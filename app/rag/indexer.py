"""Policy indexer (ARCHITECTURE.md §4).

Chunks the policy corpus into the 14 canonical clauses defined in §4.3 and
indexes them in Chroma. Each clause's stored `text` is a verbatim substring of
the corpus so the downstream substring citation check (§2.7) passes.

Global exclusions, general-scope, and general-window clauses are always part
of the candidate set (§4.2 — no filtering by component).

Design:
- Clauses are hard-coded (§4.3 table); the policy file is only read to verify
  verbatim membership at build time (anti-hallucination gate).
- Idempotency: the collection is keyed on `policy_version`; if the collection
  already contains the correct number of clauses, build_index() is a no-op
  unless force=True.
- Embeddings: delegated entirely to app.llm.embeddings.embed so tests can
  monkeypatch it without a real OpenAI key.
"""

import json

import chromadb

import app.llm.embeddings as _emb
from app.config import get_settings

# ---------------------------------------------------------------------------
# Canonical clause table (ARCHITECTURE.md §4.3)
# Each entry: (clause_id, scope, components, verbatim_text)
# scope: "component" | "global_exclusion" | "general_scope" | "general_window"
# components: list of ComponentEnum values (empty for global/general)
# ---------------------------------------------------------------------------

def _collection_name() -> str:
    """Derive the Chroma collection name from the canonical policy_version in settings.

    Called at every build_index/retrieve_policy entry so that tests reloading
    this module after monkeypatching get_settings always see the correct name.
    """
    return f"policy_{get_settings().policy_version}"


# Module-level alias — evaluated at import/reload time so imports of COLLECTION_NAME
# reflect the settings-derived name after module reload in tests.
COLLECTION_NAME: str = _collection_name()

# Verbatim texts — must be byte-for-byte substrings of sample-policy.md
_CLAUSES: list[tuple[str, str, list[str], str]] = [
    (
        "comp.main_logic_board",
        "component",
        ["main_logic_board"],
        "Full replacement.",
    ),
    (
        "comp.led_display_touchscreen",
        "component",
        ["led_display_touchscreen"],
        "Only covers dead pixels (>5) or total backlight failure.",
    ),
    (
        "comp.charging_cable_connector",
        "component",
        ["charging_cable_connector"],
        "Covers internal wiring failure; excludes external sheath cuts.",
    ),
    (
        "comp.external_housing",
        "component",
        ["external_housing"],
        "Covers structural cracks; excludes cosmetic scratches/fading.",
    ),
    (
        "excl.tampering",
        "global_exclusion",
        [],
        "Any evidence of the internal seal being broken or screws being replaced by non-authorized parts.",
    ),
    (
        "excl.environmental",
        "global_exclusion",
        [],
        'Damage caused by submersion in liquid, fire, or "Acts of God" (lightning strikes are only covered if an approved VoltEdge surge protector was used).',
    ),
    (
        "excl.cosmetic",
        "global_exclusion",
        [],
        "Scratches, dents, or discoloration that do not impact the functional performance of the device.",
    ),
    (
        "excl.software",
        "global_exclusion",
        [],
        "Failures caused by the installation of third-party firmware or unauthorized mobile app integrations.",
    ),
    (
        "excl.debris",
        "global_exclusion",
        [],
        'Build-up of "extreme debris" or insect infestation within the cooling vents.',
    ),
    (
        "gen.scope",
        "general_scope",
        [],
        'VoltEdge warrants that the hardware components (The "Product") will be free from material defects in workmanship and materials under "Normal Use."',
    ),
    (
        "gen.normal_use.temp",
        "general_scope",
        [],
        "Operation within the temperature range of -20°C to 50°C.",
    ),
    (
        "gen.normal_use.install",
        "general_scope",
        [],
        "Installation by a certified VoltEdge technician or an authorized third-party partner.",
    ),
    (
        "gen.normal_use.power",
        "general_scope",
        [],
        "Connection to a grounded power source with surge protection (minimum 3000 Joules).",
    ),
    (
        "gen.window",
        "general_window",
        [],
        "24 months from the date of activation or 26 months from the date of manufacture, whichever occurs first.",
    ),
]


def _verify_verbatim(policy_text: str) -> None:
    """Assert every canonical clause text is a verbatim substring of policy_text.

    Raises ValueError if any clause text is missing — this guards the
    cite-or-abstain gate against silent index/corpus divergence.
    """
    for clause_id, _scope, _comps, text in _CLAUSES:
        if text not in policy_text:
            raise ValueError(
                f"Clause {clause_id!r} text not found verbatim in policy corpus.\n"
                f"  Expected substring: {text!r}"
            )


def _get_client() -> chromadb.Client:
    settings = get_settings()
    return chromadb.PersistentClient(path=settings.chroma_dir)


def build_index(force: bool = False) -> int:
    """(Re)build the Chroma policy index.

    Returns the clause count (always 14 for this corpus). Idempotent: if the
    collection already contains the correct number of clauses and force=False,
    the index is not rebuilt.

    Args:
        force: Delete and recreate the collection even if already indexed.

    Returns:
        Number of clauses indexed.
    """
    settings = get_settings()

    # Read and verify policy corpus
    policy_text = open(settings.policy_path, encoding="utf-8").read()
    _verify_verbatim(policy_text)

    client = _get_client()
    expected_count = len(_CLAUSES)
    # Resolve collection name fresh from settings so tests that monkeypatch
    # get_settings (after module reload) always use the correct derived name.
    collection_name = _collection_name()

    # Idempotency: if collection exists with the correct id set AND verbatim
    # texts, skip rebuild.  Count-only is insufficient — a stale/corrupt
    # 14-row collection would pass the count check while containing wrong text,
    # breaking the §4 cite-or-abstain guarantee (R4-M2).
    if not force:
        try:
            col = client.get_collection(name=collection_name)
            if col.count() == expected_count:
                canonical_ids = {clause_id for clause_id, _, _, _ in _CLAUSES}
                canonical_texts: dict[str, str] = {
                    clause_id: text for clause_id, _, _, text in _CLAUSES
                }
                stored = col.get(include=["documents"])  # ids always returned
                stored_ids = set(stored["ids"])
                stored_text_by_id: dict[str, str] = dict(
                    zip(stored["ids"], stored["documents"])
                )
                ids_match = stored_ids == canonical_ids
                texts_match = ids_match and all(
                    stored_text_by_id.get(cid) == canonical_texts[cid]
                    for cid in canonical_ids
                )
                if ids_match and texts_match:
                    return expected_count
                # Fall through to rebuild — mismatch detected
        except Exception:
            pass  # collection doesn't exist yet — fall through to creation

    # Delete existing collection if present (force or stale count)
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    col = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # Embed all clause texts in one batch
    texts = [text for _, _, _, text in _CLAUSES]
    embeddings = _emb.embed(texts)

    ids = [clause_id for clause_id, _, _, _ in _CLAUSES]
    metadatas = [
        {
            "clause_id": clause_id,
            "scope": scope,
            "components": json.dumps(components),
        }
        for clause_id, scope, components, _ in _CLAUSES
    ]

    col.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    return col.count()
