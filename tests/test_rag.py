"""RAG indexer + retriever tests (TDD-first).

Tests cover:
  1. build_index ingests exactly the 14 clauses; each text is verbatim substring of policy.
  2. Global exclusions always appear in retrieve_policy results.
  3. crack-on-glass: multi-component query returns both component clauses + all globals + gen.*.
  4. Abstain flag behaviour (below-threshold → abstain=True; on-target → abstain=False, full set).
  5. Idempotent re-index: calling build_index() twice doesn't duplicate clauses.

Mocking strategy: monkeypatch `app.llm.embeddings.embed` with a deterministic fake that returns
fixed-length vectors so no OpenAI key is needed. Chroma uses a temp dir (tmp_path) so the real
data/chroma is never touched.
"""

import math
import pytest

from app.schemas.enums import ComponentEnum
from app.schemas.policy import PolicyClause, PolicyResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

EMBEDDING_DIM = 8  # small deterministic dimension for tests


def _fake_embed(texts: list[str], *, batch_size: int = 100) -> list[list[float]]:
    """Deterministic embedder: each text maps to a unique unit vector based on its hash."""
    results: list[list[float]] = []
    for text in texts:
        seed = hash(text) & 0xFFFFFFFF
        vec = [(((seed >> i) & 1) * 2.0 - 1.0) for i in range(EMBEDDING_DIM)]
        mag = math.sqrt(sum(v * v for v in vec)) or 1.0
        results.append([v / mag for v in vec])
    return results


@pytest.fixture()
def rag_env(tmp_path, monkeypatch):
    """Patch embedder and chroma dir; return (build_index, retrieve_policy) callables."""
    # Patch the embeddings module before importing indexer/retriever
    import app.llm.embeddings as emb_mod
    monkeypatch.setattr(emb_mod, "embed", _fake_embed)

    # Override settings so chroma writes to tmp dir, not data/chroma
    import app.config as cfg_mod
    from app.config import Settings

    fake_settings = Settings(
        openai_api_key="test",
        chroma_dir=str(tmp_path / "chroma"),
        rag_abstain_threshold=0.50,
    )
    monkeypatch.setattr(cfg_mod, "get_settings", lambda: fake_settings)

    # Clear lru_cache if it was already populated
    try:
        cfg_mod.get_settings.cache_clear()
    except AttributeError:
        pass

    # Now import the modules under test (after monkeypatching)
    import importlib
    import app.rag.indexer as idx_mod
    import app.rag.retriever as ret_mod
    importlib.reload(idx_mod)
    importlib.reload(ret_mod)

    return idx_mod.build_index, ret_mod.retrieve_policy, fake_settings


# ---------------------------------------------------------------------------
# The 14 canonical clauses (brief §4.3 table) — ids and texts must be exact
# ---------------------------------------------------------------------------

EXPECTED_CLAUSES: list[tuple[str, str]] = [
    ("comp.main_logic_board",           "Full replacement."),
    ("comp.led_display_touchscreen",    "Only covers dead pixels (>5) or total backlight failure."),
    ("comp.charging_cable_connector",   "Covers internal wiring failure; excludes external sheath cuts."),
    ("comp.external_housing",           "Covers structural cracks; excludes cosmetic scratches/fading."),
    ("excl.tampering",                  "Any evidence of the internal seal being broken or screws being replaced by non-authorized parts."),
    ("excl.environmental",              'Damage caused by submersion in liquid, fire, or "Acts of God" (lightning strikes are only covered if an approved VoltEdge surge protector was used).'),
    ("excl.cosmetic",                   "Scratches, dents, or discoloration that do not impact the functional performance of the device."),
    ("excl.software",                   "Failures caused by the installation of third-party firmware or unauthorized mobile app integrations."),
    ("excl.debris",                     'Build-up of "extreme debris" or insect infestation within the cooling vents.'),
    ("gen.scope",                       'VoltEdge warrants that the hardware components (The "Product") will be free from material defects in workmanship and materials under "Normal Use."'),
    ("gen.normal_use.temp",             "Operation within the temperature range of -20°C to 50°C."),
    ("gen.normal_use.install",          "Installation by a certified VoltEdge technician or an authorized third-party partner."),
    ("gen.normal_use.power",            "Connection to a grounded power source with surge protection (minimum 3000 Joules)."),
    ("gen.window",                      "24 months from the date of activation or 26 months from the date of manufacture, whichever occurs first."),
]

GLOBAL_EXCLUSION_IDS = {
    "excl.tampering", "excl.environmental", "excl.cosmetic", "excl.software", "excl.debris",
}

GENERAL_SCOPE_IDS = {
    "gen.scope", "gen.normal_use.temp", "gen.normal_use.install", "gen.normal_use.power",
}

GENERAL_WINDOW_IDS = {"gen.window"}


# ---------------------------------------------------------------------------
# Test 1 — build_index returns exactly 14 clauses, each verbatim in policy file
# ---------------------------------------------------------------------------

def test_build_index_clause_count_and_verbatim(rag_env):
    """build_index() must return 14 and every clause text must be in sample-policy.md."""
    build_index, _, settings = rag_env

    policy_text = open("sample-policy.md", encoding="utf-8").read()

    count = build_index()

    assert count == len(EXPECTED_CLAUSES), (
        f"Expected {len(EXPECTED_CLAUSES)} clauses, got {count}"
    )

    # Round-trip: retrieve all clauses to check verbatim membership
    from app.rag.retriever import retrieve_policy
    import app.config as cfg_mod
    import app.llm.embeddings as emb_mod
    # ensure monkeypatches are active
    result = retrieve_policy(
        query_aspects=["check_all"],
        components=[
            ComponentEnum.MAIN_LOGIC_BOARD,
            ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            ComponentEnum.CHARGING_CABLE_CONNECTOR,
            ComponentEnum.EXTERNAL_HOUSING,
        ],
    )

    stored_ids = {c.clause_id for c in result.clauses}
    for clause_id, text in EXPECTED_CLAUSES:
        assert text in policy_text, (
            f"Clause {clause_id!r} text not found verbatim in sample-policy.md: {text!r}"
        )
        assert clause_id in stored_ids, f"Clause {clause_id!r} missing from index"


# ---------------------------------------------------------------------------
# Test 2 — global exclusions always appear (even for unrelated component query)
# ---------------------------------------------------------------------------

def test_global_exclusions_always_present(rag_env):
    """retrieve_policy for main_logic_board must still return all 5 excl.* and gen.scope."""
    build_index, retrieve_policy, _ = rag_env

    build_index()

    result = retrieve_policy(
        query_aspects=["dead_pixels"],
        components=[ComponentEnum.MAIN_LOGIC_BOARD],
    )

    result_ids = {c.clause_id for c in result.clauses}

    for excl_id in GLOBAL_EXCLUSION_IDS:
        assert excl_id in result_ids, (
            f"Global exclusion {excl_id!r} missing from retrieve_policy result"
        )
    assert "gen.scope" in result_ids, "gen.scope clause missing from result"


# ---------------------------------------------------------------------------
# Test 3 — crack-on-glass: multi-component returns both component clauses + all globals
# ---------------------------------------------------------------------------

def test_crack_on_glass_multi_component(rag_env):
    """crack-on-glass scenario: both led_display_touchscreen and external_housing returned."""
    build_index, retrieve_policy, _ = rag_env

    build_index()

    result = retrieve_policy(
        query_aspects=["structural_crack", "cosmetic_only"],
        components=[
            ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            ComponentEnum.EXTERNAL_HOUSING,
        ],
    )

    result_ids = {c.clause_id for c in result.clauses}

    # Both component clauses must be present
    assert "comp.led_display_touchscreen" in result_ids, (
        "comp.led_display_touchscreen missing from crack-on-glass result"
    )
    assert "comp.external_housing" in result_ids, (
        "comp.external_housing missing from crack-on-glass result"
    )

    # All global exclusions present
    for excl_id in GLOBAL_EXCLUSION_IDS:
        assert excl_id in result_ids, f"{excl_id!r} missing from crack-on-glass result"

    # All general scope clauses present
    for gen_id in GENERAL_SCOPE_IDS:
        assert gen_id in result_ids, f"{gen_id!r} missing from crack-on-glass result"

    # General window present
    assert "gen.window" in result_ids, "gen.window missing from crack-on-glass result"


# ---------------------------------------------------------------------------
# Test 4a — below-threshold → abstain=True (but full clause set still returned)
# ---------------------------------------------------------------------------

def test_abstain_below_threshold(rag_env, monkeypatch):
    """When threshold is very high, max_score < threshold → abstain=True, clauses still present."""
    build_index, retrieve_policy, settings = rag_env

    # Force abstain by pushing threshold above any possible score
    monkeypatch.setattr(settings, "rag_abstain_threshold", 999.0)

    build_index()

    result = retrieve_policy(
        query_aspects=["xyzzy_no_match_at_all"],
        components=[ComponentEnum.MAIN_LOGIC_BOARD],
    )

    assert result.abstain is True, f"Expected abstain=True, got abstain={result.abstain}"
    # Full clause set still returned despite abstain (no pruning)
    assert len(result.clauses) > 0, "Clauses must still be returned even when abstain=True"


# ---------------------------------------------------------------------------
# Test 4b — on-target query → abstain=False
# ---------------------------------------------------------------------------

def test_abstain_false_on_target(rag_env):
    """On-target query with threshold=0.0 → abstain=False; full clause set returned (no pruning).

    With threshold=0.0 and scores clamped to [0, 1], max_score >= 0.0 is always true
    for a non-empty result set, so abstain=False is guaranteed and meaningful.
    This directly exercises the abstain=False path that the prior vacuous version skipped.
    """
    build_index, retrieve_policy, settings = rag_env

    # Push threshold to 0.0 so any non-negative max_score avoids abstain.
    # Scores are clamped to [0, 1] in the retriever, so max_score >= 0.0 always holds
    # when clauses are returned — making abstain=False deterministic and non-trivial.
    settings.rag_abstain_threshold = 0.0

    build_index()

    # Query aspects that map to comp.external_housing ("structural cracks" / "cosmetic scratches").
    # The embedder is deterministic, so the cosine score is fixed; what matters is it's >= 0.0.
    result = retrieve_policy(
        query_aspects=["structural_crack", "covers_structural_cracks"],
        components=[ComponentEnum.EXTERNAL_HOUSING],
    )

    # Core assertion: abstain must be False on an on-target retrieval with threshold=0.0
    assert result.abstain is False, (
        f"Expected abstain=False with threshold=0.0, got abstain={result.abstain} "
        f"(max_score={result.max_score})"
    )

    # Full clause set returned — no pruning regardless of abstain
    assert len(result.clauses) > 0, "Clause list must not be empty"
    assert isinstance(result.max_score, float)
    assert result.max_score >= 0.0, f"max_score should be non-negative, got {result.max_score}"

    result_ids = {c.clause_id for c in result.clauses}

    # Component clause for the queried component must be present
    assert "comp.external_housing" in result_ids, (
        "comp.external_housing clause missing from on-target result"
    )

    # All global exclusions must still be present (full-retrieve, no pruning)
    for excl_id in GLOBAL_EXCLUSION_IDS:
        assert excl_id in result_ids, (
            f"Global exclusion {excl_id!r} missing from on-target result"
        )


# ---------------------------------------------------------------------------
# Test 5 — idempotent re-index: calling build_index() twice doesn't duplicate clauses
# ---------------------------------------------------------------------------

def test_build_index_idempotent(rag_env):
    """Calling build_index() twice returns the same clause count without duplication."""
    build_index, retrieve_policy, _ = rag_env

    count1 = build_index()
    count2 = build_index()

    assert count1 == count2 == len(EXPECTED_CLAUSES), (
        f"Idempotency failed: first={count1}, second={count2}, expected={len(EXPECTED_CLAUSES)}"
    )

    # Verify no duplicates in the stored collection
    result = retrieve_policy(
        query_aspects=["check_all"],
        components=[
            ComponentEnum.MAIN_LOGIC_BOARD,
            ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            ComponentEnum.CHARGING_CABLE_CONNECTOR,
            ComponentEnum.EXTERNAL_HOUSING,
        ],
    )
    clause_ids = [c.clause_id for c in result.clauses]
    assert len(clause_ids) == len(set(clause_ids)), (
        f"Duplicate clause_ids after double index: {clause_ids}"
    )


# ---------------------------------------------------------------------------
# Test 6 — R4-M2: stale/corrupt collection with correct count must be REBUILT
# ---------------------------------------------------------------------------

def test_build_index_rebuilds_on_corrupt_content(rag_env):
    """R4-M2: build_index() must verify stored content, not just count.

    Pre-populate a Chroma collection with the correct number of rows (14)
    but with WRONG text for one clause. Then call build_index() without
    force=True and assert it detects the mismatch and rebuilds, so a
    subsequent retrieve returns canonical verbatim text (corrupt text is gone).
    """
    build_index, retrieve_policy, settings = rag_env

    import chromadb
    import json
    from app.rag.indexer import _CLAUSES, COLLECTION_NAME

    # Seed the collection with 14 rows, but corrupt one clause's text
    client = chromadb.PersistentClient(path=settings.chroma_dir)
    col = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    CORRUPT_TEXT = "CORRUPT: this text is not from sample-policy.md"
    ids = []
    embeddings = []
    documents = []
    metadatas = []

    import math

    def _local_embed(text: str) -> list[float]:
        seed = hash(text) & 0xFFFFFFFF
        vec = [(((seed >> i) & 1) * 2.0 - 1.0) for i in range(8)]
        mag = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / mag for v in vec]

    for i, (clause_id, scope, components, canonical_text) in enumerate(_CLAUSES):
        # Corrupt the first clause's text; leave the rest canonical
        text = CORRUPT_TEXT if i == 0 else canonical_text
        ids.append(clause_id)
        embeddings.append(_local_embed(text))
        documents.append(text)
        metadatas.append({
            "clause_id": clause_id,
            "scope": scope,
            "components": json.dumps(components),
        })

    col.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    # Verify the corrupt collection has the right count (14) before the test
    assert col.count() == len(_CLAUSES), "Pre-condition: seeded collection must have 14 rows"

    # Call build_index() without force — must detect mismatch and rebuild
    count = build_index()
    assert count == len(_CLAUSES), f"Expected {len(_CLAUSES)}, got {count}"

    # Verify the rebuilt collection has canonical text, not the corrupt text
    import app.config as cfg_mod
    rebuilt_client = chromadb.PersistentClient(path=settings.chroma_dir)
    rebuilt_col = rebuilt_client.get_collection(name=COLLECTION_NAME)
    all_docs = rebuilt_col.get(include=["documents"])

    stored_texts = set(all_docs["documents"])
    assert CORRUPT_TEXT not in stored_texts, (
        "Corrupt text still present after build_index() — rebuild did NOT happen"
    )

    # The first clause's canonical text must now be present
    canonical_first = _CLAUSES[0][3]
    assert canonical_first in stored_texts, (
        f"Canonical text for first clause missing after rebuild: {canonical_first!r}"
    )


# ---------------------------------------------------------------------------
# Test R5-M2a — indexer collection name is derived from settings.policy_version
# ---------------------------------------------------------------------------

def test_indexer_collection_uses_settings_policy_version(rag_env, monkeypatch):
    """R5-M2: the Chroma collection name must be derived from settings.policy_version,
    not a hard-coded literal like 'policy_v1'.

    The canonical collection name must equal f"policy_{settings.policy_version}"
    (or a settings-derived equivalent). Here we verify that calling build_index()
    with a custom policy_version creates a collection whose name matches the
    settings-derived value — not the old hard-coded 'policy_v1'.
    """
    import chromadb
    import app.rag.indexer as idx_mod

    build_index, _, settings = rag_env

    # Build the index
    count = build_index()
    assert count == len(EXPECTED_CLAUSES)

    # The collection must be named after the settings policy_version
    expected_collection = f"policy_{settings.policy_version}"
    client = chromadb.PersistentClient(path=settings.chroma_dir)
    # get_collection raises if it doesn't exist
    col = client.get_collection(name=expected_collection)
    assert col.count() == len(EXPECTED_CLAUSES), (
        f"Collection '{expected_collection}' should have {len(EXPECTED_CLAUSES)} clauses"
    )


# ---------------------------------------------------------------------------
# Test R5-M2b — retrieved clauses carry policy_version from settings
# ---------------------------------------------------------------------------

def test_retrieved_clauses_carry_policy_version(rag_env):
    """R5-M2: every PolicyClause returned by retrieve_policy must have
    policy_version == settings.policy_version (the single canonical constant).
    """
    build_index, retrieve_policy, settings = rag_env

    build_index()

    result = retrieve_policy(
        query_aspects=["structural_crack"],
        components=[ComponentEnum.EXTERNAL_HOUSING],
    )

    assert len(result.clauses) > 0, "Clauses must be returned"
    for clause in result.clauses:
        assert clause.policy_version == settings.policy_version, (
            f"Clause {clause.clause_id!r} has policy_version={clause.policy_version!r}, "
            f"expected {settings.policy_version!r}"
        )


def test_build_index_rebuilds_on_extra_id(rag_env):
    """R4-M2 variant: collection with correct count but a WRONG id must be rebuilt.

    Seed 13 canonical clauses + 1 row with a bogus id (same count = 14).
    build_index() must detect the id mismatch and rebuild so the canonical
    id set is restored exactly.
    """
    build_index, retrieve_policy, settings = rag_env

    import chromadb
    import json
    import math
    from app.rag.indexer import _CLAUSES, COLLECTION_NAME

    def _local_embed(text: str) -> list[float]:
        seed = hash(text) & 0xFFFFFFFF
        vec = [(((seed >> i) & 1) * 2.0 - 1.0) for i in range(8)]
        mag = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / mag for v in vec]

    client = chromadb.PersistentClient(path=settings.chroma_dir)
    col = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Use 13 canonical clauses + 1 bogus id (total = 14, same count)
    BOGUS_ID = "bogus.noncanonical_id"
    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for clause_id, scope, components, text in _CLAUSES[:-1]:  # first 13
        ids.append(clause_id)
        embeddings.append(_local_embed(text))
        documents.append(text)
        metadatas.append({
            "clause_id": clause_id,
            "scope": scope,
            "components": json.dumps(components),
        })

    # Add bogus row in place of the 14th canonical clause
    ids.append(BOGUS_ID)
    embeddings.append(_local_embed("bogus text"))
    documents.append("bogus text")
    metadatas.append({"clause_id": BOGUS_ID, "scope": "general_scope", "components": "[]"})

    col.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    assert col.count() == len(_CLAUSES), "Pre-condition: seeded collection must have 14 rows"

    # build_index() must detect the wrong id and rebuild
    count = build_index()
    assert count == len(_CLAUSES)

    rebuilt_client = chromadb.PersistentClient(path=settings.chroma_dir)
    rebuilt_col = rebuilt_client.get_collection(name=COLLECTION_NAME)
    all_data = rebuilt_col.get(include=["documents"])
    stored_ids = set(all_data["ids"])

    assert BOGUS_ID not in stored_ids, (
        "Bogus id still present after build_index() — rebuild did NOT happen"
    )
    canonical_last_id = _CLAUSES[-1][0]
    assert canonical_last_id in stored_ids, (
        f"Last canonical id {canonical_last_id!r} missing after rebuild"
    )


# ---------------------------------------------------------------------------
# Per-aspect MAX scoring (verdict-critical fix)
# ---------------------------------------------------------------------------
#
# These tests pin the CORE of the fix: a clause is scored as the MAX cosine over
# the INDIVIDUAL aspect embeddings, NOT the cosine to an averaged centroid. The
# averaging bug let heterogeneous aspects (free-text symptom + snake_case enum
# names) point the centroid "between" clauses, matching none well, spuriously
# abstaining even when the on-target clause was in the candidate set.
#
# To make the contrast deterministic we use a CONTROLLED embedder keyed by text:
# the target clause's verbatim text and ONE on-target aspect map to the SAME unit
# vector; the other (noise) aspects map to vectors ORTHOGONAL to it. With that
# setup the per-aspect MAX score for the target clause is exactly 1.0, while the
# OLD averaged-centroid score would have been well below τ (we compute it below).

# Canonical LED-display clause text (must stay byte-identical to the indexer's).
_LED_CLAUSE_ID = "comp.led_display_touchscreen"
_LED_CLAUSE_TEXT = "Only covers dead pixels (>5) or total backlight failure."

# 8-dim controlled basis vectors (mirrors EMBEDDING_DIM). Each is a UNIT vector
# along one axis, so any two distinct ones are orthogonal (cosine 0.0).
_E0 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # the "on-target" direction
_E1 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # noise aspect A
_E2 = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # noise aspect B


def _controlled_rag_env(tmp_path, monkeypatch, vec_by_text: dict[str, list[float]]):
    """Build a rag_env whose embedder maps each text to a CALLER-CHOSEN vector.

    Unknown texts fall back to a fixed orthogonal "junk" axis (last dim) so every
    other (non-target) clause scores ~0 against the on-target aspect — keeping the
    test focused on the single clause/aspect pair under inspection.
    """
    def _controlled_embed(texts, *, batch_size: int = 100):
        out = []
        for t in texts:
            if t in vec_by_text:
                out.append(list(vec_by_text[t]))
            else:
                # Orthogonal junk axis (last dim) — distinct from _E0/_E1/_E2.
                junk = [0.0] * EMBEDDING_DIM
                junk[EMBEDDING_DIM - 1] = 1.0
                out.append(junk)
        return out

    import app.llm.embeddings as emb_mod
    monkeypatch.setattr(emb_mod, "embed", _controlled_embed)

    import app.config as cfg_mod
    from app.config import Settings

    fake_settings = Settings(
        openai_api_key="test",
        chroma_dir=str(tmp_path / "chroma"),
        rag_abstain_threshold=0.50,
    )
    monkeypatch.setattr(cfg_mod, "get_settings", lambda: fake_settings)
    try:
        cfg_mod.get_settings.cache_clear()
    except AttributeError:
        pass

    import importlib
    import app.rag.indexer as idx_mod
    import app.rag.retriever as ret_mod
    importlib.reload(idx_mod)
    importlib.reload(ret_mod)
    return idx_mod.build_index, ret_mod.retrieve_policy, fake_settings


def test_per_aspect_max_beats_averaging(tmp_path, monkeypatch):
    """Per-aspect MAX lifts the on-target clause above τ where averaging would abstain.

    Controlled setup:
      - The LED clause's stored embedding = _E0.
      - Aspect "dead pixels" (normalized from "dead_pixels") also embeds to _E0
        → cosine(aspect, clause) == 1.0.
      - Two noise aspects embed to _E1 and _E2 (orthogonal to _E0)
        → cosine(noise, clause) == 0.0.

    With PER-ASPECT MAX the clause scores max(1.0, 0.0, 0.0) == 1.0 ≥ τ (0.50)
    → NOT abstain.

    Contrast — the OLD averaged centroid would be (E0+E1+E2)/3 then re-normalized
    to (1,1,1,0…)/√3; its cosine to the clause (_E0) is (1/√3)/1 ≈ 0.577 here for
    THREE aspects, but the failure mode generalizes: with N noisy aspects the
    centroid cosine decays ~1/√N and drops below τ. We assert the MAX path holds at
    1.0 regardless of how many noise aspects dilute the mean.
    """
    build_index, retrieve_policy, settings = _controlled_rag_env(
        tmp_path,
        monkeypatch,
        vec_by_text={
            # Stored clause embedding (indexer embeds the verbatim clause text).
            _LED_CLAUSE_TEXT: list(_E0),
            # On-target aspect — note the NORMALIZED form is what gets embedded.
            "dead pixels": list(_E0),
            # Noise aspects (already lowercase/underscore-free → unchanged).
            "noise one": list(_E1),
            "noise two": list(_E2),
        },
    )

    build_index()

    result = retrieve_policy(
        # snake_case enum name on purpose — normalization turns it into "dead pixels".
        query_aspects=["dead_pixels", "noise one", "noise two"],
        components=[ComponentEnum.LED_DISPLAY_TOUCHSCREEN],
    )

    led = next(c for c in result.clauses if c.clause_id == _LED_CLAUSE_ID)
    assert led.score == pytest.approx(1.0), (
        f"per-aspect MAX must score the on-target clause ~1.0, got {led.score}"
    )
    assert result.max_score == pytest.approx(1.0)
    assert result.abstain is False, (
        "a single strongly-matching aspect must clear τ regardless of noise aspects"
    )

    # Sanity: the OLD averaged-centroid cosine for this exact setup is ~0.577,
    # which is > τ for THREE aspects but illustrates the dilution; prove the MAX
    # path strictly dominates the mean of the per-aspect cosines (1.0 vs 0.333).
    mean_of_cosines = (1.0 + 0.0 + 0.0) / 3
    assert led.score > mean_of_cosines, (
        "MAX over per-aspect cosines must dominate the averaged signal"
    )


def test_per_aspect_max_survives_heavy_noise(tmp_path, monkeypatch):
    """With MANY noise aspects, MAX still clears τ where the centroid would abstain.

    Stack the LED clause's single on-target aspect ("dead pixels" → _E0) against
    FIVE orthogonal noise aspects. The averaged-centroid cosine decays to
    (1/√6) ≈ 0.408 < τ (0.50) → averaging ABSTAINS. Per-aspect MAX stays at 1.0
    → does NOT abstain. This is the dead-pixel golden-path failure in miniature.
    """
    # Five distinct orthogonal noise axes (dims 1..5), each a unit vector.
    noise_texts = {f"noise {i}": [1.0 if j == i else 0.0 for j in range(EMBEDDING_DIM)]
                   for i in range(1, 6)}

    build_index, retrieve_policy, settings = _controlled_rag_env(
        tmp_path,
        monkeypatch,
        vec_by_text={
            _LED_CLAUSE_TEXT: list(_E0),
            "dead pixels": list(_E0),
            **noise_texts,
        },
    )

    build_index()

    result = retrieve_policy(
        query_aspects=["dead_pixels", *noise_texts.keys()],
        components=[ComponentEnum.LED_DISPLAY_TOUCHSCREEN],
    )

    led = next(c for c in result.clauses if c.clause_id == _LED_CLAUSE_ID)
    assert led.score == pytest.approx(1.0)
    assert result.abstain is False

    # Demonstrate the averaging contrast explicitly: centroid of [_E0, 5 orthogonal
    # noise axes] normalized has cosine (1/√6) ≈ 0.408 to _E0 — BELOW τ=0.50.
    centroid_cosine = 1.0 / (6 ** 0.5)
    assert centroid_cosine < settings.rag_abstain_threshold, (
        "precondition: averaging WOULD have abstained on this aspect set"
    )
    assert led.score > centroid_cosine


def test_dead_pixel_aspect_set_selects_and_scores_led_clause(tmp_path, monkeypatch):
    """The dead-pixel golden aspect set picks + scores the LED clause above τ (no abstain).

    Aspect set mirrors what the orchestrator builds for the dead-pixel path:
    ["<symptom>", "cosmetic_only", "dead_pixels"]. Under a fake embedder that gives
    the normalized "dead pixels" aspect the LED clause's stored vector, retrieval
    must (a) include comp.led_display_touchscreen in the candidate set and
    (b) score it ≥ τ so retrieval does NOT abstain — the exact regression that used
    to short-circuit POLICY_LOOKUP to NEEDS_MORE_INFO before diagnostic capture.
    """
    build_index, retrieve_policy, settings = _controlled_rag_env(
        tmp_path,
        monkeypatch,
        vec_by_text={
            _LED_CLAUSE_TEXT: list(_E0),
            "dead pixels": list(_E0),            # on-target aspect → clause vector
            "cosmetic only": list(_E1),          # normalized "cosmetic_only" (noise)
            "black dots appeared on the display": list(_E2),  # free-text symptom (noise)
        },
    )

    build_index()

    result = retrieve_policy(
        query_aspects=[
            "black dots appeared on the display",  # symptom
            "cosmetic_only",                       # snake_case enum name
            "dead_pixels",                         # snake_case enum name
        ],
        components=[ComponentEnum.LED_DISPLAY_TOUCHSCREEN],
    )

    result_ids = {c.clause_id for c in result.clauses}
    assert _LED_CLAUSE_ID in result_ids, "LED display clause must be a candidate"

    led = next(c for c in result.clauses if c.clause_id == _LED_CLAUSE_ID)
    assert led.score >= settings.rag_abstain_threshold, (
        f"LED clause must clear τ via the 'dead pixels' aspect, got {led.score}"
    )
    assert result.abstain is False, (
        "dead-pixel aspect set must NOT abstain once the LED clause clears τ"
    )
