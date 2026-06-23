"""Policy retriever (ARCHITECTURE.md §4): cite-or-abstain.

Full-retrieve strategy (§4.2 / §4.4 — NO pruning):
  1. All clauses whose `components` intersect the requested components
     (every candidate, never just one).
  2. UNION all global_exclusion clauses (unconditionally).
  3. UNION all general_scope clauses (gen.scope, gen.normal_use.*) (unconditionally).
  4. UNION general_window clause (unconditionally).

Scores rank clauses by relevance to query_aspects but NEVER remove a clause.
Pruning by score is forbidden (that was the v1 recall bug).

abstain = (max_score < settings.rag_abstain_threshold)

Scoring (PER-ASPECT MAX, not centroid):
  - Embed each query aspect INDIVIDUALLY (after underscore->space, lowercase
    normalization), then score a clause as the MAX cosine over those aspect vectors.
  - max_score is the max per-clause score; abstain still means max_score < τ.
  - This replaces the v1 averaged-centroid query vector: averaging heterogeneous
    aspects matched no clause well and spuriously abstained even with the on-target
    clause present. A single strong aspect now lifts its clause above τ on its own.
  - For deterministic testing the embedder is monkeypatched; no real API call needed.
"""

import json

import chromadb

import app.llm.embeddings as _emb
from app.config import get_settings
from app.rag.indexer import _collection_name, _CLAUSES
from app.schemas.enums import ComponentEnum
from app.schemas.policy import PolicyClause, PolicyResult


def _get_client() -> chromadb.Client:
    settings = get_settings()
    return chromadb.PersistentClient(path=settings.chroma_dir)


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x * x for x in a) ** 0.5
    mag_b = sum(x * x for x in b) ** 0.5
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot / (mag_a * mag_b)


def _normalize_aspect(aspect: str) -> str:
    """Normalize a single query aspect BEFORE embedding (scoring-only de-noising).

    The orchestrator (app/agent/orchestrator.py:314-326) builds query_aspects as
    ``[symptom] + present damage-category field_names`` — and those field_names are
    snake_case enum names ("dead_pixels", "cosmetic_only", "backlight_failure").
    A snake_case token embeds further from the natural-language clause text than the
    plain phrase does, which depresses the per-aspect cosine and can push an
    otherwise-matching clause below τ. Replacing underscores with spaces and
    lowercasing ("dead_pixels" -> "dead pixels", "cosmetic_only" -> "cosmetic only")
    closes that gap.

    Scoping note: this normalization is applied ONLY to the text we embed for
    SCORING. It never mutates the clause texts (which must stay verbatim for the
    §2.7/§4.7 substring citation gate) nor the returned aspect/clause objects.
    """
    return aspect.replace("_", " ").lower()


def retrieve_policy(
    query_aspects: list[str], components: list[ComponentEnum]
) -> PolicyResult:
    """Retrieve verbatim policy clauses for cite-or-abstain.

    Args:
        query_aspects: Free-text aspect tokens describing the claim
                       (e.g. ["structural_crack", "cosmetic_only"]).
        components:    Candidate components resolved upstream by the orchestrator.
                       A LIST per §4.4 — each component's clause is included.

    Returns:
        PolicyResult with the full candidate clause set, per-clause scores,
        max_score, and abstain flag.
    """
    settings = get_settings()
    client = _get_client()
    col = client.get_collection(name=_collection_name())

    component_values = {c.value for c in components}

    # -----------------------------------------------------------------------
    # Fetch all documents from Chroma (full collection — no similarity filter)
    # -----------------------------------------------------------------------
    all_docs = col.get(include=["documents", "metadatas", "embeddings"])

    # Build a lookup: clause_id -> (text, scope, components, embedding)
    stored: dict[str, tuple[str, str, list[str], list[float]]] = {}
    for doc, meta, emb in zip(
        all_docs["documents"], all_docs["metadatas"], all_docs["embeddings"]
    ):
        clause_id = meta["clause_id"]
        scope = meta["scope"]
        comps: list[str] = json.loads(meta["components"])
        stored[clause_id] = (doc, scope, comps, list(emb))

    # -----------------------------------------------------------------------
    # Select candidate clause ids (full-retrieve, §4.2)
    # -----------------------------------------------------------------------
    selected_ids: set[str] = set()

    for clause_id, (_, scope, comps, _emb_vec) in stored.items():
        if scope == "component":
            # Include if any stored component intersects the requested components
            if set(comps) & component_values:
                selected_ids.add(clause_id)
        else:
            # global_exclusion, general_scope, general_window — always included
            selected_ids.add(clause_id)

    # -----------------------------------------------------------------------
    # Score each selected clause against query_aspects — PER-ASPECT MAX.
    # -----------------------------------------------------------------------
    # A clause's score is the MAX cosine over the INDIVIDUAL aspect embeddings,
    # NOT the cosine to an averaged centroid. Averaging was the verdict-critical
    # bug: heterogeneous aspects (free-text symptom + snake_case enum names, e.g.
    # ["black dots appeared on the display", "cosmetic_only", "dead_pixels"]) pull
    # the centroid "between" them so it matches NO clause well, spuriously abstaining
    # even when the on-target clause is in the candidate set. With per-aspect MAX a
    # single strongly-matching aspect (e.g. "dead pixels" -> comp.led_display_touchscreen)
    # lifts its clause above τ regardless of the other noisy aspects.
    #
    # Aspects are normalized (underscores->spaces, lowercased) and embedded
    # individually — never collapsed into a centroid. We embed each NORMALIZED aspect
    # but keep the un-normalized clause texts untouched (§2.7/§4.7 verbatim citations).
    if query_aspects:
        aspect_embeddings = _emb.embed([_normalize_aspect(a) for a in query_aspects])
    else:
        # No aspects → no signal → every clause scores 0.0 → abstain (unchanged §4.5).
        aspect_embeddings = []

    policy_version = settings.policy_version
    clauses: list[PolicyClause] = []
    for clause_id in selected_ids:
        text, _scope, _comps, emb_vec = stored[clause_id]
        # max over per-aspect cosines; clamp each to [0, 1] (deterministic test
        # vectors can be negative). default=0.0 covers the empty-aspects case.
        score = max(
            (max(0.0, _cosine(av, emb_vec)) for av in aspect_embeddings),
            default=0.0,
        )
        clauses.append(PolicyClause(
            clause_id=clause_id,
            text=text,
            score=score,
            policy_version=policy_version,  # §4.6/§4.7 canonical version carried end-to-end
        ))

    # Sort descending by score for readability; ordering does not affect logic
    clauses.sort(key=lambda c: c.score, reverse=True)

    max_score = max((c.score for c in clauses), default=0.0)
    abstain = max_score < settings.rag_abstain_threshold

    return PolicyResult(clauses=clauses, max_score=max_score, abstain=abstain)
