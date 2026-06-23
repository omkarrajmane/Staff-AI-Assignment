"""RAG retrieval contracts (ARCHITECTURE.md §4).

The retriever returns verbatim policy clauses for cite-or-abstain. A clause's
`text` MUST be a verbatim substring of the policy corpus so the decision
engine's substring citation check (§2.7/§4) can validate every citation.
"""

from typing import Optional

from pydantic import BaseModel, Field


class PolicyClause(BaseModel):
    clause_id: str
    text: str                            # verbatim substring of the policy corpus (cite-or-abstain)
    score: float = 0.0
    policy_version: Optional[str] = None  # §4.6/§4.7 canonical version carried end-to-end


class PolicyResult(BaseModel):
    """Result of retrieve_policy (§4). `abstain=True` => no clause cleared the
    threshold; the engine must NOT infer a verdict from a generic photo (§0.6)."""

    clauses: list[PolicyClause] = Field(default_factory=list)
    max_score: float = 0.0
    abstain: bool = True
