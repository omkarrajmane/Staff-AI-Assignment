"""The decision split (ARCHITECTURE.md §2.5/§5).

`AdjudicationEvidence` is what the LLM emits — ADVISORY only, no field can bind a
verdict. `DecisionOutput` is what the deterministic engine renders — binding,
reproducible, and every `policy_basis` entry is a verbatim, version-pinned clause
validated against `retrieved_policy`.
"""

from typing import Optional

from pydantic import BaseModel, Field

from app.schemas.enums import ComponentEnum, DecisionVerdict


class PolicyBasisEntry(BaseModel):
    clause_id: str
    quoted_text: str          # must be a substring of a retrieved clause (§2.7 gate)
    applied_as: str           # e.g. "coverage" | "exclusion"


class AdjudicationEvidence(BaseModel):
    """LLM output — ADVISORY (§2.5). The model organizes and cites evidence;
    `recommended_action` is a suggestion the engine may overrule."""

    component: ComponentEnum
    rationale: str
    recommended_action: str                       # ADVISORY — engine may overrule
    policy_basis: list[PolicyBasisEntry] = Field(default_factory=list)
    evidence_summary: str = ""
    contradictions: list[str] = Field(default_factory=list)


class PinnedVersions(BaseModel):
    policy_version: str
    rule_table_version: str
    snapshot_version: str


class DecisionOutput(BaseModel):
    """Binding verdict from the deterministic engine (§2.5/§5).

    Invariant: `policy_basis` has >=1 verbatim, version-pinned clause validated
    against retrieved_policy; a failed citation check routes to ESCALATED.
    """

    decision: DecisionVerdict
    component: ComponentEnum
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    rationale: str
    policy_basis: list[PolicyBasisEntry] = Field(default_factory=list)
    evidence_used: list[str] = Field(default_factory=list)
    entitlement_snapshot_ref: Optional[str] = None
    missing_or_blocking: list[str] = Field(default_factory=list)
    escalation_reason: Optional[str] = None
    pinned_versions: Optional[PinnedVersions] = None
    # The adjudication ("as-of") date the engine resolved the warranty-window math
    # against — the PINNED, persisted clock input (ISO-8601 yyyy-mm-dd). Recorded so
    # the verdict is self-describing and replayable byte-for-byte: the same pinned
    # date on every re-run/replay yields the same window verdict, instead of an
    # un-pinned date.today() that could flip IN_WINDOW↔EXPIRED on a later day.
    # Optional/None on logs that predate the field (legacy fallback to today()).
    as_of_date: Optional[str] = None
