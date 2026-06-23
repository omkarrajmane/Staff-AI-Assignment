"""ClaimState — the single typed claim object (ARCHITECTURE.md §2.2).

This is the assembly buffer for AdjudicationEvidence and the audit record for the
eventual DecisionOutput. In production this is persisted by a graph checkpointer
keyed by claim_id; at P0 it is either carried in-memory for structured requests
or rehydrated from the JSONL event log for chat requests.

P0 NOTE: registry / fraud / diagnostic accumulators are present for contract
fidelity but are stubbed (architecture-only). Optional everywhere so partial
state is valid mid-flow.
"""

from typing import Optional, TypedDict

from app.schemas.adjudication import AdjudicationEvidence, DecisionOutput, PinnedVersions
from app.schemas.damage_report import VoltEdgeDamageReport
from app.schemas.dialogue import DialoguePhase, SlotRecord
from app.schemas.entitlement import EntitlementSnapshot
from app.schemas.enums import CanonicalStage, ComponentEnum
from app.schemas.policy import PolicyResult


class Message(TypedDict):
    role: str
    content: str


class Issue(TypedDict, total=False):
    component: ComponentEnum
    symptom: str
    claimed_cause: str
    install_env: str


class ClaimState(TypedDict, total=False):
    claim_id: str
    stage: CanonicalStage
    transcript: list[Message]
    classified_issue: Optional[Issue]

    # registry-first (§0.2) — architecture-only at P0
    entitlement_snapshot: Optional[EntitlementSnapshot]

    # evidence accumulators
    validator_reports: list[VoltEdgeDamageReport]
    retrieved_policy: Optional[PolicyResult]
    contradictions: list[str]

    # durable view aid (v2): the cited clause ids folded from a DECISION_RENDERED
    # payload's optional "retrieved_clause_ids" key, so a GET after reload can
    # surface the same clauses the inline POST response carried (retrieved_policy
    # itself is not persisted). Optional — absent until a decision was rendered.
    retrieved_clause_ids: list[str]

    # binding outputs
    adjudication_evidence: Optional[AdjudicationEvidence]   # LLM, advisory
    decision: Optional[DecisionOutput]                      # engine, binding

    # control / concurrency
    pinned_versions: Optional[PinnedVersions]
    state_version: int
    attempt_counts: dict[str, int]

    # PINNED adjudication ("as-of") date — captured ONCE per claim at claim creation
    # (CLAIM_OPENED payload) and folded here, so it survives a restart and is
    # identical on every replay/re-run. Every decide() caller passes this as
    # incident_date so the warranty-window math is a pure function of pinned inputs
    # and never reads the wall clock. ISO-8601 yyyy-mm-dd. Optional — absent on logs
    # that predate the field (the engine then falls back to date.today()).
    as_of_date: Optional[str]

    # conversational dialogue state (v2 re-engineering)
    phase: DialoguePhase
    slot_record: SlotRecord
    current_slot: Optional[str]
    nonprogress_count: int
    job_status: str   # "" | "queued" | "processing" | "done" | "failed"
