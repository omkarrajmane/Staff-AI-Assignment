"""EntitlementSnapshot — registry system-of-record contract (ARCHITECTURE.md §3.3).

ARCHITECTURE-ONLY AT P0. The Device Registry is the v2 system-of-record, but it
is out of P0 scope (see ARCHITECTURE.md §3, roadmap §10). The contract is kept
here so the state object and decision engine compile against the real shape; at
P0 the prototype either trusts a customer-supplied / fixture entitlement or
routes to ESCALATED (fail-closed) rather than inventing entitlement from a
receipt photo.

TODO(impl): the field set below is a faithful-but-partial transcription of §3.3.
Reconcile against the §3.3 table + §3.10 example before wiring a real registry.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.enums import ComponentEnum


class SurgeProtectorProof(BaseModel):
    """Registry-proven surge protector status (ARCHITECTURE.md §5.5).

    present=True means the protector is registry-proven registered.
    present=False means the registry proves no approved protector is registered.
    present=None means presence is not establishable from the registry.
    """

    present: Optional[bool] = None     # True=registered, False=registry-proven absent, None=not establishable
    serial: Optional[str] = None


class EntitlementSnapshot(BaseModel):
    entitlement_id: str
    serial: str
    sku: Optional[str] = None

    # Authoritative warranty clock (§3.4) — set by the registry, NEVER by a receipt.
    activation_date: Optional[str] = None
    manufacture_date: Optional[str] = None
    warranty_end: Optional[str] = None          # general window; capped per-component at decision

    components_present: list[ComponentEnum] = Field(default_factory=list)

    # Objective gate flags (§3.5) — these drive objective auto-DENY / ESCALATE.
    void: bool = False
    counterfeit: bool = False
    recall_batch: bool = False

    prior_claims: list[str] = Field(default_factory=list)
    ownership_transfer_chain: list[str] = Field(default_factory=list)

    # Resilience (§3.8): degraded lookup never auto-denies and never auto-approves.
    source_status: Literal["ok", "degraded", "unavailable"] = "ok"

    # Pinned at ENTITLEMENT_CHECK (§2.2 version pinning); carried into DecisionOutput.
    snapshot_version: Optional[str] = None

    # §5.5 lightning coverage condition — registry-proven, never self-attested.
    approved_surge_protector: Optional[SurgeProtectorProof] = None
