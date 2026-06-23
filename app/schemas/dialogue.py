"""Conversational dialogue contracts — the v2 re-engineering source of truth.

This module is the single source of truth for the conversational intake loop and
the append-only event log. Later stages (event store, dialogue agent, registry,
worker) depend on the EXACT public names/types declared here.

IMPORT DISCIPLINE: this module imports ONLY from sibling schema modules
(enums / entitlement / adjudication / damage_report). It MUST NEVER import from
``app.schemas.state`` — ``state.py`` imports FROM here, so the dependency edge is
one-way (state -> dialogue) to keep the import graph acyclic.

-----------------------------------------------------------------------------
COMPLETENESS RULE (the slot-fill contract)
-----------------------------------------------------------------------------
``SLOT_TABLE`` declares every slot the agent may ask for. Stage 3 implements the
completeness predicate; the contract it MUST satisfy is documented here:

- Required base slots: ``component``, ``symptom`` (always required).
- Identity group (``fallback_group="identity"``) is satisfied iff
  ``order_id`` is present OR (``serial`` AND ``email``) are both present. The
  three identity slots are individually marked ``required`` but the group is what
  actually gates completeness. (NB: ``policy`` here means VoltEdge's own warranty
  *terms document* — the RAG corpus — NOT a customer-held identifier; a customer
  holds an order number, a device serial, and an email.)
- ``claimed_cause`` is required ONLY when the symptom/cause text indicates liquid
  or lightning/surge damage (``conditional_kind="liquid_or_lightning"``).
- ``install_env`` is required ONLY for a lightning/surge claim
  (``conditional_kind="lightning"``).
- ``plan_id`` (extended protection-plan number) and ``purchase_date`` are
  optional and NEVER block completeness.

MANDATORY PHOTO: once the text/identity slots above are complete, a damage photo
is required for EVERY claim (policy §4 requires visual evidence). The dialogue
ALWAYS requests a photo before it can reach ``READY``; ``READY`` is reachable only
after a valid photo is on file (``SlotRecord.photo_count >= 1``). A customer who
declines or cannot provide a photo is escalated to a human (``photo_declined`` ->
``ESCALATED_TO_HUMAN``) — a decline must NOT skip to ``READY`` or auto-adjudicate.
"photo" is NOT a ``SLOT_TABLE`` slot; the photo gate lives in the Stage 3
``decide_phase`` logic, not in completeness.

-----------------------------------------------------------------------------
EVENT PAYLOAD CONTRACT (the append-only log shape)
-----------------------------------------------------------------------------
Every ``Event`` carries a ``type`` and a ``payload`` dict. Writers (Stage 5/6)
and the reader/fold (Stage 2) MUST agree on the per-type payload shape below.
``model_dump()`` refers to the Pydantic v2 dump of the named schema.

- CLAIM_OPENED:        {"as_of": <ISO yyyy-mm-dd>}   # optional, additive
                        # The PINNED adjudication ("as-of") date, stamped ONCE at
                        # claim creation so every replay/re-run adjudicates the
                        # warranty window against the SAME clock (reproducibility,
                        # §5.7). Folds into ClaimState.as_of_date; every decide()
                        # caller passes it as incident_date. Absent on logs that
                        # predate the field → engine falls back to date.today().
- USER_MSG:            {"role": "user", "content": <RAW user text, verbatim for audit>}
- SLOTS_EXTRACTED:     {"slot_record": <SlotRecord.model_dump()>,
                        "current_slot": <str|null>,
                        "nonprogress_count": <int>}
- AGENT_MSG:           {"role": "assistant", "content": <str>}
- PHASE_TRANSITION:    {"from": <phase value|null>, "to": <phase value>,
                        "reason": <str|null>}
- ENTITLEMENT_RESOLVED:{"snapshot": <EntitlementSnapshot.model_dump()|null>,
                        "source_status": <str>}
- IMAGE_VALIDATED:     {"report": <VoltEdgeDamageReport.model_dump()>, "status": <str>}
- PROCESSING_ENQUEUED: {}
- DECISION_RENDERED:   {"decision": <DecisionOutput.model_dump()>,
                        # The decision dump itself now carries an optional
                        # "as_of_date" (the resolved, pinned adjudication date the
                        # engine decided the warranty window against) so the verdict
                        # record is self-describing and replayable; it round-trips
                        # through DecisionOutput, no separate fold needed.
                        # OPTIONAL additive keys (backward-compatible; absent on
                        # older logs / the async-worker path). Persist the rich
                        # view the inline POST response carried so a later GET
                        # rehydrates the same stage + cited clauses:
                        "stage": <CanonicalStage value, str>,           # optional
                        "retrieved_clause_ids": <list[str]>}            # optional
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from pydantic import BaseModel

from app.schemas.enums import ComponentEnum


class DialoguePhase(str, Enum):
    """The conversational phase of a claim (v2 re-engineering).

    Drives the chat loop: while COLLECTING the agent elicits text/identity slots;
    AWAITING_IMAGE means those are complete and a mandatory damage photo is being
    requested (policy §4); READY means the slot set is complete AND a valid photo
    is on file; PROCESSING means the claim has been enqueued for adjudication;
    RESOLVED / ESCALATED_TO_HUMAN are terminal (a photo decline lands here).
    """

    COLLECTING = "collecting"
    AWAITING_IMAGE = "awaiting_image"
    READY = "ready"
    PROCESSING = "processing"
    RESOLVED = "resolved"
    ESCALATED_TO_HUMAN = "escalated_to_human"


class SlotRecord(BaseModel):
    """The accumulating slot buffer for the conversational intake loop.

    EVERY field is optional/defaulted — a partial record is valid mid-flow. The
    completeness predicate (Stage 3) decides whether the record is sufficient to
    proceed; it is NOT enforced here.
    """

    # issue
    component: Optional[ComponentEnum] = None
    symptom: Optional[str] = None
    claimed_cause: Optional[str] = None
    install_env: Optional[str] = None

    # identity
    order_id: Optional[str] = None
    serial: Optional[str] = None
    purchase_date: Optional[str] = None
    email: Optional[str] = None
    # extended protection-plan number — present only for add-on holders; optional,
    # captured if volunteered, never required and never a primary lookup selector.
    plan_id: Optional[str] = None

    # evidence
    photo_count: int = 0
    photo_declined: bool = False


@dataclass(frozen=True)
class SlotSpec:
    """A single declarative slot the agent may elicit.

    ``conditional_kind`` marks slots that are only required for certain claims:
    - None                 -> base requiredness governed by ``required``
    - "liquid_or_lightning"-> required only for liquid / lightning / surge claims
    - "lightning"          -> required only for a lightning / surge claim

    The completeness logic itself lives in Stage 3; ``SlotSpec`` only declares
    the metadata that logic reads.
    """

    name: str
    required: bool
    canonical_question: str
    priority: int  # lower = asked first
    fallback_group: Optional[str] = None
    conditional_kind: Optional[str] = None


# Declarative slot table (priority order — lower priority asked first).
SLOT_TABLE: tuple[SlotSpec, ...] = (
    SlotSpec(
        name="component",
        required=True,
        priority=1,
        canonical_question=(
            "Which part of your product is having the issue — for example the "
            "screen, battery, charging cable, or housing?"
        ),
    ),
    SlotSpec(
        name="symptom",
        required=True,
        priority=2,
        canonical_question="Can you describe exactly what's happening with it?",
    ),
    SlotSpec(
        name="order_id",
        required=True,
        priority=3,
        fallback_group="identity",
        canonical_question=(
            "What's your order number? (It's on your receipt or order "
            "confirmation.)"
        ),
    ),
    SlotSpec(
        name="serial",
        required=True,
        priority=4,
        fallback_group="identity",
        canonical_question="What's the serial number on the device?",
    ),
    SlotSpec(
        name="email",
        required=True,
        priority=5,
        fallback_group="identity",
        canonical_question="What email address is associated with the purchase?",
    ),
    SlotSpec(
        name="claimed_cause",
        required=False,
        priority=6,
        conditional_kind="liquid_or_lightning",
        canonical_question=(
            "Do you know what caused the issue — for example a drop, spill, or "
            "power surge?"
        ),
    ),
    SlotSpec(
        name="install_env",
        required=False,
        priority=7,
        conditional_kind="lightning",
        canonical_question=(
            "Was the device connected through an approved surge protector when "
            "this happened?"
        ),
    ),
    SlotSpec(
        name="purchase_date",
        required=False,
        priority=8,
        canonical_question="Roughly when did you purchase the device?",
    ),
    SlotSpec(
        # Never required (no fallback_group, no conditional_kind), so next_question
        # never actively asks it — it exists only so the extractor can CAPTURE it
        # when an extended-plan holder volunteers their plan number.
        name="plan_id",
        required=False,
        priority=9,
        canonical_question=(
            "If you purchased an extended protection plan, what's its plan "
            "number? (Optional.)"
        ),
    ),
)


class EventType(str, Enum):
    """The append-only event log vocabulary (see module docstring for payloads)."""

    CLAIM_OPENED = "claim_opened"
    USER_MSG = "user_msg"
    SLOTS_EXTRACTED = "slots_extracted"
    AGENT_MSG = "agent_msg"
    PHASE_TRANSITION = "phase_transition"
    ENTITLEMENT_RESOLVED = "entitlement_resolved"
    IMAGE_VALIDATED = "image_validated"
    PROCESSING_ENQUEUED = "processing_enqueued"
    DECISION_RENDERED = "decision_rendered"


# Bump when the persisted Event/payload shape changes incompatibly.
EVENT_SCHEMA_VERSION = 1


class Event(BaseModel):
    """One immutable entry in a claim's append-only log.

    ``payload`` is an open dict whose shape is governed per ``type`` by the
    EVENT PAYLOAD CONTRACT in the module docstring (not enforced at the type
    level so the log stays forward-compatible).
    """

    event_id: str
    claim_id: str
    type: EventType
    schema_version: int = EVENT_SCHEMA_VERSION
    ts: str  # ISO-8601 UTC string
    payload: dict
