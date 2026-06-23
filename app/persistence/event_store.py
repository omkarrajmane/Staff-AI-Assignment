"""Durable append-only event store + rehydration adapter (Stage 2).

Each claim owns one append-only ``{claims_event_root}/{claim_id}.jsonl`` log: one
JSON-serialized :class:`~app.schemas.dialogue.Event` per line, written under an
``fcntl.flock`` exclusive lock so concurrent writers to the SAME claim never
interleave a line. ``load_state`` replays a claim's log IN FILE ORDER, folding the
events into a :class:`~app.schemas.state.ClaimState` — that fold *is* the
rehydration adapter the dialogue agent / worker rebuild from on restart.

The per-type payload shapes consumed by the fold are governed by the EVENT
PAYLOAD CONTRACT in ``app.schemas.dialogue``'s module docstring; this module
obeys it exactly.

The event-store root is resolved via ``get_settings().claims_event_root`` at call
time (NOT import time) so the test harness's per-test tmp-dir override is honoured.
"""

import fcntl
import json
import logging
import os
import uuid
from datetime import datetime, timezone

from pydantic import TypeAdapter, ValidationError

from app.config import get_settings
from app.schemas.adjudication import DecisionOutput
from app.schemas.damage_report import VoltEdgeDamageReport
from app.schemas.dialogue import (
    EVENT_SCHEMA_VERSION,
    DialoguePhase,
    Event,
    EventType,
    SlotRecord,
)
from app.schemas.entitlement import EntitlementSnapshot
from app.schemas.enums import CanonicalStage
from app.schemas.state import ClaimState, Issue

logger = logging.getLogger(__name__)

# The IMAGE_VALIDATED payload carries a VoltEdgeDamageReport.model_dump(); the
# union is discriminated on the ``status`` literal, so a TypeAdapter reconstructs
# the correct member (OK / needs_reupload / rejected) from the dumped dict.
_DAMAGE_REPORT_ADAPTER: TypeAdapter[VoltEdgeDamageReport] = TypeAdapter(
    VoltEdgeDamageReport
)


class ClaimNotFound(Exception):
    """Raised when a claim's append-only log file does not exist."""


def _root() -> str:
    """Resolve the event-store root at call time (honours test overrides)."""
    return get_settings().claims_event_root


def _log_path(claim_id: str) -> str:
    return os.path.join(_root(), f"{claim_id}.jsonl")


def append_event(claim_id: str, type: EventType, payload: dict) -> Event:
    """Append one event to a claim's log and return it.

    Generates ``event_id`` / ``ts`` here (normal app code), serializes the Event
    to a single JSON line, and appends it under an exclusive ``flock`` on the log
    file (single-writer-per-claim) with ``flush`` + ``fsync`` for durability.
    """
    event = Event(
        event_id=uuid.uuid4().hex,
        claim_id=claim_id,
        type=type,
        schema_version=EVENT_SCHEMA_VERSION,
        ts=datetime.now(timezone.utc).isoformat(),
        payload=payload,
    )

    root = _root()
    os.makedirs(root, exist_ok=True)
    line = event.model_dump_json() + "\n"

    path = os.path.join(root, f"{claim_id}.jsonl")
    with open(path, "a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    return event


def _fold(state: ClaimState, event: Event) -> None:
    """Apply one event to the accumulating ClaimState (in-place)."""
    payload = event.payload

    if event.type == EventType.CLAIM_OPENED:
        state.clear()
        state.update(
            {
                "claim_id": event.claim_id,
                "phase": DialoguePhase.COLLECTING,
                "slot_record": SlotRecord(),
                "transcript": [],
                "classified_issue": None,
                "validator_reports": [],
                "contradictions": [],
                "nonprogress_count": 0,
                "current_slot": None,
                "job_status": "",
            }
        )
        # PINNED adjudication date (EVENT PAYLOAD CONTRACT, optional additive key):
        # stamped once at claim creation so every replay/re-run adjudicates against
        # the SAME clock. Absent on logs that predate the field → stays None and the
        # engine falls back to date.today() (legacy behaviour).
        as_of = payload.get("as_of")
        if as_of is not None:
            state["as_of_date"] = as_of

    elif event.type in (EventType.USER_MSG, EventType.AGENT_MSG):
        state.setdefault("transcript", []).append(
            {"role": payload["role"], "content": payload["content"]}
        )

    elif event.type == EventType.SLOTS_EXTRACTED:
        slot_record = SlotRecord.model_validate(payload["slot_record"])
        state["slot_record"] = slot_record
        state["current_slot"] = payload["current_slot"]
        state["nonprogress_count"] = payload["nonprogress_count"]
        # Mirror the issue slots into classified_issue so the adjudication core's
        # run_claim (which reads classified_issue) works directly off rehydration.
        issue: Issue = {}
        if slot_record.component is not None:
            issue["component"] = slot_record.component
        if slot_record.symptom is not None:
            issue["symptom"] = slot_record.symptom
        if slot_record.claimed_cause is not None:
            issue["claimed_cause"] = slot_record.claimed_cause
        if slot_record.install_env is not None:
            issue["install_env"] = slot_record.install_env
        state["classified_issue"] = issue

    elif event.type == EventType.PHASE_TRANSITION:
        state["phase"] = DialoguePhase(payload["to"])

    elif event.type == EventType.ENTITLEMENT_RESOLVED:
        snapshot = payload.get("snapshot")
        state["entitlement_snapshot"] = (
            EntitlementSnapshot.model_validate(snapshot) if snapshot else None
        )

    elif event.type == EventType.IMAGE_VALIDATED:
        report = _DAMAGE_REPORT_ADAPTER.validate_python(payload["report"])
        state.setdefault("validator_reports", []).append(report)

    elif event.type == EventType.PROCESSING_ENQUEUED:
        state["job_status"] = "queued"

    elif event.type == EventType.DECISION_RENDERED:
        state["decision"] = DecisionOutput.model_validate(payload["decision"])
        state["job_status"] = "done"
        # OPTIONAL additive keys (EVENT PAYLOAD CONTRACT): make the inline POST
        # response's stage + cited clause ids durable so a later GET matches.
        stage = payload.get("stage")
        if stage is not None:
            state["stage"] = CanonicalStage(stage)
        clause_ids = payload.get("retrieved_clause_ids")
        if clause_ids is not None:
            state["retrieved_clause_ids"] = list(clause_ids)


def load_state(claim_id: str) -> ClaimState:
    """Replay a claim's log and fold it into a ClaimState (rehydration adapter).

    Raises :class:`ClaimNotFound` if the log file does not exist. Malformed lines
    are skipped with a warning and never crash the replay.
    """
    path = _log_path(claim_id)
    if not os.path.exists(path):
        raise ClaimNotFound(claim_id)

    state: ClaimState = {}
    skipped = 0
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                data = json.loads(raw)
                event = Event.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as exc:
                skipped += 1
                logger.warning(
                    "Skipping malformed event line %d in %s.jsonl: %s",
                    lineno,
                    claim_id,
                    exc,
                )
                continue
            # A VALID envelope can still carry a malformed/missing payload that
            # raises inside _fold (e.g. a SLOTS_EXTRACTED with a non-dict
            # slot_record). One bad payload must not abort rehydration of the
            # whole claim — skip the offending event and keep folding the rest.
            try:
                _fold(state, event)
            except Exception as exc:  # noqa: BLE001 — corrupt payload, never crash replay
                skipped += 1
                logger.warning(
                    "Skipping event line %d in %s.jsonl with corrupt payload "
                    "(type=%s): %s",
                    lineno,
                    claim_id,
                    event.type.value,
                    exc,
                )
                continue

    if skipped:
        logger.warning(
            "load_state(%s): skipped %d malformed line(s)", claim_id, skipped
        )

    return state


def claim_exists(claim_id: str) -> bool:
    """Return True iff a log file exists for the claim."""
    return os.path.exists(_log_path(claim_id))


def read_events(claim_id: str) -> list[dict]:
    """Return a claim's raw append-only event log as a list of dicts (in order).

    The durable audit trail, surfaced for observability (GET /claims/{id}/events).
    Raises :class:`ClaimNotFound` if the log file does not exist; malformed lines
    are skipped with a warning (consistent with load_state).
    """
    path = _log_path(claim_id)
    if not os.path.exists(path):
        raise ClaimNotFound(claim_id)

    events: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                events.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                logger.warning(
                    "read_events: skipping malformed line %d in %s.jsonl: %s",
                    lineno,
                    claim_id,
                    exc,
                )
    return events


def list_claim_ids() -> list[str]:
    """Return the basenames (without .jsonl) of every log under the root.

    Used by Stage 5 startup recovery to discover claims to rehydrate. Returns an
    empty list if the root does not yet exist.
    """
    root = _root()
    if not os.path.isdir(root):
        return []
    return [
        name[: -len(".jsonl")]
        for name in os.listdir(root)
        if name.endswith(".jsonl")
    ]
