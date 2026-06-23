"""Durable event store + rehydration adapter tests (Stage 2).

Relies on the autouse ``_hermetic_event_store`` fixture in conftest.py, which
points ``claims_event_root`` at a fresh per-test tmp dir, so nothing here writes
to the real ``data/claims`` tree.
"""

import json
import threading

import pytest

from app.persistence.event_store import (
    ClaimNotFound,
    append_event,
    claim_exists,
    list_claim_ids,
    load_state,
)
from app.schemas.adjudication import DecisionOutput
from app.schemas.damage_report import (
    DamageReportBody,
    DamageReportNeedsReupload,
    DamageReportOK,
)
from app.schemas.dialogue import DialoguePhase, EventType, SlotRecord
from app.schemas.entitlement import EntitlementSnapshot
from app.schemas.enums import ComponentEnum, DecisionVerdict


def _log_path(claim_id: str):
    from app.config import get_settings
    import os

    return os.path.join(get_settings().claims_event_root, f"{claim_id}.jsonl")


def _ok_report(component: ComponentEnum = ComponentEnum.BATTERY) -> DamageReportOK:
    return DamageReportOK(
        status="ok",
        report=DamageReportBody(
            image_type="device_photo", detected_component=component
        ),
    )


def _seed_full_claim(claim_id: str) -> dict:
    """Append a representative end-to-end event stream and return expected values."""
    append_event(claim_id, EventType.CLAIM_OPENED, {})
    append_event(
        claim_id, EventType.USER_MSG, {"role": "user", "content": "battery is swollen"}
    )
    append_event(
        claim_id,
        EventType.AGENT_MSG,
        {"role": "assistant", "content": "What is your order id?"},
    )

    slot_record = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="swollen and not charging",
        claimed_cause="spill",
        install_env="surge protector",
        order_id="ORD-123",
        serial="SN-9",
        email="a@b.com",
        photo_count=1,
    )
    append_event(
        claim_id,
        EventType.SLOTS_EXTRACTED,
        {
            "slot_record": slot_record.model_dump(),
            "current_slot": "email",
            "nonprogress_count": 2,
        },
    )

    append_event(
        claim_id,
        EventType.PHASE_TRANSITION,
        {"from": DialoguePhase.COLLECTING.value, "to": DialoguePhase.READY.value,
         "reason": "slots complete"},
    )

    snapshot = EntitlementSnapshot(
        entitlement_id="ent-1", serial="SN-9", source_status="ok"
    )
    append_event(
        claim_id,
        EventType.ENTITLEMENT_RESOLVED,
        {"snapshot": snapshot.model_dump(), "source_status": "ok"},
    )

    report = _ok_report(ComponentEnum.BATTERY)
    append_event(
        claim_id,
        EventType.IMAGE_VALIDATED,
        {"report": report.model_dump(), "status": "ok"},
    )

    append_event(claim_id, EventType.PROCESSING_ENQUEUED, {})

    decision = DecisionOutput(
        decision=DecisionVerdict.APPROVED,
        component=ComponentEnum.BATTERY,
        rationale="covered",
    )
    append_event(
        claim_id, EventType.DECISION_RENDERED, {"decision": decision.model_dump()}
    )

    return {
        "slot_record": slot_record,
        "snapshot": snapshot,
        "report": report,
        "decision": decision,
    }


def test_append_returns_event_with_generated_fields():
    event = append_event("c1", EventType.CLAIM_OPENED, {})
    assert event.claim_id == "c1"
    assert event.type == EventType.CLAIM_OPENED
    assert event.event_id  # uuid hex generated
    assert event.ts  # iso ts generated
    assert event.schema_version >= 1


def test_round_trip_reconstructs_full_state():
    expected = _seed_full_claim("claim-full")
    state = load_state("claim-full")

    # transcript
    assert state["transcript"] == [
        {"role": "user", "content": "battery is swollen"},
        {"role": "assistant", "content": "What is your order id?"},
    ]

    # slot_record
    assert state["slot_record"] == expected["slot_record"]
    assert state["current_slot"] == "email"
    assert state["nonprogress_count"] == 2

    # classified_issue mirrored from slot_record issue fields
    assert state["classified_issue"] == {
        "component": ComponentEnum.BATTERY,
        "symptom": "swollen and not charging",
        "claimed_cause": "spill",
        "install_env": "surge protector",
    }

    # phase
    assert state["phase"] == DialoguePhase.READY

    # entitlement snapshot
    assert state["entitlement_snapshot"] == expected["snapshot"]

    # validator reports (reconstructed VoltEdgeDamageReport union member)
    assert len(state["validator_reports"]) == 1
    report = state["validator_reports"][0]
    assert isinstance(report, DamageReportOK)
    assert report == expected["report"]

    # decision + job_status
    assert state["decision"] == expected["decision"]
    assert state["job_status"] == "done"


def test_rehydrate_across_simulated_restart_is_identical():
    _seed_full_claim("claim-restart")
    first = load_state("claim-restart")
    # Simulate a process restart: fold the on-disk log again from scratch.
    second = load_state("claim-restart")
    assert first == second


def test_classified_issue_only_includes_present_slots():
    append_event("partial", EventType.CLAIM_OPENED, {})
    slot_record = SlotRecord(component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN, symptom="cracked")
    append_event(
        "partial",
        EventType.SLOTS_EXTRACTED,
        {
            "slot_record": slot_record.model_dump(),
            "current_slot": "order_id",
            "nonprogress_count": 0,
        },
    )
    state = load_state("partial")
    assert state["classified_issue"] == {
        "component": ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        "symptom": "cracked",
    }


def test_entitlement_null_snapshot_yields_none():
    append_event("ent-null", EventType.CLAIM_OPENED, {})
    append_event(
        "ent-null",
        EventType.ENTITLEMENT_RESOLVED,
        {"snapshot": None, "source_status": "unavailable"},
    )
    state = load_state("ent-null")
    assert state["entitlement_snapshot"] is None


def test_image_validated_non_ok_report_reconstructs_union_member():
    append_event("img", EventType.CLAIM_OPENED, {})
    needs = DamageReportNeedsReupload(error_reason="blurry", quality_flags=["blur"])
    append_event(
        "img",
        EventType.IMAGE_VALIDATED,
        {"report": needs.model_dump(), "status": "needs_reupload"},
    )
    state = load_state("img")
    assert len(state["validator_reports"]) == 1
    report = state["validator_reports"][0]
    assert isinstance(report, DamageReportNeedsReupload)
    assert report == needs


def test_concurrent_writers_single_claim_no_lost_or_corrupt_lines():
    claim_id = "concurrent"
    append_event(claim_id, EventType.CLAIM_OPENED, {})

    n_threads = 4
    n_per_thread = 50

    def worker(thread_idx: int) -> None:
        for i in range(n_per_thread):
            append_event(
                claim_id,
                EventType.USER_MSG,
                {"role": "user", "content": f"t{thread_idx}-{i}"},
            )

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 1 CLAIM_OPENED + (n_threads * n_per_thread) USER_MSG lines, each valid JSON.
    with open(_log_path(claim_id), "r", encoding="utf-8") as fh:
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]

    expected_total = 1 + n_threads * n_per_thread
    assert len(lines) == expected_total
    for ln in lines:
        json.loads(ln)  # raises if any line was interleaved / corrupt

    # And every appended message survives the fold.
    state = load_state(claim_id)
    assert len(state["transcript"]) == n_threads * n_per_thread


def test_malformed_line_is_skipped(caplog):
    append_event("malformed", EventType.CLAIM_OPENED, {})
    append_event(
        "malformed",
        EventType.USER_MSG,
        {"role": "user", "content": "hello"},
    )
    # Inject a junk line into the middle of the log.
    with open(_log_path("malformed"), "a", encoding="utf-8") as fh:
        fh.write("this is not json{{{\n")
    append_event(
        "malformed",
        EventType.AGENT_MSG,
        {"role": "assistant", "content": "hi"},
    )

    import logging

    with caplog.at_level(logging.WARNING):
        state = load_state("malformed")

    # Valid events still folded; malformed line skipped (no crash).
    assert state["transcript"] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    assert any("malformed" in rec.message.lower() or "skip" in rec.message.lower()
               for rec in caplog.records)


def test_corrupt_payload_in_valid_envelope_is_skipped(caplog):
    """A VALID Event whose payload is malformed must not abort the whole replay.

    Regression (FIX 2): load_state only skipped lines that failed JSON/Event
    validation; a valid envelope with a bad payload (e.g. SLOTS_EXTRACTED with a
    non-dict slot_record, or DECISION_RENDERED with a bad decision) raised inside
    _fold and broke GET/status/recovery for the entire claim. The fold call is now
    wrapped so a single bad payload is counted + skipped and the rest still folds.
    """
    append_event("corrupt", EventType.CLAIM_OPENED, {})
    append_event(
        "corrupt", EventType.USER_MSG, {"role": "user", "content": "battery swollen"}
    )

    # Hand-write a VALID Event envelope whose SLOTS_EXTRACTED payload is malformed:
    # slot_record is a string, not a SlotRecord dict → SlotRecord.model_validate
    # raises inside _fold. (append_event would reject a non-dict payload, so we
    # write the line directly, mirroring on-disk corruption.)
    bad_event = {
        "event_id": "deadbeef",
        "claim_id": "corrupt",
        "type": EventType.SLOTS_EXTRACTED.value,
        "schema_version": 1,
        "ts": "2026-01-01T00:00:00+00:00",
        "payload": {"slot_record": "NOT-A-DICT", "current_slot": None,
                    "nonprogress_count": 0},
    }
    with open(_log_path("corrupt"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad_event) + "\n")

    # A DECISION_RENDERED with a bad decision dict — also corrupt at fold time.
    bad_decision_event = {
        "event_id": "cafef00d",
        "claim_id": "corrupt",
        "type": EventType.DECISION_RENDERED.value,
        "schema_version": 1,
        "ts": "2026-01-01T00:00:01+00:00",
        "payload": {"decision": {"decision": "NOT-A-VERDICT"}},
    }
    with open(_log_path("corrupt"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad_decision_event) + "\n")

    # A good event AFTER the corrupt ones must still fold.
    append_event(
        "corrupt", EventType.AGENT_MSG, {"role": "assistant", "content": "thanks"}
    )

    import logging

    with caplog.at_level(logging.WARNING):
        state = load_state("corrupt")  # must NOT raise

    # Replay survived: the good events folded, the corrupt payloads were skipped.
    assert state["transcript"] == [
        {"role": "user", "content": "battery swollen"},
        {"role": "assistant", "content": "thanks"},
    ]
    # The corrupt SLOTS_EXTRACTED did not set classified_issue/slot_record.
    assert state.get("classified_issue") in (None, {})
    # The corrupt DECISION_RENDERED did not set a decision.
    assert state.get("decision") is None
    assert any("corrupt" in rec.message.lower() or "skip" in rec.message.lower()
               for rec in caplog.records)


def test_missing_claim_raises_claim_not_found():
    with pytest.raises(ClaimNotFound):
        load_state("does-not-exist")


def test_claim_exists():
    assert claim_exists("nope") is False
    append_event("yes", EventType.CLAIM_OPENED, {})
    assert claim_exists("yes") is True


def test_list_claim_ids_returns_created_claims():
    assert list_claim_ids() == []
    append_event("alpha", EventType.CLAIM_OPENED, {})
    append_event("beta", EventType.CLAIM_OPENED, {})
    assert sorted(list_claim_ids()) == ["alpha", "beta"]


# ---------------------------------------------------------------------------
# Pinned adjudication ("as-of") date folds from CLAIM_OPENED (FIX: clock pinning)
# ---------------------------------------------------------------------------

def test_claim_opened_folds_pinned_as_of_date():
    """CLAIM_OPENED's optional 'as_of' key folds into state['as_of_date'] so every
    later replay/adjudication reads the SAME pinned clock."""
    append_event("c-asof", EventType.CLAIM_OPENED, {"as_of": "2025-07-01"})
    state = load_state("c-asof")
    assert state["as_of_date"] == "2025-07-01"


def test_claim_opened_without_as_of_leaves_date_unset():
    """A legacy CLAIM_OPENED with no 'as_of' key folds to no as_of_date (engine then
    falls back to date.today()) — backward-compatible with pre-existing logs."""
    append_event("c-legacy", EventType.CLAIM_OPENED, {})
    state = load_state("c-legacy")
    assert state.get("as_of_date") is None


def test_pinned_as_of_date_survives_full_replay():
    """The pinned as-of date is durable: it remains identical after a full replay
    that also folds later events (so a restart re-drives with the same clock)."""
    append_event("c-replay", EventType.CLAIM_OPENED, {"as_of": "2025-07-01"})
    append_event(
        "c-replay",
        EventType.SLOTS_EXTRACTED,
        {
            "slot_record": SlotRecord(
                component=ComponentEnum.MAIN_LOGIC_BOARD, symptom="board_failure"
            ).model_dump(),
            "current_slot": None,
            "nonprogress_count": 0,
        },
    )
    append_event(
        "c-replay",
        EventType.PHASE_TRANSITION,
        {"from": "collecting", "to": "processing", "reason": None},
    )
    state = load_state("c-replay")
    assert state["as_of_date"] == "2025-07-01"
