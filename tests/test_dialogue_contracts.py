"""Contract tests for app/schemas/dialogue.py (Stage 1 source of truth).

These lock the public interface downstream stages depend on: SlotRecord round-trip,
SLOT_TABLE invariants, Event validation, and DialoguePhase membership.
"""

from app.schemas.dialogue import (
    EVENT_SCHEMA_VERSION,
    SLOT_TABLE,
    DialoguePhase,
    Event,
    EventType,
    SlotRecord,
    SlotSpec,
)
from app.schemas.enums import ComponentEnum


# ---------------------------------------------------------------------------
# SlotRecord — partial records are valid; model_dump/model_validate round-trips
# ---------------------------------------------------------------------------

def test_slot_record_accepts_empty_dict():
    """An empty {} is a valid (fully-default) SlotRecord."""
    rec = SlotRecord.model_validate({})
    assert rec.component is None
    assert rec.symptom is None
    assert rec.photo_count == 0
    assert rec.photo_declined is False


def test_slot_record_accepts_partial_dict():
    """A partial dict validates; unspecified fields stay default."""
    rec = SlotRecord.model_validate(
        {"component": "battery", "symptom": "won't charge", "photo_count": 2}
    )
    assert rec.component is ComponentEnum.BATTERY
    assert rec.symptom == "won't charge"
    assert rec.photo_count == 2
    # Untouched fields keep defaults.
    assert rec.serial is None
    assert rec.photo_declined is False


def test_slot_record_round_trips():
    """model_dump -> model_validate reproduces an equal record."""
    rec = SlotRecord(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        symptom="dead pixels",
        claimed_cause="drop",
        install_env="surge protector",
        order_id="ORD-123",
        serial="SN-1",
        purchase_date="2025-01-01",
        email="a@b.com",
        plan_id="EPP-9",
        photo_count=1,
        photo_declined=True,
    )
    dumped = rec.model_dump()
    assert isinstance(dumped, dict)
    rehydrated = SlotRecord.model_validate(dumped)
    assert rehydrated == rec


# ---------------------------------------------------------------------------
# SLOT_TABLE — priorities, questions, identity fallback group
# ---------------------------------------------------------------------------

def test_slot_table_entries_are_slotspecs():
    """SLOT_TABLE is a tuple of frozen SlotSpec dataclasses."""
    assert isinstance(SLOT_TABLE, tuple)
    assert all(isinstance(s, SlotSpec) for s in SLOT_TABLE)


def test_slot_table_priorities_unique_and_ascending():
    """Priorities are unique and strictly ascending in declaration order."""
    priorities = [s.priority for s in SLOT_TABLE]
    assert len(priorities) == len(set(priorities)), "priorities must be unique"
    assert priorities == sorted(priorities), "SLOT_TABLE must be priority-ascending"


def test_slot_table_every_entry_has_canonical_question():
    """Every slot carries a non-empty canonical_question."""
    for spec in SLOT_TABLE:
        assert spec.canonical_question.strip(), f"{spec.name} has empty question"


def test_slot_table_identity_fallback_group():
    """Identity fallback_group is present on exactly order_id/serial/email."""
    identity = {s.name for s in SLOT_TABLE if s.fallback_group == "identity"}
    assert identity == {"order_id", "serial", "email"}


def test_slot_table_order_id_renamed_and_question_drops_policy_wording():
    """The primary identity slot is `order_id` (not `policy_or_order_id`) and its
    canonical question asks for the order number — never the "policy number"."""
    by_name = {s.name: s for s in SLOT_TABLE}
    assert "policy_or_order_id" not in by_name
    assert "order_id" in by_name
    order_spec = by_name["order_id"]
    assert order_spec.required is True
    assert order_spec.priority == 3
    assert order_spec.fallback_group == "identity"
    q = order_spec.canonical_question.lower()
    assert "order number" in q
    assert "policy number" not in q


def test_slot_table_plan_id_is_optional_never_required():
    """`plan_id` exists for capture only: required=False, no fallback_group, no
    conditional_kind, priority 9 — so next_question never actively asks it."""
    by_name = {s.name: s for s in SLOT_TABLE}
    assert "plan_id" in by_name
    plan_spec = by_name["plan_id"]
    assert plan_spec.required is False
    assert plan_spec.priority == 9
    assert plan_spec.fallback_group is None
    assert plan_spec.conditional_kind is None
    assert "optional" in plan_spec.canonical_question.lower()


def test_slot_table_conditional_kinds():
    """Conditional kinds are declared exactly as the completeness contract requires."""
    by_name = {s.name: s for s in SLOT_TABLE}
    assert by_name["claimed_cause"].conditional_kind == "liquid_or_lightning"
    assert by_name["install_env"].conditional_kind == "lightning"
    # Base required slots carry no conditional_kind.
    assert by_name["component"].conditional_kind is None
    assert by_name["symptom"].conditional_kind is None


def test_slot_spec_is_frozen():
    """SlotSpec is a frozen dataclass (immutable contract)."""
    import dataclasses

    spec = SLOT_TABLE[0]
    with __import__("pytest").raises(dataclasses.FrozenInstanceError):
        spec.priority = 99  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Event — validates with every EventType; schema_version defaults to 1
# ---------------------------------------------------------------------------

def test_event_validates_for_all_event_types():
    """Event accepts every EventType value with a payload dict."""
    for et in EventType:
        ev = Event(
            event_id="evt-1",
            claim_id="claim-1",
            type=et,
            ts="2026-06-22T00:00:00Z",
            payload={},
        )
        assert ev.type is et
        assert ev.claim_id == "claim-1"
        assert isinstance(ev.payload, dict)


def test_event_schema_version_defaults_to_one():
    """schema_version defaults to EVENT_SCHEMA_VERSION == 1."""
    assert EVENT_SCHEMA_VERSION == 1
    ev = Event(
        event_id="evt-2",
        claim_id="claim-2",
        type=EventType.CLAIM_OPENED,
        ts="2026-06-22T00:00:00Z",
        payload={},
    )
    assert ev.schema_version == 1


def test_event_round_trips():
    """Event round-trips through model_dump/model_validate."""
    ev = Event(
        event_id="evt-3",
        claim_id="claim-3",
        type=EventType.USER_MSG,
        ts="2026-06-22T00:00:00Z",
        payload={"role": "user", "content": "hello"},
    )
    rehydrated = Event.model_validate(ev.model_dump())
    assert rehydrated == ev


# ---------------------------------------------------------------------------
# DialoguePhase — the six expected members
# ---------------------------------------------------------------------------

def test_dialogue_phase_has_six_members():
    """DialoguePhase declares exactly the six expected phases."""
    assert {p.value for p in DialoguePhase} == {
        "collecting",
        "awaiting_image",
        "ready",
        "processing",
        "resolved",
        "escalated_to_human",
    }
    assert len(DialoguePhase) == 6
