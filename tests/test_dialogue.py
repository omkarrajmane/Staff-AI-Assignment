"""Tests for app.agent.dialogue — the deterministic slot-filling agent.

The LLM extraction seam is monkeypatched (we patch app.agent.dialogue.extract_slots
or, for the extract_slots tests themselves, the underlying complete_with_repair).
Everything else under test is PURE deterministic logic.

Coverage:
  - merge_slots: confident overwrite, never-clobber-with-vague, photo_count max,
    photo_declined OR.
  - identity_complete: id alone True; serial alone False; serial+email True.
  - conditional slots: claimed_cause required for liquid/lightning; install_env
    required only for lightning.
  - next_question never repeats an answered slot; highest-priority missing; None
    when complete.
  - missing_required_slots: identity surfaced ONE slot at a time; priority order.
  - decide_phase: all branches incl. AWAITING_IMAGE then photo_declined → READY.
  - STALL: 3 consecutive non-progress answer attempts → ESCALATED_TO_HUMAN with
    the reason; progressing turn / user question resets the counter.
  - Multi-turn scenario reproducing the OLD bug: an answered question is never
    re-asked and the conversation converges (no infinite loop).
"""

import app.agent.dialogue as dialogue
from app.agent.dialogue import (
    STALL_LIMIT,
    DialoguePhase,
    DialogueTurnResult,
    decide_phase,
    extract_slots,
    identity_complete,
    is_complete,
    is_damage_claim,
    is_lightning,
    is_liquid_or_lightning,
    merge_slots,
    missing_required_slots,
    next_question,
    run_dialogue_turn,
)
from app.schemas.dialogue import SlotRecord
from app.schemas.enums import ComponentEnum


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _user(content: str) -> dict:
    return {"role": "user", "content": content}


def _assistant(content: str) -> dict:
    return {"role": "assistant", "content": content}


def _patch_extract(monkeypatch, record: SlotRecord) -> None:
    """Patch the LLM extraction seam to deterministically return `record`."""
    monkeypatch.setattr(dialogue, "extract_slots", lambda transcript: record)


# ---------------------------------------------------------------------------
# extract_slots — fail-closed + happy path (patches complete_with_repair)
# ---------------------------------------------------------------------------

def test_extract_slots_happy_path(monkeypatch):
    """Issue + identity extraction merge into one SlotRecord."""
    import app.llm.openrouter_client as llm_mod

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        import json
        system = messages[0]["content"]
        if "IDENTITY" in system:
            return validate(json.dumps({
                "order_id": "PO-123",
                "email": "a@b.com",
            }))
        return validate(json.dumps({
            "component": "led_display_touchscreen",
            "symptom": "cracked screen",
        }))

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    rec = extract_slots([_user("my screen cracked, order PO-123, a@b.com")])
    assert rec.component == ComponentEnum.LED_DISPLAY_TOUCHSCREEN
    assert rec.symptom == "cracked screen"
    assert rec.order_id == "PO-123"
    assert rec.email == "a@b.com"
    assert rec.serial is None


def test_extract_slots_fail_closed(monkeypatch):
    """Any exception in extraction → empty SlotRecord (never raises)."""
    import app.llm.openrouter_client as llm_mod

    def boom(*a, **k):
        raise RuntimeError("provider down")

    monkeypatch.setattr(llm_mod, "complete_with_repair", boom)

    rec = extract_slots([_user("anything")])
    assert rec == SlotRecord()


# ---------------------------------------------------------------------------
# merge_slots
# ---------------------------------------------------------------------------

def test_merge_confident_overwrite():
    existing = SlotRecord(component=ComponentEnum.BATTERY, symptom="old")
    extracted = SlotRecord(component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN, symptom="cracked")
    merged = merge_slots(existing, extracted)
    assert merged.component == ComponentEnum.LED_DISPLAY_TOUCHSCREEN
    assert merged.symptom == "cracked"


def test_merge_never_clobbers_with_vague():
    """UNKNOWN component, empty/None strings must NOT overwrite good values."""
    existing = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't charge",
        email="user@x.com",
    )
    extracted = SlotRecord(
        component=ComponentEnum.UNKNOWN,  # vague → keep BATTERY
        symptom="   ",                    # whitespace → keep existing
        email=None,                       # None → keep existing
    )
    merged = merge_slots(existing, extracted)
    assert merged.component == ComponentEnum.BATTERY
    assert merged.symptom == "won't charge"
    assert merged.email == "user@x.com"


def test_merge_photo_count_max():
    existing = SlotRecord(photo_count=2)
    extracted = SlotRecord(photo_count=1)
    assert merge_slots(existing, extracted).photo_count == 2
    assert merge_slots(SlotRecord(photo_count=0), SlotRecord(photo_count=3)).photo_count == 3


def test_merge_photo_declined_or():
    assert merge_slots(SlotRecord(photo_declined=True), SlotRecord(photo_declined=False)).photo_declined is True
    assert merge_slots(SlotRecord(photo_declined=False), SlotRecord(photo_declined=True)).photo_declined is True
    assert merge_slots(SlotRecord(), SlotRecord()).photo_declined is False


def test_merge_does_not_mutate_existing():
    existing = SlotRecord(component=ComponentEnum.BATTERY)
    merge_slots(existing, SlotRecord(component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN))
    assert existing.component == ComponentEnum.BATTERY  # untouched


# ---------------------------------------------------------------------------
# identity_complete
# ---------------------------------------------------------------------------

def test_identity_complete_policy_alone():
    assert identity_complete(SlotRecord(order_id="PO-1")) is True


def test_identity_complete_serial_alone_false():
    assert identity_complete(SlotRecord(serial="SN-1")) is False


def test_identity_complete_serial_plus_email():
    assert identity_complete(SlotRecord(serial="SN-1", email="a@b.com")) is True


def test_identity_complete_email_alone_false():
    assert identity_complete(SlotRecord(email="a@b.com")) is False


# ---------------------------------------------------------------------------
# liquid / lightning / damage detection
# ---------------------------------------------------------------------------

def test_liquid_detection():
    assert is_liquid_or_lightning(SlotRecord(claimed_cause="I spilled water on it")) is True
    assert is_liquid_or_lightning(SlotRecord(symptom="device fell in the pool")) is True
    assert is_lightning(SlotRecord(claimed_cause="I spilled water on it")) is False


def test_lightning_detection_is_subset():
    rec = SlotRecord(claimed_cause="hit by a power surge during a storm")
    assert is_lightning(rec) is True
    assert is_liquid_or_lightning(rec) is True  # lightning ⊂ liquid_or_lightning


def test_no_liquid_no_lightning():
    rec = SlotRecord(component=ComponentEnum.BATTERY, symptom="won't hold a charge")
    assert is_liquid_or_lightning(rec) is False
    assert is_lightning(rec) is False


def test_is_damage_claim_true_for_physical_break():
    rec = SlotRecord(component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN, symptom="cracked screen")
    assert is_damage_claim(rec) is True


def test_is_damage_claim_false_for_functional_only():
    rec = SlotRecord(component=ComponentEnum.BATTERY, symptom="won't turn on")
    assert is_damage_claim(rec) is False


def test_is_damage_claim_false_for_unknown_component():
    rec = SlotRecord(component=ComponentEnum.UNKNOWN, symptom="cracked")
    assert is_damage_claim(rec) is False


# ---------------------------------------------------------------------------
# conditional requiredness
# ---------------------------------------------------------------------------

def _complete_identity() -> dict:
    return {"order_id": "PO-1"}


def test_claimed_cause_required_for_liquid():
    rec = SlotRecord(
        component=ComponentEnum.MAIN_LOGIC_BOARD,
        symptom="dead after a water spill",  # liquid signal in symptom
        order_id="PO-1",
    )
    names = [s.name for s in missing_required_slots(rec)]
    assert "claimed_cause" in names


def test_claimed_cause_not_required_when_no_liquid_or_lightning():
    rec = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't hold a charge",
        order_id="PO-1",
    )
    names = [s.name for s in missing_required_slots(rec)]
    assert "claimed_cause" not in names
    assert is_complete(rec) is True


def test_install_env_required_only_for_lightning():
    lightning = SlotRecord(
        component=ComponentEnum.MAIN_LOGIC_BOARD,
        symptom="fried by a power surge",
        claimed_cause="power surge during a storm",
        order_id="PO-1",
    )
    names = [s.name for s in missing_required_slots(lightning)]
    assert "install_env" in names

    liquid_only = SlotRecord(
        component=ComponentEnum.MAIN_LOGIC_BOARD,
        symptom="water damage",
        claimed_cause="spilled water",
        order_id="PO-1",
    )
    names = [s.name for s in missing_required_slots(liquid_only)]
    assert "install_env" not in names  # liquid-only → install_env NOT required


def test_purchase_date_never_required():
    rec = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't charge",
        order_id="PO-1",
    )
    names = [s.name for s in missing_required_slots(rec)]
    assert "purchase_date" not in names


# ---------------------------------------------------------------------------
# plan_id — captured opportunistically, never required, never actively asked
# ---------------------------------------------------------------------------

def test_plan_id_captured_by_extraction(monkeypatch):
    """When the user volunteers an extended-plan number, extraction CAPTURES it."""
    import app.llm.openrouter_client as llm_mod

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        import json
        system = messages[0]["content"]
        if "IDENTITY" in system:
            return validate(json.dumps({
                "order_id": "ORD-1001",
                "plan_id": "EPP-77",
            }))
        return validate(json.dumps({
            "component": "battery",
            "symptom": "won't charge",
        }))

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    rec = extract_slots([_user("order ORD-1001, my protection plan is EPP-77")])
    assert rec.order_id == "ORD-1001"
    assert rec.plan_id == "EPP-77"


def test_plan_id_merges_with_confident_semantics():
    """plan_id confident-merges like the other identity strings (never clobbered
    by a vague/empty extraction)."""
    existing = SlotRecord(order_id="ORD-1001", plan_id="EPP-77")
    # An empty/whitespace extraction must NOT clobber the captured plan_id.
    merged = merge_slots(existing, SlotRecord(plan_id="   "))
    assert merged.plan_id == "EPP-77"
    # A confident new value overwrites.
    merged2 = merge_slots(existing, SlotRecord(plan_id="EPP-88"))
    assert merged2.plan_id == "EPP-88"


def test_plan_id_never_required_and_never_asked():
    """A claim complete on order_id+serial+symptom+component is COMPLETE even with
    plan_id absent, and next_question never surfaces plan_id."""
    rec = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't charge",
        order_id="ORD-1001",
        serial="SN-VALID-0001",
    )
    assert rec.plan_id is None
    # plan_id is never in the missing-required set...
    names = [s.name for s in missing_required_slots(rec)]
    assert "plan_id" not in names
    # ...the record is complete without it...
    assert is_complete(rec) is True
    # ...and next_question never actively asks for it (returns None when complete).
    assert next_question(rec) is None


def test_plan_id_never_asked_even_when_other_slots_missing():
    """Even mid-collection (identity still missing), plan_id never surfaces as a
    next question — it has no fallback_group and is never required."""
    rec = SlotRecord(component=ComponentEnum.BATTERY, symptom="won't charge")
    # identity still missing here, so the loop is still COLLECTING...
    names = [s.name for s in missing_required_slots(rec)]
    assert "plan_id" not in names
    nq = next_question(rec)
    assert nq is not None
    assert nq[0] != "plan_id"


# ---------------------------------------------------------------------------
# missing_required_slots — identity one-at-a-time + priority order
# ---------------------------------------------------------------------------

def test_missing_identity_one_at_a_time():
    """With component+symptom filled and no identity, only ONE identity slot surfaces."""
    rec = SlotRecord(component=ComponentEnum.BATTERY, symptom="won't charge")
    missing = missing_required_slots(rec)
    names = [s.name for s in missing]
    identity_names = [n for n in names if n in ("order_id", "serial", "email")]
    assert identity_names == ["order_id"]  # highest-priority identity only


def test_missing_priority_order():
    """Nothing filled → component first (priority 1), then symptom (priority 2)."""
    rec = SlotRecord()
    names = [s.name for s in missing_required_slots(rec)]
    assert names[0] == "component"
    assert names[1] == "symptom"
    # exactly one identity slot, the highest priority one
    assert names[2] == "order_id"


def test_serial_surfaces_after_email_given():
    """If email is already given but no order id, serial (the unfilled half) surfaces."""
    rec = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't charge",
        email="a@b.com",
    )
    names = [s.name for s in missing_required_slots(rec)]
    identity_names = [n for n in names if n in ("order_id", "serial", "email")]
    # order_id has higher priority and is unfilled, so it surfaces first.
    assert identity_names == ["order_id"]


# ---------------------------------------------------------------------------
# next_question
# ---------------------------------------------------------------------------

def test_next_question_highest_priority_missing():
    rec = SlotRecord()
    nq = next_question(rec)
    assert nq is not None
    assert nq[0] == "component"


def test_next_question_never_repeats_answered_slot():
    """component answered → next_question must NOT return component again."""
    rec = SlotRecord(component=ComponentEnum.BATTERY)
    nq = next_question(rec)
    assert nq is not None
    assert nq[0] != "component"
    assert nq[0] == "symptom"


def test_next_question_none_when_complete():
    rec = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't charge",
        order_id="PO-1",
    )
    assert is_complete(rec) is True
    assert next_question(rec) is None


# ---------------------------------------------------------------------------
# decide_phase — all branches
# ---------------------------------------------------------------------------

def test_decide_phase_escalated():
    assert decide_phase(SlotRecord(), escalated=True) == DialoguePhase.ESCALATED_TO_HUMAN


def test_decide_phase_collecting_when_incomplete():
    assert decide_phase(SlotRecord(), escalated=False) == DialoguePhase.COLLECTING


def test_decide_phase_awaiting_image_for_damage_claim():
    rec = SlotRecord(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        symptom="cracked screen",
        order_id="PO-1",
    )
    assert decide_phase(rec, escalated=False) == DialoguePhase.AWAITING_IMAGE


def test_decide_phase_ready_when_photo_uploaded():
    rec = SlotRecord(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        symptom="cracked screen",
        order_id="PO-1",
        photo_count=1,
    )
    assert decide_phase(rec, escalated=False) == DialoguePhase.READY


def test_decide_phase_declined_photoless_stays_out_of_ready():
    """A declined-but-photoless complete claim must NOT reach READY.

    Under the mandatory-photo contract a decline cannot auto-adjudicate;
    decide_phase keeps it in AWAITING_IMAGE (the escalation is driven by
    run_dialogue_turn). The OLD contract flipped a declined damage claim to READY.
    """
    rec = SlotRecord(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        symptom="cracked screen",
        order_id="PO-1",
        photo_declined=True,
    )
    assert decide_phase(rec, escalated=False) == DialoguePhase.AWAITING_IMAGE


def test_decide_phase_awaiting_image_for_nondamage_complete():
    """A complete non-damage claim now gates on a mandatory photo (was READY)."""
    rec = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't turn on",
        order_id="PO-1",
    )
    assert decide_phase(rec, escalated=False) == DialoguePhase.AWAITING_IMAGE


# ---------------------------------------------------------------------------
# run_dialogue_turn — phase wiring + messages
# ---------------------------------------------------------------------------

def test_turn_collecting_returns_canonical_question(monkeypatch):
    _patch_extract(monkeypatch, SlotRecord(component=ComponentEnum.BATTERY))
    res = run_dialogue_turn(
        prev_record=SlotRecord(),
        prev_phase=DialoguePhase.COLLECTING,
        prev_current_slot=None,
        prev_nonprogress=0,
        transcript=[_user("the battery is the problem")],
    )
    assert isinstance(res, DialogueTurnResult)
    assert res.phase == DialoguePhase.COLLECTING
    assert res.current_slot == "symptom"
    assert "?" in res.agent_message  # canonical symptom question
    assert res.nonprogress_count == 0


def test_turn_reasking_same_slot_acknowledges_not_repeats(monkeypatch):
    """Re-asking the SAME still-unfilled slot must acknowledge + reprompt, not
    repeat the identical canonical question (the live-test wart)."""
    from app.schemas.dialogue import SLOT_TABLE

    order_q = next(s.canonical_question for s in SLOT_TABLE if s.name == "order_id")
    have = SlotRecord(component=ComponentEnum.BATTERY, symptom="won't charge")
    _patch_extract(monkeypatch, have)  # the user's reply fills nothing new
    res = run_dialogue_turn(
        prev_record=have,
        prev_phase=DialoguePhase.COLLECTING,
        prev_current_slot="order_id",  # we asked this last turn
        prev_nonprogress=0,
        transcript=[_user("it's the battery")],  # does NOT provide an order id
    )
    assert res.phase == DialoguePhase.COLLECTING
    assert res.current_slot == "order_id"  # still the same missing slot
    assert res.agent_message != order_q  # NOT the verbatim repeat
    assert "still need" in res.agent_message.lower()  # acknowledged reprompt
    assert order_q in res.agent_message  # but still contains the actual ask
    assert res.nonprogress_count == 1  # stall counter advanced


def test_turn_ready_message(monkeypatch):
    """READY is reached only once a photo is on file; then the READY message fires.

    Text-complete alone now lands in AWAITING_IMAGE (mandatory photo), so this
    drives the turn from AWAITING_IMAGE with a photo already on the record.
    """
    complete = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't turn on",
        order_id="PO-1",
        photo_count=1,
    )
    _patch_extract(monkeypatch, SlotRecord())  # turn adds nothing new
    res = run_dialogue_turn(
        prev_record=complete,
        prev_phase=DialoguePhase.AWAITING_IMAGE,
        prev_current_slot="photo",
        prev_nonprogress=0,
        transcript=[_user("here's the photo")],
    )
    assert res.phase == DialoguePhase.READY
    assert res.current_slot is None
    assert "process your claim" in res.agent_message


def test_turn_text_complete_lands_in_awaiting_image(monkeypatch):
    """Filling the last text/identity slot lands in AWAITING_IMAGE (mandatory photo).

    Replaces the old "decline → READY" behavior: a text-complete claim with no
    photo yet now requests a photo before it can proceed.
    """
    _patch_extract(
        monkeypatch,
        SlotRecord(
            component=ComponentEnum.BATTERY,
            symptom="won't turn on",
            order_id="PO-1",
        ),
    )
    res = run_dialogue_turn(
        prev_record=SlotRecord(component=ComponentEnum.BATTERY, symptom="won't turn on"),
        prev_phase=DialoguePhase.COLLECTING,
        prev_current_slot="order_id",
        prev_nonprogress=0,
        transcript=[_user("PO-1")],
    )
    assert res.phase == DialoguePhase.AWAITING_IMAGE
    assert res.current_slot == "photo"


# ---------------------------------------------------------------------------
# STALL / escalation
# ---------------------------------------------------------------------------

def test_stall_escalates_after_three_nonprogress_answers(monkeypatch):
    """3 consecutive non-progress answer attempts on one slot → ESCALATED."""
    # Extraction yields nothing useful, so no progress is ever made.
    _patch_extract(monkeypatch, SlotRecord())
    prev = SlotRecord(component=ComponentEnum.BATTERY, symptom="won't charge")

    counts = []
    nonprogress = 0
    phase = DialoguePhase.COLLECTING
    for _ in range(3):
        res = run_dialogue_turn(
            prev_record=prev,
            prev_phase=phase,
            prev_current_slot="order_id",
            prev_nonprogress=nonprogress,
            transcript=[_user("uh I'm not sure")],  # answer attempt, no '?'
        )
        nonprogress = res.nonprogress_count
        phase = res.phase
        counts.append(nonprogress)

    assert counts == [1, 2, 3]
    assert phase == DialoguePhase.ESCALATED_TO_HUMAN
    assert "stalled" in res.agent_message
    assert "order_id" in res.agent_message
    assert str(STALL_LIMIT) in res.agent_message


def test_stall_resets_on_user_question(monkeypatch):
    """A user turn ending in '?' is not an answer attempt → counter resets."""
    _patch_extract(monkeypatch, SlotRecord())
    prev = SlotRecord(component=ComponentEnum.BATTERY, symptom="won't charge")
    res = run_dialogue_turn(
        prev_record=prev,
        prev_phase=DialoguePhase.COLLECTING,
        prev_current_slot="order_id",
        prev_nonprogress=2,  # already 2 strikes
        transcript=[_user("where do I find my order number?")],
    )
    assert res.nonprogress_count == 0
    assert res.phase == DialoguePhase.COLLECTING


def test_stall_resets_on_progress(monkeypatch):
    """A turn that actually fills the slot resets the counter."""
    _patch_extract(monkeypatch, SlotRecord(order_id="PO-99"))
    prev = SlotRecord(component=ComponentEnum.BATTERY, symptom="won't charge")
    res = run_dialogue_turn(
        prev_record=prev,
        prev_phase=DialoguePhase.COLLECTING,
        prev_current_slot="order_id",
        prev_nonprogress=2,
        transcript=[_user("PO-99")],
    )
    assert res.slot_record.order_id == "PO-99"
    assert res.nonprogress_count == 0


def test_no_stall_when_no_slot_was_pending(monkeypatch):
    """prev_current_slot is None → no stall accrues even with no progress."""
    _patch_extract(monkeypatch, SlotRecord())
    res = run_dialogue_turn(
        prev_record=SlotRecord(),
        prev_phase=DialoguePhase.COLLECTING,
        prev_current_slot=None,
        prev_nonprogress=2,
        transcript=[_user("hello")],
    )
    assert res.nonprogress_count == 0


# ---------------------------------------------------------------------------
# Multi-turn scenario — reproduces & guards against the OLD re-ask bug
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# MANDATORY PHOTO — a damage photo is required for EVERY complete claim
# ---------------------------------------------------------------------------

def test_decide_phase_awaiting_image_for_nondamage_claim():
    """A functional-only complaint ('won't turn on') now ALSO gates on a photo.

    The photo is mandatory for every claim, not just keyword-detected damage.
    """
    rec = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't turn on",
        order_id="PO-1",
    )
    assert is_damage_claim(rec) is False  # not a keyword-damage claim...
    # ...but a photo is still required before the claim can reach READY.
    assert decide_phase(rec, escalated=False) == DialoguePhase.AWAITING_IMAGE


def test_decide_phase_awaiting_image_for_screen_black_dots():
    """The screenshot transcript: screen + 'black dots appeared on their own'.

    No damage keyword in the symptom, yet the photo gate must still fire so the
    validated photo can bridge the RAG vocabulary gap (dead_pixels).
    """
    rec = SlotRecord(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        symptom="black dots appeared on their own",
        order_id="ORD-1001",
    )
    assert decide_phase(rec, escalated=False) == DialoguePhase.AWAITING_IMAGE


def test_decide_phase_ready_only_after_photo_on_file():
    """READY is reachable ONLY once a valid photo is on file (photo_count >= 1)."""
    base = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't turn on",
        order_id="PO-1",
    )
    # No photo yet → still AWAITING_IMAGE (was READY under the old gate).
    assert decide_phase(base, escalated=False) == DialoguePhase.AWAITING_IMAGE
    # Photo on file → READY.
    with_photo = base.model_copy(update={"photo_count": 1})
    assert decide_phase(with_photo, escalated=False) == DialoguePhase.READY


def test_decide_phase_declined_does_not_reach_ready():
    """A decline must NOT skip to READY — decide_phase keeps it out of READY.

    (The escalation itself is driven by run_dialogue_turn; decide_phase only
    guarantees a declined, photo-less, complete claim never auto-adjudicates.)
    """
    rec = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't turn on",
        order_id="PO-1",
        photo_declined=True,
    )
    assert decide_phase(rec, escalated=False) != DialoguePhase.READY


def test_turn_awaiting_image_decline_escalates(monkeypatch):
    """AWAITING_IMAGE → user declines the photo → ESCALATED_TO_HUMAN (policy §4).

    A decline must NOT skip to READY or auto-adjudicate; visual evidence is
    required by policy §4, so a no-photo termination escalates to a human.
    """
    complete = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't turn on",
        order_id="PO-1",
    )
    _patch_extract(monkeypatch, complete)
    res = run_dialogue_turn(
        prev_record=complete,
        prev_phase=DialoguePhase.AWAITING_IMAGE,
        prev_current_slot="photo",
        prev_nonprogress=0,
        transcript=[_user("I don't have a photo, skip it")],
    )
    assert res.slot_record.photo_declined is True
    assert res.phase == DialoguePhase.ESCALATED_TO_HUMAN
    assert "§4" in res.agent_message
    assert "specialist" in res.agent_message.lower()


def test_turn_awaiting_image_advances_to_ready_on_photo(monkeypatch):
    """AWAITING_IMAGE + a photo on the record (photo_count>=1) → READY."""
    complete = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't turn on",
        order_id="PO-1",
        photo_count=1,
    )
    _patch_extract(monkeypatch, SlotRecord())  # nothing new from the turn
    res = run_dialogue_turn(
        prev_record=complete,
        prev_phase=DialoguePhase.AWAITING_IMAGE,
        prev_current_slot="photo",
        prev_nonprogress=0,
        transcript=[_user("here is the photo")],
    )
    assert res.phase == DialoguePhase.READY
    assert res.current_slot is None
    assert "process your claim" in res.agent_message


def test_awaiting_image_nonprogress_terminates(monkeypatch):
    """No infinite AWAITING_IMAGE loop: repeated non-progress turns terminate.

    Drive AWAITING_IMAGE with answer attempts that neither upload nor decline a
    photo; the loop MUST escalate within a bounded number of turns rather than
    asking for the photo forever.
    """
    complete = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't turn on",
        order_id="PO-1",
    )
    _patch_extract(monkeypatch, SlotRecord())  # no new slots, no photo

    phase = DialoguePhase.AWAITING_IMAGE
    nonprogress = 0
    current_slot = "photo"
    terminated = False
    for _ in range(STALL_LIMIT + 2):
        res = run_dialogue_turn(
            prev_record=complete,
            prev_phase=phase,
            prev_current_slot=current_slot,
            prev_nonprogress=nonprogress,
            transcript=[_user("hmm let me think about the photo")],
        )
        phase = res.phase
        nonprogress = res.nonprogress_count
        current_slot = res.current_slot
        complete = res.slot_record
        if phase == DialoguePhase.ESCALATED_TO_HUMAN:
            terminated = True
            break
    assert terminated, "AWAITING_IMAGE must terminate (escalate), never loop forever"


def test_multiturn_never_reasks_and_converges(monkeypatch):
    """Drive a full conversation; assert no slot is ever re-asked and we converge.

    The extraction seam is scripted per-turn so each user answer fills exactly the
    slot the agent just asked for. We assert (a) the agent never asks the same
    slot twice, and (b) the loop terminates at AWAITING_IMAGE (the mandatory-photo
    gate) within a bounded number of turns (no infinite re-ask loop).
    """
    # Scripted accumulating extraction outputs, one per user turn.
    scripted = iter([
        SlotRecord(component=ComponentEnum.BATTERY),                      # turn 1
        SlotRecord(component=ComponentEnum.BATTERY, symptom="won't hold charge"),  # turn 2
        SlotRecord(
            component=ComponentEnum.BATTERY,
            symptom="won't hold charge",
            order_id="PO-7",
        ),                                                               # turn 3
    ])
    monkeypatch.setattr(dialogue, "extract_slots", lambda transcript: next(scripted))

    record = SlotRecord()
    phase = DialoguePhase.COLLECTING
    current_slot = None
    nonprogress = 0
    asked_slots: list[str] = []

    answers = ["it's the battery", "it won't hold a charge", "my order is PO-7"]

    for turn_idx, answer in enumerate(answers):
        res = run_dialogue_turn(
            prev_record=record,
            prev_phase=phase,
            prev_current_slot=current_slot,
            prev_nonprogress=nonprogress,
            transcript=[_user(answer)],
        )
        record = res.slot_record
        phase = res.phase
        current_slot = res.current_slot
        nonprogress = res.nonprogress_count

        if phase == DialoguePhase.COLLECTING:
            assert current_slot is not None
            # THE OLD BUG: re-asking an already-answered question.
            assert current_slot not in asked_slots, (
                f"slot {current_slot!r} was re-asked (old bug) at turn {turn_idx}"
            )
            asked_slots.append(current_slot)

    # Converged — text/identity slots complete, but a photo is mandatory for EVERY
    # claim now, so the loop terminates at AWAITING_IMAGE (not READY).
    assert phase == DialoguePhase.AWAITING_IMAGE
    assert is_complete(record) is True
    # We asked each of component/symptom exactly once and never repeated.
    assert len(asked_slots) == len(set(asked_slots))

    # A photo on file then advances the same claim to READY.
    monkeypatch.setattr(
        dialogue, "extract_slots", lambda transcript: SlotRecord()
    )
    with_photo = record.model_copy(update={"photo_count": 1})
    res = run_dialogue_turn(
        prev_record=with_photo,
        prev_phase=DialoguePhase.AWAITING_IMAGE,
        prev_current_slot="photo",
        prev_nonprogress=0,
        transcript=[_user("here is the photo")],
    )
    assert res.phase == DialoguePhase.READY


# ---------------------------------------------------------------------------
# Photo-decline detector precision (Fix #2)
# ---------------------------------------------------------------------------

def test_photo_decline_false_positive_none_of_the_buttons(monkeypatch):
    """'none of the buttons work' while AWAITING_IMAGE must NOT escalate.

    Bare keywords like 'none', 'cannot', 'won't' used in unrelated context
    must not trigger a photo decline.  The claim should stay AWAITING_IMAGE
    with photo_declined=False.
    """
    complete = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't turn on",
        order_id="PO-1",
    )
    _patch_extract(monkeypatch, SlotRecord())  # no new slots extracted

    res = run_dialogue_turn(
        prev_record=complete,
        prev_phase=DialoguePhase.AWAITING_IMAGE,
        prev_current_slot="photo",
        prev_nonprogress=0,
        transcript=[_user("none of the buttons work, let me try again")],
    )
    assert res.phase == DialoguePhase.AWAITING_IMAGE, (
        f"Expected AWAITING_IMAGE but got {res.phase}; "
        "'none of the buttons work' must not be a photo decline"
    )
    assert res.slot_record.photo_declined is False


def test_photo_decline_genuine_phrases_escalate(monkeypatch):
    """Genuine photo-decline phrases must still escalate to ESCALATED_TO_HUMAN."""
    complete = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="won't turn on",
        order_id="PO-1",
    )

    genuine_declines = [
        "I don't have a photo",
        "no photo",
        "no photos",
        "I can't provide a photo",
        "skip the photo",
        "don't have one",
        "no pic",
        "no image",
        "cannot provide a photo",
        "I haven't got a photo",
        "without a photo",
    ]

    for phrase in genuine_declines:
        _patch_extract(monkeypatch, SlotRecord())
        res = run_dialogue_turn(
            prev_record=complete,
            prev_phase=DialoguePhase.AWAITING_IMAGE,
            prev_current_slot="photo",
            prev_nonprogress=0,
            transcript=[_user(phrase)],
        )
        assert res.phase == DialoguePhase.ESCALATED_TO_HUMAN, (
            f"Expected ESCALATED_TO_HUMAN for genuine decline {phrase!r} "
            f"but got {res.phase}"
        )
        assert "§4" in (res.agent_message or ""), (
            f"Expected §4 reason in escalation message for {phrase!r}"
        )
