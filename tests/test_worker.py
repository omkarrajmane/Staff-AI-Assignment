"""Durable async worker tests (Stage 5).

These tests stay FOCUSED on worker orchestration: the adjudication core
(:func:`app.agent.orchestrator.run_claim`) is monkeypatched to return a canned
``decision`` so we never stand up the RAG / LLM / vision stack. They rely on the
autouse ``_hermetic_event_store`` fixture in conftest.py for an isolated, empty
event store per test.

pytest-asyncio is NOT installed in this repo, so queue/loop coverage uses
``asyncio.run`` directly and is kept minimal; the sync surface
(:func:`process_claim`, :func:`enqueue`, :func:`recover_pending`) is tested
synchronously.
"""

import asyncio
import threading

import pytest

from app.persistence.event_store import append_event, load_state
from app.schemas.adjudication import DecisionOutput
from app.schemas.dialogue import DialoguePhase, EventType, SlotRecord
from app.schemas.entitlement import EntitlementSnapshot
from app.schemas.enums import ComponentEnum, DecisionVerdict
import app.worker.processor as worker


@pytest.fixture(autouse=True)
def _reset_worker_state():
    """Clear module-level transport state between tests (in-flight / queue / task)."""
    worker._in_flight.clear()
    worker._queue = None
    worker._worker_task = None
    yield
    worker._in_flight.clear()
    worker._queue = None
    worker._worker_task = None


@pytest.fixture(autouse=True)
def _stub_composer(monkeypatch):
    """Stub the verdict composer so worker tests never hit the LLM.

    The async worker composes a customer-facing bubble (compose_agent_message) and
    persists it as an AGENT_MSG once a verdict is rendered. compose_agent_message
    makes a network LLM call, so we stub it (as imported into the worker module) to
    a deterministic, verdict-reflecting string: every worker test stays hermetic
    while still being able to assert the bubble's content.
    """
    def fake_compose(state):
        decision = state.get("decision")
        if decision is None:
            return ""
        return f"{decision.decision.value.upper()} — your claim outcome."

    monkeypatch.setattr(worker, "compose_agent_message", fake_compose, raising=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _canned_decision(
    verdict: DecisionVerdict = DecisionVerdict.APPROVED,
    component: ComponentEnum = ComponentEnum.BATTERY,
) -> DecisionOutput:
    return DecisionOutput(
        decision=verdict,
        component=component,
        rationale="canned verdict for worker test",
    )


def _patch_run_claim(monkeypatch, decision=None):
    """Patch run_claim (as imported in the worker) to set a canned decision."""
    rendered = decision or _canned_decision()

    def fake_run_claim(state, *, pending_images=None):
        state["decision"] = rendered
        return state

    monkeypatch.setattr(worker, "run_claim", fake_run_claim)
    return rendered


def _open_claim_with_identity(claim_id: str, **identity) -> SlotRecord:
    """Seed a claim that has been collected (slots incl. identity) but not adjudicated."""
    slot_record = SlotRecord(
        component=ComponentEnum.BATTERY,
        symptom="battery swollen",
        **identity,
    )
    append_event(claim_id, EventType.CLAIM_OPENED, {})
    append_event(
        claim_id,
        EventType.SLOTS_EXTRACTED,
        {
            "slot_record": slot_record.model_dump(),
            "current_slot": None,
            "nonprogress_count": 0,
        },
    )
    return slot_record


def _events_of(claim_id: str, etype: EventType) -> list:
    """Read the raw log and return parsed events of one type (for assertions)."""
    import json
    import os

    from app.config import get_settings
    from app.schemas.dialogue import Event

    path = os.path.join(get_settings().claims_event_root, f"{claim_id}.jsonl")
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            event = Event.model_validate(json.loads(raw))
            if event.type == etype:
                out.append(event)
    return out


# ---------------------------------------------------------------------------
# process_claim: registry path (entitlement resolution)
# ---------------------------------------------------------------------------

def test_process_claim_resolves_entitlement_and_renders_decision(monkeypatch):
    rendered = _patch_run_claim(monkeypatch)
    _open_claim_with_identity("c-reg", order_id="ORD-1001")

    worker.process_claim("c-reg")

    # ENTITLEMENT_RESOLVED written with source_status "ok" and a real snapshot.
    ent_events = _events_of("c-reg", EventType.ENTITLEMENT_RESOLVED)
    assert len(ent_events) == 1
    assert ent_events[0].payload["source_status"] == "ok"
    snapshot = EntitlementSnapshot.model_validate(ent_events[0].payload["snapshot"])
    assert snapshot.source_status == "ok"
    assert snapshot.entitlement_id == "ENT-001"

    # DECISION_RENDERED + PHASE_TRANSITION -> RESOLVED follow.
    state = load_state("c-reg")
    assert state["decision"].decision == rendered.decision
    assert state["phase"] == DialoguePhase.RESOLVED
    assert len(_events_of("c-reg", EventType.DECISION_RENDERED)) == 1
    transitions = _events_of("c-reg", EventType.PHASE_TRANSITION)
    assert transitions[-1].payload["to"] == DialoguePhase.RESOLVED.value


# ---------------------------------------------------------------------------
# process_claim: structured path — snapshot already present, registry NOT consulted
# ---------------------------------------------------------------------------

def test_process_claim_trusts_existing_snapshot_no_registry_call(monkeypatch):
    _patch_run_claim(monkeypatch)

    def _boom(identity):
        raise AssertionError("entitlement_lookup must not be called when a snapshot exists")

    monkeypatch.setattr(worker, "entitlement_lookup", _boom)

    _open_claim_with_identity("c-struct", order_id="ORD-1001")
    preset = EntitlementSnapshot(
        entitlement_id="ENT-PRESET", serial="SN-9", source_status="ok"
    )
    append_event(
        "c-struct",
        EventType.ENTITLEMENT_RESOLVED,
        {"snapshot": preset.model_dump(), "source_status": "ok"},
    )

    worker.process_claim("c-struct")  # must NOT raise (registry not consulted)

    # No SECOND ENTITLEMENT_RESOLVED was written — the preset is reused.
    assert len(_events_of("c-struct", EventType.ENTITLEMENT_RESOLVED)) == 1
    state = load_state("c-struct")
    assert state["entitlement_snapshot"].entitlement_id == "ENT-PRESET"
    assert state["decision"] is not None


# ---------------------------------------------------------------------------
# Idempotency: process_claim twice renders only once
# ---------------------------------------------------------------------------

def test_process_claim_is_idempotent(monkeypatch):
    _patch_run_claim(monkeypatch)
    _open_claim_with_identity("c-idem", order_id="ORD-1001")

    worker.process_claim("c-idem")
    worker.process_claim("c-idem")  # second call must be a no-op

    assert len(_events_of("c-idem", EventType.DECISION_RENDERED)) == 1
    # And entitlement was only resolved once too.
    assert len(_events_of("c-idem", EventType.ENTITLEMENT_RESOLVED)) == 1


# ---------------------------------------------------------------------------
# enqueue dup-protection
# ---------------------------------------------------------------------------

def test_enqueue_dup_protection(monkeypatch):
    _patch_run_claim(monkeypatch)
    _open_claim_with_identity("c-enq", order_id="ORD-1001")

    first = worker.enqueue("c-enq")
    second = worker.enqueue("c-enq")

    assert first is True
    assert second is False

    # Enqueue moved the dialogue into PROCESSING and folded job_status to "queued".
    state = load_state("c-enq")
    assert state["phase"] == DialoguePhase.PROCESSING
    assert state["job_status"] == "queued"
    # Only one enqueue actually persisted events.
    assert len(_events_of("c-enq", EventType.PROCESSING_ENQUEUED)) == 1


# ---------------------------------------------------------------------------
# recover_pending: a claim left in PROCESSING with no decision is recovered
# ---------------------------------------------------------------------------

def test_recover_pending_detects_interrupted_claim():
    # Craft a claim enqueued (PROCESSING) but interrupted before any decision.
    _open_claim_with_identity("c-stuck", order_id="ORD-1001")
    append_event("c-stuck", EventType.PROCESSING_ENQUEUED, {})
    append_event(
        "c-stuck",
        EventType.PHASE_TRANSITION,
        {
            "from": DialoguePhase.READY.value,
            "to": DialoguePhase.PROCESSING.value,
            "reason": None,
        },
    )

    # A second, already-resolved claim must NOT be recovered.
    _open_claim_with_identity("c-done", order_id="ORD-1001")
    append_event(
        "c-done",
        EventType.DECISION_RENDERED,
        {"decision": _canned_decision().model_dump()},
    )
    append_event(
        "c-done",
        EventType.PHASE_TRANSITION,
        {
            "from": DialoguePhase.PROCESSING.value,
            "to": DialoguePhase.RESOLVED.value,
            "reason": None,
        },
    )

    recovered = worker.recover_pending()

    assert recovered == ["c-stuck"]
    assert "c-stuck" in worker._in_flight


# ---------------------------------------------------------------------------
# Fail-closed: run_claim raises -> ESCALATED decision persisted, never propagates
# ---------------------------------------------------------------------------

def test_process_claim_fails_closed_on_core_exception(monkeypatch):
    # Speed up the retry backoff so the test stays fast.
    monkeypatch.setattr(worker, "_BACKOFF_BASE_SECONDS", 0.0)

    def _explode(state, *, pending_images=None):
        raise RuntimeError("transient adjudication failure")

    monkeypatch.setattr(worker, "run_claim", _explode)
    _open_claim_with_identity("c-fail", order_id="ORD-1001")

    worker.process_claim("c-fail")  # must NOT raise

    state = load_state("c-fail")
    decision = state["decision"]
    assert decision is not None
    assert decision.decision == DecisionVerdict.ESCALATED
    assert decision.escalation_reason == "processing_failed"
    assert state["phase"] == DialoguePhase.RESOLVED


def test_process_claim_fails_closed_on_provider_timeout(monkeypatch):
    """MINOR (#9): a PROVIDER TIMEOUT raised out of the adjudication core must
    fail-closed to an ESCALATED, RESOLVED claim — never propagate, never hang. This
    is the end-to-end proof that the LLM client timeout (settings.llm_timeout_seconds)
    surfaces as an exception the worker's _adjudicate_with_retry / process_claim
    boundary converts to the system's fail-closed path."""
    monkeypatch.setattr(worker, "_BACKOFF_BASE_SECONDS", 0.0)

    def _timeout(state, *, pending_images=None):
        # A real timeout exception (what the SDK surfaces when llm_timeout_seconds
        # elapses against a hung provider).
        raise TimeoutError("provider timed out")

    monkeypatch.setattr(worker, "run_claim", _timeout)
    _open_claim_with_identity("c-timeout", order_id="ORD-1001")

    worker.process_claim("c-timeout")  # must NOT raise / hang

    state = load_state("c-timeout")
    decision = state["decision"]
    assert decision is not None
    assert decision.decision == DecisionVerdict.ESCALATED
    assert decision.escalation_reason == "processing_failed"
    assert state["phase"] == DialoguePhase.RESOLVED


# ---------------------------------------------------------------------------
# Minimal worker_loop / lifecycle coverage (asyncio.run; no pytest-asyncio)
# ---------------------------------------------------------------------------

def test_worker_loop_processes_enqueued_claim(monkeypatch):
    _patch_run_claim(monkeypatch)
    _open_claim_with_identity("c-loop", order_id="ORD-1001")

    async def scenario():
        await worker.start_worker()
        enqueued = worker.enqueue("c-loop")
        assert enqueued is True
        # Let the worker drain the queue, then stop it cleanly.
        assert worker._queue is not None
        await asyncio.wait_for(worker._queue.join(), timeout=5)
        await worker.stop_worker()

    asyncio.run(scenario())

    state = load_state("c-loop")
    assert state["decision"] is not None
    assert state["phase"] == DialoguePhase.RESOLVED
    assert len(_events_of("c-loop", EventType.DECISION_RENDERED)) == 1


# ---------------------------------------------------------------------------
# FIX 1 — entitlement_lookup failure is inside the fail-closed boundary
# ---------------------------------------------------------------------------

def test_process_claim_fails_closed_on_entitlement_lookup_exception(monkeypatch):
    """entitlement_lookup raising must NOT leave the claim stuck in processing.

    Regression: previously process_claim raised BEFORE persisting any decision,
    so the claim stayed phase=processing and recover_pending only re-stuck it.
    The lookup is now inside the fail-closed boundary: any exception renders an
    ESCALATED decision (escalation_reason="entitlement_lookup_failed") and moves
    the claim to RESOLVED.
    """
    # run_claim must never be reached — the failure is at entitlement resolution.
    def _run_claim_should_not_run(state, *, pending_images=None):
        raise AssertionError("run_claim must not run when entitlement lookup fails")

    monkeypatch.setattr(worker, "run_claim", _run_claim_should_not_run)

    def _boom(identity):
        raise RuntimeError("registry connection refused")

    monkeypatch.setattr(worker, "entitlement_lookup", _boom)
    # A claim with identity but NO snapshot — forces the lookup path.
    _open_claim_with_identity("c-entfail", order_id="ORD-1001")

    worker.process_claim("c-entfail")  # must NOT raise

    state = load_state("c-entfail")
    decision = state["decision"]
    assert decision is not None
    assert decision.decision == DecisionVerdict.ESCALATED
    assert decision.escalation_reason == "entitlement_lookup_failed"
    # No longer stuck in processing — RESOLVED + a single rendered decision.
    assert state["phase"] == DialoguePhase.RESOLVED
    assert len(_events_of("c-entfail", EventType.DECISION_RENDERED)) == 1
    # No ENTITLEMENT_RESOLVED was written (the lookup blew up before persisting).
    assert len(_events_of("c-entfail", EventType.ENTITLEMENT_RESOLVED)) == 0

    # recover_pending must NOT re-stick it (it's RESOLVED with a decision now).
    recovered = worker.recover_pending()
    assert "c-entfail" not in recovered


# ---------------------------------------------------------------------------
# FIX 5 — enqueue() dedupe is atomic across concurrent request threads
# ---------------------------------------------------------------------------

def test_enqueue_is_atomic_across_threads(monkeypatch):
    """Two concurrent enqueue() calls on the same READY claim: exactly one wins.

    Regression: FastAPI runs sync endpoints in a threadpool, so two requests
    could both load a READY claim and both enqueue before either recorded the
    PROCESSING_ENQUEUED event / _in_flight. The check-and-set is now under a
    module lock, so only the first caller enqueues.
    """
    _patch_run_claim(monkeypatch)
    _open_claim_with_identity("c-race", order_id="ORD-1001")

    barrier = threading.Barrier(2)
    results: list[bool] = []
    results_lock = threading.Lock()

    def _attempt() -> None:
        barrier.wait()  # release both threads as close together as possible
        outcome = worker.enqueue("c-race")
        with results_lock:
            results.append(outcome)

    threads = [threading.Thread(target=_attempt) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Exactly one True / one False, and exactly one PROCESSING_ENQUEUED persisted.
    assert sorted(results) == [False, True]
    assert len(_events_of("c-race", EventType.PROCESSING_ENQUEUED)) == 1
    state = load_state("c-race")
    assert state["phase"] == DialoguePhase.PROCESSING
    assert state["job_status"] == "queued"


# ---------------------------------------------------------------------------
# Customer-facing bubble — the worker persists an AGENT_MSG phrasing the verdict
# ---------------------------------------------------------------------------

def test_process_claim_appends_customer_facing_agent_msg(monkeypatch):
    """The async chat path must persist a customer-facing AGENT_MSG bubble.

    Regression: process_claim rendered the verdict (DECISION_RENDERED) but never
    appended an assistant turn, so a chat-path verdict showed only in the decision
    side-panel — never as a chat message. After "let me process your claim now"
    the customer saw nothing. The worker now composes a natural-language summary
    and persists it as an AGENT_MSG so it becomes the latest assistant turn.
    """
    rendered = _patch_run_claim(monkeypatch, _canned_decision(DecisionVerdict.APPROVED))

    _open_claim_with_identity("c-bubble", order_id="ORD-1001")
    # The dialogue's READY turn is the last assistant turn before adjudication.
    append_event(
        "c-bubble",
        EventType.AGENT_MSG,
        {"role": "assistant", "content": "Thanks — let me process your claim now."},
    )

    worker.process_claim("c-bubble")

    # The verdict bubble is appended AFTER the READY turn (two AGENT_MSGs now).
    agent_msgs = _events_of("c-bubble", EventType.AGENT_MSG)
    assert len(agent_msgs) == 2
    assert agent_msgs[-1].payload["role"] == "assistant"
    assert agent_msgs[-1].payload["content"] == "APPROVED — your claim outcome."

    # It is the LATEST assistant turn after rehydration (what the chat UI shows).
    state = load_state("c-bubble")
    latest_assistant = next(
        t["content"] for t in reversed(state["transcript"]) if t["role"] == "assistant"
    )
    assert latest_assistant == "APPROVED — your claim outcome."
    assert state["decision"].decision == rendered.decision


def test_process_claim_appends_agent_msg_on_fail_closed_escalation(monkeypatch):
    """A fail-closed ESCALATED verdict also gets a customer-facing AGENT_MSG.

    The bubble is composed in the single decision-persisting funnel, so every
    fail-closed path (here: entitlement_lookup raising) surfaces the outcome as a
    chat message too — not only in the decision side-panel.
    """
    def _run_claim_should_not_run(state, *, pending_images=None):
        raise AssertionError("run_claim must not run when entitlement lookup fails")

    monkeypatch.setattr(worker, "run_claim", _run_claim_should_not_run)

    def _boom(identity):
        raise RuntimeError("registry connection refused")

    monkeypatch.setattr(worker, "entitlement_lookup", _boom)
    _open_claim_with_identity("c-bubble-esc", order_id="ORD-1001")

    worker.process_claim("c-bubble-esc")

    agent_msgs = _events_of("c-bubble-esc", EventType.AGENT_MSG)
    assert len(agent_msgs) == 1
    assert agent_msgs[-1].payload["content"] == "ESCALATED — your claim outcome."
    state = load_state("c-bubble-esc")
    assert state["decision"].decision == DecisionVerdict.ESCALATED


def test_process_claim_empty_composer_message_appends_no_bubble(monkeypatch):
    """An empty composed message appends NO AGENT_MSG (mirrors append_agent_turn)."""
    _patch_run_claim(monkeypatch, _canned_decision(DecisionVerdict.APPROVED))
    monkeypatch.setattr(worker, "compose_agent_message", lambda state: "")
    _open_claim_with_identity("c-empty", order_id="ORD-1001")

    worker.process_claim("c-empty")

    assert _events_of("c-empty", EventType.AGENT_MSG) == []
    state = load_state("c-empty")
    assert state["decision"].decision == DecisionVerdict.APPROVED
    assert state["phase"] == DialoguePhase.RESOLVED


def test_process_claim_composer_exception_never_breaks_adjudication(monkeypatch):
    """A raising composer must NOT lose the verdict or escape the worker.

    The bubble is a cosmetic seam. Even if compose_agent_message regresses and
    raises, process_claim must still persist the verdict + RESOLVED and not raise;
    only the chat bubble is dropped.
    """
    _patch_run_claim(monkeypatch, _canned_decision(DecisionVerdict.APPROVED))

    def _boom_compose(state):
        raise RuntimeError("composer regressed")

    monkeypatch.setattr(worker, "compose_agent_message", _boom_compose)
    _open_claim_with_identity("c-compose-fail", order_id="ORD-1001")

    worker.process_claim("c-compose-fail")  # must NOT raise

    state = load_state("c-compose-fail")
    assert state["decision"].decision == DecisionVerdict.APPROVED
    assert state["phase"] == DialoguePhase.RESOLVED
    assert len(_events_of("c-compose-fail", EventType.DECISION_RENDERED)) == 1
    # The verdict is durable; only the cosmetic bubble was dropped.
    assert _events_of("c-compose-fail", EventType.AGENT_MSG) == []


def test_verdict_bubble_persisted_after_decision_marker(monkeypatch):
    """The verdict AGENT_MSG is written AFTER DECISION_RENDERED.

    DECISION_RENDERED is the idempotency marker: process_claim no-ops once it
    exists, and recover_pending only re-drives decision-less PROCESSING claims.
    Persisting the cosmetic bubble AFTER that marker closes the crash window where
    a dangling bubble (no decision) would be duplicated by a recovery re-run.
    """
    _patch_run_claim(monkeypatch, _canned_decision(DecisionVerdict.APPROVED))
    _open_claim_with_identity("c-order", order_id="ORD-1001")

    worker.process_claim("c-order")

    # Read the full log in file order and locate the two event types.
    import json
    import os

    from app.config import get_settings
    from app.schemas.dialogue import Event

    path = os.path.join(get_settings().claims_event_root, "c-order.jsonl")
    ordered_types: list[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if raw:
                ordered_types.append(Event.model_validate(json.loads(raw)).type.value)

    decision_idx = ordered_types.index(EventType.DECISION_RENDERED.value)
    bubble_idx = ordered_types.index(EventType.AGENT_MSG.value)
    assert decision_idx < bubble_idx, (
        "verdict bubble (AGENT_MSG) must be persisted AFTER the DECISION_RENDERED "
        "idempotency marker to avoid recovery duplication"
    )


def test_verdict_bubble_persisted_before_resolved_transition(monkeypatch):
    """The verdict bubble (AGENT_MSG) must be persisted BEFORE the phase→RESOLVED
    transition.

    The UI polls status and stops the instant it sees phase=resolved, then fetches
    the transcript once. compose_agent_message is a slow LLM call; if the bubble
    were written AFTER the resolved transition, that fetch would race ahead of the
    bubble and the chat would never show the verdict (observed in claim 24df2b13:
    bubble landed ~6s after resolved). Writing the bubble before the resolved
    signal guarantees it is present when the UI fetches.
    """
    _patch_run_claim(monkeypatch, _canned_decision(DecisionVerdict.APPROVED))
    _open_claim_with_identity("c-order2", order_id="ORD-1001")

    worker.process_claim("c-order2")

    import json
    import os

    from app.config import get_settings
    from app.schemas.dialogue import Event

    path = os.path.join(get_settings().claims_event_root, "c-order2.jsonl")
    events = []
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if raw:
                events.append(Event.model_validate(json.loads(raw)))

    bubble_idx = next(
        i for i, e in enumerate(events)
        if e.type == EventType.AGENT_MSG
        and e.payload.get("content", "").startswith("APPROVED")
    )
    resolved_idx = next(
        i for i, e in enumerate(events)
        if e.type == EventType.PHASE_TRANSITION
        and e.payload.get("to") == DialoguePhase.RESOLVED.value
    )
    assert bubble_idx < resolved_idx, (
        "verdict bubble must be persisted BEFORE the phase→resolved transition so "
        "the UI (which stops polling at resolved) sees it"
    )


# ---------------------------------------------------------------------------
# Worker fail-closed verdicts carry the PINNED as-of date (uniform stamp)
# ---------------------------------------------------------------------------

_PINNED_AS_OF = "2025-07-01"


def _open_claim_with_pinned_as_of(claim_id: str, **identity) -> None:
    """Seed a collected-but-unadjudicated claim whose CLAIM_OPENED pins an as-of date."""
    slot_record = SlotRecord(
        component=ComponentEnum.BATTERY, symptom="battery swollen", **identity
    )
    append_event(claim_id, EventType.CLAIM_OPENED, {"as_of": _PINNED_AS_OF})
    append_event(
        claim_id,
        EventType.SLOTS_EXTRACTED,
        {
            "slot_record": slot_record.model_dump(),
            "current_slot": None,
            "nonprogress_count": 0,
        },
    )


def test_worker_entitlement_lookup_failure_stamps_pinned_as_of(monkeypatch):
    """The fail-closed ESCALATED from an entitlement-lookup failure carries the
    PINNED as_of_date (folded from CLAIM_OPENED), not None."""
    def _boom(identity):
        raise RuntimeError("registry down")

    monkeypatch.setattr(worker, "entitlement_lookup", _boom)
    _open_claim_with_pinned_as_of("c-entfail", order_id="ORD-1001")

    worker.process_claim("c-entfail")

    state = load_state("c-entfail")
    assert state["decision"].decision == DecisionVerdict.ESCALATED
    assert state["decision"].as_of_date == _PINNED_AS_OF, (
        "worker entitlement-lookup fail-closed verdict must carry the pinned as_of"
    )


def test_worker_retry_exhaustion_stamps_pinned_as_of(monkeypatch):
    """The fail-closed ESCALATED from exhausted adjudication retries carries the
    PINNED as_of_date."""
    def _always_raises(state, *, pending_images=None):
        raise RuntimeError("transient adjudication failure")

    monkeypatch.setattr(worker, "run_claim", _always_raises)
    # Speed up the retry backoff so the test is fast.
    monkeypatch.setattr(worker, "_BACKOFF_BASE_SECONDS", 0.0)

    _open_claim_with_pinned_as_of("c-retryfail", order_id="ORD-1001")
    # Preset a snapshot so process_claim skips the registry step and goes straight
    # to _adjudicate_with_retry (isolating the retry-exhaustion fail-closed path).
    preset = EntitlementSnapshot(
        entitlement_id="ENT-PRESET", serial="SN-9", source_status="ok"
    )
    append_event(
        "c-retryfail",
        EventType.ENTITLEMENT_RESOLVED,
        {"snapshot": preset.model_dump(), "source_status": "ok"},
    )

    worker.process_claim("c-retryfail")

    state = load_state("c-retryfail")
    assert state["decision"].decision == DecisionVerdict.ESCALATED
    assert "processing_failed" in (state["decision"].escalation_reason or "")
    assert state["decision"].as_of_date == _PINNED_AS_OF, (
        "worker retry-exhaustion fail-closed verdict must carry the pinned as_of"
    )


# ---------------------------------------------------------------------------
# recover_pending: POST-DECISION interrupt is repaired, not wedged (#5 / Codex #2)
# ---------------------------------------------------------------------------
#
# The finalize is 3 separate appends: DECISION_RENDERED -> AGENT_MSG (bubble) ->
# PHASE_TRANSITION->RESOLVED. A crash AFTER DECISION_RENDERED but BEFORE the
# RESOLVED transition leaves phase==PROCESSING WITH a decision present. The old
# recover_pending only re-drove decision-LESS PROCESSING claims, so this post-
# decision state was never repaired — wedged forever (the UI polls processing
# indefinitely though a real verdict exists). recover_pending now COMPLETES THE
# TAIL: it appends only the missing events to reach a clean RESOLVED with exactly
# one bubble (re-enqueue would be a no-op — the DECISION_RENDERED idempotency
# marker is already present).


def _seed_post_decision_interrupt(claim_id: str, verdict: DecisionVerdict) -> None:
    """Seed a claim crashed mid-finalize: PROCESSING + a decision, NO RESOLVED."""
    _open_claim_with_identity(claim_id, order_id="ORD-1001")
    append_event(claim_id, EventType.PROCESSING_ENQUEUED, {})
    append_event(
        claim_id,
        EventType.PHASE_TRANSITION,
        {"from": DialoguePhase.READY.value, "to": DialoguePhase.PROCESSING.value, "reason": None},
    )
    append_event(
        claim_id,
        EventType.DECISION_RENDERED,
        {"decision": _canned_decision(verdict).model_dump()},
    )


def _resolved_transitions(claim_id: str) -> list:
    return [
        e for e in _events_of(claim_id, EventType.PHASE_TRANSITION)
        if e.payload["to"] == DialoguePhase.RESOLVED.value
    ]


def test_recover_pending_finalizes_post_decision_interrupt():
    """A PROCESSING claim WITH a decision but no RESOLVED is repaired to RESOLVED
    with exactly one bubble — not wedged forever."""
    _seed_post_decision_interrupt("c-postdec", DecisionVerdict.APPROVED)

    # Sanity: the interrupted state is PROCESSING + decision, no bubble, no RESOLVED.
    pre = load_state("c-postdec")
    assert pre["phase"] == DialoguePhase.PROCESSING
    assert pre["decision"] is not None
    assert _events_of("c-postdec", EventType.AGENT_MSG) == []

    recovered = worker.recover_pending()

    assert "c-postdec" in recovered
    state = load_state("c-postdec")
    assert state["phase"] == DialoguePhase.RESOLVED
    assert state["decision"].decision == DecisionVerdict.APPROVED
    # Exactly one customer-facing bubble was composed by the tail completion.
    bubbles = _events_of("c-postdec", EventType.AGENT_MSG)
    assert len(bubbles) == 1
    assert bubbles[0].payload["content"] == "APPROVED — your claim outcome."
    # Finalized synchronously — NOT re-enqueued, so it must not leak into _in_flight.
    assert "c-postdec" not in worker._in_flight


def test_recover_pending_finalize_is_idempotent():
    """Running recovery twice writes no duplicate bubble or RESOLVED transition."""
    _seed_post_decision_interrupt("c-postdec2", DecisionVerdict.DENIED)

    first = worker.recover_pending()
    assert "c-postdec2" in first
    assert len(_events_of("c-postdec2", EventType.AGENT_MSG)) == 1
    assert len(_resolved_transitions("c-postdec2")) == 1

    # Second pass: the claim is RESOLVED now, so it must not be touched again.
    second = worker.recover_pending()
    assert "c-postdec2" not in second
    assert len(_events_of("c-postdec2", EventType.AGENT_MSG)) == 1  # no duplicate bubble
    assert len(_resolved_transitions("c-postdec2")) == 1  # no duplicate RESOLVED


def test_recover_pending_finalize_does_not_duplicate_existing_bubble():
    """Crash AFTER the bubble but BEFORE RESOLVED: the bubble already exists, so the
    tail completion appends ONLY the RESOLVED transition — never a second bubble."""
    _seed_post_decision_interrupt("c-postbub", DecisionVerdict.APPROVED)
    append_event(
        "c-postbub",
        EventType.AGENT_MSG,
        {"role": "assistant", "content": "APPROVED — your claim outcome.", "verdict_bubble": True},
    )

    recovered = worker.recover_pending()

    assert "c-postbub" in recovered
    state = load_state("c-postbub")
    assert state["phase"] == DialoguePhase.RESOLVED
    # Still exactly one bubble (the pre-existing one) — no duplicate composed.
    assert len(_events_of("c-postbub", EventType.AGENT_MSG)) == 1
    assert len(_resolved_transitions("c-postbub")) == 1


def test_recover_pending_finalize_ignores_non_verdict_assistant_message():
    """A COSMETIC assistant message after the decision (e.g. a processing-hold) is NOT
    the verdict bubble (Codex MINOR): recovery must still compose the REAL verdict
    bubble rather than mistake the cosmetic message for it and resolve without one."""
    _seed_post_decision_interrupt("c-cosmetic", DecisionVerdict.APPROVED)
    # A cosmetic, NON-verdict assistant message lands post-decision/pre-resolved.
    append_event(
        "c-cosmetic",
        EventType.AGENT_MSG,
        {"role": "assistant", "content": "Thanks — your claim is being processed."},
    )

    recovered = worker.recover_pending()

    assert "c-cosmetic" in recovered
    state = load_state("c-cosmetic")
    assert state["phase"] == DialoguePhase.RESOLVED
    # The real verdict bubble WAS composed and is marked verdict_bubble=True, despite
    # the cosmetic message preceding it.
    bubbles = _events_of("c-cosmetic", EventType.AGENT_MSG)
    verdict_bubbles = [b for b in bubbles if b.payload.get("verdict_bubble") is True]
    assert len(verdict_bubbles) == 1, (
        f"recovery must compose the real verdict bubble; got bubbles={[b.payload for b in bubbles]}"
    )
