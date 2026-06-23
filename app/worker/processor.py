"""Durable async worker + the single adjudication entrypoint (Stage 5).

WHY THIS LAYER EXISTS
---------------------
Adjudication (the deterministic :func:`app.agent.orchestrator.run_claim` core) is
synchronous and may do network I/O (RAG + LLM). Running it inline on the request
path would block the FastAPI event loop and couple the HTTP response to a slow
backend. This module decouples the two:

  * :func:`process_claim` is the SINGLE synchronous adjudication entrypoint. It
    rehydrates a claim from the event store, resolves entitlement if needed,
    runs the unchanged core, and persists the verdict — fail-closed everywhere.
  * An in-process ``asyncio.Queue`` + a background worker task (:func:`worker_loop`)
    feed claim ids to :func:`process_claim` inside a thread executor so the sync
    core never blocks the loop.

PRODUCTION SWAP
---------------
The module-level queue / in-flight set / task handle implement an IN-PROCESS,
single-node durable-enough worker: durability comes from the append-only event
store (an enqueue is a persisted ``PROCESSING_ENQUEUED`` event, and
:func:`recover_pending` re-enqueues claims interrupted mid-processing on
restart). For multi-node production this whole transport swaps for a real broker
(e.g. SQS / Redis / a DB-backed outbox) consumed by separate worker processes;
:func:`process_claim`, :func:`enqueue`, and :func:`recover_pending` keep their
signatures — only the queue/loop internals change.

EVENT PAYLOAD CONTRACT: this module obeys the contract in
``app.schemas.dialogue``'s module docstring exactly.
"""

import asyncio
import logging
import threading
import time
from datetime import date
from typing import Optional

from app.agent.converse import compose_agent_message
from app.agent.orchestrator import _short_circuit, run_claim
from app.persistence.event_store import (
    ClaimNotFound,
    append_event,
    list_claim_ids,
    load_state,
    read_events,
)
from app.registry.lookup import entitlement_lookup
from app.schemas.adjudication import DecisionOutput
from app.schemas.dialogue import DialoguePhase, EventType
from app.schemas.enums import ComponentEnum, DecisionVerdict
from app.schemas.state import ClaimState

logger = logging.getLogger(__name__)

# Number of additional attempts at the adjudication core on transient failure
# (so total attempts = _MAX_RETRIES + 1) before we fail closed to ESCALATED.
_MAX_RETRIES = 2
# Base backoff in seconds; multiplied by the (1-based) attempt number.
_BACKOFF_BASE_SECONDS = 0.05

# ---------------------------------------------------------------------------
# Module-level async transport state (in-process; see module docstring).
# ---------------------------------------------------------------------------
_queue: Optional["asyncio.Queue[str]"] = None
_worker_task: Optional["asyncio.Task[None]"] = None
# Claim ids currently queued or being processed — dup-protection without a DB read.
_in_flight: set[str] = set()
# Guards the enqueue() check-and-set so two threadpool requests (FastAPI runs sync
# endpoints in a threadpool) cannot both load a READY claim and both enqueue it.
_enqueue_lock = threading.Lock()


# ---------------------------------------------------------------------------
# The single adjudication entrypoint
# ---------------------------------------------------------------------------

def process_claim(claim_id: str) -> None:
    """Adjudicate one claim end-to-end and persist the verdict (SYNCHRONOUS).

    The single adjudication entrypoint. Idempotent / terminal-safe: a claim that
    already has a rendered decision returns immediately (no double-render). Never
    raises on an adjudication failure — it fails closed to an ESCALATED decision.

    Sequence:
      1. Rehydrate state from the event store.
      2. If a decision already exists -> return (idempotent / terminal).
      3. Resolve entitlement via the registry IF absent AND identity is present;
         trust an already-present snapshot (structured-input path) — never re-look-up.
      4. Run the unchanged deterministic core with a small retry+backoff; on final
         failure synthesize a fail-closed ESCALATED decision.
      5. Persist DECISION_RENDERED + a PHASE_TRANSITION -> RESOLVED.
    """
    state: ClaimState = load_state(claim_id)

    # 2. IDEMPOTENT / TERMINAL — a DECISION_RENDERED already folded in.
    if state.get("decision") is not None:
        logger.info("process_claim(%s): decision already rendered; no-op", claim_id)
        return

    # 3. ENTITLEMENT — registry-first, but trust an already-present snapshot.
    #    The lookup may do I/O; an exception here must NOT leave the claim stuck in
    #    phase=processing (recover_pending would only re-stick it). Catch ANY error
    #    and fail closed to an ESCALATED decision + RESOLVED, mirroring the
    #    adjudication-step boundary below (§0.7 fail-closed resilience).
    if state.get("entitlement_snapshot") is None and _has_identity(state):
        try:
            snapshot = entitlement_lookup(state["slot_record"])
        except Exception as exc:  # noqa: BLE001 — fail-closed boundary, never propagate
            logger.error(
                "process_claim(%s): entitlement_lookup failed; failing closed (ESCALATED)",
                claim_id,
                exc_info=exc,
            )
            state["decision"] = _short_circuit(
                DecisionVerdict.ESCALATED,
                _component_hint(state),
                "entitlement lookup failed; fail-closed to human review",
                escalation_reason="entitlement_lookup_failed",
                as_of_date=_pinned_as_of_iso(state),
            )
            _persist_decision_and_resolve(claim_id, state)
            return
        logger.info(
            "claim %s entitlement resolved: source_status=%s",
            claim_id,
            snapshot.source_status,
        )
        append_event(
            claim_id,
            EventType.ENTITLEMENT_RESOLVED,
            {
                "snapshot": snapshot.model_dump(),
                "source_status": snapshot.source_status,
            },
        )
        state["entitlement_snapshot"] = snapshot

    # 4. ADJUDICATE — unchanged core, retry transient failures, fail closed.
    state = _adjudicate_with_retry(claim_id, state)

    # 5. PERSIST verdict + dialogue phase transition to RESOLVED.
    _persist_decision_and_resolve(claim_id, state)


def _persist_decision_and_resolve(claim_id: str, state: ClaimState) -> None:
    """Persist DECISION_RENDERED + a PHASE_TRANSITION -> RESOLVED for a claim.

    The single place that writes a verdict to the log on the worker path, so the
    fail-closed branches (entitlement-lookup failure, exhausted adjudication
    retries) and the happy path all leave the claim RESOLVED with a decision —
    never stuck in phase=processing.

    It is also the single place the async chat path renders a CUSTOMER-FACING
    bubble. The inline/structured path phrases the verdict via append_agent_turn;
    the async worker had no equivalent, so a chat-path verdict showed only in the
    decision side-panel — after "let me process your claim now" the customer saw
    no chat message. We compose the same advisory summary here and persist it as
    an AGENT_MSG so it becomes the latest assistant turn. Because every fail-closed
    branch funnels through here, even an ESCALATED fail-closed outcome gets a bubble.

    ORDERING is load-bearing. We COMPOSE the bubble first (a slow LLM call) but
    persist NOTHING during it, then write the events in this exact order:
        DECISION_RENDERED  →  AGENT_MSG (bubble)  →  PHASE_TRANSITION → RESOLVED
      * Compose-before-any-write: a crash during the slow compose leaves a
        decision-less PROCESSING claim that recover_pending re-drives cleanly — no
        dangling/partial bubble, so no duplicate on recovery. The composer is also
        guarded (fail-closed) so a regressed composer can never break adjudication
        or lose the verdict; the decision object is already rendered, so the bubble
        can never change a verdict.
      * DECISION_RENDERED before AGENT_MSG: the decision is the idempotency marker
        (process_claim no-ops, and recover_pending re-drives only decision-less
        PROCESSING claims) — once it is written, the bubble can never be duplicated.
      * AGENT_MSG before the RESOLVED transition: the UI polls status and STOPS the
        instant it sees phase=resolved, then fetches the transcript once. Emitting
        RESOLVED last guarantees the bubble is already present at that fetch; writing
        it after RESOLVED races the (slow-composed) bubble past the UI, so the chat
        would never show the verdict.
    """
    decision: DecisionOutput = state["decision"]

    # 1. Compose the customer-facing bubble FIRST (slow LLM call; persists nothing).
    #    Guarded: a composer fault must never break adjudication or lose the verdict.
    try:
        agent_message = compose_agent_message(state)
    except Exception:  # noqa: BLE001 — cosmetic seam must never break adjudication
        logger.warning(
            "process_claim(%s): verdict bubble composition failed; continuing "
            "without a chat bubble",
            claim_id,
            exc_info=True,
        )
        agent_message = ""

    # 2. Persist the verdict (idempotency marker), then the bubble, then RESOLVED.
    append_event(
        claim_id,
        EventType.DECISION_RENDERED,
        {"decision": decision.model_dump()},
    )
    if agent_message:
        append_event(
            claim_id,
            EventType.AGENT_MSG,
            # verdict_bubble tags THIS as the customer-facing verdict bubble so
            # recover_pending's _has_bubble_after_decision can tell it apart from a
            # cosmetic post-decision message and never skip the real one (Codex MINOR).
            {"role": "assistant", "content": agent_message, "verdict_bubble": True},
        )
    current_phase = state.get("phase")
    append_event(
        claim_id,
        EventType.PHASE_TRANSITION,
        {
            "from": current_phase.value if isinstance(current_phase, DialoguePhase) else None,
            "to": DialoguePhase.RESOLVED.value,
            "reason": None,
        },
    )
    logger.info(
        "process_claim(%s): rendered %s", claim_id, decision.decision.value
    )


def _has_identity(state: ClaimState) -> bool:
    """True iff the rehydrated slot_record carries any registry-selecting identity."""
    slot_record = state.get("slot_record")
    if slot_record is None:
        return False
    return bool(
        slot_record.order_id
        or slot_record.serial
        or slot_record.email
    )


def _adjudicate_with_retry(claim_id: str, state: ClaimState) -> ClaimState:
    """Run the core with a small retry+backoff; fail closed to ESCALATED.

    run_claim sets ``state['decision']`` and returns the state. Only an exception
    raised OUT of run_claim is treated as transient/fatal here; a verdict the core
    itself rendered (including its own ESCALATED short-circuits) is respected.
    """
    component = _component_hint(state)
    last_exc: Optional[BaseException] = None

    for attempt in range(_MAX_RETRIES + 1):
        try:
            return run_claim(state)
        except Exception as exc:  # noqa: BLE001 — fail-closed boundary, never propagate
            last_exc = exc
            logger.warning(
                "process_claim(%s): adjudication attempt %d/%d failed: %s",
                claim_id,
                attempt + 1,
                _MAX_RETRIES + 1,
                exc,
            )
            if attempt < _MAX_RETRIES:
                time.sleep(_BACKOFF_BASE_SECONDS * (attempt + 1))

    # Final failure — synthesize a fail-closed ESCALATED decision (never raise).
    logger.error(
        "process_claim(%s): adjudication exhausted retries; failing closed (ESCALATED)",
        claim_id,
        exc_info=last_exc,
    )
    state["decision"] = _short_circuit(
        DecisionVerdict.ESCALATED,
        component,
        "adjudication failed after retries; fail-closed to human review",
        escalation_reason="processing_failed",
        as_of_date=_pinned_as_of_iso(state),
    )
    return state


def _component_hint(state: ClaimState) -> ComponentEnum:
    """Best-effort component for a fail-closed decision; defaults to UNKNOWN."""
    classified_issue = state.get("classified_issue") or {}
    return classified_issue.get("component", ComponentEnum.UNKNOWN)


def _pinned_as_of_iso(state: ClaimState) -> str:
    """Resolve the PINNED as-of ISO date for a worker-synthesized fail-closed verdict.

    The worker's fail-closed ESCALATED decisions (entitlement-lookup failure,
    exhausted-retries) are built directly via _short_circuit and bypass run_claim,
    so they must stamp the pinned date themselves to keep the guarantee UNIFORM. The
    date was folded from CLAIM_OPENED into state['as_of_date']; fall back to today()
    only for legacy claims with no pinned date (mirrors run_claim/decide()).
    """
    return state.get("as_of_date") or date.today().isoformat()


# ---------------------------------------------------------------------------
# In-process async queue + lifecycle (production swap: see module docstring)
# ---------------------------------------------------------------------------

async def start_worker() -> None:
    """Create the queue and launch :func:`worker_loop` as a task. Idempotent.

    Called from the FastAPI lifespan (Stage 6). Safe to call more than once: a
    second call is a no-op while the worker task is already running.
    """
    global _queue, _worker_task
    if _worker_task is not None and not _worker_task.done():
        return
    if _queue is None:
        _queue = asyncio.Queue()
    _worker_task = asyncio.create_task(worker_loop())
    logger.info("worker started")


async def stop_worker() -> None:
    """Cancel and await the worker task cleanly. Idempotent."""
    global _worker_task
    task = _worker_task
    _worker_task = None
    if task is None:
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    logger.info("worker stopped")


async def worker_loop() -> None:
    """Consume claim ids forever, running the sync core in a thread executor.

    The sync :func:`process_claim` is offloaded via ``run_in_executor`` so it
    never blocks the event loop. ``task_done`` and the in-flight discard always
    run in a finally so a failed claim cannot wedge the queue or leak its slot.
    """
    assert _queue is not None, "worker_loop requires start_worker() to have run"
    loop = asyncio.get_running_loop()
    while True:
        claim_id = await _queue.get()
        try:
            await loop.run_in_executor(None, process_claim, claim_id)
        except Exception:  # noqa: BLE001 — process_claim fails closed; log defensively
            logger.exception("worker_loop: process_claim(%s) raised", claim_id)
        finally:
            _in_flight.discard(claim_id)
            _queue.task_done()


def enqueue(claim_id: str) -> bool:
    """Enqueue a claim for async adjudication. IDEMPOTENT (dup-protected).

    Returns False (no-op) when the claim is already in flight or past intake:
      * dialogue phase is already PROCESSING or RESOLVED, OR
      * the claim id is in the in-flight set, OR
      * job_status is one of {"queued", "processing", "done"}.
    Otherwise persists the enqueue events (so the intent survives a restart),
    marks the claim in-flight, pushes it onto the queue if the loop is running,
    and returns True.

    Safe to call from an async endpoint: persistence + ``put_nowait`` are sync.
    If the queue/loop isn't running (inline / tests) the enqueue events are still
    persisted and True is returned, so the caller may run :func:`process_claim`
    inline.
    """
    # The check-and-set is ATOMIC across request threads: FastAPI runs sync
    # endpoints in a threadpool, so two concurrent /messages can both load a READY
    # claim. Holding _enqueue_lock for the whole dedupe decision (load → check →
    # persist enqueue events → mark in-flight) guarantees only the FIRST caller
    # enqueues; the second observes the now-PROCESSING phase / in-flight set and
    # returns False. (load_state + append_event are sync, so the lock never awaits.)
    with _enqueue_lock:
        state: ClaimState = load_state(claim_id)

        phase = state.get("phase")
        job_status = state.get("job_status", "")
        if (
            phase in (DialoguePhase.PROCESSING, DialoguePhase.RESOLVED)
            or claim_id in _in_flight
            or job_status in {"queued", "processing", "done"}
        ):
            return False

        # Persist the enqueue intent: PROCESSING_ENQUEUED folds to job_status="queued";
        # the phase transition moves the dialogue into PROCESSING.
        append_event(claim_id, EventType.PROCESSING_ENQUEUED, {})
        append_event(
            claim_id,
            EventType.PHASE_TRANSITION,
            {
                "from": phase.value if isinstance(phase, DialoguePhase) else None,
                "to": DialoguePhase.PROCESSING.value,
                "reason": None,
            },
        )

        _in_flight.add(claim_id)
        if _queue is not None:
            # put_nowait is sync and the queue is unbounded, so this never blocks.
            _queue.put_nowait(claim_id)
        return True


def _has_bubble_after_decision(claim_id: str) -> bool:
    """True iff the VERDICT bubble was written AFTER the last DECISION_RENDERED.

    Used by :func:`_finalize_tail` to decide whether the verdict bubble still needs
    composing: a claim that crashed AFTER the bubble (but before the RESOLVED
    transition) already has it, so re-composing would duplicate it.

    Matches ONLY an assistant AGENT_MSG explicitly tagged ``verdict_bubble=True``. A
    cosmetic post-decision message (e.g. a "still processing" hold appended by a
    racing follow-up before the RESOLVED transition) is NOT the verdict bubble and
    must not suppress composing the real one (Codex MINOR).
    """
    events = read_events(claim_id)
    last_decision_idx = -1
    for i, ev in enumerate(events):
        if ev.get("type") == EventType.DECISION_RENDERED.value:
            last_decision_idx = i
    if last_decision_idx < 0:
        return False
    for ev in events[last_decision_idx + 1:]:
        payload = ev.get("payload") or {}
        if (
            ev.get("type") == EventType.AGENT_MSG.value
            and payload.get("role") == "assistant"
            and payload.get("verdict_bubble") is True
        ):
            return True
    return False


def _finalize_tail(claim_id: str, state: ClaimState) -> None:
    """Complete an interrupted finalize: a PROCESSING claim that already has a
    rendered decision but never reached the RESOLVED transition (crash between
    DECISION_RENDERED and PHASE_TRANSITION->RESOLVED).

    Re-enqueuing is a no-op here — the DECISION_RENDERED idempotency marker is
    already present, so :func:`process_claim` would immediately return. Instead we
    append ONLY the MISSING tail events to reach the same clean RESOLVED state
    :func:`_persist_decision_and_resolve` would have produced:
      * the customer-facing AGENT_MSG bubble, IF none was written after the decision
        (guarded/fail-closed — an empty or raising composer appends nothing, exactly
        like the normal finalize), and
      * the PHASE_TRANSITION -> RESOLVED.

    Idempotent: the bubble is added only when absent, and the only caller
    (:func:`recover_pending`) gates on phase==PROCESSING — once this writes the
    RESOLVED transition the claim no longer matches, so a later pass is a no-op.
    """
    # Crash AFTER the bubble but before RESOLVED must NOT duplicate it.
    if not _has_bubble_after_decision(claim_id):
        try:
            agent_message = compose_agent_message(state)
        except Exception:  # noqa: BLE001 — cosmetic seam must never break recovery
            logger.warning(
                "recover_pending(%s): verdict bubble composition failed; finalizing "
                "without a chat bubble",
                claim_id,
                exc_info=True,
            )
            agent_message = ""
        if agent_message:
            append_event(
                claim_id,
                EventType.AGENT_MSG,
                {"role": "assistant", "content": agent_message, "verdict_bubble": True},
            )

    current_phase = state.get("phase")
    append_event(
        claim_id,
        EventType.PHASE_TRANSITION,
        {
            "from": current_phase.value if isinstance(current_phase, DialoguePhase) else None,
            "to": DialoguePhase.RESOLVED.value,
            "reason": None,
        },
    )
    logger.info(
        "recover_pending: finalized interrupted post-decision claim %s", claim_id
    )


def recover_pending() -> list[str]:
    """Repair claims interrupted mid-processing at startup; return the repaired ids.

    Called at startup (Stage 6 lifespan). A claim whose dialogue phase is PROCESSING
    was interrupted; how we repair it depends on whether a verdict was already
    rendered before the crash:

      * NO decision yet — the "persisted enqueue + restart = stuck forever" failure:
        re-drive it by pushing it back onto the live queue / in-flight set (the
        PROCESSING_ENQUEUED + PHASE_TRANSITION events are already persisted, so we
        do NOT re-append them — :func:`enqueue` would no-op on the PROCESSING phase).
      * A decision IS present — a crash between DECISION_RENDERED and the RESOLVED
        transition (the finalize is three separate appends). Re-enqueue is a no-op
        (the idempotency marker exists), so we COMPLETE THE TAIL via
        :func:`_finalize_tail` instead of leaving the claim wedged in PROCESSING.
    """
    recovered: list[str] = []
    for claim_id in list_claim_ids():
        try:
            state = load_state(claim_id)
        except ClaimNotFound:
            continue
        phase = state.get("phase")
        if phase != DialoguePhase.PROCESSING:
            continue
        if state.get("decision") is None:
            # Decision-less interrupt — re-drive adjudication from scratch.
            _in_flight.add(claim_id)
            if _queue is not None:
                _queue.put_nowait(claim_id)
            recovered.append(claim_id)
            logger.info("recover_pending: re-enqueued interrupted claim %s", claim_id)
        else:
            # Post-decision interrupt — finish the finalize tail (do NOT re-enqueue;
            # do NOT mark in-flight — this is completed synchronously here).
            _finalize_tail(claim_id, state)
            recovered.append(claim_id)
    return recovered
