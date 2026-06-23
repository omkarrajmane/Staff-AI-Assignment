"""FastAPI entrypoint for the VoltEdge Warranty & Claims Agent (v2 re-engineering).

Endpoints:
  GET  /healthz                  — liveness probe
  POST /claims                   — create a claim; route to the structured/legacy
                                   synchronous path OR the pure-chat dialogue path
  POST /claims/{id}/messages     — append user message, advance, return view
  POST /claims/{id}/images       — multipart image upload + validator, advance, return view
  GET  /claims/{id}              — current claim view (rehydrated from the event store)
  GET  /claims/{id}/status       — lightweight phase / job_status / decision poll

DUAL-PATH ROUTING (Stage 6)
---------------------------
The event store is now the single source of truth — every claim persists an
append-only log and GET / status rehydrate from it. Each write endpoint routes by
claim KIND:

  A. STRUCTURED / LEGACY (entitlement supplied OR a decision already exists)
     → SYNCHRONOUS INLINE adjudication via ``advance_claim`` so the HTTP response
       carries the rich in-memory state (stage=DECISION, decision, clauses). We
       ALSO persist the events (USER_MSG/IMAGE_VALIDATED + DECISION_RENDERED +
       PHASE_TRANSITION→RESOLVED) so a later GET rehydrates the same verdict.

  B. PURE-CHAT (no entitlement supplied AND no decision yet)
     → the deterministic dialogue agent (``run_dialogue_turn``) drives slot
       collection; when it reaches READY the claim is ``enqueue``-d for the async
       worker (phase→PROCESSING, decision still null until the worker renders it).

The deterministic ``decide()`` engine stays the SOLE verdict authority on both
paths; no LLM/dialogue output can set a verdict.
"""

import logging
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, model_validator

from app.agent.dialogue import run_dialogue_turn
from app.agent.orchestrator import _short_circuit, advance_claim
from app.config import get_settings
from app.persistence.event_store import (
    ClaimNotFound,
    append_event,
    load_state,
    read_events,
)
from app.schemas.adjudication import DecisionOutput
from app.schemas.dialogue import DialoguePhase, EventType, SlotRecord
from app.schemas.entitlement import EntitlementSnapshot, SurgeProtectorProof
from app.schemas.enums import CanonicalStage, ComponentEnum, DecisionVerdict
from app.schemas.state import ClaimState, Issue
from app.vision.validator import validate_damage_image
from app.worker.processor import enqueue, recover_pending, start_worker, stop_worker
import app.llm.openrouter_client as llm

# ---------------------------------------------------------------------------
# Module-level logging setup for the "app" package.
#
# uvicorn does NOT attach a handler to the root logger (it uses its own named
# loggers: "uvicorn", "uvicorn.access", "uvicorn.error"), so app.* records
# that merely propagate to root are silently dropped inside the container.
# We attach an explicit stdout StreamHandler directly to the "app" logger so
# all submodule loggers (app.main, app.agent.*, app.worker.*, …) emit
# immediately — independent of uvicorn's handler topology.
#
# Idempotent (guards on existing handlers) so re-imports and test runs do not
# stack duplicate handlers.  propagate=False prevents double-emit when a
# parent/root handler is configured later.
# ---------------------------------------------------------------------------
_app_log = logging.getLogger("app")
if not _app_log.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    _app_log.addHandler(_h)
_app_log.setLevel(logging.INFO)
_app_log.propagate = False

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# source_status normalization (R4-M4)
#
# EntitlementSnapshot.source_status is Literal["ok","degraded","unavailable"].
# The API layer accepts a raw str so callers can send aliases or typos.
# Unknown values MUST NOT crash the handler — they normalize to "degraded"
# so the orchestrator treats registry state as uncertain and fails closed
# (ESCALATED), consistent with §3.8 resilience rules.
# ---------------------------------------------------------------------------

_SourceStatusLiteral = Literal["ok", "degraded", "unavailable"]

_SOURCE_STATUS_ALIASES: dict[str, _SourceStatusLiteral] = {
    # canonical values pass through
    "ok": "ok",
    "degraded": "degraded",
    "unavailable": "unavailable",
    # recognized aliases
    "partial": "degraded",
    "down": "unavailable",
}
_SOURCE_STATUS_FALLBACK: _SourceStatusLiteral = "degraded"


def _normalize_source_status(raw: str) -> _SourceStatusLiteral:
    """Map a raw API string to a valid EntitlementSnapshot source_status literal.

    Canonical values pass through unchanged. Recognized aliases are mapped to
    their canonical equivalent. Any other value (typo, future variant) falls
    back to "degraded" — this ensures an unknown registry state routes to
    ESCALATED rather than crashing with a Pydantic ValidationError.
    """
    normalized = _SOURCE_STATUS_ALIASES.get(raw.lower().strip())
    if normalized is None:
        logger.warning(
            "Unknown source_status %r received; normalizing to %r (fail-closed).",
            raw,
            _SOURCE_STATUS_FALLBACK,
        )
        return _SOURCE_STATUS_FALLBACK
    return normalized


# ---------------------------------------------------------------------------
# Lifespan: best-effort index build + async worker lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(application: FastAPI):
    try:
        from app.rag.indexer import build_index
        build_index()
        logger.info("Policy index ready.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Index build failed at startup (continuing): %s", exc)

    # Start the async adjudication worker and re-drive any claim left mid-flight
    # by a previous process (durable enqueue + restart recovery, Stage 5/6).
    await start_worker()

    # LLM connection warm-up: fire one cheap throwaway call so the connection
    # pool + OpenRouter cold-routing are warm before any user request arrives.
    # Non-fatal — a warm-up failure must never block startup.
    try:
        llm.chat([{"role": "user", "content": "ping"}], smart=False, max_tokens=1)
        logger.info("LLM connection warmed up.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM warm-up failed (continuing): %s", exc)

    try:
        recovered = recover_pending()
        if recovered:
            logger.info("recover_pending re-enqueued %d claim(s).", len(recovered))
    except Exception as exc:  # noqa: BLE001 — startup recovery is best-effort
        logger.warning("recover_pending failed at startup (continuing): %s", exc)

    try:
        yield
    finally:
        await stop_worker()


app = FastAPI(
    title="VoltEdge Warranty & Claims Agent",
    description="v2 — dialogue agent + RAG + visual validator + deterministic decision engine.",
    version="0.2.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request-size guard (#4, BLOCKER 2) — reject oversized bodies BEFORE multipart
# materialization.
#
# A route-handler-level cap runs only AFTER Starlette has already parsed/spooled
# the ENTIRE multipart body (UploadFile = File(...)), so it cannot stop the
# framework from accepting an oversized upload — the OOM/DoS window is already
# open by then. This pure-ASGI middleware inspects the Content-Length header on
# the raw scope and short-circuits with a 413 BEFORE the body is consumed, so an
# over-limit upload is rejected at ingress. The handler keeps its bounded read as
# defense against a LYING or ABSENT Content-Length (this guard can't trust a
# header that may be wrong/missing — it only catches the honest oversized case
# cheaply; the bounded read backstops the rest).
#
# The cap is read from settings at request time so tests can override it.
# ---------------------------------------------------------------------------

class _MaxBodySizeMiddleware:
    """ASGI middleware: 413 when Content-Length exceeds settings.max_upload_bytes."""

    def __init__(self, application) -> None:
        self.app = application

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") == "http":
            cap = get_settings().max_upload_bytes
            content_length = self._content_length(scope)
            if content_length is not None and content_length > cap:
                logger.warning(
                    "rejecting request: Content-Length %d exceeds cap %d",
                    content_length,
                    cap,
                )
                await self._reject_413(send, cap)
                return
        await self.app(scope, receive, send)

    @staticmethod
    def _content_length(scope) -> Optional[int]:
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    return int(value)
                except (ValueError, TypeError):
                    return None
        return None

    @staticmethod
    async def _reject_413(send, cap: int) -> None:
        import json as _json

        body = _json.dumps(
            {"detail": f"Request body exceeds the maximum allowed size of {cap} bytes."}
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


app.add_middleware(_MaxBodySizeMiddleware)


# ---------------------------------------------------------------------------
# GET / — single-file chat window
# ---------------------------------------------------------------------------

@app.get("/")
def index() -> FileResponse:
    """Serve the single-file HTTP chat window."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


# ---------------------------------------------------------------------------
# Healthz
# ---------------------------------------------------------------------------

@app.get("/healthz")
def healthz() -> dict:
    """Liveness probe. Confirms the app boots and settings load."""
    s = get_settings()
    return {
        "status": "ok",
        "models": {
            "smart": s.model_smart,
            "cheap": s.model_cheap,
            "vision": s.model_vision,
            "embedding": s.embedding_model,
        },
    }


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class SurgeProtectorProofIn(BaseModel):
    """API mirror of SurgeProtectorProof (ARCHITECTURE.md §5.5).

    present=True  — registry-proven registered.
    present=False — registry-proven absent.
    present=None  — not establishable from registry.
    """

    present: Optional[bool] = None
    serial: Optional[str] = None


class EntitlementIn(BaseModel):
    entitlement_id: str
    serial: str
    source_status: str = "ok"
    activation_date: Optional[str] = None
    manufacture_date: Optional[str] = None
    warranty_end: Optional[str] = None
    components_present: list[str] = []
    snapshot_version: Optional[str] = None
    void: bool = False
    counterfeit: bool = False
    recall_batch: bool = False
    # §5.5 surge-protector proof — registry-sourced, never self-attested.
    approved_surge_protector: Optional[SurgeProtectorProofIn] = None


class ClaimCreateRequest(BaseModel):
    component: Optional[ComponentEnum] = None
    symptom: Optional[str] = None
    claimed_cause: Optional[str] = None
    message: Optional[str] = None
    entitlement: Optional[EntitlementIn] = None


class MessageRequest(BaseModel):
    # §field-alias — accept both `content` (canonical) and `message` (alias)
    # so callers familiar with POST /claims do not get a 422 on the follow-up.
    content: Optional[str] = None
    message: Optional[str] = None

    @model_validator(mode="after")
    def _coalesce_content(self) -> "MessageRequest":
        """Coalesce `content` / `message` into `content`.

        Precedence: content > message. Both absent → 422.
        """
        if self.content is not None:
            # content already set — message alias is ignored.
            return self
        if self.message is not None:
            self.content = self.message
            return self
        raise ValueError("Either 'content' or 'message' is required.")


# ---------------------------------------------------------------------------
# Helper: build a JSON-serializable claim view from ClaimState
# ---------------------------------------------------------------------------

def _claim_view(state: ClaimState) -> dict:
    """Return a plain dict view of ClaimState — never JSON-dump the TypedDict directly."""
    decision: Optional[DecisionOutput] = state.get("decision")
    retrieved = state.get("retrieved_policy")
    transcript = state.get("transcript") or []
    latest_agent_message = next(
        (turn["content"] for turn in reversed(transcript) if turn.get("role") == "assistant"),
        None,
    )
    phase = state.get("phase")
    stage = state.get("stage", "")
    return {
        "claim_id": state.get("claim_id", ""),
        "stage": stage.value if isinstance(stage, CanonicalStage) else stage,
        "phase": phase.value if isinstance(phase, DialoguePhase) else None,
        "decision": decision.model_dump() if decision is not None else None,
        # retrieved_policy holds the rich in-memory clauses (inline POST path);
        # after a reload that object is gone, so fall back to the clause ids the
        # DECISION_RENDERED payload persisted (folded into state) so GET matches.
        "retrieved_clause_ids": (
            [c.clause_id for c in retrieved.clauses]
            if retrieved is not None
            else state.get("retrieved_clause_ids", [])
        ),
        "validator_report_count": len(state.get("validator_reports") or []),
        "transcript": transcript,
        "latest_agent_message": latest_agent_message,
    }


_ESCALATED_TERMINAL_MESSAGE = (
    "This claim has been escalated to a specialist who will follow up."
)

# A claim whose CURRENT verdict is one of these is FINALIZED — IMMUTABLE to
# customer writes. A finalized claim must NEVER be silently re-adjudicated by a
# follow-up message or a new (possibly contradicting) image: re-opening a finalized
# verdict is allowed ONLY via an explicit, audited admin/appeal event, never on the
# customer write path (ARCHITECTURE.md §2 re-adjudication policy; §5.7).
#
# NEEDS_MORE_INFO is deliberately EXCLUDED: that verdict is BY DESIGN continuable —
# the customer is expected to supply the requested photo/diagnostic to complete the
# claim — so it must stay writable and re-adjudicable.
_FINALIZED_VERDICTS = frozenset(
    {DecisionVerdict.APPROVED, DecisionVerdict.DENIED, DecisionVerdict.ESCALATED}
)

_FINALIZED_TERMINAL_MESSAGE = (
    "This claim has already been finalized; its decision is on record. "
    "If you believe it should be reconsidered, please contact support to open a review."
)


def _finalized_verdict(state: ClaimState) -> Optional[DecisionVerdict]:
    """Return the claim's FINALIZED verdict, or None if it is still continuable.

    Finalized is defined by the DECISION VERDICT, not the dialogue phase: the inline
    structured path sets phase=RESOLVED for EVERY verdict including NEEDS_MORE_INFO,
    which is designed to be continued. So we key off DecisionOutput.decision and
    treat only {APPROVED, DENIED, ESCALATED} as immutable.
    """
    decision: Optional[DecisionOutput] = state.get("decision")
    if decision is not None and decision.decision in _FINALIZED_VERDICTS:
        return decision.decision
    return None


def _terminal_escalated_view(claim_id: str) -> dict:
    """Append a deterministic follow-up turn and return the (still-escalated) view.

    Used when a follow-up message/image lands on a chat claim already in
    ESCALATED_TO_HUMAN. The phase stays terminal — we only add a cosmetic
    assistant turn (no LLM, no verdict, no dialogue turn) so latest_agent_message
    tells the customer a human is handling it.
    """
    append_event(
        claim_id,
        EventType.AGENT_MSG,
        {"role": "assistant", "content": _ESCALATED_TERMINAL_MESSAGE},
    )
    return _claim_view(load_state(claim_id))


_PROCESSING_HOLD_MESSAGE = (
    "Thanks — your claim is being processed right now. Hang tight; I'll have an "
    "update for you shortly."
)


def _processing_hold_view(claim_id: str) -> dict:
    """Append a cosmetic 'still processing' turn and return the (unchanged) view.

    Used when a follow-up message/image lands on a claim that is mid-PROCESSING
    (#6). The async worker owns the verdict; a follow-up here must NOT run a
    dialogue turn, re-adjudicate, or enqueue — any of which would persist a
    PHASE_TRANSITION away from PROCESSING and break the UI poll contract (the
    poller stops the instant phase leaves ``processing``). The raw
    USER_MSG / IMAGE_VALIDATED is still kept in the audit log by the caller; here we
    add ONLY a NON-terminal cosmetic assistant turn so the customer is told to wait.
    The phase stays PROCESSING (no transition is written).
    """
    append_event(
        claim_id,
        EventType.AGENT_MSG,
        {"role": "assistant", "content": _PROCESSING_HOLD_MESSAGE},
    )
    return _claim_view(load_state(claim_id))


def _terminal_finalized_view(claim_id: str) -> dict:
    """Append a deterministic follow-up turn and return the (unchanged) finalized view.

    Used when a follow-up message/image lands on a claim whose verdict is already
    finalized (APPROVED/DENIED/ESCALATED). Mirrors ``_terminal_escalated_view``:
    the raw USER_MSG / IMAGE_VALIDATED is still kept in the audit log by the caller,
    but here we add ONLY a cosmetic assistant turn (no LLM, no dialogue, no
    re-adjudication) so we never append a second DECISION_RENDERED that could
    silently flip the verdict.
    """
    append_event(
        claim_id,
        EventType.AGENT_MSG,
        {"role": "assistant", "content": _FINALIZED_TERMINAL_MESSAGE},
    )
    return _claim_view(load_state(claim_id))


# ---------------------------------------------------------------------------
# NEEDS_MORE_INFO loop bound (FIX #2 — "it never gives up")
#
# NEEDS_MORE_INFO is intentionally NOT a FINALIZED verdict — it is BY DESIGN
# continuable (the customer is expected to supply the requested photo/diagnostic).
# But that opens a degenerate loop: every follow-up TEXT message re-runs the same
# deterministic adjudication, which re-renders the SAME NEEDS_MORE_INFO forever. A
# text reply can NEVER satisfy a visual/diagnostic ask, so the claim re-asks without
# end. We bound it: after _NMI_REPROMPT_LIMIT consecutive non-progress re-asks we
# escalate to a human. An admissible image (an ok IMAGE_VALIDATED) is genuine
# progress and RESETS the counter, as does any non-NMI verdict.
# ---------------------------------------------------------------------------

_NMI_REPROMPT_LIMIT = 3

# Intake-style NMI asks a TEXT reply CAN satisfy: the customer can describe the
# affected component / symptom in words. These must NOT be bounded — they flow to
# adjudication so the new text is actually classified (Codex MAJOR). EVERY other NMI
# ask is treated as text-unsatisfiable and IS bounded: a photo, a guided diagnostic
# capture, OR an objective predicate the evidence simply does not meet (e.g.
# "dead_pixel_count <= 5"). Defaulting unknown asks to "bound" fails SAFE — a stuck
# claim escalates to a human review instead of re-asking forever (Codex MINOR: the
# prior visual-token allowlist missed objective-predicate NMIs and let them loop).
#
# COUPLING WARNING (regression-locked by test_is_text_completable_block_real_labels):
# these tokens are coupled to the ACTUAL intake-NMI label strings the orchestrator emits
# ("classified_issue (component + symptom required)" and "...component and ...symptom
# required"). Do NOT broaden to a bare "component"/"symptom" token: that would ALSO match
# the OBJECTIVE-PREDICATE NMI label "component-specific evidence or predicate match"
# (engine), wrongly mark it text-completable, and re-introduce the very loop this bound
# exists to kill. If you change an intake label's wording, update a token here AND the test.
_TEXT_COMPLETABLE_TOKENS = (
    "describe",
    "component + symptom",
    "component and",
    "what part",
    "which part",
    "more detail",
    "more information",
)


def _is_text_completable_block(missing_or_blocking: Optional[list[str]]) -> bool:
    """True iff ANY outstanding NMI ask is an intake-style ask a text reply can satisfy.

    When True the NMI loop bound does NOT fire — the claim flows to adjudication so the
    customer's new text is classified. An empty list or no intake token returns False,
    so the ask is treated as text-unsatisfiable and the loop is bounded (fail-safe to
    human review rather than an unbounded re-ask)."""
    reasons = missing_or_blocking or []
    return any(
        any(token in reason.lower() for token in _TEXT_COMPLETABLE_TOKENS)
        for reason in reasons
    )

# Guards the NMI-stall check-and-escalate so two concurrent POST /messages at the
# limit cannot both write an ESCALATED verdict (FastAPI runs sync endpoints in a
# threadpool — the SAME race _enqueue_lock guards in app/worker/processor.py). The
# escalation reloads fresh state INSIDE this lock and re-checks the finalized guard,
# so only the FIRST caller renders the verdict; the second sees it and falls through
# to the audit-only terminal view. load_state + append_event are sync, so it never awaits.
_nmi_escalation_lock = threading.Lock()

_NMI_STALL_ESCALATION_MESSAGE = (
    "It looks like we haven't been able to gather what's needed over chat, so I'm "
    "connecting you with a human specialist who can take it from here. They'll follow "
    "up with you directly."
)


def _nmi_reprompt_count(claim_id: str) -> int:
    """Count the TRAILING run of consecutive NEEDS_MORE_INFO re-asks (FIX #2).

    PURE read over the append-only log (no writes). Walks events in order and tracks
    a running count that:
      - RESETS to 0 on an ``IMAGE_VALIDATED`` whose payload status == "ok" (an
        admissible image is genuine progress toward satisfying the ask),
      - RESETS to 0 on any ``DECISION_RENDERED`` whose verdict is NOT NEEDS_MORE_INFO
        (the claim moved off the re-ask track), and
      - INCREMENTS on each ``DECISION_RENDERED`` whose verdict IS NEEDS_MORE_INFO.

    Returns the trailing count. Events are raw dicts (``read_events``), so comparisons
    use ``EventType.*.value`` / ``DecisionVerdict.*.value``. A missing claim → 0.
    """
    try:
        events = read_events(claim_id)
    except ClaimNotFound:
        return 0

    count = 0
    for event in events:
        etype = event.get("type")
        payload = event.get("payload") or {}
        if etype == EventType.IMAGE_VALIDATED.value:
            if payload.get("status") == "ok":
                count = 0
        elif etype == EventType.DECISION_RENDERED.value:
            verdict = (payload.get("decision") or {}).get("decision")
            if verdict == DecisionVerdict.NEEDS_MORE_INFO.value:
                count += 1
            else:
                count = 0
    return count


def _escalate_stalled_nmi(claim_id: str, loaded: ClaimState) -> dict:
    """Escalate a stalled NEEDS_MORE_INFO claim to a human and return the view (FIX #2).

    Builds a REAL ESCALATED decision (via _short_circuit, NO LLM call), persists it
    as a DECISION_RENDERED, adds the deterministic stall bubble (AGENT_MSG), and
    transitions the phase to RESOLVED. Because ESCALATED IS a finalized verdict, every
    later customer write becomes audit-only (_finalized_verdict guard) — so the
    re-ask loop dies here. The prior decision's component is preserved (fallback
    UNKNOWN) and the claim's pinned as-of date is carried through.
    """
    prior_decision: Optional[DecisionOutput] = loaded.get("decision")
    component = prior_decision.component if prior_decision is not None else ComponentEnum.UNKNOWN

    decision = _short_circuit(
        DecisionVerdict.ESCALATED,
        component,
        "needs-more-info loop did not progress over chat; escalating to human review",
        escalation_reason="needs_more_info_stall",
        as_of_date=loaded.get("as_of_date") or date.today().isoformat(),
    )
    append_event(
        claim_id,
        EventType.DECISION_RENDERED,
        {"decision": decision.model_dump()},
    )
    append_event(
        claim_id,
        EventType.AGENT_MSG,
        {"role": "assistant", "content": _NMI_STALL_ESCALATION_MESSAGE},
    )
    prev_phase = loaded.get("phase")
    append_event(
        claim_id,
        EventType.PHASE_TRANSITION,
        {
            "from": prev_phase.value if isinstance(prev_phase, DialoguePhase) else None,
            "to": DialoguePhase.RESOLVED.value,
            "reason": "needs_more_info_stall",
        },
    )
    return _claim_view(load_state(claim_id))


# ---------------------------------------------------------------------------
# Internal helpers: event-store-backed dual-path routing
# ---------------------------------------------------------------------------

def _normalize_component(raw: str) -> ComponentEnum:
    """Map a raw API component string to a ComponentEnum, fail-closed on unknown.

    Mirrors _normalize_source_status (#11): an unrecognized component string must
    NOT crash the handler with a bare ``ComponentEnum(raw)`` ValueError → HTTP 500.
    It normalizes to ``ComponentEnum.UNKNOWN`` (which routes to clarification, never
    a guess, per §6.2) with a logged warning.
    """
    try:
        return ComponentEnum(raw)
    except ValueError:
        logger.warning(
            "Unknown component %r in components_present; normalizing to UNKNOWN.", raw
        )
        return ComponentEnum.UNKNOWN


def _validate_iso_date(raw: Optional[str]) -> tuple[Optional[str], bool]:
    """Return (date_or_None, ok). A bad/unparseable date is dropped (None) and ok=False.

    The decision engine parses these with ``date.fromisoformat`` UNWRAPPED, so a
    garbage value would raise inside ``decide()`` → HTTP 500 (#11). We pre-validate
    here: a malformed date is treated as ABSENT and the caller degrades the
    snapshot so the claim fails closed (ESCALATED), never crashes.
    """
    if raw is None:
        return None, True
    try:
        date.fromisoformat(raw)
        return raw, True
    except (ValueError, TypeError):
        logger.warning("Malformed date %r in entitlement; treating as absent.", raw)
        return None, False


def _build_entitlement_snapshot(ent: EntitlementIn) -> EntitlementSnapshot:
    """Build an EntitlementSnapshot from the API body (trusted fixture at P0).

    Boundary-normalizes malformed input fail-closed (#11): unknown components map
    to UNKNOWN, and an unparseable date is dropped AND degrades source_status so the
    claim routes to ESCALATED rather than raising an unhandled exception inside the
    engine (HTTP 500). Only ``source_status`` was previously normalized this way.
    """
    surge_proof: Optional[SurgeProtectorProof] = None
    if ent.approved_surge_protector is not None:
        sp = ent.approved_surge_protector
        surge_proof = SurgeProtectorProof(present=sp.present, serial=sp.serial)

    activation_date, act_ok = _validate_iso_date(ent.activation_date)
    manufacture_date, man_ok = _validate_iso_date(ent.manufacture_date)
    warranty_end, war_ok = _validate_iso_date(ent.warranty_end)

    source_status = _normalize_source_status(ent.source_status)
    # A bad date leaves the warranty clock uncertain — degrade so the engine fails
    # closed (degraded registry never auto-approves / auto-denies, §3.8).
    if not (act_ok and man_ok and war_ok) and source_status == "ok":
        source_status = "degraded"

    return EntitlementSnapshot(
        entitlement_id=ent.entitlement_id,
        serial=ent.serial,
        source_status=source_status,
        activation_date=activation_date,
        manufacture_date=manufacture_date,
        warranty_end=warranty_end,
        components_present=[_normalize_component(c) for c in ent.components_present],
        snapshot_version=ent.snapshot_version,
        void=ent.void,
        counterfeit=ent.counterfeit,
        recall_batch=ent.recall_batch,
        approved_surge_protector=surge_proof,
    )


def _advance_claim_fail_closed(in_memory: ClaimState) -> ClaimState:
    """Run the inline adjudication core, fail-closed on ANY unexpected raise (#11).

    The async worker wraps ``run_claim`` in ``_adjudicate_with_retry`` so a bad body
    or an engine fault becomes an ESCALATED decision, never a propagated exception.
    The inline structured path had NO such guard, so a malformed entitlement (bad
    date / unknown component slipping past boundary normalization) or any engine
    fault raised straight out → HTTP 500, visibly violating §0.7 fail-closed.

    This mirrors the worker's pattern for the inline path: on any exception we
    synthesize a fail-closed ESCALATED decision, STAMPED with the claim's PINNED
    as-of date (consistent with the criticals work), and return the state with that
    decision set so the normal persist path records it + responds 200.
    """
    try:
        return advance_claim(in_memory)
    except Exception:  # noqa: BLE001 — fail-closed boundary, never propagate (→500)
        logger.error(
            "inline adjudication raised; failing closed (ESCALATED)", exc_info=True
        )
        classified_issue = in_memory.get("classified_issue") or {}
        component = classified_issue.get("component", ComponentEnum.UNKNOWN)
        in_memory["decision"] = _short_circuit(
            DecisionVerdict.ESCALATED,
            component,
            "adjudication failed; fail-closed to human review",
            escalation_reason="processing_failed",
            as_of_date=in_memory.get("as_of_date") or date.today().isoformat(),
        )
        return in_memory


def _decision_render_payload(in_memory: ClaimState, decision: DecisionOutput) -> dict:
    """Build the DECISION_RENDERED payload, including the optional additive keys.

    The base ``{"decision": ...}`` is the only required key (EVENT PAYLOAD
    CONTRACT). We also persist the rich view the inline POST response carried —
    ``stage`` (the CanonicalStage value) and ``retrieved_clause_ids`` (from
    ``retrieved_policy``) — so a later GET rehydrates the same stage + cited
    clauses. Both keys are additive/optional and backward-compatible.
    """
    payload: dict = {"decision": decision.model_dump()}
    stage = in_memory.get("stage")
    if isinstance(stage, CanonicalStage):
        payload["stage"] = stage.value
    retrieved = in_memory.get("retrieved_policy")
    if retrieved is not None:
        payload["retrieved_clause_ids"] = [c.clause_id for c in retrieved.clauses]
    return payload


def _persist_inline_assistant_turns(
    claim_id: str, prior_transcript: list, in_memory: ClaimState
) -> None:
    """Persist the assistant turn(s) advance_claim appended to the transcript.

    advance_claim funnels through append_agent_turn, which appends a cosmetic
    assistant turn to the IN-MEMORY transcript only. Without persisting it a later
    GET rehydrates without ``latest_agent_message``. We diff the in-memory
    transcript against the transcript that was passed in and append an AGENT_MSG
    for each NEW assistant turn (user turns were already persisted upstream).
    """
    new_turns = (in_memory.get("transcript") or [])[len(prior_transcript):]
    for turn in new_turns:
        if turn.get("role") == "assistant":
            append_event(
                claim_id,
                EventType.AGENT_MSG,
                {"role": "assistant", "content": turn.get("content", "")},
            )


def _persist_structured_issue(claim_id: str, classified_issue: Issue) -> None:
    """Persist structured intake fields so reload reconstructs classified_issue.

    The event-store fold mirrors a SLOTS_EXTRACTED ``slot_record`` into
    ``classified_issue`` (component/symptom/claimed_cause/install_env). Structured
    POST /claims fields are not free text the dialogue agent extracts, so we
    encode them directly into a SlotRecord and persist that — without it, a GET /
    re-adjudication after reload would see an empty issue and fail the INTAKE gate.
    No-op when the issue carries nothing to mirror.
    """
    if not classified_issue:
        return
    slot_record = SlotRecord(
        component=classified_issue.get("component"),
        symptom=classified_issue.get("symptom"),
        claimed_cause=classified_issue.get("claimed_cause"),
        install_env=classified_issue.get("install_env"),
    )
    append_event(
        claim_id,
        EventType.SLOTS_EXTRACTED,
        {
            "slot_record": slot_record.model_dump(),
            "current_slot": None,
            "nonprogress_count": 0,
        },
    )


def _is_structured_path(state: ClaimState) -> bool:
    """True iff a FOLLOW-UP (message/image) should use the synchronous structured path.

    A structured/legacy claim is identified on reload by a registry
    entitlement_snapshot OR an already-rendered decision. (classified_issue is NOT
    a discriminator here: pure-chat claims also accumulate it via the dialogue's
    SLOTS_EXTRACTED fold — the create-time routing already separates the two by
    request shape, and by follow-up time a structured claim always carries a
    decision and/or an entitlement_snapshot.) Anything else is a pure-chat claim
    driven by the dialogue agent + async worker.
    """
    return (
        state.get("entitlement_snapshot") is not None
        or state.get("decision") is not None
    )


def _run_structured_adjudication(claim_id: str, loaded: ClaimState) -> ClaimState:
    """Adjudicate a structured/legacy claim INLINE and persist the verdict.

    Rebuilds a fresh adjudication ClaimState from the rehydrated log (classified
    issue + entitlement + full transcript + accumulated validator reports), runs
    the unchanged ``advance_claim`` core inline so the response carries the rich
    in-memory state, then persists DECISION_RENDERED + PHASE_TRANSITION→RESOLVED
    so a later GET rehydrates the same verdict. Returns the in-memory state.

    Already-validated images flow through the rehydrated ``validator_reports``
    (folded from IMAGE_VALIDATED events), so no ``pending_images`` are passed —
    the inline core never re-validates an image the endpoint already accepted.
    """
    prior_transcript = list(loaded.get("transcript") or [])
    in_memory: ClaimState = {
        "claim_id": claim_id,
        "classified_issue": loaded.get("classified_issue") or {},
        "entitlement_snapshot": loaded.get("entitlement_snapshot"),
        "transcript": list(prior_transcript),
        "validator_reports": list(loaded.get("validator_reports") or []),
        "contradictions": list(loaded.get("contradictions") or []),
        # Carry the claim's PINNED as-of date through the rebuild so a follow-up
        # re-adjudication uses the SAME clock as the original verdict.
        "as_of_date": loaded.get("as_of_date"),
    }

    # Fail-closed (#11): an engine fault on the follow-up inline path becomes an
    # ESCALATED decision (pinned as-of stamped), never a propagated 500.
    in_memory = _advance_claim_fail_closed(in_memory)

    decision: Optional[DecisionOutput] = in_memory.get("decision")
    if decision is not None:
        # Persist the assistant turn BEFORE the decision so a GET rehydrates the
        # same latest_agent_message the inline response carried.
        _persist_inline_assistant_turns(claim_id, prior_transcript, in_memory)
        append_event(
            claim_id,
            EventType.DECISION_RENDERED,
            _decision_render_payload(in_memory, decision),
        )
        prev_phase = loaded.get("phase")
        append_event(
            claim_id,
            EventType.PHASE_TRANSITION,
            {
                "from": prev_phase.value if isinstance(prev_phase, DialoguePhase) else None,
                "to": DialoguePhase.RESOLVED.value,
                "reason": None,
            },
        )
        # Mirror the persisted transition onto the in-memory state so the inline
        # POST view equals a later GET rehydrate (phase=resolved in both).
        in_memory["phase"] = DialoguePhase.RESOLVED
    return in_memory


def _persist_dialogue_turn(claim_id: str, loaded: ClaimState, result) -> None:
    """Persist a pure-chat dialogue turn's events per the EVENT PAYLOAD CONTRACT.

    Writes SLOTS_EXTRACTED, AGENT_MSG, and (when the phase changed) a
    PHASE_TRANSITION. When the turn reached READY the claim is enqueued for the
    async worker (which itself persists the PROCESSING phase transition).
    """
    append_event(
        claim_id,
        EventType.SLOTS_EXTRACTED,
        {
            "slot_record": result.slot_record.model_dump(),
            "current_slot": result.current_slot,
            "nonprogress_count": result.nonprogress_count,
        },
    )
    append_event(
        claim_id,
        EventType.AGENT_MSG,
        {"role": "assistant", "content": result.agent_message},
    )

    prev_phase = loaded.get("phase")
    if result.phase != prev_phase:
        append_event(
            claim_id,
            EventType.PHASE_TRANSITION,
            {
                "from": prev_phase.value if isinstance(prev_phase, DialoguePhase) else None,
                "to": result.phase.value,
                "reason": None,
            },
        )

    # When collection completes, hand the claim to the async worker. enqueue()
    # persists PROCESSING_ENQUEUED + the PROCESSING phase transition and pushes
    # the id onto the live queue (a no-op return if already in flight).
    if result.phase == DialoguePhase.READY:
        enqueue(claim_id)


def _dialogue_state(claim_id: str) -> ClaimState:
    """Rehydrate a claim for the response view after a dialogue turn / enqueue."""
    return load_state(claim_id)


# ---------------------------------------------------------------------------
# POST /claims — create a new claim
# ---------------------------------------------------------------------------

@app.post("/claims")
def create_claim(body: ClaimCreateRequest) -> dict:
    """Create a claim, persist it, and route to the structured or pure-chat path."""
    claim_id = str(uuid.uuid4())
    # PIN the adjudication ("as-of") date ONCE, at claim creation, into the durable
    # CLAIM_OPENED payload. Every later decide()/re-adjudication reads this same
    # pinned date (folded into state['as_of_date']) instead of the wall clock, so a
    # verdict is replayable and a long-pending claim re-driven on a later day cannot
    # silently flip IN_WINDOW↔EXPIRED (ARCHITECTURE reproducibility claim, §5.7).
    as_of = date.today().isoformat()
    append_event(claim_id, EventType.CLAIM_OPENED, {"as_of": as_of})

    if body.message:
        # RAW user text stored verbatim for audit (EVENT PAYLOAD CONTRACT).
        append_event(
            claim_id,
            EventType.USER_MSG,
            {"role": "user", "content": body.message},
        )

    # Build classified_issue from ONLY the provided structured fields. If neither
    # component nor symptom is supplied, leave it empty ({}) — advance_claim's
    # slot-fill guard will classify the opening message into the issue.
    classified_issue: Issue = {}
    if body.component is not None:
        classified_issue["component"] = body.component
    if body.symptom is not None:
        classified_issue["symptom"] = body.symptom
    if body.claimed_cause:
        classified_issue["claimed_cause"] = body.claimed_cause

    # ------------------------------------------------------------------
    # PATH A — structured input (entitlement OR component/symptom supplied)
    #          → synchronous inline adjudication (preserves legacy behavior).
    # ------------------------------------------------------------------
    _path = "structured" if (body.entitlement is not None or classified_issue) else "chat"
    logger.info("claim %s opened (path=%s)", claim_id, _path)
    if body.entitlement is not None or classified_issue:
        snapshot: Optional[EntitlementSnapshot] = None
        if body.entitlement is not None:
            snapshot = _build_entitlement_snapshot(body.entitlement)
            append_event(
                claim_id,
                EventType.ENTITLEMENT_RESOLVED,
                {
                    "snapshot": snapshot.model_dump(),
                    "source_status": snapshot.source_status,
                },
            )

        # Persist the structured issue so a later GET / re-adjudication rehydrates
        # the same classified_issue from the log (the fold mirrors it).
        _persist_structured_issue(claim_id, classified_issue)

        transcript = []
        if body.message:
            transcript.append({"role": "user", "content": body.message})
        prior_transcript = list(transcript)

        in_memory: ClaimState = {
            "claim_id": claim_id,
            "classified_issue": classified_issue,
            "entitlement_snapshot": snapshot,
            "transcript": transcript,
            "validator_reports": [],
            "contradictions": [],
            # Thread the PINNED as-of date so the inline verdict uses the same clock
            # a later GET / re-adjudication rehydrates from the log.
            "as_of_date": as_of,
        }
        # Fail-closed (#11): a malformed body or engine fault becomes an ESCALATED
        # decision (pinned as-of stamped) + a clean 200, never a propagated 500.
        in_memory = _advance_claim_fail_closed(in_memory)

        decision: Optional[DecisionOutput] = in_memory.get("decision")
        if decision is not None:
            logger.info("claim %s verdict: %s", claim_id, decision.decision.value)
            # Persist the assistant turn so a later GET shows latest_agent_message.
            _persist_inline_assistant_turns(claim_id, prior_transcript, in_memory)
            append_event(
                claim_id,
                EventType.DECISION_RENDERED,
                _decision_render_payload(in_memory, decision),
            )
            append_event(
                claim_id,
                EventType.PHASE_TRANSITION,
                {"from": None, "to": DialoguePhase.RESOLVED.value, "reason": None},
            )
            # Mirror the persisted transition so the inline POST view equals a
            # later GET rehydrate (phase=resolved in both).
            in_memory["phase"] = DialoguePhase.RESOLVED
        return _claim_view(in_memory)

    # ------------------------------------------------------------------
    # PATH B — pure chat (no entitlement, no structured issue) → dialogue
    #          agent + async worker.
    # ------------------------------------------------------------------
    loaded = load_state(claim_id)
    result = run_dialogue_turn(
        prev_record=loaded.get("slot_record") or SlotRecord(),
        prev_phase=loaded.get("phase", DialoguePhase.COLLECTING),
        prev_current_slot=loaded.get("current_slot"),
        prev_nonprogress=loaded.get("nonprogress_count", 0),
        transcript=loaded.get("transcript") or [],
    )
    _persist_dialogue_turn(claim_id, loaded, result)
    logger.info(
        "claim %s turn: phase=%s current_slot=%s",
        claim_id,
        result.phase.value,
        result.current_slot,
    )
    return _claim_view(_dialogue_state(claim_id))


# ---------------------------------------------------------------------------
# POST /claims/{id}/messages — append user message and advance
# ---------------------------------------------------------------------------

@app.post("/claims/{claim_id}/messages")
def add_message(claim_id: str, body: MessageRequest) -> dict:
    """Append a user message and advance the claim along its routed path."""
    try:
        loaded = load_state(claim_id)
    except ClaimNotFound:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id!r} not found.")

    # RAW user text stored verbatim for audit (EVENT PAYLOAD CONTRACT). We append
    # it even on a terminal claim so the audit log keeps every customer turn.
    append_event(
        claim_id,
        EventType.USER_MSG,
        {"role": "user", "content": body.content},
    )
    logger.info(
        "claim %s user turn: %.80r",
        claim_id,
        body.content,
    )
    loaded = load_state(claim_id)

    # FINALIZED — a claim whose CURRENT verdict is APPROVED/DENIED/ESCALATED is
    # immutable to customer writes. Keep the audit USER_MSG above, but do NOT
    # re-adjudicate (which would append a SECOND DECISION_RENDERED and could
    # silently flip e.g. APPROVED→DENIED). Checked BEFORE _is_structured_path so a
    # finalized structured claim is protected. NEEDS_MORE_INFO is intentionally NOT
    # finalized — that verdict is designed to be continued.
    if _finalized_verdict(loaded) is not None:
        return _terminal_finalized_view(claim_id)

    # TERMINAL — a chat claim already escalated to a human is terminal: keep the
    # audit turn above but do NOT run another dialogue turn (which could revert it
    # to collecting/ready/processing). Scoped to ESCALATED_TO_HUMAN only. (A
    # photo-declined chat claim lands here with NO decision, so it is not caught by
    # the finalized-verdict check above.)
    if loaded.get("phase") == DialoguePhase.ESCALATED_TO_HUMAN:
        return _terminal_escalated_view(claim_id)

    # PROCESSING — the async worker is mid-adjudication and OWNS the verdict. Keep
    # the audit USER_MSG above, but do NOT run a dialogue turn, re-adjudicate, or
    # enqueue (#6): any of those would persist a PHASE_TRANSITION away from
    # PROCESSING and break the UI poll contract. Return a cosmetic, NON-terminal
    # "still processing" view. Checked before the structured/chat branches.
    if loaded.get("phase") == DialoguePhase.PROCESSING:
        return _processing_hold_view(claim_id)

    # NEEDS_MORE_INFO LOOP BOUND (FIX #2) — a NEEDS_MORE_INFO verdict is continuable,
    # so a TEXT follow-up would otherwise re-render the SAME NEEDS_MORE_INFO forever
    # (a text reply can never satisfy a visual/diagnostic ask). After
    # _NMI_REPROMPT_LIMIT consecutive non-progress re-asks, escalate to a human: the
    # resulting ESCALATED verdict IS finalized, so all later writes become audit-only
    # and the loop dies. The USER_MSG above is kept for audit. Checked AFTER the
    # finalized/escalated/processing guards and BEFORE the structured branch. NOT
    # applied to the image-upload path — an admissible image is genuine progress.
    current_decision: Optional[DecisionOutput] = loaded.get("decision")
    if (
        current_decision is not None
        and current_decision.decision == DecisionVerdict.NEEDS_MORE_INFO
        # Scope to asks a text reply can NEVER satisfy (photo/diagnostic). A
        # text-completable intake NMI must flow to adjudication so the customer's new
        # text is processed, not pre-emptively escalated (Codex MAJOR).
        and not _is_text_completable_block(current_decision.missing_or_blocking)
        and _nmi_reprompt_count(claim_id) >= _NMI_REPROMPT_LIMIT
    ):
        # Atomic check-and-escalate (mirrors worker _enqueue_lock): two concurrent
        # /messages at the limit could both pass the pre-check above and both write an
        # ESCALATED verdict. Hold the lock for the whole reload→re-check→write so only
        # the FIRST caller escalates; a racing second caller sees the now-finalized
        # verdict and returns the audit-only terminal view (no duplicate DECISION_RENDERED).
        with _nmi_escalation_lock:
            fresh = load_state(claim_id)
            if _finalized_verdict(fresh) is not None:
                return _terminal_finalized_view(claim_id)
            logger.info("claim %s NEEDS_MORE_INFO loop bound reached; escalating to human", claim_id)
            return _escalate_stalled_nmi(claim_id, fresh)

    # PATH A — structured/legacy → synchronous inline adjudication.
    if _is_structured_path(loaded):
        in_memory = _run_structured_adjudication(claim_id, loaded)
        decision = in_memory.get("decision")
        if decision is not None:
            logger.info("claim %s verdict: %s", claim_id, decision.decision.value)
        return _claim_view(in_memory)

    # PATH B — pure chat → dialogue turn (+ enqueue when READY).
    result = run_dialogue_turn(
        prev_record=loaded.get("slot_record") or SlotRecord(),
        prev_phase=loaded.get("phase", DialoguePhase.COLLECTING),
        prev_current_slot=loaded.get("current_slot"),
        prev_nonprogress=loaded.get("nonprogress_count", 0),
        transcript=loaded.get("transcript") or [],
    )
    _persist_dialogue_turn(claim_id, loaded, result)
    logger.info(
        "claim %s turn: phase=%s current_slot=%s",
        claim_id,
        result.phase.value,
        result.current_slot,
    )
    return _claim_view(_dialogue_state(claim_id))


# ---------------------------------------------------------------------------
# POST /claims/{id}/images — multipart image upload, validate, advance
# ---------------------------------------------------------------------------

@app.post("/claims/{claim_id}/images")
async def upload_image(
    claim_id: str,
    file: UploadFile = File(...),
    expected_subject: str = Form(...),
) -> dict:
    """Validate an uploaded image; on ok persist + advance, else ask for a re-shot."""
    try:
        loaded = load_state(claim_id)
    except ClaimNotFound:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id!r} not found.")

    settings = get_settings()

    # #4 — per-claim image cap: a claim cannot accumulate unbounded images. Count
    # the images already validated onto this claim (folded into validator_reports)
    # and reject cleanly (413) before reading/validating a new one — never a 500.
    existing_image_count = len(loaded.get("validator_reports") or [])
    if existing_image_count >= settings.max_images_per_claim:
        logger.warning(
            "claim %s rejected image upload: per-claim cap %d reached",
            claim_id,
            settings.max_images_per_claim,
        )
        raise HTTPException(
            status_code=413,
            detail=(
                f"This claim already has the maximum of "
                f"{settings.max_images_per_claim} images."
            ),
        )

    # #4 — byte cap with a BOUNDED read: read at most max_upload_bytes + 1 so a
    # lying Content-Length cannot smuggle a larger body past the cap, and an
    # over-cap upload is rejected (413) before it is ever decoded — no
    # decompression-bomb / OOM exposure, never a 500 / MemoryError.
    cap = settings.max_upload_bytes
    image_bytes = await file.read(cap + 1)
    if len(image_bytes) > cap:
        logger.warning(
            "claim %s rejected image upload: over byte cap (%d bytes)", claim_id, cap
        )
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded image exceeds the maximum allowed size of {cap} bytes.",
        )

    report = validate_damage_image(image_bytes, expected_subject)
    logger.info("claim %s image_status=%s", claim_id, report.status)

    if report.status == "ok":
        append_event(
            claim_id,
            EventType.IMAGE_VALIDATED,
            {"report": report.model_dump(), "status": report.status},
        )
        loaded = load_state(claim_id)

        # FINALIZED — a claim whose CURRENT verdict is APPROVED/DENIED/ESCALATED is
        # immutable to customer writes. The IMAGE_VALIDATED above keeps the upload in
        # the audit log, but a new (possibly contradicting) photo must NOT re-enter
        # adjudication and append a SECOND DECISION_RENDERED that could silently flip
        # the verdict (e.g. APPROVED→DENIED on a structural_crack photo). This check
        # is BEFORE _is_structured_path — fixing the ordering bug where a finalized
        # structured claim was re-adjudicated because the terminal check sat AFTER
        # the structured branch. NEEDS_MORE_INFO is intentionally NOT finalized: a
        # claim awaiting the requested photo MUST proceed to a real verdict here.
        if _finalized_verdict(loaded) is not None:
            return {
                "image_status": report.status,
                "claim": _terminal_finalized_view(claim_id),
            }

        # TERMINAL — a chat claim already escalated to a human is terminal: the
        # IMAGE_VALIDATED above keeps the upload in the audit log, but we do NOT
        # run another dialogue turn or enqueue (which could revert the phase). (A
        # photo-declined chat claim lands here with NO decision, so it is not caught
        # by the finalized-verdict check above.)
        if loaded.get("phase") == DialoguePhase.ESCALATED_TO_HUMAN:
            return {
                "image_status": report.status,
                "claim": _terminal_escalated_view(claim_id),
            }

        # PROCESSING — the async worker is mid-adjudication and OWNS the verdict.
        # The IMAGE_VALIDATED above keeps the upload in the audit log, but we do NOT
        # run a dialogue turn, re-adjudicate, or enqueue (#6): any of those would
        # persist a PHASE_TRANSITION away from PROCESSING and break the UI poll
        # contract. Return a cosmetic, NON-terminal "still processing" view.
        if loaded.get("phase") == DialoguePhase.PROCESSING:
            return {
                "image_status": report.status,
                "claim": _processing_hold_view(claim_id),
            }

        # PATH A — structured/legacy → synchronous inline adjudication. We pass
        # the accumulated validator reports through the loaded state (rebuilt in
        # _run_structured_adjudication), NOT pending_images, since the image was
        # already validated above and folded into validator_reports. Reached only
        # for a NON-finalized structured claim — i.e. one whose current verdict is
        # NEEDS_MORE_INFO (continuation) or which has no decision yet.
        if _is_structured_path(loaded):
            in_memory = _run_structured_adjudication(claim_id, loaded)
            return {"image_status": report.status, "claim": _claim_view(in_memory)}

        # PATH B — pure chat: the photo now counts toward completeness. Bump the
        # photo_count on the rehydrated slot record so decide_phase can advance
        # past AWAITING_IMAGE, run the dialogue turn, and enqueue when READY.
        prev_record = loaded.get("slot_record") or SlotRecord()
        prev_record = prev_record.model_copy(deep=True)
        prev_record.photo_count = len(loaded.get("validator_reports") or [])
        result = run_dialogue_turn(
            prev_record=prev_record,
            prev_phase=loaded.get("phase", DialoguePhase.COLLECTING),
            prev_current_slot=loaded.get("current_slot"),
            prev_nonprogress=loaded.get("nonprogress_count", 0),
            transcript=loaded.get("transcript") or [],
        )
        _persist_dialogue_turn(claim_id, loaded, result)
        return {"image_status": report.status, "claim": _claim_view(_dialogue_state(claim_id))}

    # needs_reupload or rejected — surface it, don't crash, don't adjudicate.
    error_reason = getattr(report, "error_reason", None)

    # FINALIZED — a closed claim (APPROVED/DENIED/ESCALATED) must not invite a
    # re-upload. Persist the non-ok report to the audit log for ALL statuses (every
    # customer upload is kept), then return the finalized terminal view WITHOUT the
    # reupload prompt and WITHOUT re-adjudication. Mirrors the ok-path finalized
    # behavior; checked against `loaded` (the pre-image state, whose verdict the new
    # photo cannot have changed).
    if _finalized_verdict(loaded) is not None:
        append_event(
            claim_id,
            EventType.IMAGE_VALIDATED,
            {"report": report.model_dump(), "status": report.status},
        )
        return {
            "image_status": report.status,
            "error_reason": error_reason,
            "claim": _terminal_finalized_view(claim_id),
        }

    # PROCESSING — the async worker is mid-adjudication and OWNS the verdict. Keep
    # the non-ok upload in the audit log (IMAGE_VALIDATED, as the finalized path
    # does), but do NOT append a reupload prompt and do NOT advance/enqueue (#6) —
    # any of which could regress the phase. Return the cosmetic "still processing"
    # view. Mirrors the ok-path PROCESSING guard.
    if loaded.get("phase") == DialoguePhase.PROCESSING:
        append_event(
            claim_id,
            EventType.IMAGE_VALIDATED,
            {"report": report.model_dump(), "status": report.status},
        )
        return {
            "image_status": report.status,
            "error_reason": error_reason,
            "claim": _processing_hold_view(claim_id),
        }

    # Non-finalized: persist the non-ok report as an IMAGE_VALIDATED event for
    # audit AND so it counts as an upload ATTEMPT toward the per-claim cap (MAJOR 1,
    # #4). Without this, an attacker could spam unlimited INVALID uploads — each
    # still hitting the quality gate / VLM — and never trip the cap (which counts
    # folded IMAGE_VALIDATED events). The deterministic engine still IGNORES non-ok
    # reports (every consumer guards on isinstance(r, DamageReportOK)), so this never
    # affects a verdict — perception != adjudication.
    append_event(
        claim_id,
        EventType.IMAGE_VALIDATED,
        {"report": report.model_dump(), "status": report.status},
    )

    # Append a DETERMINISTIC assistant turn (no LLM call) asking for a clearer photo
    # so latest_agent_message reflects the ask. Cosmetic conversation only.
    append_event(
        claim_id,
        EventType.AGENT_MSG,
        {
            "role": "assistant",
            "content": (
                f"That photo couldn't be used ({report.status}: {error_reason}). "
                f"Please upload a clearer photo of the {expected_subject}."
            ),
        },
    )
    return {
        "image_status": report.status,
        "error_reason": error_reason,
        "claim": _claim_view(_dialogue_state(claim_id)),
    }


# ---------------------------------------------------------------------------
# GET /claims/{id} — return current claim view (rehydrated from the event store)
# ---------------------------------------------------------------------------

@app.get("/claims/{claim_id}")
def get_claim(claim_id: str) -> dict:
    """Return the current claim view, rehydrated from the append-only log."""
    try:
        state = load_state(claim_id)
    except ClaimNotFound:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id!r} not found.")
    return _claim_view(state)


# ---------------------------------------------------------------------------
# GET /claims/{id}/status — lightweight poll for the UI
# ---------------------------------------------------------------------------

@app.get("/claims/{claim_id}/status")
def get_claim_status(claim_id: str) -> dict:
    """Return a lightweight poll view: phase, job_status, and decision (if any)."""
    try:
        state = load_state(claim_id)
    except ClaimNotFound:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id!r} not found.")

    phase = state.get("phase")
    decision: Optional[DecisionOutput] = state.get("decision")
    return {
        "claim_id": claim_id,
        "phase": phase.value if isinstance(phase, DialoguePhase) else None,
        "job_status": state.get("job_status", ""),
        "decision": decision.model_dump() if decision is not None else None,
    }


# ---------------------------------------------------------------------------
# GET /claims/{id}/events — the append-only audit log (observability)
# ---------------------------------------------------------------------------

@app.get("/claims/{claim_id}/events")
def get_claim_events(claim_id: str) -> dict:
    """Return the claim's raw append-only event log (the durable audit trail)."""
    try:
        events = read_events(claim_id)
    except ClaimNotFound:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id!r} not found.")
    return {"claim_id": claim_id, "count": len(events), "events": events}
