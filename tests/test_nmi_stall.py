"""Tests for the post-RESOLVED NEEDS_MORE_INFO loop bound (FIX #2, app/main.py).

ROOT CAUSE (already diagnosed): when a claim's verdict is NEEDS_MORE_INFO, every
follow-up TEXT message routes to ``_run_structured_adjudication`` → ``run_claim``,
which deterministically re-renders the SAME NEEDS_MORE_INFO forever. NEEDS_MORE_INFO
is intentionally NOT in ``_FINALIZED_VERDICTS`` (it is continuable), so nothing
terminates it — and a text reply can never satisfy a visual/diagnostic ask, so the
loop "never gives up".

The fix bounds it: after ``_NMI_REPROMPT_LIMIT`` consecutive non-progress text
re-asks, the claim is escalated to a human (a real ESCALATED decision, which IS
finalized, so all later writes become audit-only and the loop dies). An admissible
image is genuine progress and RESETS the counter.

Two layers of coverage:
  (a) PURE-UNIT — ``_nmi_reprompt_count`` over a synthetic event log (reset on an
      ok IMAGE_VALIDATED; reset on a non-NMI DECISION_RENDERED; increment on each
      NMI DECISION_RENDERED).
  (b) INTEGRATION — POST /claims/{id}/messages until the limit flips the verdict to
      ESCALATED with the deterministic stall bubble, and a FURTHER message is
      audit-only (finalized terminal view).

Mirrors tests/test_api.py's TestClient + monkeypatch patterns and uses the hermetic
event-store fixture from tests/conftest.py.
"""

import importlib

import pytest
from fastapi.testclient import TestClient

from app.schemas.adjudication import DecisionOutput
from app.schemas.dialogue import DialoguePhase, EventType
from app.schemas.enums import ComponentEnum, DecisionVerdict


# ---------------------------------------------------------------------------
# (a) PURE-UNIT — _nmi_reprompt_count over a synthetic event log
# ---------------------------------------------------------------------------

def _nmi_decision_payload(verdict: DecisionVerdict) -> dict:
    """Build a DECISION_RENDERED payload carrying the given verdict."""
    decision = DecisionOutput(
        decision=verdict,
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        confidence=0.0,
        rationale="synthetic",
        missing_or_blocking=[],
        policy_basis=[],
    )
    return {"decision": decision.model_dump()}


def test_nmi_reprompt_count_three_consecutive_renders():
    """Three consecutive NEEDS_MORE_INFO renders → count == 3."""
    from app.main import _nmi_reprompt_count
    from app.persistence.event_store import append_event

    claim_id = "nmi-count-three"
    append_event(claim_id, EventType.CLAIM_OPENED, {"as_of": "2026-06-23"})
    for _ in range(3):
        append_event(
            claim_id,
            EventType.DECISION_RENDERED,
            _nmi_decision_payload(DecisionVerdict.NEEDS_MORE_INFO),
        )

    assert _nmi_reprompt_count(claim_id) == 3


def test_nmi_reprompt_count_ok_image_resets():
    """An ok IMAGE_VALIDATED between NMI renders RESETS the trailing count."""
    from app.main import _nmi_reprompt_count
    from app.persistence.event_store import append_event

    claim_id = "nmi-count-image-reset"
    append_event(claim_id, EventType.CLAIM_OPENED, {"as_of": "2026-06-23"})
    # Two NMI renders, then an admissible image (progress), then one more NMI.
    append_event(claim_id, EventType.DECISION_RENDERED, _nmi_decision_payload(DecisionVerdict.NEEDS_MORE_INFO))
    append_event(claim_id, EventType.DECISION_RENDERED, _nmi_decision_payload(DecisionVerdict.NEEDS_MORE_INFO))
    append_event(claim_id, EventType.IMAGE_VALIDATED, {"report": {}, "status": "ok"})
    append_event(claim_id, EventType.DECISION_RENDERED, _nmi_decision_payload(DecisionVerdict.NEEDS_MORE_INFO))

    # The two pre-image NMIs are discarded by the reset; only the trailing one counts.
    assert _nmi_reprompt_count(claim_id) == 1


def test_nmi_reprompt_count_non_ok_image_does_not_reset():
    """A NON-ok IMAGE_VALIDATED (needs_reupload) is NOT progress → no reset."""
    from app.main import _nmi_reprompt_count
    from app.persistence.event_store import append_event

    claim_id = "nmi-count-bad-image"
    append_event(claim_id, EventType.CLAIM_OPENED, {"as_of": "2026-06-23"})
    append_event(claim_id, EventType.DECISION_RENDERED, _nmi_decision_payload(DecisionVerdict.NEEDS_MORE_INFO))
    append_event(claim_id, EventType.IMAGE_VALIDATED, {"report": {}, "status": "needs_reupload"})
    append_event(claim_id, EventType.DECISION_RENDERED, _nmi_decision_payload(DecisionVerdict.NEEDS_MORE_INFO))

    assert _nmi_reprompt_count(claim_id) == 2


def test_nmi_reprompt_count_non_nmi_render_resets():
    """A non-NMI verdict (e.g. APPROVED) render RESETS the count to 0."""
    from app.main import _nmi_reprompt_count
    from app.persistence.event_store import append_event

    claim_id = "nmi-count-approved-reset"
    append_event(claim_id, EventType.CLAIM_OPENED, {"as_of": "2026-06-23"})
    append_event(claim_id, EventType.DECISION_RENDERED, _nmi_decision_payload(DecisionVerdict.NEEDS_MORE_INFO))
    append_event(claim_id, EventType.DECISION_RENDERED, _nmi_decision_payload(DecisionVerdict.NEEDS_MORE_INFO))
    append_event(claim_id, EventType.DECISION_RENDERED, _nmi_decision_payload(DecisionVerdict.APPROVED))

    assert _nmi_reprompt_count(claim_id) == 0


def test_nmi_reprompt_count_unknown_claim_returns_zero():
    """ClaimNotFound must be guarded → return 0, never raise."""
    from app.main import _nmi_reprompt_count

    assert _nmi_reprompt_count("does-not-exist-zzz") == 0


# ---------------------------------------------------------------------------
# (b) INTEGRATION — add_message bounds the loop and escalates
# ---------------------------------------------------------------------------

EMBEDDING_DIM = 8


def _fake_embed(texts: list[str], *, batch_size: int = 100) -> list[list[float]]:
    """Deterministic embedder — no OpenAI key (mirrors tests/test_api.py)."""
    import math

    results: list[list[float]] = []
    for text in texts:
        seed = hash(text) & 0xFFFFFFFF
        vec = [(((seed >> i) & 1) * 2.0 - 1.0) for i in range(EMBEDDING_DIM)]
        mag = math.sqrt(sum(v * v for v in vec)) or 1.0
        results.append([v / mag for v in vec])
    return results


@pytest.fixture()
def api_client(tmp_path, monkeypatch):
    """Build a real Chroma index with a fake embedder, then yield a TestClient.

    Mirrors the api_client fixture in tests/test_api.py (same hermetic seams).
    """
    import app.llm.embeddings as emb_mod
    monkeypatch.setattr(emb_mod, "embed", _fake_embed)

    import app.config as cfg_mod
    from app.config import Settings

    fake_settings = Settings(
        openai_api_key="test",
        chroma_dir=str(tmp_path / "chroma"),
        rag_abstain_threshold=0.0,
    )
    monkeypatch.setattr(cfg_mod, "get_settings", lambda: fake_settings)
    try:
        cfg_mod.get_settings.cache_clear()
    except AttributeError:
        pass

    import app.rag.indexer as idx_mod
    import app.rag.retriever as ret_mod
    importlib.reload(idx_mod)
    importlib.reload(ret_mod)
    idx_mod.build_index(force=True)

    import app.main as main_mod
    importlib.reload(main_mod)

    # HERMETICITY: stub the composer so the conversational turn never hits the net.
    import app.agent.converse as converse_mod
    monkeypatch.setattr(converse_mod, "compose_agent_message", lambda state: "stub-agent-msg")

    import app.worker.processor as worker_mod

    def _reset_worker_state() -> None:
        worker_mod._in_flight.clear()
        worker_mod._queue = None
        worker_mod._worker_task = None

    _reset_worker_state()

    with TestClient(main_mod.app) as client:
        yield client

    _reset_worker_state()


def _seed_nmi_structured_claim(api_client) -> str:
    """Create a structured claim that resolves to NEEDS_MORE_INFO.

    The claim carries an entitlement_snapshot — so ``_is_structured_path`` is True
    and every follow-up message routes through the structured re-adjudication loop.
    ``advance_claim`` is expected to be monkeypatched (via ``_force_nmi_advance``)
    BEFORE this is called so BOTH the create-time adjudication and every follow-up
    deterministically render NEEDS_MORE_INFO.
    """
    create_body = {
        "component": "led_display_touchscreen",
        "symptom": "dead pixels",
        "entitlement": {
            "entitlement_id": "ent-nmi-stall-001",
            "serial": "SN-NMI-STALL-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "components_present": ["led_display_touchscreen"],
            "snapshot_version": "snap-2026-01",
        },
    }
    resp = api_client.post("/claims", json=create_body)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["decision"]["decision"] == "NEEDS_MORE_INFO", (
        f"seed claim must start NEEDS_MORE_INFO, got {data['decision']['decision']}"
    )
    return data["claim_id"]


def _force_nmi_advance(monkeypatch):
    """Monkeypatch app.main.advance_claim to deterministically render NEEDS_MORE_INFO.

    Avoids the network and pins the follow-up re-adjudication to a stable NMI verdict
    so the loop bound is exercised deterministically.
    """
    import app.main as main_mod

    def _fake_advance(state, *, pending_images=None):
        state["decision"] = DecisionOutput(
            decision=DecisionVerdict.NEEDS_MORE_INFO,
            component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            confidence=0.0,
            rationale="still needs a guided on-screen test-pattern photo",
            missing_or_blocking=["guided_test_pattern (DIAGNOSTIC_CAPTURE)"],
            policy_basis=[],
            as_of_date=state.get("as_of_date") or "2026-06-23",
        )
        return state

    monkeypatch.setattr(main_mod, "advance_claim", _fake_advance)


def _force_intake_nmi_advance(monkeypatch):
    """Monkeypatch advance_claim to render a TEXT-COMPLETABLE intake NMI.

    The missing reason ("describe the issue / component") is satisfiable by a text
    reply, so the loop bound must NOT escalate it — it must flow to adjudication so
    the customer's new text is actually processed (Codex MAJOR).
    """
    import app.main as main_mod

    def _fake_advance(state, *, pending_images=None):
        state["decision"] = DecisionOutput(
            decision=DecisionVerdict.NEEDS_MORE_INFO,
            component=ComponentEnum.UNKNOWN,
            confidence=0.0,
            rationale="describe the issue / component",
            missing_or_blocking=["describe the issue / component"],
            policy_basis=[],
            as_of_date=state.get("as_of_date") or "2026-06-23",
        )
        return state

    monkeypatch.setattr(main_mod, "advance_claim", _fake_advance)


def test_nmi_loop_does_not_escalate_text_completable_ask(api_client, monkeypatch):
    """A TEXT-COMPLETABLE intake NMI must NOT be escalated by the loop bound (Codex
    MAJOR). The bound is scoped to visual/diagnostic asks a text reply cannot satisfy,
    so an intake "describe the issue" ask keeps flowing to adjudication — the new text
    is processed every turn instead of being pre-emptively escalated."""
    import app.main as main_mod

    _force_intake_nmi_advance(monkeypatch)
    claim_id = _seed_nmi_structured_claim(api_client)

    last = None
    for _ in range(main_mod._NMI_REPROMPT_LIMIT + 2):
        resp = api_client.post(f"/claims/{claim_id}/messages", json={"content": "it is the screen"})
        assert resp.status_code == 200, resp.text
        last = resp.json()

    assert last["decision"]["decision"] == "NEEDS_MORE_INFO", (
        f"a text-completable NMI must not be stall-escalated, got {last['decision']['decision']}"
    )
    assert last["decision"].get("escalation_reason") != "needs_more_info_stall"


def test_is_text_completable_block_real_labels():
    """Regression lock (Codex MAJOR): the loop-bound allowlist must classify the ACTUAL
    NMI label strings the orchestrator/engine emit. Text-completable intake asks → True
    (flow to adjudication, never stall-escalated); visual / objective-predicate / internal
    asks a text reply can NEVER satisfy → False (bounded → escalate after the stall limit).

    This guarantees no real text-completable label is silently stall-escalated, AND that
    the objective-predicate label is NOT mistaken for text-completable — broadening a token
    to bare "component" would flip that last assertion and re-open the loop this bound kills.
    """
    from app.main import _is_text_completable_block

    # Text-completable intake asks the orchestrator actually emits — must NOT be bounded.
    assert _is_text_completable_block(
        ["classified_issue (component + symptom required)"]
    ) is True
    assert _is_text_completable_block(
        ["classified_issue.component and classified_issue.symptom required"]
    ) is True

    # Asks a text reply can NEVER satisfy — MUST be bounded (so: not text-completable).
    assert _is_text_completable_block(
        ["identifiable device photo (component was 'unknown')"]
    ) is False
    assert _is_text_completable_block(
        ["component-specific evidence or predicate match"]
    ) is False  # objective predicate — the bare-"component" broadening hazard
    assert _is_text_completable_block(["policy clause for this claim aspect"]) is False
    assert _is_text_completable_block(
        ["image 'device_photo' blocked: needs_reupload / blurry"]
    ) is False
    # Empty / absent → fail-safe to bounded.
    assert _is_text_completable_block([]) is False
    assert _is_text_completable_block(None) is False


def test_nmi_loop_escalates_after_limit(api_client, monkeypatch):
    """After _NMI_REPROMPT_LIMIT consecutive text re-asks, the claim flips to ESCALATED
    with the deterministic stall bubble, and a further message is audit-only."""
    import app.main as main_mod

    _force_nmi_advance(monkeypatch)
    claim_id = _seed_nmi_structured_claim(api_client)

    # The seed already produced ONE NMI render. The limit is 3, so the count must
    # reach >= 3 BEFORE a message escalates. Send text messages; each re-renders NMI
    # (count: 2, 3) and the one that lands when count >= 3 escalates.
    last = None
    for _ in range(main_mod._NMI_REPROMPT_LIMIT + 2):
        resp = api_client.post(f"/claims/{claim_id}/messages", json={"content": "here is more text"})
        assert resp.status_code == 200, resp.text
        last = resp.json()
        if last["decision"]["decision"] == "ESCALATED":
            break

    assert last is not None
    assert last["decision"]["decision"] == "ESCALATED", (
        f"the NMI loop must terminate in ESCALATED, got {last['decision']['decision']}"
    )
    assert last["decision"]["escalation_reason"] == "needs_more_info_stall"
    # The deterministic stall bubble must be surfaced as the latest agent message.
    assert last["latest_agent_message"] == main_mod._NMI_STALL_ESCALATION_MESSAGE
    # Phase must be terminal (RESOLVED).
    assert last["phase"] == DialoguePhase.RESOLVED.value


def test_nmi_escalation_is_finalized_further_message_audit_only(api_client, monkeypatch):
    """Once escalated, a FURTHER message must be audit-only — no new decision, the
    finalized terminal view is returned (the loop is dead)."""
    import app.main as main_mod

    _force_nmi_advance(monkeypatch)
    claim_id = _seed_nmi_structured_claim(api_client)

    # Drive to ESCALATED.
    for _ in range(main_mod._NMI_REPROMPT_LIMIT + 2):
        resp = api_client.post(f"/claims/{claim_id}/messages", json={"content": "more"})
        assert resp.status_code == 200, resp.text
        if resp.json()["decision"]["decision"] == "ESCALATED":
            break

    # Count DECISION_RENDERED events before the extra message.
    events_before = api_client.get(f"/claims/{claim_id}/events").json()["events"]
    renders_before = sum(1 for e in events_before if e["type"] == "decision_rendered")

    # A FURTHER message must NOT re-adjudicate (finalized verdict is immutable).
    resp = api_client.post(f"/claims/{claim_id}/messages", json={"content": "are you there?"})
    assert resp.status_code == 200, resp.text
    after = resp.json()
    assert after["decision"]["decision"] == "ESCALATED"

    events_after = api_client.get(f"/claims/{claim_id}/events").json()["events"]
    renders_after = sum(1 for e in events_after if e["type"] == "decision_rendered")
    assert renders_after == renders_before, (
        "a further message on a finalized ESCALATED claim must NOT add a DECISION_RENDERED"
    )
    # The user turn is still kept for audit.
    user_msgs = [e for e in events_after if e["type"] == "user_msg"]
    assert any("are you there?" in (e["payload"].get("content") or "") for e in user_msgs), (
        "the further user message must be kept in the audit log"
    )


# ---------------------------------------------------------------------------
# (c) CONCURRENCY (Codex round 2) — the escalation must be idempotent when two
# /messages race at the limit. _nmi_escalation_lock + an in-lock finalized recheck
# guarantee exactly ONE ESCALATED verdict is rendered (no duplicate DECISION_RENDERED).
# ---------------------------------------------------------------------------

def test_nmi_escalation_idempotent_under_concurrent_messages(api_client, monkeypatch):
    """Two concurrent POST /messages at the limit must render the ESCALATED verdict
    exactly ONCE (the lock + in-lock finalized recheck prevent a double render)."""
    from concurrent.futures import ThreadPoolExecutor

    import app.main as main_mod

    _force_nmi_advance(monkeypatch)
    claim_id = _seed_nmi_structured_claim(api_client)

    # Drive the claim to the brink: seed produced 1 NMI render; two more text messages
    # bring the trailing NMI count to _NMI_REPROMPT_LIMIT (3) WITHOUT yet escalating,
    # so the next two messages both observe NMI-at-limit and contend on the lock.
    for _ in range(main_mod._NMI_REPROMPT_LIMIT - 1):
        resp = api_client.post(f"/claims/{claim_id}/messages", json={"content": "more text"})
        assert resp.status_code == 200, resp.text
        assert resp.json()["decision"]["decision"] == "NEEDS_MORE_INFO"

    # Fire two messages concurrently — both see NMI + count >= limit.
    def _post(_i):
        return api_client.post(f"/claims/{claim_id}/messages", json={"content": "still here"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_post, range(2)))

    for r in results:
        assert r.status_code == 200, r.text
        assert r.json()["decision"]["decision"] == "ESCALATED"

    # Exactly ONE ESCALATED DECISION_RENDERED must exist (no concurrent double render).
    events = api_client.get(f"/claims/{claim_id}/events").json()["events"]
    escalated_renders = [
        e
        for e in events
        if e["type"] == "decision_rendered"
        and (e["payload"].get("decision") or {}).get("decision") == "ESCALATED"
    ]
    assert len(escalated_renders) == 1, (
        f"concurrent escalation must render ESCALATED exactly once, got {len(escalated_renders)}"
    )
