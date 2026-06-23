"""Tests for orchestrator.advance_claim — the conversational funnel.

advance_claim is a thin wrapper around the pure run_claim core. It adds only:
  a. ADVISORY slot-filling (classify_issue -> merge_issue) gated by has_user_text
     AND not-already-complete, so structured-input callers never hit the network.
  b. a cosmetic assistant turn (append_agent_turn) on every path.

The deterministic decide() engine remains the SOLE verdict authority. These tests
mock classify_issue + append_agent_turn AS IMPORTED INTO the orchestrator module
(monkeypatch.setattr(orch_mod, "classify_issue", ...)), matching the existing
convention used for author_adjudication_evidence in test_orchestrator.py.
"""

import math
import io
import pytest
from PIL import Image

from app.schemas.adjudication import (
    AdjudicationEvidence,
    DecisionOutput,
    PolicyBasisEntry,
)
from app.schemas.damage_report import (
    DamageReportBody,
    DamageReportOK,
    DamageCategories,
    Quality,
    Provenance,
    ReceiptOCR,
    SerialOCR,
)
from app.schemas.entitlement import EntitlementSnapshot
from app.schemas.enums import ComponentEnum, DecisionVerdict
from app.schemas.policy import PolicyResult
from app.schemas.state import ClaimState, Issue


# ---------------------------------------------------------------------------
# Shared helpers (mirrors test_orchestrator.py style)
# ---------------------------------------------------------------------------

EMBEDDING_DIM = 8


def _fake_embed(texts: list[str], *, batch_size: int = 100) -> list[list[float]]:
    """Deterministic embedder — unit vector per text hash (no OpenAI key needed)."""
    results: list[list[float]] = []
    for text in texts:
        seed = hash(text) & 0xFFFFFFFF
        vec = [(((seed >> i) & 1) * 2.0 - 1.0) for i in range(EMBEDDING_DIM)]
        mag = math.sqrt(sum(v * v for v in vec)) or 1.0
        results.append([v / mag for v in vec])
    return results


def _make_valid_jpeg(width: int = 300, height: int = 300) -> bytes:
    img = Image.new("RGB", (width, height))
    for x in range(width):
        for y in range(height):
            img.putpixel((x, y), (255 if (x + y) % 2 == 0 else 0,) * 3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _ok_damage_report(component: ComponentEnum) -> DamageReportOK:
    return DamageReportOK(
        status="ok",
        report=DamageReportBody(
            image_type="device_photo",
            detected_component=component,
            damage_categories=DamageCategories(),
            dead_pixel_count=None,
            receipt_ocr=ReceiptOCR(),
            serial_ocr=SerialOCR(),
            quality=Quality(),
            overall_confidence=0.9,
            provenance=Provenance(),
        ),
    )


def _canned_adjudication(component: ComponentEnum, clause_id: str, quoted_text: str) -> AdjudicationEvidence:
    return AdjudicationEvidence(
        component=component,
        rationale="Material defect confirmed by visual inspection.",
        recommended_action="APPROVED",
        policy_basis=[
            PolicyBasisEntry(
                clause_id=clause_id,
                quoted_text=quoted_text,
                applied_as="coverage",
            )
        ],
        evidence_summary="Component defect within warranty window.",
        contradictions=[],
    )


def _ok_snapshot(serial: str) -> EntitlementSnapshot:
    return EntitlementSnapshot(
        entitlement_id="ent-adv",
        serial=serial,
        source_status="ok",
        activation_date="2025-01-01",
        manufacture_date="2024-11-01",
        warranty_end="2027-01-01",
        components_present=[ComponentEnum.LED_DISPLAY_TOUCHSCREEN, ComponentEnum.MAIN_LOGIC_BOARD],
        snapshot_version="snap-2026-01",
    )


# ---------------------------------------------------------------------------
# RAG fixture: real Chroma in tmp dir, fake embedder, low abstain threshold
# ---------------------------------------------------------------------------

@pytest.fixture()
def rag_env(tmp_path, monkeypatch):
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

    import importlib
    import app.rag.indexer as idx_mod
    import app.rag.retriever as ret_mod
    importlib.reload(idx_mod)
    importlib.reload(ret_mod)

    idx_mod.build_index(force=True)

    return fake_settings


# ---------------------------------------------------------------------------
# Test 1 — text-only transcript, no classified_issue:
#          classify_issue IS called, result merged, run_claim proceeds.
# ---------------------------------------------------------------------------

def test_advance_text_only_calls_classify_and_merges(rag_env, monkeypatch):
    """A free-text opening with no classified_issue triggers advisory slot-filling.

    classify_issue (as imported into the orchestrator module) must be called with
    the transcript, its confident result merged into classified_issue, and run_claim
    must then proceed past the INTAKE gate to a terminal DecisionOutput.
    """
    from app.agent import orchestrator as orch_mod
    import app.llm.openrouter_client as llm_mod

    component = ComponentEnum.LED_DISPLAY_TOUCHSCREEN

    # VLM seam: image validation succeeds
    ok_report = _ok_damage_report(component)

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        return ok_report

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    # Authoring seam: canned APPROVED-recommending evidence
    canned_evidence = _canned_adjudication(component, "comp.led_display_touchscreen", "Full replacement.")
    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned_evidence)

    # Spy classify_issue (as imported into the orchestrator module)
    classify_calls: list = []

    def spy_classify_issue(transcript):
        classify_calls.append(transcript)
        return Issue(component=component, symptom="cracked screen")

    monkeypatch.setattr(orch_mod, "classify_issue", spy_classify_issue)

    # Spy append_agent_turn so this test does not depend on the composer/LLM
    append_calls: list = []

    def spy_append_agent_turn(state):
        append_calls.append(state)

    monkeypatch.setattr(orch_mod, "append_agent_turn", spy_append_agent_turn)

    state: ClaimState = {
        "claim_id": "claim-adv-text-only",
        "transcript": [{"role": "user", "content": "my charger screen is cracked"}],
        "entitlement_snapshot": _ok_snapshot("SN-ADV-001"),
        "validator_reports": [],
        "contradictions": [],
    }

    result = orch_mod.advance_claim(state, pending_images=[(_make_valid_jpeg(), "device_photo")])

    # classify_issue WAS called exactly once with the transcript
    assert len(classify_calls) == 1, "classify_issue must be called for free-text intake"
    assert classify_calls[0] == state["transcript"]

    # Result was merged into classified_issue
    merged = result.get("classified_issue")
    assert merged is not None
    assert merged["component"] == component
    assert merged["symptom"] == "cracked screen"

    # run_claim proceeded to a real terminal decision (past the INTAKE gate)
    decision = result.get("decision")
    assert decision is not None
    assert isinstance(decision, DecisionOutput)
    assert decision.decision != DecisionVerdict.NEEDS_MORE_INFO, (
        f"INTAKE gate should have cleared after slot-fill; got {decision.decision}"
    )


# ---------------------------------------------------------------------------
# Test 2 — classified_issue already complete + NO user text:
#          classify_issue must NOT be called (guard protects existing suite).
# ---------------------------------------------------------------------------

def test_advance_complete_issue_no_user_text_skips_classify(rag_env, monkeypatch):
    """The structured-input path (complete issue, no user text) must NOT hit the
    network. classify_issue must NOT be called — this is the property that keeps
    the existing run_claim/test_api suites hermetic.
    """
    from app.agent import orchestrator as orch_mod
    import app.llm.openrouter_client as llm_mod

    component = ComponentEnum.MAIN_LOGIC_BOARD

    ok_report = _ok_damage_report(component)

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        return ok_report

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    canned_evidence = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")
    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned_evidence)

    # classify_issue must NOT be called — make it explode if it is.
    def exploding_classify_issue(transcript):
        raise AssertionError("classify_issue must NOT be called for a complete structured issue")

    monkeypatch.setattr(orch_mod, "classify_issue", exploding_classify_issue)

    # Neutralise append_agent_turn (composer) so we isolate the guard behaviour.
    monkeypatch.setattr(orch_mod, "append_agent_turn", lambda state: None)

    state: ClaimState = {
        "claim_id": "claim-adv-structured",
        # No transcript / no user text at all
        "classified_issue": Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="board_failure",
            claimed_cause="material defect",
        ),
        "entitlement_snapshot": _ok_snapshot("SN-ADV-002"),
        "validator_reports": [],
        "contradictions": [],
    }

    # Must not raise (which would mean classify_issue was wrongly called)
    result = orch_mod.advance_claim(state, pending_images=[(_make_valid_jpeg(), "device_photo")])

    decision = result.get("decision")
    assert decision is not None
    assert isinstance(decision, DecisionOutput)
    # Issue was already complete, so it survives unchanged
    assert result["classified_issue"]["component"] == ComponentEnum.MAIN_LOGIC_BOARD
    assert result["classified_issue"]["symptom"] == "board_failure"


# ---------------------------------------------------------------------------
# Test 3 — append_agent_turn invoked exactly once and assistant turn present.
# ---------------------------------------------------------------------------

def test_advance_appends_agent_turn_once(monkeypatch):
    """append_agent_turn (as imported into the orchestrator module) is invoked
    exactly once on every path, and an assistant turn is present afterwards.

    Uses the INTAKE short-circuit path (no classified_issue, no user text) so no
    network is touched: classify_issue is guarded out, run_claim short-circuits at
    INTAKE, and append_agent_turn runs once.
    """
    from app.agent import orchestrator as orch_mod

    # classify_issue must not be called on this path (no user text) — guard it.
    monkeypatch.setattr(
        orch_mod,
        "classify_issue",
        lambda t: (_ for _ in ()).throw(AssertionError("classify_issue must not run without user text")),
    )

    # Spy append_agent_turn: count calls and append a real assistant turn.
    append_calls: list = []

    def spy_append_agent_turn(state):
        append_calls.append(state)
        if "transcript" not in state or state["transcript"] is None:
            state["transcript"] = []
        state["transcript"].append({"role": "assistant", "content": "spy turn"})

    monkeypatch.setattr(orch_mod, "append_agent_turn", spy_append_agent_turn)

    state: ClaimState = {
        "claim_id": "claim-adv-append-once",
        # No classified_issue, no transcript -> run_claim short-circuits at INTAKE
        "validator_reports": [],
        "contradictions": [],
    }

    result = orch_mod.advance_claim(state, pending_images=None)

    # append_agent_turn invoked exactly once
    assert len(append_calls) == 1, f"append_agent_turn must be called once, got {len(append_calls)}"

    # An assistant turn is present in the transcript
    transcript = result.get("transcript") or []
    assistant_turns = [t for t in transcript if t.get("role") == "assistant"]
    assert len(assistant_turns) == 1, f"exactly one assistant turn expected, got {len(assistant_turns)}"
    assert assistant_turns[0]["content"] == "spy turn"

    # The decision is still the engine's (NEEDS_MORE_INFO at the INTAKE gate)
    decision = result.get("decision")
    assert decision is not None
    assert isinstance(decision, DecisionOutput)
    assert decision.decision == DecisionVerdict.NEEDS_MORE_INFO


# ---------------------------------------------------------------------------
# Test 4 — incomplete classified_issue + user text triggers slot-fill too.
# ---------------------------------------------------------------------------

def test_advance_incomplete_issue_with_user_text_calls_classify(rag_env, monkeypatch):
    """An incomplete classified_issue (e.g. UNKNOWN component) plus user text must
    still trigger classify_issue, with the result merged (no-clobber semantics)."""
    from app.agent import orchestrator as orch_mod
    import app.llm.openrouter_client as llm_mod

    component = ComponentEnum.LED_DISPLAY_TOUCHSCREEN

    ok_report = _ok_damage_report(component)

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        return ok_report

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    canned_evidence = _canned_adjudication(component, "comp.led_display_touchscreen", "Full replacement.")
    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned_evidence)

    classify_calls: list = []

    def spy_classify_issue(transcript):
        classify_calls.append(transcript)
        # The new turn resolves the component
        return Issue(component=component, symptom="cracked screen")

    monkeypatch.setattr(orch_mod, "classify_issue", spy_classify_issue)
    monkeypatch.setattr(orch_mod, "append_agent_turn", lambda state: None)

    state: ClaimState = {
        "claim_id": "claim-adv-incomplete",
        "transcript": [{"role": "user", "content": "it's the screen, it's cracked"}],
        "classified_issue": Issue(component=ComponentEnum.UNKNOWN, symptom=""),
        "entitlement_snapshot": _ok_snapshot("SN-ADV-004"),
        "validator_reports": [],
        "contradictions": [],
    }

    result = orch_mod.advance_claim(state, pending_images=[(_make_valid_jpeg(), "device_photo")])

    assert len(classify_calls) == 1, "classify_issue must run for an incomplete issue with user text"
    merged = result["classified_issue"]
    assert merged["component"] == component
    assert merged["symptom"] == "cracked screen"


# ---------------------------------------------------------------------------
# Test 5 — whitespace-only symptom routes to NEEDS_MORE_INFO at INTAKE (BLOCKER)
# ---------------------------------------------------------------------------

def test_advance_whitespace_symptom_stays_at_intake(monkeypatch):
    """A structured claim with symptom='   ' (whitespace) must not advance past INTAKE.

    Whitespace-only symptom is treated as missing (fail-closed §0.7 / slot-fill
    merge integrity). The INTAKE gate must route to NEEDS_MORE_INFO regardless of
    whether the component is confident.
    """
    from app.agent import orchestrator as orch_mod
    from app.schemas.enums import DecisionVerdict

    # classify_issue must NOT be called (no user text in transcript)
    monkeypatch.setattr(
        orch_mod,
        "classify_issue",
        lambda t: (_ for _ in ()).throw(AssertionError("classify_issue must not run here")),
    )

    # Neutralise append_agent_turn so the test is hermetic
    monkeypatch.setattr(orch_mod, "append_agent_turn", lambda state: None)

    state = {
        "claim_id": "claim-whitespace-symptom",
        # Whitespace-only symptom — must be treated as missing at the INTAKE gate
        "classified_issue": {
            "component": ComponentEnum.BATTERY,
            "symptom": "   ",
        },
        "validator_reports": [],
        "contradictions": [],
    }

    result = orch_mod.advance_claim(state, pending_images=None)

    decision = result.get("decision")
    assert decision is not None
    assert decision.decision == DecisionVerdict.NEEDS_MORE_INFO, (
        f"whitespace symptom must stay at INTAKE (NEEDS_MORE_INFO), got {decision.decision}"
    )
