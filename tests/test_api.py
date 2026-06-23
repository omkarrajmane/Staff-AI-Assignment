"""FastAPI handler tests (TDD-first, brief-F mandate).

TestClient integration tests: real orchestrator, real RAG (fake embedder, temp Chroma),
LLM seams mocked:
  - app.agent.orchestrator.author_adjudication_evidence  (authoring seam)
  - app.llm.openrouter_client.complete_with_repair        (VLM seam)
  - app.llm.embeddings.embed                             (fake deterministic)

Fixture builds the real Chroma index BEFORE constructing TestClient.

Acceptance tests:
  1. /healthz regression — still returns 200 {"status":"ok", ...}
  2. Happy path — POST /claims -> POST /claims/{id}/images -> GET /claims/{id} → APPROVED
  3. Registry-unavailable / no entitlement — POST /claims → ESCALATED
  4. Abstain → NEEDS_MORE_INFO
  5. Image upload: dark image → image_status == "needs_reupload" (no crash)
  6. 404s on unknown claim id (messages / images / GET)
  7. F4 (lightning + surge-protector proof via API):
     a. present=true → APPROVED
     b. present=false → DENIED
     c. omitted/present=null → ESCALATED
"""

import importlib
import io
import math

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.schemas.adjudication import (
    AdjudicationEvidence,
    PolicyBasisEntry,
)
from app.schemas.damage_report import (
    DamageCategories,
    DamageFinding,
    DamageReportBody,
    DamageReportNeedsReupload,
    DamageReportOK,
    Provenance,
    Quality,
    ReceiptOCR,
    SerialOCR,
)
from app.schemas.enums import ComponentEnum
from app.schemas.policy import PolicyResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

EMBEDDING_DIM = 8


def _fake_embed(texts: list[str], *, batch_size: int = 100) -> list[list[float]]:
    """Deterministic embedder — unit vector per text hash (no OpenAI key)."""
    results: list[list[float]] = []
    for text in texts:
        seed = hash(text) & 0xFFFFFFFF
        vec = [(((seed >> i) & 1) * 2.0 - 1.0) for i in range(EMBEDDING_DIM)]
        mag = math.sqrt(sum(v * v for v in vec)) or 1.0
        results.append([v / mag for v in vec])
    return results


def _make_valid_jpeg(width: int = 300, height: int = 300) -> bytes:
    """Build a valid JPEG with enough variance to pass the quality gate."""
    img = Image.new("RGB", (width, height))
    for x in range(width):
        for y in range(height):
            img.putpixel((x, y), (255 if (x + y) % 2 == 0 else 0,) * 3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_dark_jpeg(width: int = 300, height: int = 300) -> bytes:
    """Build a very dark JPEG that will fail the brightness quality gate."""
    img = Image.new("RGB", (width, height), color=(2, 2, 2))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _ok_damage_report(component: ComponentEnum) -> DamageReportOK:
    """Build a minimal DamageReportOK for the given component."""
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


def _canned_adjudication(
    component: ComponentEnum, clause_id: str, quoted_text: str
) -> AdjudicationEvidence:
    """Return canned AdjudicationEvidence for monkeypatching the authoring seam."""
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


# ---------------------------------------------------------------------------
# Core fixture: patch embedder + chroma, build real index, return TestClient
# ---------------------------------------------------------------------------

@pytest.fixture()
def api_client(tmp_path, monkeypatch):
    """Build a real Chroma index with a fake embedder, then yield a TestClient.

    The index is built BEFORE the TestClient is constructed so that retrieval
    works deterministically in tests without any real API keys.
    """
    # 1. Patch embedder
    import app.llm.embeddings as emb_mod
    monkeypatch.setattr(emb_mod, "embed", _fake_embed)

    # 2. Override settings: tmp chroma dir + zero abstain threshold + fake key
    import app.config as cfg_mod
    from app.config import Settings

    fake_settings = Settings(
        openai_api_key="test",
        chroma_dir=str(tmp_path / "chroma"),
        rag_abstain_threshold=0.0,  # low so on-target queries don't abstain
    )
    monkeypatch.setattr(cfg_mod, "get_settings", lambda: fake_settings)
    try:
        cfg_mod.get_settings.cache_clear()
    except AttributeError:
        pass

    # 3. Reload RAG modules so they pick up the patched settings + embedder
    import app.rag.indexer as idx_mod
    import app.rag.retriever as ret_mod
    importlib.reload(idx_mod)
    importlib.reload(ret_mod)

    # 4. Build real index (before TestClient, so retrieval works in tests)
    idx_mod.build_index(force=True)

    # 5. Import app.main AFTER patching so the lifespan hook uses patched settings
    import app.main as main_mod
    importlib.reload(main_mod)

    # 5b. HERMETICITY: advance_claim funnels through append_agent_turn ->
    # compose_agent_message -> llm.chat, which the per-test mocks do NOT cover.
    # Stub the composer for ALL API tests so the conversational turn never hits
    # the network. This keeps every existing (and new) API test network-free.
    import app.agent.converse as converse_mod
    monkeypatch.setattr(converse_mod, "compose_agent_message", lambda state: "stub-agent-msg")

    # 5c. WORKER STATE: the app lifespan now owns the async adjudication worker
    # (Stage 6). Its module-level queue/task are bound to whatever event loop runs
    # the lifespan; because that state is global it would otherwise leak a queue
    # bound to a previous test's (now-closed) loop into the next TestClient. Reset
    # it before AND after each test so every TestClient builds a fresh queue on its
    # own loop.
    import app.worker.processor as worker_mod

    def _reset_worker_state() -> None:
        worker_mod._in_flight.clear()
        worker_mod._queue = None
        worker_mod._worker_task = None

    _reset_worker_state()

    # 6. Yield TestClient (lifespan runs: best-effort build_index, which is a no-op here)
    with TestClient(main_mod.app) as client:
        yield client

    _reset_worker_state()


# ---------------------------------------------------------------------------
# Test 1 — /healthz regression guard
# ---------------------------------------------------------------------------

def test_healthz(api_client):
    """/healthz must return 200 with status=ok regardless of any other state."""
    resp = api_client.get("/healthz")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "models" in data


# ---------------------------------------------------------------------------
# Test 2 — happy path: POST /claims → POST /images → GET → APPROVED
# ---------------------------------------------------------------------------

def test_happy_path_approved(api_client, monkeypatch):
    """
    Scenario: valid entitlement (source_status=ok, in-window), one device photo (OK),
    main_logic_board material defect; author_adjudication_evidence returns canned evidence.
    Expected: GET /claims/{id} → decision.decision == "APPROVED".
    """
    component = ComponentEnum.MAIN_LOGIC_BOARD
    quoted_text = "Full replacement."

    # Mock VLM seam
    ok_report = _ok_damage_report(component)

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        return ok_report

    import app.llm.openrouter_client as llm_mod
    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    # Mock authoring seam
    canned_evidence = _canned_adjudication(component, "comp.main_logic_board", quoted_text)

    def fake_author(state, retrieved_policy):
        return canned_evidence

    import app.agent.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", fake_author)

    # POST /claims — create with valid entitlement
    create_body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "claimed_cause": "material defect",
        "entitlement": {
            "entitlement_id": "ent-api-001",
            "serial": "SN-API-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "components_present": ["main_logic_board"],
            "snapshot_version": "snap-2026-01",
        },
    }
    resp = api_client.post("/claims", json=create_body)
    assert resp.status_code == 200, f"POST /claims failed: {resp.text}"
    data = resp.json()
    assert "claim_id" in data
    claim_id = data["claim_id"]
    assert "stage" in data

    # POST /claims/{id}/images — upload a valid image
    image_bytes = _make_valid_jpeg()
    resp = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("photo.jpg", image_bytes, "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert resp.status_code == 200, f"POST /claims/{claim_id}/images failed: {resp.text}"
    img_data = resp.json()
    assert img_data["image_status"] == "ok", f"Expected image_status=ok, got: {img_data}"

    # GET /claims/{id} — verify APPROVED decision
    resp = api_client.get(f"/claims/{claim_id}")
    assert resp.status_code == 200, f"GET /claims/{claim_id} failed: {resp.text}"
    view = resp.json()
    assert view["claim_id"] == claim_id
    decision = view.get("decision")
    assert decision is not None, "decision must not be null after happy path"
    assert decision["decision"] == "APPROVED", (
        f"Expected APPROVED, got {decision['decision']}; rationale: {decision.get('rationale')}"
    )


# ---------------------------------------------------------------------------
# Test 3 — no entitlement → ESCALATED (registry-first fail-closed)
# ---------------------------------------------------------------------------

def test_no_entitlement_escalated(api_client):
    """POST /claims without an entitlement → orchestrator returns ESCALATED."""
    create_body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
    }
    resp = api_client.post("/claims", json=create_body)
    assert resp.status_code == 200, f"POST /claims should not crash: {resp.text}"
    data = resp.json()
    decision = data.get("decision")
    assert decision is not None, "decision must be set when no entitlement"
    assert decision["decision"] == "ESCALATED", (
        f"Expected ESCALATED (registry-first), got {decision['decision']}"
    )


def test_entitlement_source_unavailable_escalated(api_client):
    """POST /claims with source_status=unavailable → ESCALATED."""
    create_body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-down-001",
            "serial": "SN-DOWN-001",
            "source_status": "unavailable",
        },
    }
    resp = api_client.post("/claims", json=create_body)
    assert resp.status_code == 200
    data = resp.json()
    decision = data.get("decision")
    assert decision is not None
    assert decision["decision"] == "ESCALATED"


# ---------------------------------------------------------------------------
# Test 4 — genuine abstain → ESCALATED (fail-closed §4.5/§0.7)
# ---------------------------------------------------------------------------

def test_abstain_escalated(api_client, monkeypatch):
    """Force retriever to abstain → decision == ESCALATED.

    Policy change: a GENUINE abstain (no clause clears τ) is now fail-closed to human
    review through the full API path, NOT NEEDS_MORE_INFO. With per-aspect MAX scoring
    a real claim's on-target clause clears τ; a forced abstain models the
    truly-unmatchable case, which must route to a human (ESCALATED, FINALIZED).
    """
    # Mock VLM to return OK so image validation passes
    component = ComponentEnum.MAIN_LOGIC_BOARD
    ok_report = _ok_damage_report(component)

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        return ok_report

    import app.llm.openrouter_client as llm_mod
    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    # Force retriever to abstain
    def fake_retrieve_policy(query_aspects, components):
        return PolicyResult(clauses=[], max_score=0.0, abstain=True)

    import app.rag.retriever as ret_mod
    monkeypatch.setattr(ret_mod, "retrieve_policy", fake_retrieve_policy)

    import app.agent.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "retrieve_policy", fake_retrieve_policy)

    create_body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-abstain-001",
            "serial": "SN-ABSTAIN-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "snapshot_version": "snap-2026-01",
        },
    }
    resp = api_client.post("/claims", json=create_body)
    assert resp.status_code == 200
    data = resp.json()
    claim_id = data["claim_id"]

    # Upload image so IMAGE_VALIDATION stage proceeds
    image_bytes = _make_valid_jpeg()
    resp = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("photo.jpg", image_bytes, "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert resp.status_code == 200

    # Now GET to see final decision — should be ESCALATED due to genuine abstain
    resp = api_client.get(f"/claims/{claim_id}")
    assert resp.status_code == 200
    view = resp.json()
    decision = view.get("decision")
    assert decision is not None
    assert decision["decision"] == "ESCALATED", (
        f"Expected ESCALATED (genuine abstain → human review), got {decision['decision']}"
    )


# ---------------------------------------------------------------------------
# Test 4b — ASYNC-WORKER abstain → ESCALATED is TERMINAL on follow-up (Codex MINOR)
#
# Test 4 proves the INLINE/structured path. This proves the OTHER path: a pure-chat
# claim adjudicated by worker.process_claim() with a genuine abstain resolves
# ESCALATED (a FINALIZED verdict), and a later follow-up message must NOT
# re-adjudicate — the finalized guard covers the async-worker path too, so the
# NEEDS_MORE_INFO loop cannot reopen via the worker path either.
# ---------------------------------------------------------------------------

def test_async_worker_abstain_escalated_is_terminal_on_followup(api_client, monkeypatch):
    """Pure-chat claim → worker.process_claim() with retriever abstain → ESCALATED;
    a follow-up message does NOT append a second DECISION_RENDERED (terminal)."""
    import app.agent.orchestrator as orch_mod
    import app.rag.retriever as ret_mod
    import app.worker.processor as worker
    from app.persistence.event_store import append_event
    from app.schemas.dialogue import EventType, SlotRecord
    from app.schemas.entitlement import EntitlementSnapshot

    # Force a genuine abstain (no clause clears tau) on the core's retriever.
    def fake_retrieve_policy(query_aspects, components):
        return PolicyResult(clauses=[], max_score=0.0, abstain=True)

    monkeypatch.setattr(ret_mod, "retrieve_policy", fake_retrieve_policy)
    monkeypatch.setattr(orch_mod, "retrieve_policy", fake_retrieve_policy)
    # Keep the worker's verdict-bubble composer network-free (its bound reference is
    # the real one; the api_client stub only patches the converse module attribute).
    monkeypatch.setattr(
        worker, "compose_agent_message",
        lambda state: f"{state['decision'].decision.value.upper()} — outcome.",
        raising=False,
    )

    # Seed a pure-chat claim in PROCESSING with an OK entitlement so process_claim
    # trusts the snapshot and reaches POLICY_LOOKUP, where the abstain fires.
    claim_id = "worker-abstain-terminal-1"
    append_event(claim_id, EventType.CLAIM_OPENED, {"as_of": "2026-06-23"})
    slot_record = SlotRecord(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        symptom="black dots appeared",
        order_id="ORD-WORKER-1",
        photo_count=1,
    )
    append_event(
        claim_id,
        EventType.SLOTS_EXTRACTED,
        {"slot_record": slot_record.model_dump(), "current_slot": None, "nonprogress_count": 0},
    )
    append_event(
        claim_id,
        EventType.ENTITLEMENT_RESOLVED,
        {
            "snapshot": EntitlementSnapshot(
                entitlement_id="ENT-W1", serial="SN-W1", source_status="ok"
            ).model_dump(),
            "source_status": "ok",
        },
    )
    append_event(claim_id, EventType.PROCESSING_ENQUEUED, {})
    append_event(
        claim_id,
        EventType.PHASE_TRANSITION,
        {"from": "ready", "to": "processing", "reason": None},
    )

    def _decision_events() -> list:
        events = api_client.get(f"/claims/{claim_id}/events").json()["events"]
        return [e for e in events if e["type"] == "decision_rendered"]

    # The async worker adjudicates: genuine abstain → fail-closed ESCALATED.
    worker.process_claim(claim_id)

    rendered = _decision_events()
    assert len(rendered) == 1, f"worker must render exactly one decision, got {len(rendered)}"
    assert rendered[0]["payload"]["decision"]["decision"] == "ESCALATED", (
        "a genuine abstain on the worker path must fail closed to ESCALATED"
    )

    # A follow-up message must hit the finalized guard — NO re-adjudication.
    resp = api_client.post(f"/claims/{claim_id}/messages", json={"content": "any update?"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["decision"]["decision"] == "ESCALATED", "verdict must stay ESCALATED"
    assert len(_decision_events()) == 1, (
        "a follow-up on a finalized ESCALATED worker claim must NOT re-adjudicate"
    )


# ---------------------------------------------------------------------------
# Test 5 — image upload: dark image → image_status == "needs_reupload" (no crash)
# ---------------------------------------------------------------------------

def test_image_upload_dark_needs_reupload(api_client, monkeypatch):
    """POST /claims/{id}/images with a too-dark image → image_status == needs_reupload."""
    # Mock LLM seams so POST /claims doesn't reach the network
    component = ComponentEnum.MAIN_LOGIC_BOARD
    canned_evidence = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")

    import app.agent.orchestrator as orch_mod
    import app.llm.openrouter_client as llm_mod

    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned_evidence)
    monkeypatch.setattr(
        llm_mod,
        "complete_with_repair",
        lambda messages, validate, *, vision=False, smart=False, max_repairs=2: _ok_damage_report(component),
    )

    # Create a claim first
    create_body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-dark-001",
            "serial": "SN-DARK-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "snapshot_version": "snap-2026-01",
        },
    }
    resp = api_client.post("/claims", json=create_body)
    assert resp.status_code == 200
    claim_id = resp.json()["claim_id"]

    # Upload a dark image — quality gate in validator returns needs_reupload
    dark_bytes = _make_dark_jpeg()
    resp = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("dark.jpg", dark_bytes, "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert resp.status_code == 200, f"Dark image upload must not crash: {resp.text}"
    data = resp.json()
    assert data["image_status"] == "needs_reupload", (
        f"Expected needs_reupload for dark image, got {data['image_status']}"
    )
    assert "error_reason" in data


# ---------------------------------------------------------------------------
# Test 6 — 404s on unknown claim id
# ---------------------------------------------------------------------------

def test_404_get_unknown_claim(api_client):
    """GET /claims/{unknown} → 404."""
    resp = api_client.get("/claims/does-not-exist-zzz")
    assert resp.status_code == 404


def test_404_messages_unknown_claim(api_client):
    """POST /claims/{unknown}/messages → 404."""
    resp = api_client.post(
        "/claims/does-not-exist-zzz/messages",
        json={"content": "hello"},
    )
    assert resp.status_code == 404


def test_404_images_unknown_claim(api_client):
    """POST /claims/{unknown}/images → 404."""
    image_bytes = _make_valid_jpeg()
    resp = api_client.post(
        "/claims/does-not-exist-zzz/images",
        files={"file": ("photo.jpg", image_bytes, "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Test 7 — POST /claims/{id}/messages advances the claim
# ---------------------------------------------------------------------------

def test_messages_endpoint_advances_claim(api_client, monkeypatch):
    """POST /claims/{id}/messages appends message and re-runs claim; returns updated view."""
    # Mock LLM seams so neither create nor message POST hits the network
    component = ComponentEnum.MAIN_LOGIC_BOARD
    canned_evidence = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")

    import app.agent.orchestrator as orch_mod
    import app.llm.openrouter_client as llm_mod

    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned_evidence)
    monkeypatch.setattr(
        llm_mod,
        "complete_with_repair",
        lambda messages, validate, *, vision=False, smart=False, max_repairs=2: _ok_damage_report(component),
    )

    create_body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-msg-001",
            "serial": "SN-MSG-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "snapshot_version": "snap-2026-01",
        },
    }
    resp = api_client.post("/claims", json=create_body)
    assert resp.status_code == 200
    claim_id = resp.json()["claim_id"]

    # Send a message
    resp = api_client.post(
        f"/claims/{claim_id}/messages",
        json={"content": "Can you please review my claim?"},
    )
    assert resp.status_code == 200, f"POST /messages failed: {resp.text}"
    data = resp.json()
    assert "claim_id" in data
    assert data["claim_id"] == claim_id
    assert "stage" in data


# ---------------------------------------------------------------------------
# Test 8 — F4: lightning + surge-protector proof via API (ARCHITECTURE.md §5.5)
#
# The env clause text must be a verbatim substring of the retrieved
# excl.environmental clause in the RAG corpus; use the exact text from the
# policy fixture (also used in test_decision.py / test_rag.py).
# ---------------------------------------------------------------------------

_ENV_CLAUSE_QUOTED = (
    'Damage caused by submersion in liquid, fire, or "Acts of God" '
    "(lightning strikes are only covered if an approved VoltEdge surge protector was used)."
)

_LIGHTNING_ENTITLEMENT_BASE = {
    "entitlement_id": "ent-lightning-001",
    "serial": "SN-LIGHTNING-001",
    "source_status": "ok",
    "activation_date": "2025-01-01",
    "manufacture_date": "2024-11-01",
    "warranty_end": "2027-01-01",
    "components_present": ["main_logic_board"],
    "snapshot_version": "snap-2026-01",
}


def _lightning_adjudication(component: ComponentEnum) -> "AdjudicationEvidence":
    """Canned evidence for lightning claims: cite excl.environmental as coverage."""
    return AdjudicationEvidence(
        component=component,
        rationale="Lightning strike with registry-proven approved surge protector.",
        recommended_action="APPROVED",
        policy_basis=[
            PolicyBasisEntry(
                clause_id="excl.environmental",
                quoted_text=_ENV_CLAUSE_QUOTED,
                applied_as="coverage",
            ),
            PolicyBasisEntry(
                clause_id="comp.main_logic_board",
                quoted_text="Full replacement.",
                applied_as="coverage",
            ),
        ],
        evidence_summary="Lightning claim with protector proof.",
        contradictions=[],
    )


def _setup_lightning_mocks(monkeypatch) -> None:
    """Patch VLM and authoring seams for lightning tests."""
    component = ComponentEnum.MAIN_LOGIC_BOARD

    import app.llm.openrouter_client as llm_mod
    monkeypatch.setattr(
        llm_mod,
        "complete_with_repair",
        lambda messages, validate, *, vision=False, smart=False, max_repairs=2: _ok_damage_report(component),
    )

    import app.agent.orchestrator as orch_mod
    monkeypatch.setattr(
        orch_mod,
        "author_adjudication_evidence",
        lambda state, retrieved_policy: _lightning_adjudication(component),
    )


def test_lightning_surge_protector_present_approved(api_client, monkeypatch):
    """F4a: lightning claim with approved_surge_protector.present=true → APPROVED.

    The API must accept approved_surge_protector in the entitlement body,
    map it into EntitlementSnapshot.approved_surge_protector, and the engine
    must gate on SurgeProtectorProof.present=True → fall-through → APPROVED.
    """
    _setup_lightning_mocks(monkeypatch)

    ent = {**_LIGHTNING_ENTITLEMENT_BASE, "approved_surge_protector": {"present": True, "serial": "SP-VE-001"}}
    body = {
        "component": "main_logic_board",
        "symptom": "surge_damage",
        "claimed_cause": "lightning strike",
        "entitlement": ent,
    }
    resp = api_client.post("/claims", json=body)
    assert resp.status_code == 200, f"POST /claims failed: {resp.text}"
    data = resp.json()
    decision = data.get("decision")
    assert decision is not None, "decision must be set for lightning+protector claim"
    assert decision["decision"] == "APPROVED", (
        f"F4a: expected APPROVED (lightning + registry-proven protector present), "
        f"got {decision['decision']}; rationale: {decision.get('rationale')}"
    )


def test_lightning_surge_protector_absent_denied(api_client, monkeypatch):
    """F4b: lightning claim with approved_surge_protector.present=false → DENIED.

    Registry-proven absent protector is an objective exclusion (G5 §5.5).
    """
    _setup_lightning_mocks(monkeypatch)

    ent = {**_LIGHTNING_ENTITLEMENT_BASE, "approved_surge_protector": {"present": False}}
    body = {
        "component": "main_logic_board",
        "symptom": "surge_damage",
        "claimed_cause": "lightning strike",
        "entitlement": ent,
    }
    resp = api_client.post("/claims", json=body)
    assert resp.status_code == 200, f"POST /claims failed: {resp.text}"
    data = resp.json()
    decision = data.get("decision")
    assert decision is not None, "decision must be set for lightning+no-protector claim"
    assert decision["decision"] == "DENIED", (
        f"F4b: expected DENIED (lightning + registry-proven protector absent), "
        f"got {decision['decision']}; rationale: {decision.get('rationale')}"
    )


def test_lightning_surge_protector_omitted_escalated(api_client, monkeypatch):
    """F4c: lightning claim with no approved_surge_protector field → ESCALATED.

    When the field is absent (or present=null), protector presence is not
    establishable from the registry → fail-closed → ESCALATED.
    """
    _setup_lightning_mocks(monkeypatch)

    # No approved_surge_protector key at all
    body = {
        "component": "main_logic_board",
        "symptom": "surge_damage",
        "claimed_cause": "lightning strike",
        "entitlement": _LIGHTNING_ENTITLEMENT_BASE,
    }
    resp = api_client.post("/claims", json=body)
    assert resp.status_code == 200, f"POST /claims failed: {resp.text}"
    data = resp.json()
    decision = data.get("decision")
    assert decision is not None, "decision must be set for lightning+unknown-protector claim"
    assert decision["decision"] == "ESCALATED", (
        f"F4c: expected ESCALATED (lightning + protector presence unknown/omitted), "
        f"got {decision['decision']}; rationale: {decision.get('rationale')}"
    )


# ---------------------------------------------------------------------------
# Test R4-M4 — arbitrary source_status must not crash; must fail closed
# ---------------------------------------------------------------------------

def test_invalid_source_status_does_not_500(api_client):
    """R4-M4: POST /claims with source_status='partial' (non-literal) must NOT return 500.

    An unsupported source_status value previously caused an uncaught Pydantic
    ValidationError inside the handler → HTTP 500. The fix must normalize
    unknown values to a non-'ok' status so the orchestrator fails closed
    (ESCALATED) rather than crashing.
    """
    body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-bad-status-001",
            "serial": "SN-BAD-001",
            "source_status": "partial",  # not in {"ok", "degraded", "unavailable"}
        },
    }
    resp = api_client.post("/claims", json=body)
    assert resp.status_code == 200, (
        f"R4-M4: invalid source_status must not crash the handler (got {resp.status_code}): {resp.text}"
    )
    data = resp.json()
    decision = data.get("decision")
    assert decision is not None, "R4-M4: decision must be set (fail-closed)"
    assert decision["decision"] == "ESCALATED", (
        f"R4-M4: unknown source_status must route to ESCALATED (fail-closed), "
        f"got {decision['decision']}"
    )


def test_alias_partial_source_status_escalated(api_client):
    """R4-M4b: 'partial' may be normalized to 'degraded' — registry degradation → ESCALATED."""
    body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-partial-001",
            "serial": "SN-PARTIAL-001",
            "source_status": "partial",
        },
    }
    resp = api_client.post("/claims", json=body)
    # Must not be a server error regardless of normalization path
    assert resp.status_code != 500, (
        f"R4-M4b: source_status='partial' must not crash the server"
    )
    data = resp.json()
    decision = data.get("decision")
    assert decision is not None
    assert decision["decision"] == "ESCALATED", (
        f"R4-M4b: degraded registry must route to ESCALATED, got {decision['decision']}"
    )


def test_gibberish_source_status_does_not_500(api_client):
    """R4-M4c: completely unknown source_status (e.g. 'xyzzy') must not 500."""
    body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-xyzzy-001",
            "serial": "SN-XYZZY-001",
            "source_status": "xyzzy",
        },
    }
    resp = api_client.post("/claims", json=body)
    assert resp.status_code == 200, (
        f"R4-M4c: gibberish source_status must not crash (got {resp.status_code}): {resp.text}"
    )
    data = resp.json()
    decision = data.get("decision")
    assert decision is not None
    assert decision["decision"] == "ESCALATED", (
        f"R4-M4c: unknown source_status must fail closed to ESCALATED, got {decision['decision']}"
    )


def test_valid_ok_source_status_proceeds(api_client, monkeypatch):
    """R4-M4d: source_status='ok' must still allow normal claim processing (regression guard)."""
    component = ComponentEnum.MAIN_LOGIC_BOARD
    canned_evidence = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")

    import app.agent.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned_evidence)

    body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-ok-r4-001",
            "serial": "SN-OK-R4-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "components_present": ["main_logic_board"],
            "snapshot_version": "snap-2026-01",
        },
    }
    resp = api_client.post("/claims", json=body)
    assert resp.status_code == 200, f"R4-M4d: source_status=ok must not crash: {resp.text}"
    data = resp.json()
    # ok status should not auto-escalate from status alone (may still need images etc)
    assert data.get("decision") is not None or data.get("stage") is not None, (
        "R4-M4d: claim must be created and have stage or decision"
    )


# ---------------------------------------------------------------------------
# Test — GET / serves the chat window HTML
# ---------------------------------------------------------------------------

def test_index_returns_html(api_client):
    """GET / must return 200 and serve HTML (the single-file chat window)."""
    resp = api_client.get("/")
    assert resp.status_code == 200, f"GET / failed: {resp.text}"
    assert "text/html" in resp.headers.get("content-type", "")
    assert "<html" in resp.text.lower()


# ---------------------------------------------------------------------------
# Test — message-only POST /claims (no component/symptom) uses classify_issue
# ---------------------------------------------------------------------------

def test_message_only_claim_uses_classify_issue(api_client, monkeypatch):
    """POST /claims with only `message` (no component/symptom) → advance_claim's
    slot-fill guard calls classify_issue to fill the issue from the transcript.

    We mock classify_issue to return a COMPLETE Issue so the claim advances past
    the INTAKE gate, and assert the mock was actually invoked.
    """
    from app.schemas.enums import ComponentEnum as _CE

    component = _CE.MAIN_LOGIC_BOARD
    canned_evidence = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")

    import app.agent.orchestrator as orch_mod
    import app.llm.openrouter_client as llm_mod

    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned_evidence)
    monkeypatch.setattr(
        llm_mod,
        "complete_with_repair",
        lambda messages, validate, *, vision=False, smart=False, max_repairs=2: _ok_damage_report(component),
    )

    classify_calls: list = []

    def fake_classify_issue(transcript):
        classify_calls.append(transcript)
        return {"component": component, "symptom": "board_failure"}

    monkeypatch.setattr(orch_mod, "classify_issue", fake_classify_issue)

    # No component/symptom — only an opening message describing the issue.
    body = {
        "message": "my main board is dead, nothing turns on",
        "entitlement": {
            "entitlement_id": "ent-msgonly-001",
            "serial": "SN-MSGONLY-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "components_present": ["main_logic_board"],
            "snapshot_version": "snap-2026-01",
        },
    }
    resp = api_client.post("/claims", json=body)
    assert resp.status_code == 200, f"message-only POST /claims failed: {resp.text}"
    data = resp.json()

    # classify_issue must have been used to fill the empty issue from the message.
    assert classify_calls, "classify_issue must be called for a message-only claim"
    # It must have received the transcript carrying the opening message.
    sent_transcript = classify_calls[0]
    assert any(t.get("role") == "user" for t in sent_transcript), (
        "classify_issue must receive the user transcript"
    )

    # The claim must advance PAST the INTAKE short-circuit. With the issue filled
    # by classify, the orchestrator reaches the DECISION stage (the no-photo
    # NEEDS_MORE_INFO here is a legitimate downstream verdict, NOT the INTAKE
    # short-circuit that an empty issue would have produced).
    assert data["stage"] == "DECISION", (
        f"claim should advance past INTAKE to DECISION once classify fills the issue, got stage={data['stage']!r}"
    )
    decision = data.get("decision")
    assert decision is not None, "decision must be set after classify fills the issue"


# ---------------------------------------------------------------------------
# Test — _claim_view exposes transcript + latest_agent_message
# ---------------------------------------------------------------------------

def test_claim_view_exposes_transcript_and_latest_agent_message(api_client, monkeypatch):
    """_claim_view must expose `transcript` and `latest_agent_message` keys.

    The api_client fixture stubs compose_agent_message → "stub-agent-msg", so the
    appended assistant turn surfaces deterministically as latest_agent_message.
    """
    component = ComponentEnum.MAIN_LOGIC_BOARD
    canned_evidence = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")

    import app.agent.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned_evidence)

    body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "message": "hello, my board failed",
        "entitlement": {
            "entitlement_id": "ent-view-001",
            "serial": "SN-VIEW-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "components_present": ["main_logic_board"],
            "snapshot_version": "snap-2026-01",
        },
    }
    resp = api_client.post("/claims", json=body)
    assert resp.status_code == 200, f"POST /claims failed: {resp.text}"
    data = resp.json()

    assert "transcript" in data, "_claim_view must expose 'transcript'"
    assert isinstance(data["transcript"], list)
    assert "latest_agent_message" in data, "_claim_view must expose 'latest_agent_message'"
    # The assistant turn (stubbed composer) must be reflected as latest_agent_message.
    assert data["latest_agent_message"] == "stub-agent-msg", (
        f"latest_agent_message must reflect the last assistant turn, got {data['latest_agent_message']!r}"
    )
    # transcript must contain both the user opening message and the assistant turn.
    roles = [t["role"] for t in data["transcript"]]
    assert "user" in roles and "assistant" in roles, f"transcript roles: {roles}"


# ---------------------------------------------------------------------------
# Test — MessageRequest field-alias: `message` accepted alongside `content`
# ---------------------------------------------------------------------------

def _create_claim_for_messages(api_client, monkeypatch) -> str:
    """Create a minimal claim and return its claim_id (shared by alias tests)."""
    component = ComponentEnum.MAIN_LOGIC_BOARD
    canned_evidence = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")

    import app.agent.orchestrator as orch_mod
    import app.llm.openrouter_client as llm_mod

    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned_evidence)
    monkeypatch.setattr(
        llm_mod,
        "complete_with_repair",
        lambda messages, validate, *, vision=False, smart=False, max_repairs=2: _ok_damage_report(component),
    )

    create_body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-alias-base-001",
            "serial": "SN-ALIAS-BASE-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "snapshot_version": "snap-2026-01",
        },
    }
    resp = api_client.post("/claims", json=create_body)
    assert resp.status_code == 200, f"claim creation failed: {resp.text}"
    return resp.json()["claim_id"]


def test_messages_content_field_still_works(api_client, monkeypatch):
    """Regression guard: `content` field on POST /claims/{id}/messages still returns 200."""
    claim_id = _create_claim_for_messages(api_client, monkeypatch)
    resp = api_client.post(
        f"/claims/{claim_id}/messages",
        json={"content": "Is my claim approved?"},
    )
    assert resp.status_code == 200, f"`content` field must still work: {resp.text}"
    data = resp.json()
    assert data["claim_id"] == claim_id
    assert "stage" in data


def test_messages_message_alias_works(api_client, monkeypatch):
    """New alias: `message` field is accepted and behaves equivalently to `content`."""
    claim_id = _create_claim_for_messages(api_client, monkeypatch)
    resp = api_client.post(
        f"/claims/{claim_id}/messages",
        json={"message": "What is the status of my claim?"},
    )
    assert resp.status_code == 200, f"`message` alias must be accepted (got 422 before fix): {resp.text}"
    data = resp.json()
    assert data["claim_id"] == claim_id
    # The user turn must have landed in the transcript.
    transcript = data.get("transcript") or []
    user_turns = [t for t in transcript if t.get("role") == "user"]
    assert any("What is the status" in (t.get("content") or "") for t in user_turns), (
        f"`message` value must appear in transcript as a user turn; transcript: {transcript}"
    )


def test_messages_neither_field_returns_422(api_client, monkeypatch):
    """Posting `{}` (neither content nor message) must return 422."""
    claim_id = _create_claim_for_messages(api_client, monkeypatch)
    resp = api_client.post(
        f"/claims/{claim_id}/messages",
        json={},
    )
    assert resp.status_code == 422, (
        f"Empty body must return 422 (missing required text), got {resp.status_code}: {resp.text}"
    )


def test_messages_content_wins_over_message(api_client, monkeypatch):
    """When both `content` and `message` are provided, `content` takes precedence."""
    claim_id = _create_claim_for_messages(api_client, monkeypatch)
    resp = api_client.post(
        f"/claims/{claim_id}/messages",
        json={"content": "content-value", "message": "message-value"},
    )
    assert resp.status_code == 200, f"both fields provided must return 200: {resp.text}"
    data = resp.json()
    transcript = data.get("transcript") or []
    user_turns = [t for t in transcript if t.get("role") == "user"]
    # `content` wins: "content-value" must appear, "message-value" must not be the stored text.
    assert any("content-value" in (t.get("content") or "") for t in user_turns), (
        f"`content` must win over `message`; transcript: {transcript}"
    )
    assert not any("message-value" in (t.get("content") or "") for t in user_turns), (
        f"`message` must be ignored when `content` is provided; transcript: {transcript}"
    )


# ---------------------------------------------------------------------------
# Test — MessageRequest schema edge cases: empty-string + explicit-null
# (locks the coalesce semantics at the schema layer — fast, no orchestrator run)
# ---------------------------------------------------------------------------

def test_message_request_empty_content_preserved():
    """`{"content": ""}` validates (backward-compat: old `content: str` accepted "")."""
    from app.main import MessageRequest

    obj = MessageRequest.model_validate({"content": ""})
    assert obj.content == ""


def test_message_request_empty_message_alias_coalesces():
    """`{"message": ""}` coalesces the empty alias into `content` (message is not None)."""
    from app.main import MessageRequest

    obj = MessageRequest.model_validate({"message": ""})
    assert obj.content == ""


def test_message_request_explicit_null_content_rejected():
    """`{"content": null}` with no alias is rejected (matches old non-null `content: str`)."""
    from pydantic import ValidationError

    from app.main import MessageRequest

    with pytest.raises(ValidationError):
        MessageRequest.model_validate({"content": None})


def test_message_request_explicit_null_message_rejected():
    """`{"message": null}` with no `content` is rejected (no usable text)."""
    from pydantic import ValidationError

    from app.main import MessageRequest

    with pytest.raises(ValidationError):
        MessageRequest.model_validate({"message": None})


def test_message_request_null_content_falls_back_to_message_alias():
    """`{"content": null, "message": "x"}` falls back to the alias (permissive, additive)."""
    from app.main import MessageRequest

    obj = MessageRequest.model_validate({"content": None, "message": "x"})
    assert obj.content == "x"


# ---------------------------------------------------------------------------
# Test — /images non-ok appends a deterministic ask-for-better-photo turn
# ---------------------------------------------------------------------------

def test_images_non_ok_appends_ask_for_better_photo(api_client, monkeypatch):
    """POST /claims/{id}/images with a non-ok validator report must append a
    DETERMINISTIC assistant turn asking for a clearer photo and surface it in
    latest_agent_message (no LLM call on this branch).
    """
    component = ComponentEnum.MAIN_LOGIC_BOARD
    canned_evidence = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")

    import app.agent.orchestrator as orch_mod
    import app.llm.openrouter_client as llm_mod
    import app.main as main_mod

    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned_evidence)
    monkeypatch.setattr(
        llm_mod,
        "complete_with_repair",
        lambda messages, validate, *, vision=False, smart=False, max_repairs=2: _ok_damage_report(component),
    )

    # Create a valid claim first.
    create_body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-imgnonok-001",
            "serial": "SN-IMGNONOK-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "components_present": ["main_logic_board"],
            "snapshot_version": "snap-2026-01",
        },
    }
    resp = api_client.post("/claims", json=create_body)
    assert resp.status_code == 200
    claim_id = resp.json()["claim_id"]

    # Force the validator to return a needs_reupload report (no real image processing).
    def fake_validate(image_bytes, expected_subject):
        return DamageReportNeedsReupload(status="needs_reupload", error_reason="blurry")

    monkeypatch.setattr(main_mod, "validate_damage_image", fake_validate)

    image_bytes = _make_valid_jpeg()
    resp = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("blurry.jpg", image_bytes, "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert resp.status_code == 200, f"non-ok image upload must not crash: {resp.text}"
    data = resp.json()
    assert data["image_status"] == "needs_reupload"
    assert data["error_reason"] == "blurry"

    claim_view = data["claim"]
    latest = claim_view["latest_agent_message"]
    assert latest is not None, "non-ok image must surface an ask-for-better-photo turn"
    assert "clearer photo" in latest, f"expected ask-for-better-photo turn, got: {latest!r}"
    assert "needs_reupload" in latest and "blurry" in latest, (
        f"deterministic turn must include status + reason, got: {latest!r}"
    )
    assert "device_photo" in latest, f"turn must name the expected subject, got: {latest!r}"


# ---------------------------------------------------------------------------
# FIX 3 — GET is consistent with the structured inline POST response
# ---------------------------------------------------------------------------

def test_structured_post_and_get_views_are_consistent(api_client, monkeypatch):
    """A structured POST /claims response and a later GET /claims/{id} must agree.

    Regression (FIX 3): the inline POST built a rich view (latest_agent_message,
    stage, retrieved_clause_ids) from in-memory state, but a later GET rehydrated
    WITHOUT them. The assistant turn is now persisted (AGENT_MSG) and the
    DECISION_RENDERED payload carries the additive stage + retrieved_clause_ids
    keys, so GET reconstructs the same view.
    """
    component = ComponentEnum.MAIN_LOGIC_BOARD
    canned_evidence = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")

    import app.agent.orchestrator as orch_mod
    import app.llm.openrouter_client as llm_mod

    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned_evidence)
    monkeypatch.setattr(
        llm_mod,
        "complete_with_repair",
        lambda messages, validate, *, vision=False, smart=False, max_repairs=2: _ok_damage_report(component),
    )

    create_body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "claimed_cause": "material defect",
        "message": "my main board failed",
        "entitlement": {
            "entitlement_id": "ent-view-consistency-001",
            "serial": "SN-VIEW-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "components_present": ["main_logic_board"],
            "snapshot_version": "snap-2026-01",
        },
    }
    post_resp = api_client.post("/claims", json=create_body)
    assert post_resp.status_code == 200, post_resp.text
    post_view = post_resp.json()
    claim_id = post_view["claim_id"]

    # The inline POST response carried the rich view.
    assert post_view["decision"] is not None
    assert post_view["latest_agent_message"] is not None
    assert post_view["stage"], "inline POST must carry a stage"
    assert post_view["retrieved_clause_ids"], "inline POST must carry cited clauses"

    # A later GET rehydrates from the log and MUST match the POST response.
    get_resp = api_client.get(f"/claims/{claim_id}")
    assert get_resp.status_code == 200, get_resp.text
    get_view = get_resp.json()

    assert get_view["latest_agent_message"] == post_view["latest_agent_message"]
    assert get_view["stage"] == post_view["stage"]
    assert get_view["retrieved_clause_ids"] == post_view["retrieved_clause_ids"]
    assert get_view["decision"]["decision"] == post_view["decision"]["decision"]


# ===========================================================================
# Finalized-verdict immutability (FIX: no silent re-adjudication on follow-up)
#
# ARCHITECTURE.md §2 / §5.7: a FINALIZED verdict (APPROVED/DENIED/ESCALATED) may
# be re-opened ONLY via an explicit, audited admin event — NEVER silently by a
# customer follow-up message or a new (possibly contradicting) image. The ONLY
# continuable verdict is NEEDS_MORE_INFO (the customer is asked to complete it).
# ===========================================================================

def _crack_damage_report(component: ComponentEnum) -> DamageReportOK:
    """A device photo whose structural_crack finding contradicts an APPROVED verdict.

    On a charging_cable_connector this is a sheath-cut DENY; on a main_logic_board
    it changes the evidence set — either way, re-adjudicating it on an already
    APPROVED claim could flip the verdict, which is exactly what must NOT happen."""
    cats = DamageCategories(
        structural_crack=DamageFinding(present=True, confidence=0.95),
    )
    return DamageReportOK(
        status="ok",
        report=DamageReportBody(
            image_type="device_photo",
            detected_component=component,
            damage_categories=cats,
            dead_pixel_count=None,
            receipt_ocr=ReceiptOCR(),
            serial_ocr=SerialOCR(),
            quality=Quality(),
            overall_confidence=0.9,
            provenance=Provenance(),
        ),
    )


def _diagnostic_dead_pixel_report(count: int = 12) -> DamageReportOK:
    """A diagnostic_capture report carrying an admissible dead_pixel_count > 5.

    This is the evidence a NEEDS_MORE_INFO touchscreen claim is asked to supply so
    it can proceed to a real verdict (APPROVED via R2)."""
    return DamageReportOK(
        status="ok",
        report=DamageReportBody(
            image_type="diagnostic_capture",
            detected_component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            damage_categories=DamageCategories(),
            dead_pixel_count=count,
            receipt_ocr=ReceiptOCR(),
            serial_ocr=SerialOCR(),
            quality=Quality(),
            overall_confidence=0.9,
            provenance=Provenance(),
        ),
    )


def _decision_event_count(api_client, claim_id: str) -> int:
    """Count DECISION_RENDERED events in the durable audit log via the events API."""
    resp = api_client.get(f"/claims/{claim_id}/events")
    assert resp.status_code == 200, resp.text
    events = resp.json()["events"]
    return sum(1 for e in events if e["type"] == "decision_rendered")


def _switchable_vlm(monkeypatch, holder: dict) -> None:
    """Patch the VLM seam to return holder['report'] on each call (test mutates it)."""
    import app.llm.openrouter_client as llm_mod
    monkeypatch.setattr(
        llm_mod,
        "complete_with_repair",
        lambda messages, validate, *, vision=False, smart=False, max_repairs=2: holder["report"],
    )


def test_finalized_approved_claim_ignores_contradicting_crack_photo(api_client, monkeypatch):
    """(a) An APPROVED structured claim that then receives a contradicting
    structural_crack photo STAYS APPROVED with NO second DECISION_RENDERED."""
    component = ComponentEnum.MAIN_LOGIC_BOARD
    holder = {"report": _ok_damage_report(component)}
    _switchable_vlm(monkeypatch, holder)

    canned = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")
    import app.agent.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda state, rp: canned)

    create_body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "claimed_cause": "material defect",
        "entitlement": {
            "entitlement_id": "ent-final-001",
            "serial": "SN-FINAL-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "components_present": ["main_logic_board"],
            "snapshot_version": "snap-2026-01",
        },
    }
    claim_id = api_client.post("/claims", json=create_body).json()["claim_id"]

    # First image (clean) → APPROVED + finalized.
    r1 = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("ok.jpg", _make_valid_jpeg(), "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert r1.json()["claim"]["decision"]["decision"] == "APPROVED", r1.text
    # The DECISION_RENDERED count at the moment the verdict becomes finalized. (The
    # initial photo-less POST renders a continuable NEEDS_MORE_INFO and the first
    # photo renders APPROVED, so this is legitimately > 1; what matters is that the
    # contradicting photo below does NOT push it any higher.)
    count_at_finalize = _decision_event_count(api_client, claim_id)

    # Second image — a CONTRADICTING structural_crack photo. Must be ignored.
    holder["report"] = _crack_damage_report(component)
    r2 = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("crack.jpg", _make_valid_jpeg(), "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert r2.status_code == 200, r2.text
    # Verdict UNCHANGED and NO new DECISION_RENDERED was appended after finalization.
    view = api_client.get(f"/claims/{claim_id}").json()
    assert view["decision"]["decision"] == "APPROVED", (
        "a finalized APPROVED claim must NOT silently flip on a contradicting photo"
    )
    assert _decision_event_count(api_client, claim_id) == count_at_finalize, (
        "no new DECISION_RENDERED may be appended once the verdict is finalized"
    )
    # The contradicting upload is still kept in the audit log (IMAGE_VALIDATED).
    events = api_client.get(f"/claims/{claim_id}/events").json()["events"]
    assert sum(1 for e in events if e["type"] == "image_validated") == 2


def test_finalized_denied_claim_ignores_followup_message(api_client, monkeypatch):
    """(b) A DENIED structured claim + a follow-up message STAYS DENIED with NO
    second DECISION_RENDERED."""
    _setup_lightning_mocks(monkeypatch)
    ent = {**_LIGHTNING_ENTITLEMENT_BASE, "approved_surge_protector": {"present": False}}
    body = {
        "component": "main_logic_board",
        "symptom": "surge_damage",
        "claimed_cause": "lightning strike",
        "entitlement": ent,
    }
    claim_id = api_client.post("/claims", json=body).json()["claim_id"]
    create_view = api_client.get(f"/claims/{claim_id}").json()
    assert create_view["decision"]["decision"] == "DENIED", create_view
    assert _decision_event_count(api_client, claim_id) == 1

    # Follow-up message — a customer write that must NOT re-adjudicate.
    r = api_client.post(
        f"/claims/{claim_id}/messages",
        json={"content": "Wait, please reconsider — it was definitely a defect."},
    )
    assert r.status_code == 200, r.text
    view = api_client.get(f"/claims/{claim_id}").json()
    assert view["decision"]["decision"] == "DENIED", (
        "a finalized DENIED claim must NOT flip on a customer follow-up message"
    )
    assert _decision_event_count(api_client, claim_id) == 1, (
        "no second DECISION_RENDERED may be appended for a finalized claim"
    )
    # The follow-up turn is still recorded for audit (USER_MSG kept).
    events = api_client.get(f"/claims/{claim_id}/events").json()["events"]
    assert any(e["type"] == "user_msg" for e in events)


def test_needs_more_info_claim_still_continues_to_verdict(api_client, monkeypatch):
    """(c) REGRESSION: a NEEDS_MORE_INFO claim that uploads the requested diagnostic
    image STILL proceeds to a real verdict — continuation is preserved."""
    component = ComponentEnum.LED_DISPLAY_TOUCHSCREEN
    # First report: a plain device_photo → touchscreen evidence-type gate yields
    # NEEDS_MORE_INFO (a diagnostic_capture is required to count dead pixels).
    holder = {"report": _ok_damage_report(component)}
    _switchable_vlm(monkeypatch, holder)

    canned = _canned_adjudication(
        component, "comp.led_display_touchscreen",
        "Only covers dead pixels (>5) or total backlight failure.",
    )
    import app.agent.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda state, rp: canned)

    create_body = {
        "component": "led_display_touchscreen",
        "symptom": "dead pixels across the panel",
        "entitlement": {
            # Touchscreen carries a 12-month component-term cap. Use a recent
            # activation so the cap is still OPEN as of the pinned as-of date
            # (today): activation+12mo = 2027-03-01. General window (and the matching
            # warranty_end to avoid a registry-inconsistency ESCALATE):
            # min(activation+24mo, manufacture+26mo) = 2028-03-01.
            "entitlement_id": "ent-nmi-001",
            "serial": "SN-NMI-001",
            "source_status": "ok",
            "activation_date": "2026-03-01",
            "manufacture_date": "2026-01-01",
            "warranty_end": "2028-03-01",
            "components_present": ["led_display_touchscreen"],
            "snapshot_version": "snap-2026-01",
        },
    }
    claim_id = api_client.post("/claims", json=create_body).json()["claim_id"]

    # First (plain) photo → NEEDS_MORE_INFO — NOT finalized, must stay continuable.
    r1 = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("plain.jpg", _make_valid_jpeg(), "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert r1.json()["claim"]["decision"]["decision"] == "NEEDS_MORE_INFO", r1.text

    # The requested diagnostic_capture (dead_pixel_count > 5) → claim PROCEEDS.
    holder["report"] = _diagnostic_dead_pixel_report(count=12)
    r2 = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("diag.jpg", _make_valid_jpeg(), "image/jpeg")},
        data={"expected_subject": "diagnostic_capture"},
    )
    assert r2.status_code == 200, r2.text
    view = api_client.get(f"/claims/{claim_id}").json()
    assert view["decision"]["decision"] == "APPROVED", (
        "a NEEDS_MORE_INFO claim MUST continue to a real verdict once the requested "
        f"diagnostic is supplied, got {view['decision']['decision']}"
    )


def test_finalized_claim_rejects_bad_photo_audits_and_no_reupload_prompt(api_client, monkeypatch):
    """MINOR: a FINALIZED (DENIED) claim that receives a non-ok (needs_reupload)
    photo persists the report for audit, returns the finalized terminal view with
    NO reupload prompt, and does NOT re-adjudicate (verdict unchanged, no new
    DECISION_RENDERED)."""
    _setup_lightning_mocks(monkeypatch)
    ent = {**_LIGHTNING_ENTITLEMENT_BASE, "approved_surge_protector": {"present": False}}
    body = {
        "component": "main_logic_board",
        "symptom": "surge_damage",
        "claimed_cause": "lightning strike",
        "entitlement": ent,
    }
    claim_id = api_client.post("/claims", json=body).json()["claim_id"]
    assert api_client.get(f"/claims/{claim_id}").json()["decision"]["decision"] == "DENIED"
    assert _decision_event_count(api_client, claim_id) == 1
    images_before = sum(
        1 for e in api_client.get(f"/claims/{claim_id}/events").json()["events"]
        if e["type"] == "image_validated"
    )

    # A too-dark photo fails the real brightness quality gate → needs_reupload.
    r = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("dark.jpg", _make_dark_jpeg(), "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["image_status"] in ("needs_reupload", "rejected"), out

    # The non-ok report was persisted to the audit log (ALL statuses kept).
    events = api_client.get(f"/claims/{claim_id}/events").json()["events"]
    images_after = sum(1 for e in events if e["type"] == "image_validated")
    assert images_after == images_before + 1, "non-ok report must be audited on a finalized claim"

    # NO reupload prompt — the latest assistant turn is the finalized terminal message.
    latest = out["claim"]["latest_agent_message"] or ""
    assert "clearer photo" not in latest.lower(), (
        "a finalized claim must NOT invite a re-upload"
    )
    assert "finalized" in latest.lower(), latest

    # Verdict UNCHANGED and NO new DECISION_RENDERED.
    view = api_client.get(f"/claims/{claim_id}").json()
    assert view["decision"]["decision"] == "DENIED"
    assert _decision_event_count(api_client, claim_id) == 1, (
        "no new DECISION_RENDERED may be appended for a finalized claim"
    )


def test_finalized_approved_claim_rejects_bad_photo_audits_status_no_reupload(api_client, monkeypatch):
    """MINOR (Codex's exact example): a FINALIZED *APPROVED* claim that uploads a
    non-ok (needs_reupload) photo →
      - the report IS audited as an IMAGE_VALIDATED event carrying its NON-OK status,
      - the response is the terminal finalized view (NO reupload prompt),
      - the verdict is unchanged (still APPROVED),
      - NO new DECISION_RENDERED was written,
      - adjudication is unaffected (the engine skips non-ok reports)."""
    component = ComponentEnum.MAIN_LOGIC_BOARD
    holder = {"report": _ok_damage_report(component)}
    _switchable_vlm(monkeypatch, holder)

    canned = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")
    import app.agent.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda state, rp: canned)

    create_body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "claimed_cause": "material defect",
        "entitlement": {
            "entitlement_id": "ent-final-appr-001",
            "serial": "SN-FINAL-APPR-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "components_present": ["main_logic_board"],
            "snapshot_version": "snap-2026-01",
        },
    }
    claim_id = api_client.post("/claims", json=create_body).json()["claim_id"]

    # Clean photo → APPROVED (finalized).
    r1 = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("ok.jpg", _make_valid_jpeg(), "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert r1.json()["claim"]["decision"]["decision"] == "APPROVED", r1.text
    decisions_at_finalize = _decision_event_count(api_client, claim_id)
    ok_images_before = sum(
        1 for e in api_client.get(f"/claims/{claim_id}/events").json()["events"]
        if e["type"] == "image_validated" and e["payload"].get("status") == "ok"
    )

    # A too-dark photo → needs_reupload via the REAL brightness gate (VLM not reached).
    r2 = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("dark.jpg", _make_dark_jpeg(), "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert r2.status_code == 200, r2.text
    out = r2.json()
    assert out["image_status"] in ("needs_reupload", "rejected"), out

    events = api_client.get(f"/claims/{claim_id}/events").json()["events"]
    image_events = [e for e in events if e["type"] == "image_validated"]
    # The non-ok upload was audited, carrying its NON-OK status (not faked to "ok").
    assert any(e["payload"].get("status") == out["image_status"] for e in image_events), (
        "the non-ok report must be persisted with its real status for audit"
    )
    # Adjudication is unaffected: no NEW ok report was added (engine skips non-ok).
    ok_images_after = sum(
        1 for e in image_events if e["payload"].get("status") == "ok"
    )
    assert ok_images_after == ok_images_before, "a non-ok upload must not add an ok report"

    # NO reupload prompt — latest assistant turn is the finalized terminal message.
    latest = (out["claim"]["latest_agent_message"] or "").lower()
    assert "clearer photo" not in latest, "a finalized claim must NOT invite a re-upload"
    assert "finalized" in latest, latest

    # Verdict unchanged + NO new DECISION_RENDERED.
    view = api_client.get(f"/claims/{claim_id}").json()
    assert view["decision"]["decision"] == "APPROVED"
    assert _decision_event_count(api_client, claim_id) == decisions_at_finalize, (
        "no new DECISION_RENDERED may be appended for a finalized claim"
    )


# ===========================================================================
# #4 — Upload caps (decompression-bomb / OOM DoS hardening)
#
# A single image's byte size is bounded with a BOUNDED read (a lying
# Content-Length cannot bypass it), and one claim cannot accumulate more than
# max_images_per_claim images. Over-cap rejects cleanly (HTTP 413), never a
# 500 / MemoryError, and never re-adjudicates.
# ===========================================================================

def _open_chat_claim(api_client) -> str:
    """Open a fresh pure-chat claim (no entitlement / structured fields) and
    return its id. Such a claim is non-terminal and accepts image uploads."""
    resp = api_client.post("/claims", json={"message": "my charger is damaged"})
    assert resp.status_code == 200, resp.text
    return resp.json()["claim_id"]


def test_upload_over_byte_cap_rejected_no_crash(api_client, monkeypatch):
    """#4: an upload whose body exceeds max_upload_bytes must be rejected cleanly
    (HTTP 413), never a 500 / MemoryError, and the validator must NOT run."""
    import app.config as cfg_mod

    # Tighten the cap for this test so we don't need an 8 MiB payload.
    fake_settings = cfg_mod.get_settings()
    monkeypatch.setattr(fake_settings, "max_upload_bytes", 1024, raising=False)

    # Trip-wire the validator: a rejected-at-ingest upload must never reach it.
    import app.vision.validator as val_mod

    def _tripwire(*args, **kwargs):
        raise AssertionError("validate_damage_image must not run for an over-cap upload")

    monkeypatch.setattr(val_mod, "validate_damage_image", _tripwire)
    import app.main as main_mod
    monkeypatch.setattr(main_mod, "validate_damage_image", _tripwire)

    claim_id = _open_chat_claim(api_client)
    oversized = b"x" * 5000  # > 1024-byte cap

    resp = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("big.jpg", oversized, "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert resp.status_code == 413, (
        f"#4: over-cap upload must be rejected with 413, got {resp.status_code}: {resp.text}"
    )
    assert resp.status_code != 500


def test_over_content_length_rejected_before_handler(api_client, monkeypatch):
    """BLOCKER 2 (#4): an over-limit Content-Length must be rejected with 413 by the
    request-size middleware BEFORE the multipart body is materialized and BEFORE the
    route handler runs. We trip-wire the FIRST thing the handler does (load_state):
    if it runs, the body was accepted and the middleware fired too late."""
    import app.config as cfg_mod
    import app.main as main_mod

    fake_settings = cfg_mod.get_settings()
    monkeypatch.setattr(fake_settings, "max_upload_bytes", 1024, raising=False)

    def _tripwire_load_state(*args, **kwargs):
        raise AssertionError(
            "load_state ran — the request-size middleware must reject an over-limit "
            "Content-Length BEFORE the handler (and before multipart materialization)"
        )

    # The handler calls load_state first; the validator next. Neither may run.
    monkeypatch.setattr(main_mod, "load_state", _tripwire_load_state)
    monkeypatch.setattr(
        main_mod, "validate_damage_image",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("validator must not run")),
    )

    # A body comfortably over the 1024-byte cap; TestClient sets Content-Length.
    oversized = b"x" * 9000
    resp = api_client.post(
        "/claims/any-claim-id/images",
        files={"file": ("big.jpg", oversized, "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert resp.status_code == 413, (
        f"BLOCKER 2: over-limit Content-Length must be rejected with 413 by middleware, "
        f"got {resp.status_code}: {resp.text}"
    )


def test_under_content_length_passes_middleware(api_client, monkeypatch):
    """BLOCKER 2 regression: a request UNDER the size cap passes the middleware
    untouched and is handled normally (404 here because the claim doesn't exist —
    proving the request reached the handler, not blocked by the middleware)."""
    resp = api_client.post(
        "/claims/does-not-exist-zzz/images",
        files={"file": ("ok.jpg", _make_valid_jpeg(), "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    # 404 (unknown claim) means the request flowed THROUGH the middleware to the
    # handler; it was NOT short-circuited with a 413.
    assert resp.status_code == 404, (
        f"BLOCKER 2: an under-cap request must reach the handler (404 unknown claim), "
        f"got {resp.status_code}: {resp.text}"
    )


def test_upload_within_byte_cap_still_processes(api_client, monkeypatch):
    """#4 regression: a normal-sized valid image still uploads fine under the cap."""
    component = ComponentEnum.MAIN_LOGIC_BOARD
    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        lambda messages, validate, *, vision=False, smart=False, max_repairs=2: _ok_damage_report(component),
    )

    claim_id = _open_chat_claim(api_client)
    resp = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("ok.jpg", _make_valid_jpeg(), "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["image_status"] == "ok"


def test_oversized_dimensions_rejected_via_api_no_crash(api_client, monkeypatch):
    """#4: a huge-dimension image rejected at the validator quality gate surfaces
    as image_status='rejected' (error_reason='oversized') over HTTP 200 — no 500."""
    # 13000x300 solid PNG: tiny on disk, long edge over _MAX_LONG_EDGE_PX.
    img = Image.new("RGB", (13000, 300), (128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    payload = buf.getvalue()
    assert len(payload) < 8 * 1024 * 1024  # well within the byte cap

    claim_id = _open_chat_claim(api_client)
    resp = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("bomb.png", payload, "image/png")},
        data={"expected_subject": "device_photo"},
    )
    assert resp.status_code == 200, f"#4: oversized image must not 500: {resp.text}"
    out = resp.json()
    assert out["image_status"] == "rejected"
    assert out.get("error_reason") == "oversized"


def test_per_claim_image_cap_rejected(api_client, monkeypatch):
    """#4: a claim cannot accumulate more than max_images_per_claim validated
    images — the (N+1)th upload is rejected cleanly (413), never a 500."""
    import app.config as cfg_mod

    fake_settings = cfg_mod.get_settings()
    monkeypatch.setattr(fake_settings, "max_images_per_claim", 2, raising=False)

    # Every upload validates OK so each one accumulates a validator_report.
    component = ComponentEnum.MAIN_LOGIC_BOARD
    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        lambda messages, validate, *, vision=False, smart=False, max_repairs=2: _ok_damage_report(component),
    )

    claim_id = _open_chat_claim(api_client)

    # First two uploads succeed (cap = 2).
    for i in range(2):
        r = api_client.post(
            f"/claims/{claim_id}/images",
            files={"file": (f"ok{i}.jpg", _make_valid_jpeg(), "image/jpeg")},
            data={"expected_subject": "device_photo"},
        )
        assert r.status_code == 200, f"upload {i} should succeed: {r.text}"
        assert r.json()["image_status"] == "ok"

    # The third upload exceeds the per-claim cap → rejected cleanly.
    r = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("ok3.jpg", _make_valid_jpeg(), "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert r.status_code == 413, (
        f"#4: upload beyond the per-claim cap must be rejected with 413, got {r.status_code}: {r.text}"
    )
    assert r.status_code != 500


def test_per_claim_cap_counts_non_ok_upload_attempts(api_client, monkeypatch):
    """MAJOR 1 (#4): the per-claim cap must count upload ATTEMPTS, not just ok
    reports. An attacker spamming INVALID (non-ok) uploads — each still hitting the
    quality gate / VLM — must trip the cap. Each non-ok upload is audited as an
    IMAGE_VALIDATED event (with its real non-ok status) so it counts toward the cap,
    while adjudication still ignores non-ok reports."""
    import app.config as cfg_mod

    fake_settings = cfg_mod.get_settings()
    monkeypatch.setattr(fake_settings, "max_images_per_claim", 2, raising=False)

    claim_id = _open_chat_claim(api_client)

    # Two INVALID (too-dark) uploads — each fails the real brightness gate
    # (needs_reupload), no VLM verdict, but each is a real attempt.
    for i in range(2):
        r = api_client.post(
            f"/claims/{claim_id}/images",
            files={"file": (f"dark{i}.jpg", _make_dark_jpeg(), "image/jpeg")},
            data={"expected_subject": "device_photo"},
        )
        assert r.status_code == 200, f"dark upload {i} should be handled (not capped yet): {r.text}"
        assert r.json()["image_status"] in ("needs_reupload", "rejected")

    # Each non-ok attempt was audited as an IMAGE_VALIDATED event.
    events = api_client.get(f"/claims/{claim_id}/events").json()["events"]
    image_events = [e for e in events if e["type"] == "image_validated"]
    assert len(image_events) == 2, (
        f"MAJOR 1: each non-ok upload must be audited as IMAGE_VALIDATED, got {len(image_events)}"
    )
    assert all(e["payload"].get("status") != "ok" for e in image_events), (
        "MAJOR 1: the audited attempts must carry their real non-ok status"
    )

    # The THIRD invalid upload now trips the cap (attempts counted, not ok reports).
    r = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("dark3.jpg", _make_dark_jpeg(), "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert r.status_code == 413, (
        f"MAJOR 1: spamming non-ok uploads must trip the per-claim cap (413), "
        f"got {r.status_code}: {r.text}"
    )


# ===========================================================================
# #11 — Malformed structured entitlement → fail-closed (ESCALATED), never 500
#
# The inline structured path must mirror the worker's §0.7 fail-closed posture:
# an unknown component, a garbage date, or any unexpected raise inside the engine
# becomes an ESCALATED decision + a clean 200 response, never an HTTP 500.
# ===========================================================================

def test_build_entitlement_snapshot_normalizes_unknown_component():
    """#11 unit: an unrecognized components_present entry maps to ComponentEnum.UNKNOWN
    (never a bare ComponentEnum(c) that raises)."""
    import app.main as main_mod
    from app.main import EntitlementIn

    ent = EntitlementIn(
        entitlement_id="ent-x",
        serial="SN-x",
        source_status="ok",
        components_present=["main_logic_board", "not_a_component"],
    )
    snap = main_mod._build_entitlement_snapshot(ent)

    assert ComponentEnum.MAIN_LOGIC_BOARD in snap.components_present
    assert ComponentEnum.UNKNOWN in snap.components_present, (
        "an unknown component string must normalize to UNKNOWN, not raise"
    )


def test_build_entitlement_snapshot_bad_date_degrades_and_drops():
    """#11 unit: a garbage date string is treated as ABSENT and drives
    source_status='degraded' so the claim fails closed (ESCALATED) instead of
    raising a ValueError inside the engine."""
    import app.main as main_mod
    from app.main import EntitlementIn

    ent = EntitlementIn(
        entitlement_id="ent-y",
        serial="SN-y",
        source_status="ok",
        activation_date="garbage",
        warranty_end="2027-01-01",
    )
    snap = main_mod._build_entitlement_snapshot(ent)

    assert snap.activation_date is None, "a bad date must be dropped (treated absent)"
    assert snap.source_status == "degraded", (
        "a bad date must degrade the snapshot so it fails closed to ESCALATED"
    )


def test_build_entitlement_snapshot_good_dates_preserved():
    """#11 regression: valid dates and components are preserved unchanged."""
    import app.main as main_mod
    from app.main import EntitlementIn

    ent = EntitlementIn(
        entitlement_id="ent-z",
        serial="SN-z",
        source_status="ok",
        activation_date="2025-01-01",
        manufacture_date="2024-11-01",
        warranty_end="2027-01-01",
        components_present=["main_logic_board"],
    )
    snap = main_mod._build_entitlement_snapshot(ent)

    assert snap.activation_date == "2025-01-01"
    assert snap.manufacture_date == "2024-11-01"
    assert snap.warranty_end == "2027-01-01"
    assert snap.source_status == "ok"
    assert snap.components_present == [ComponentEnum.MAIN_LOGIC_BOARD]


def test_malformed_structured_post_fails_closed_not_500(api_client):
    """#11: structured POST /claims with an unknown component AND a garbage date →
    HTTP 200 with a fail-closed decision (ESCALATED / NEEDS_MORE_INFO), NOT a 500."""
    body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-malformed-001",
            "serial": "SN-MALFORMED-001",
            "source_status": "ok",
            "activation_date": "garbage",
            "warranty_end": "2027-01-01",
            "components_present": ["not_a_component"],
        },
    }
    resp = api_client.post("/claims", json=body)
    assert resp.status_code == 200, (
        f"#11: malformed structured entitlement must NOT crash (got {resp.status_code}): {resp.text}"
    )
    assert resp.status_code != 500
    data = resp.json()
    decision = data.get("decision")
    assert decision is not None, "#11: a fail-closed decision must be rendered"
    assert decision["decision"] in ("ESCALATED", "NEEDS_MORE_INFO"), (
        f"#11: malformed input must fail closed, got {decision['decision']}"
    )


def test_inline_engine_raise_fails_closed_to_escalated(api_client, monkeypatch):
    """#11: ANY unexpected raise inside the inline adjudication core (create_claim)
    becomes a fail-closed ESCALATED decision + a clean 200, never a 500 — matching
    the worker's _adjudicate_with_retry posture (§0.7)."""
    import app.main as main_mod

    def _explode(state):
        raise RuntimeError("unexpected engine failure")

    # Patch advance_claim as imported into app.main so the inline path raises.
    monkeypatch.setattr(main_mod, "advance_claim", _explode)

    body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-raise-001",
            "serial": "SN-RAISE-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "components_present": ["main_logic_board"],
            "snapshot_version": "snap-2026-01",
        },
    }
    resp = api_client.post("/claims", json=body)
    assert resp.status_code == 200, (
        f"#11: an engine raise must fail closed (got {resp.status_code}): {resp.text}"
    )
    assert resp.status_code != 500
    decision = resp.json().get("decision")
    assert decision is not None
    assert decision["decision"] == "ESCALATED", (
        f"#11: an inline engine raise must fail closed to ESCALATED, got {decision['decision']}"
    )
    # The pinned as-of date must still be stamped on the fail-closed decision.
    assert decision.get("as_of_date") is not None, (
        "#11: the fail-closed inline decision must carry the pinned as_of_date"
    )


def test_inline_followup_engine_raise_fails_closed(api_client, monkeypatch):
    """#11: a raise inside _run_structured_adjudication (the follow-up inline path)
    also fails closed to ESCALATED + 200 — not a 500."""
    import app.main as main_mod

    # First create a clean NEEDS_MORE_INFO structured claim (continuable) so a
    # follow-up message routes through _run_structured_adjudication.
    component = ComponentEnum.MAIN_LOGIC_BOARD
    canned = _canned_adjudication(component, "comp.main_logic_board", "Full replacement.")
    import app.agent.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "author_adjudication_evidence", lambda s, r: canned)

    body = {
        "component": "main_logic_board",
        "symptom": "board_failure",
        "entitlement": {
            "entitlement_id": "ent-followraise-001",
            "serial": "SN-FOLLOWRAISE-001",
            "source_status": "ok",
            "activation_date": "2025-01-01",
            "manufacture_date": "2024-11-01",
            "warranty_end": "2027-01-01",
            "components_present": ["main_logic_board"],
            "snapshot_version": "snap-2026-01",
        },
    }
    claim_id = api_client.post("/claims", json=body).json()["claim_id"]
    # The photo-less create renders a continuable NEEDS_MORE_INFO (not finalized),
    # so a follow-up message re-enters the inline structured path.
    create_decision = api_client.get(f"/claims/{claim_id}").json()["decision"]
    assert create_decision["decision"] == "NEEDS_MORE_INFO", create_decision

    # Now make the follow-up re-adjudication raise.
    def _explode(state):
        raise RuntimeError("unexpected engine failure on follow-up")

    monkeypatch.setattr(main_mod, "advance_claim", _explode)

    resp = api_client.post(
        f"/claims/{claim_id}/messages",
        json={"content": "any update on my claim?"},
    )
    assert resp.status_code == 200, (
        f"#11: a follow-up engine raise must fail closed (got {resp.status_code}): {resp.text}"
    )
    assert resp.status_code != 500
    decision = resp.json().get("decision")
    assert decision is not None
    assert decision["decision"] == "ESCALATED", (
        f"#11: a follow-up inline engine raise must fail closed to ESCALATED, got {decision['decision']}"
    )


# ===========================================================================
# #6 — Follow-up during PROCESSING must not regress the phase
#
# The async worker owns the verdict while a claim is PROCESSING. A follow-up
# message/image must keep the audit turn but NOT run a dialogue turn, NOT
# re-adjudicate, and NOT enqueue — so no PHASE_TRANSITION away from PROCESSING is
# written (the UI poll contract: the poller stops the instant phase leaves
# 'processing'). The response is a cosmetic, NON-terminal "still processing" view.
# ===========================================================================

def _seed_processing_chat_claim(claim_id: str) -> None:
    """Seed a pure-chat claim into PROCESSING with NO decision (worker mid-flight).

    Mirrors the event sequence enqueue() persists: a complete READY-shaped slot
    record, PROCESSING_ENQUEUED, and a READY→PROCESSING transition. No registry
    entitlement and no decision, so it is a pure-chat claim the worker owns."""
    from app.persistence.event_store import append_event as _append
    from app.schemas.dialogue import EventType as _ET, SlotRecord as _SR

    _append(claim_id, _ET.CLAIM_OPENED, {"as_of": "2026-06-23"})
    slot_record = _SR(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        symptom="cracked screen",
        order_id="ORD-PROC-1",
        photo_count=1,
    )
    _append(
        claim_id,
        _ET.SLOTS_EXTRACTED,
        {"slot_record": slot_record.model_dump(), "current_slot": None, "nonprogress_count": 0},
    )
    _append(claim_id, _ET.PROCESSING_ENQUEUED, {})
    _append(
        claim_id,
        _ET.PHASE_TRANSITION,
        {"from": "ready", "to": "processing", "reason": None},
    )


def _phase_transitions_away_from_processing(api_client, claim_id: str) -> list:
    """Return PHASE_TRANSITION events whose 'from' is processing (a regression)."""
    events = api_client.get(f"/claims/{claim_id}/events").json()["events"]
    return [
        e for e in events
        if e["type"] == "phase_transition" and e["payload"].get("from") == "processing"
    ]


def test_followup_message_during_processing_does_not_regress_phase(api_client, monkeypatch):
    """#6: a follow-up MESSAGE on a PROCESSING claim keeps the audit USER_MSG, leaves
    phase=processing, writes NO transition away from PROCESSING, and does not
    re-adjudicate (no decision appears)."""
    # A dialogue turn must NOT run for a processing claim — trip-wire it.
    import app.main as main_mod

    def _tripwire(**kwargs):
        raise AssertionError("run_dialogue_turn must not run during PROCESSING")

    monkeypatch.setattr(main_mod, "run_dialogue_turn", _tripwire)

    claim_id = "proc-msg-1"
    _seed_processing_chat_claim(claim_id)
    assert api_client.get(f"/claims/{claim_id}/status").json()["phase"] == "processing"

    resp = api_client.post(
        f"/claims/{claim_id}/messages",
        json={"content": "any update on my claim?"},
    )
    assert resp.status_code == 200, resp.text
    view = resp.json()

    # Phase is still processing; no decision was rendered.
    assert view["phase"] == "processing", f"#6: phase must stay processing, got {view['phase']}"
    assert view["decision"] is None, "#6: a processing claim must not be re-adjudicated"

    # The audit USER_MSG was kept.
    events = api_client.get(f"/claims/{claim_id}/events").json()["events"]
    assert any(e["type"] == "user_msg" for e in events), "#6: audit USER_MSG must be persisted"

    # NO PHASE_TRANSITION away from PROCESSING was written.
    assert _phase_transitions_away_from_processing(api_client, claim_id) == [], (
        "#6: no PHASE_TRANSITION away from PROCESSING may be written on a follow-up"
    )
    # A cosmetic, NON-terminal hold message was surfaced.
    assert "processed" in (view["latest_agent_message"] or "").lower()


def test_followup_image_during_processing_does_not_regress_phase(api_client, monkeypatch):
    """#6: a follow-up IMAGE on a PROCESSING claim keeps the audit IMAGE_VALIDATED,
    leaves phase=processing, writes NO transition away from PROCESSING, and does not
    enqueue/adjudicate."""
    import app.main as main_mod

    def _tripwire(**kwargs):
        raise AssertionError("run_dialogue_turn must not run during PROCESSING")

    monkeypatch.setattr(main_mod, "run_dialogue_turn", _tripwire)

    # Image validates OK so only the PROCESSING guard (not a quality reject) governs.
    component = ComponentEnum.LED_DISPLAY_TOUCHSCREEN
    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        lambda messages, validate, *, vision=False, smart=False, max_repairs=2: _ok_damage_report(component),
    )

    claim_id = "proc-img-1"
    _seed_processing_chat_claim(claim_id)
    images_before = sum(
        1 for e in api_client.get(f"/claims/{claim_id}/events").json()["events"]
        if e["type"] == "image_validated"
    )

    resp = api_client.post(
        f"/claims/{claim_id}/images",
        files={"file": ("photo.jpg", _make_valid_jpeg(), "image/jpeg")},
        data={"expected_subject": "device_photo"},
    )
    assert resp.status_code == 200, resp.text
    out = resp.json()
    assert out["image_status"] == "ok", out
    view = out["claim"]

    # Phase still processing; no decision.
    assert view["phase"] == "processing", f"#6: phase must stay processing, got {view['phase']}"
    assert view["decision"] is None, "#6: a processing claim must not be re-adjudicated"

    # The IMAGE_VALIDATED was kept for audit.
    events = api_client.get(f"/claims/{claim_id}/events").json()["events"]
    images_after = sum(1 for e in events if e["type"] == "image_validated")
    assert images_after == images_before + 1, "#6: the upload must be audited (IMAGE_VALIDATED)"

    # NO PHASE_TRANSITION away from PROCESSING.
    assert _phase_transitions_away_from_processing(api_client, claim_id) == [], (
        "#6: no PHASE_TRANSITION away from PROCESSING may be written on an image follow-up"
    )
    assert "processed" in (view["latest_agent_message"] or "").lower()
