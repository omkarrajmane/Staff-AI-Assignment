"""Claim orchestrator (ARCHITECTURE.md §2).

Drives a claim through the canonical stage list. The architecture specifies a
LangGraph state machine; at P0 we implement the core subset of stages needed for
the end-to-end loop and stub the rest.

P0 stage subset (the demonstrable core loop):
  INTAKE -> (ENTITLEMENT_CHECK: trusted/fixture or ESCALATE) -> IMAGE_VALIDATION
  -> POLICY_LOOKUP -> CROSS_REFERENCE (author AdjudicationEvidence)
  -> DECISION (deterministic engine) -> outcome.

Architecture-only at P0 (skipped/stubbed): FRAUD_CORRELATION, DIAGNOSTIC_CAPTURE,
NORMAL_USE_ATTESTATION telemetry, FULFILLMENT ledger.
"""

from datetime import date
from typing import Optional

import app.llm.openrouter_client as llm
from app.agent.converse import append_agent_turn
from app.agent.intake import (
    classify_issue,
    has_user_text,
    is_issue_complete,
    merge_issue,
)
from app.decision.engine import decide, _is_lightning_cause
from app.rag.retriever import retrieve_policy
from app.safety.injection import scrub_user_input
from app.llm.openrouter_client import StructuredOutputError
from app.schemas.adjudication import (
    AdjudicationEvidence,
    DecisionOutput,
    PolicyBasisEntry,
    PinnedVersions,
)
from app.schemas.damage_report import DamageReportOK
from app.schemas.enums import CanonicalStage, ComponentEnum, DecisionVerdict
from app.schemas.policy import PolicyResult
from app.config import get_settings
from app.schemas.state import ClaimState
from app.vision.validator import validate_damage_image


# ---------------------------------------------------------------------------
# Pinned adjudication date
# ---------------------------------------------------------------------------

def _pinned_incident_date(state: ClaimState) -> Optional[date]:
    """Resolve the claim's PINNED adjudication date for decide().

    Returns the date parsed from ``state['as_of_date']`` (the as-of date stamped at
    claim creation and folded from the CLAIM_OPENED payload), or None when it is
    absent (legacy logs) or unparseable — in which case decide() falls back to
    date.today(). Fail-closed: a garbled value must NOT raise out of adjudication.
    """
    raw = state.get("as_of_date")
    if not raw:
        return None
    try:
        return date.fromisoformat(raw)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# LLM adjudication seam — isolated so tests can monkeypatch it
# ---------------------------------------------------------------------------

def author_adjudication_evidence(
    state: ClaimState,
    retrieved_policy: PolicyResult,
) -> AdjudicationEvidence:
    """CROSS_REFERENCE: the routed LLM tier organises + CITES evidence (advisory).

    Real impl calls chat()/complete_with_repair() with the retrieved clauses;
    it may quote ONLY clauses present in retrieved_policy. Tests monkeypatch
    THIS to return a canned AdjudicationEvidence.
    """
    classified_issue = state.get("classified_issue") or {}
    component = classified_issue.get("component", ComponentEnum.UNKNOWN)
    # Scrub the user-derived symptom before it reaches the cross-reference LLM prompt:
    # structured API callers can supply `symptom` directly, so an injection payload
    # would otherwise reach this seam (Codex round-2 MAJOR; defense-in-depth — this is
    # advisory, the deterministic engine remains the sole verdict authority).
    symptom = scrub_user_input(classified_issue.get("symptom", "") or "")

    # Build a structured prompt citing only retrieved clauses
    clause_lines = "\n".join(
        f"  [{c.clause_id}] {c.text}" for c in retrieved_policy.clauses
    )
    system_msg = (
        "You are a warranty-claim adjudication assistant. "
        "Organise and cite evidence from the policy clauses provided. "
        "Respond with a JSON object matching the AdjudicationEvidence schema. "
        "You MUST quote ONLY text that appears verbatim in the supplied clauses."
    )
    user_msg = (
        f"Component: {component}\nSymptom: {symptom}\n\n"
        f"Retrieved policy clauses:\n{clause_lines}\n\n"
        "Return JSON: {component, rationale, recommended_action, "
        "policy_basis: [{clause_id, quoted_text, applied_as}], "
        "evidence_summary, contradictions}"
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    def validate(text: str) -> AdjudicationEvidence:
        data = llm.parse_json_response(text)
        return AdjudicationEvidence.model_validate(data)

    result: AdjudicationEvidence = llm.complete_with_repair(
        messages, validate, smart=True, max_repairs=1,
        response_format={"type": "json_object"},
    )
    return result


# ---------------------------------------------------------------------------
# Helper: build a NEEDS_MORE_INFO / ESCALATED short-circuit DecisionOutput
# ---------------------------------------------------------------------------

def _short_circuit(
    verdict: DecisionVerdict,
    component: ComponentEnum,
    rationale: str,
    *,
    missing_or_blocking: Optional[list[str]] = None,
    escalation_reason: Optional[str] = None,
    pinned_versions: Optional[PinnedVersions] = None,
    as_of_date: Optional[str] = None,
) -> DecisionOutput:
    """Build a non-decide() verdict (INTAKE/ENTITLEMENT/image-block/fail-closed).

    ``as_of_date`` carries the claim's PINNED adjudication date so a short-circuit
    verdict is stamped the SAME way decide()'d verdicts are — the pinned-date
    guarantee is uniform across EVERY code path that renders a DecisionOutput, not
    just the ones that reach the engine. None only on legacy/no-pin callers.
    """
    return DecisionOutput(
        decision=verdict,
        component=component,
        confidence=0.0,
        rationale=rationale,
        policy_basis=[],
        missing_or_blocking=missing_or_blocking or [rationale],
        escalation_reason=escalation_reason,
        pinned_versions=pinned_versions,
        as_of_date=as_of_date,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_claim(
    state: ClaimState,
    *,
    pending_images: Optional[list[tuple[bytes, str]]] = None,
) -> ClaimState:
    """Advance a claim through the P0 stage subset and stamp the pinned as-of date.

    Thin wrapper around the unchanged core. It guarantees the pinned-date stamp is
    UNIFORM across EVERY verdict run_claim can produce: decide()'d verdicts already
    carry ``as_of_date`` (the engine stamps it), but the core's own short-circuit
    paths (INTAKE / ENTITLEMENT / image-blocking / RAG-failure / repair-exhaustion)
    build a ``_short_circuit`` DecisionOutput that bypasses decide(). Here we stamp
    the claim's pinned as-of date onto any resulting decision that the core left
    unstamped, so a short-circuit verdict is just as replayable as an engine verdict.
    """
    result = _run_claim_core(state, pending_images=pending_images)
    decision = result.get("decision")
    if decision is not None and decision.as_of_date is None:
        pinned = _pinned_incident_date(result)
        # Fall back to today() ONLY for legacy/no-pin claims, mirroring decide().
        decision.as_of_date = (pinned or date.today()).isoformat()
    return result


def _run_claim_core(
    state: ClaimState,
    *,
    pending_images: Optional[list[tuple[bytes, str]]] = None,
) -> ClaimState:
    """Advance a claim through the P0 stage subset and return the updated state
    (with state['decision'] set to a binding DecisionOutput, or a non-approve outcome).

    Stage sequence (P0 subset):
      1. INTAKE           — require classified_issue with component + symptom
      2. ENTITLEMENT_CHECK — registry-first; fail-closed on missing/unavailable
      3. IMAGE_VALIDATION  — per pending_images; blocking images → NEEDS_MORE_INFO
      4. POLICY_LOOKUP     — resolve candidate components; abstain → NEEDS_MORE_INFO
      5. CROSS_REFERENCE   — author AdjudicationEvidence via LLM seam
      6. DECISION          — deterministic engine; set state['decision']
    """
    # Initialise list fields defensively
    if "validator_reports" not in state:
        state["validator_reports"] = []
    if "contradictions" not in state:
        state["contradictions"] = []

    # ------------------------------------------------------------------
    # Stage 1: INTAKE
    # ------------------------------------------------------------------
    state["stage"] = CanonicalStage.INTAKE

    classified_issue = state.get("classified_issue")
    if not classified_issue:
        state["decision"] = _short_circuit(
            DecisionVerdict.NEEDS_MORE_INFO,
            ComponentEnum.UNKNOWN,
            "describe the issue / component",
            missing_or_blocking=["classified_issue (component + symptom required)"],
        )
        return state

    component: ComponentEnum = classified_issue.get("component", ComponentEnum.UNKNOWN)
    symptom: str = classified_issue.get("symptom") or ""
    if component == ComponentEnum.UNKNOWN or not symptom.strip():
        state["decision"] = _short_circuit(
            DecisionVerdict.NEEDS_MORE_INFO,
            component,
            "describe the issue / component",
            missing_or_blocking=["classified_issue.component and classified_issue.symptom required"],
        )
        return state

    # ------------------------------------------------------------------
    # Stage 2: ENTITLEMENT_CHECK (registry-first, §2.2 / §2.9)
    # ------------------------------------------------------------------
    state["stage"] = CanonicalStage.ENTITLEMENT_CHECK

    snapshot = state.get("entitlement_snapshot")

    if snapshot is None or snapshot.source_status != "ok":
        reason = (
            "registry unavailable: entitlement snapshot missing; fail-closed (§2.9)"
            if snapshot is None
            else f"registry non-ok: source_status='{snapshot.source_status}'; fail-closed (§0.7/§2.9/§3.8)"
        )
        state["decision"] = _short_circuit(
            DecisionVerdict.ESCALATED,
            component,
            reason,
            escalation_reason=reason,
        )
        return state

    # Pin versions at ENTITLEMENT_CHECK (§2.2 version pinning)
    # policy_version drawn from settings — single canonical constant (§4.6/§4.7 R5-M2)
    state["pinned_versions"] = PinnedVersions(
        policy_version=get_settings().policy_version,
        rule_table_version="rt.2026-01",
        snapshot_version=snapshot.snapshot_version or "snap-unknown",
    )

    # ------------------------------------------------------------------
    # Stage 3: IMAGE_VALIDATION
    # ------------------------------------------------------------------
    state["stage"] = CanonicalStage.IMAGE_VALIDATION

    pending = pending_images or []
    missing_or_blocking: list[str] = []

    for image_bytes, expected_subject in pending:
        report = validate_damage_image(image_bytes, expected_subject)
        if report.status == "ok":
            state["validator_reports"].append(report)
        else:
            # needs_reupload or rejected — collect and block
            reason_str = getattr(report, "error_reason", "unknown")
            missing_or_blocking.append(
                f"image '{expected_subject}' blocked: {report.status} / {reason_str}"
            )

    if missing_or_blocking:
        state["decision"] = _short_circuit(
            DecisionVerdict.NEEDS_MORE_INFO,
            component,
            "one or more images are blocking; reupload required",
            missing_or_blocking=missing_or_blocking,
        )
        return state

    # ------------------------------------------------------------------
    # Stage 4: POLICY_LOOKUP
    # ------------------------------------------------------------------
    state["stage"] = CanonicalStage.POLICY_LOOKUP

    # §6.2: UNKNOWN is first-class — if any OK device-photo report has
    # detected_component=UNKNOWN, short-circuit to clarification before lookup.
    for r in state["validator_reports"]:
        if isinstance(r, DamageReportOK) and r.report.detected_component == ComponentEnum.UNKNOWN:
            state["decision"] = _short_circuit(
                DecisionVerdict.NEEDS_MORE_INFO,
                component,
                "validator could not identify component (detected_component=unknown); "
                "re-shoot or clarify required (§6.2)",
                missing_or_blocking=["identifiable device photo (component was 'unknown')"],
            )
            return state

    # Resolve candidate component set from evidence (not words)
    candidate_components: set[ComponentEnum] = {component}
    for r in state["validator_reports"]:
        if isinstance(r, DamageReportOK):
            candidate_components.add(r.report.detected_component)
            # §4.2 reroute: structural_crack on display/front-glass → also include housing
            sc = r.report.damage_categories.structural_crack
            if sc.present and r.report.detected_component in (
                ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
                ComponentEnum.EXTERNAL_HOUSING,
            ):
                candidate_components.add(ComponentEnum.EXTERNAL_HOUSING)

    # Build query aspects from present damage categories and symptom
    query_aspects: list[str] = [symptom]
    for r in state["validator_reports"]:
        if isinstance(r, DamageReportOK):
            cats = r.report.damage_categories
            for field_name in (
                "structural_crack", "cosmetic_only", "dead_pixels", "backlight_failure",
                "liquid_indicator", "corrosion", "burn_fire", "broken_seal_tampering",
                "debris_infestation",
            ):
                finding = getattr(cats, field_name)
                if finding.present:
                    query_aspects.append(field_name)

    try:
        retrieved = retrieve_policy(query_aspects, list(candidate_components))
    except Exception as exc:
        # §0.7 fail-closed: RAG index missing/unavailable → ESCALATED, never approve
        reason = f"policy retrieval failed ({type(exc).__name__}); fail-closed (§0.7)"
        state["decision"] = _short_circuit(
            DecisionVerdict.ESCALATED,
            component,
            reason,
            escalation_reason="policy_retrieval_unavailable",
        )
        return state
    state["retrieved_policy"] = retrieved

    if retrieved.abstain:
        # FAIL-CLOSED on a GENUINE abstain (§4.5/§0.7): with per-aspect MAX scoring,
        # a real claim's on-target clause clears τ (the dead-pixel golden path now
        # retrieves the LED clause and proceeds to diagnostic-capture NEEDS_MORE_INFO).
        # So reaching here means NO clause cleared the citation threshold on an
        # otherwise-valid claim — there is nothing to cite and asking the customer for
        # "more info" cannot conjure a policy clause. Route to human review (ESCALATED,
        # a FINALIZED verdict) rather than looping NEEDS_MORE_INFO.
        reason = (
            "No matching warranty-policy clause was found for this claim, so it "
            "needs a human specialist to review it manually."
        )
        state["decision"] = _short_circuit(
            DecisionVerdict.ESCALATED,
            component,
            reason,
            escalation_reason="no_policy_basis_retriever_abstain",
        )
        return state

    # ------------------------------------------------------------------
    # Stage 5: CROSS_REFERENCE
    # ------------------------------------------------------------------
    state["stage"] = CanonicalStage.CROSS_REFERENCE

    try:
        adjudication_evidence = author_adjudication_evidence(state, retrieved)
    except StructuredOutputError:
        # §0.7/§6.3: repair-loop exhaustion → fail-closed, never auto-approve
        state["decision"] = _short_circuit(
            DecisionVerdict.ESCALATED,
            component,
            "structured output repair loop exhausted at CROSS_REFERENCE; fail-closed (§6.3)",
            escalation_reason="structured_output_repair_exhausted",
        )
        return state
    state["adjudication_evidence"] = adjudication_evidence

    # ------------------------------------------------------------------
    # Stage 6: DECISION
    # ------------------------------------------------------------------
    state["stage"] = CanonicalStage.DECISION

    # ADJUDICATION DATE — pass the claim's PINNED, persisted as-of date so the
    # warranty-window math is reproducible: re-running adjudication on a later day
    # (worker recovery, re-fold) cannot flip IN_WINDOW↔EXPIRED. The date is captured
    # once at claim creation (CLAIM_OPENED) and folded into state['as_of_date']; the
    # engine keeps date.today() only as a legacy fallback for logs that predate it.
    # A bad/garbled value must fail closed (None → today) rather than raise.
    incident_date = _pinned_incident_date(state)

    # R6-2: do NOT pre-empt decide() with a no-photo short-circuit here.
    # The engine's own GATE 7a blocks the APPROVED path when no DamageReportOK is
    # present, while letting objective DENY (void/counterfeit/expired) and subjective
    # ESCALATE pass through unaffected.  Removing this gate ensures those objective
    # registry facts are always reachable regardless of photo presence.

    decision_output = decide(
        adjudication_evidence,
        retrieved,
        entitlement_snapshot=snapshot,
        classified_issue=classified_issue,
        validator_reports=state.get("validator_reports"),
        contradictions=state.get("contradictions"),
        pinned_versions=state.get("pinned_versions"),
        incident_date=incident_date,
    )

    # Attach pinned_versions to the decision output for full auditability
    if decision_output.pinned_versions is None:
        decision_output.pinned_versions = state.get("pinned_versions")

    state["decision"] = decision_output
    return state


# ---------------------------------------------------------------------------
# Public funnel — conversational wrapper around the pure adjudication core
# ---------------------------------------------------------------------------

def advance_claim(
    state: ClaimState,
    *,
    pending_images: Optional[list[tuple[bytes, str]]] = None,
) -> ClaimState:
    """Advance a claim conversationally: advisory slot-fill, adjudicate, then phrase.

    Thin funnel the API calls (NOT run_claim directly). run_claim remains the pure
    adjudication core and the SOLE verdict authority; this wrapper only adds advisory
    slot-filling and a cosmetic assistant turn. Perception != adjudication and
    fail-closed both still hold — no LLM output here sets a verdict.

    Steps:
      a. Slot-fill (ADVISORY): only when the transcript has user text AND the issue
         is not already complete. This guard keeps structured-input callers from
         making any network call.
      b. run_claim(state, pending_images=...) — unchanged core.
      c. append_agent_turn(state) — append the assistant turn on every path.
    """
    transcript = state.get("transcript") or []
    if has_user_text(transcript) and not is_issue_complete(state.get("classified_issue")):
        # Scrub user turns before the cheap-tier classifier sees them. The pure-chat
        # path already scrubs via dialogue._scrub_transcript; this is the structured/
        # inline path's equivalent so raw transcript text can't carry an injection into
        # the classify LLM prompt (Codex round-2 MAJOR; defense-in-depth).
        scrubbed = [
            {**m, "content": scrub_user_input(m.get("content", ""))}
            if m.get("role") == "user"
            else m
            for m in transcript
        ]
        extracted = classify_issue(scrubbed)
        state["classified_issue"] = merge_issue(state.get("classified_issue"), extracted)

    state = run_claim(state, pending_images=pending_images)
    append_agent_turn(state)
    return state
