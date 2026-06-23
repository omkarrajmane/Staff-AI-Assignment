"""Deterministic decision engine (ARCHITECTURE.md §5).

The narrow, unforgiving core. Given a frozen evidence set + the LLM's advisory
AdjudicationEvidence, it renders exactly one binding DecisionOutput. The LLM can
inform but NEVER overrule.

Load-bearing rules to implement:
  - §5: the CORRECTED component x defect predicate table, EXACTLY.
  - §2.6/§5.4: auto-DENY ONLY on objective facts; every subjective visual
    exclusion (corrosion, liquid_indicator, broken_seal_tampering, cosmetic_only,
    debris_infestation) -> ESCALATED, never auto-deny.
  - §5.5: lightning-vs-fire branch.
  - §5.5a: housing structural_crack covered only as a defect, never accidental
    breakage (cite gen.scope as controlling basis).
  - §2.7/§4: cite-or-abstain — every policy_basis entry's quoted_text must be a
    substring of a retrieved clause; abstain -> NEEDS_MORE_INFO/ESCALATED.
  - §5.6: warranty window = snapshot window intersected with COMPONENT_TERM_MONTHS.
  - fail-closed (§0.7): any degraded path -> ESCALATED, never auto-approve.
"""

import calendar
import re
from datetime import date
from typing import Optional

from app.schemas.adjudication import (
    AdjudicationEvidence,
    DecisionOutput,
    PolicyBasisEntry,
    PinnedVersions,
)
from app.schemas.damage_report import DamageReportOK, VoltEdgeDamageReport
from app.schemas.entitlement import EntitlementSnapshot
from app.schemas.enums import ComponentEnum, DecisionVerdict, COMPONENT_TERM_MONTHS
from app.schemas.policy import PolicyClause, PolicyResult
from app.schemas.state import Issue

# ---------------------------------------------------------------------------
# Accidental-cause keyword matching (§5.5a)
# ---------------------------------------------------------------------------
_ACCIDENTAL_CAUSE_WORDS = re.compile(
    r"\b(fell|fall|fallen|drop|dropped|impact|misuse|knocked|thrown|accident)\b",
    re.IGNORECASE,
)

# Claim components that can act as housing (R8/R8a) after reroute
_HOUSING_COMPONENTS = {ComponentEnum.EXTERNAL_HOUSING}

# Lightning-related keywords in claimed_cause
_LIGHTNING_CAUSE_WORDS = re.compile(r"\b(lightning|surge|power surge)\b", re.IGNORECASE)
_FIRE_CAUSE_WORDS = re.compile(r"\b(fire|burn|scorch|flame)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# §2.7 / §4.7 — cite-or-abstain gate (pure substring check)
# ---------------------------------------------------------------------------

def _normalize_ws(text: str) -> str:
    """Collapse all whitespace runs to a single space for substring matching."""
    return " ".join(text.split())


def validate_citations(
    evidence: AdjudicationEvidence,
    retrieved_policy: PolicyResult,
    *,
    pinned_versions: Optional["PinnedVersions"] = None,
) -> list:
    """GATE 1 (§2.7/§4.7): return the list of PolicyBasisEntry that pass ALL checks:

    1. clause_id must exist in retrieved_policy (invariant 1 §4.7).
    2. quoted_text must be an exact (whitespace-normalized) substring of THAT
       clause's text — NOT any clause (invariant 1 §4.7).
    3. When both the clause's policy_version AND the pinned policy_version are
       non-None and they differ, the citation is rejected (§4.6/§4.7).
       Either being None skips the version check (backward-compat).

    <1 valid → engine ESCALATES.
    """
    # Build id → clause map for O(1) lookup and per-id substring check.
    clause_map: dict[str, PolicyClause] = {c.clause_id: c for c in retrieved_policy.clauses}
    pinned_policy_version: Optional[str] = (
        pinned_versions.policy_version if pinned_versions is not None else None
    )

    valid: list[PolicyBasisEntry] = []
    for entry in evidence.policy_basis:
        # Check 1: clause_id must exist in the retrieved set.
        clause = clause_map.get(entry.clause_id)
        if clause is None:
            continue  # unknown id → rejected

        # Check 2: quoted_text must be a substring of THAT clause's text.
        needle = _normalize_ws(entry.quoted_text)
        if needle not in _normalize_ws(clause.text):
            continue  # quote doesn't match this clause's text → rejected

        # Check 3: version equality (skip when either version is None).
        if (
            clause.policy_version is not None
            and pinned_policy_version is not None
            and clause.policy_version != pinned_policy_version
        ):
            continue  # version mismatch → rejected

        valid.append(entry)
    return valid


# ---------------------------------------------------------------------------
# §5.6 — warranty window math (snapshot-derived, component-capped)
# ---------------------------------------------------------------------------

class _WarrantyState:
    """Tri-state warranty evaluation result (§0.7 / §5.6).

    Only EXPIRED may produce a DENIED verdict on the expiry path.
    UNKNOWN must route to ESCALATED — missing registry dates are NOT an
    objective expiry fact and must never auto-deny.
    """
    IN_WINDOW = "IN_WINDOW"
    EXPIRED   = "EXPIRED"
    UNKNOWN   = "UNKNOWN"


def _add_months(d: date, months: int) -> date:
    """Add `months` calendar months to `d`, clamping day to month-end."""
    month = d.month - 1 + months
    year = d.year + month // 12
    month = month % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _parse_date(ds: str) -> date:
    return date.fromisoformat(ds)


def _in_warranty(
    snapshot: EntitlementSnapshot,
    component: ComponentEnum,
    incident_date: date,
) -> tuple[str, date]:
    """Return (warranty_state, effective_end) — tri-state per §0.7/§5.6.

    warranty_state is one of _WarrantyState.{IN_WINDOW, EXPIRED, UNKNOWN}.

    Resolution order:
    1. Both activation_date AND manufacture_date present → compute
       min(activation+24mo, manufacture+26mo) capped by component term.
       incident past effective_end → EXPIRED; else IN_WINDOW.
    2. Only warranty_end present (dates absent) → use it as the fallback:
       incident past warranty_end → EXPIRED; else IN_WINDOW.
    3. Neither dates nor warranty_end present → UNKNOWN.
       Callers MUST route UNKNOWN to ESCALATED, never DENIED (§0.7).

    General window: min(activation+24mo, manufacture+26mo).
    Component cap: activation + COMPONENT_TERM_MONTHS[component] (if present).
    Effective end: min(general_end, component_end).
    """
    if snapshot.activation_date is not None and snapshot.manufacture_date is not None:
        activation = _parse_date(snapshot.activation_date)
        manufacture = _parse_date(snapshot.manufacture_date)
        general_end = min(
            _add_months(activation, 24),
            _add_months(manufacture, 26),
        )

        term_months = COMPONENT_TERM_MONTHS.get(component)
        if term_months is not None:
            component_end = _add_months(activation, term_months)
            effective_end = min(general_end, component_end)
        else:
            effective_end = general_end

        state = _WarrantyState.IN_WINDOW if incident_date <= effective_end else _WarrantyState.EXPIRED
        return state, effective_end

    # Dates absent — try the stored warranty_end as a fallback.
    if snapshot.warranty_end is not None:
        warranty_end_date = _parse_date(snapshot.warranty_end)
        state = _WarrantyState.IN_WINDOW if incident_date <= warranty_end_date else _WarrantyState.EXPIRED
        return state, warranty_end_date

    # Neither dates nor warranty_end present — clock is unestablishable.
    return _WarrantyState.UNKNOWN, date.max


# ---------------------------------------------------------------------------
# Output builders (keep DecisionOutput construction DRY)
# ---------------------------------------------------------------------------

def _denied(
    component: ComponentEnum,
    policy_basis: list[PolicyBasisEntry],
    rationale: str,
    evidence_used: list[str] | None = None,
    escalation_reason: str | None = None,
) -> DecisionOutput:
    return DecisionOutput(
        decision=DecisionVerdict.DENIED,
        component=component,
        confidence=1.0,
        rationale=rationale,
        policy_basis=policy_basis,
        evidence_used=evidence_used or [],
        escalation_reason=escalation_reason,
    )


def _escalated(
    component: ComponentEnum,
    reason: str,
    policy_basis: list[PolicyBasisEntry] | None = None,
    missing_or_blocking: list[str] | None = None,
) -> DecisionOutput:
    return DecisionOutput(
        decision=DecisionVerdict.ESCALATED,
        component=component,
        confidence=0.0,
        rationale=reason,
        policy_basis=policy_basis or [],
        escalation_reason=reason,
        missing_or_blocking=missing_or_blocking or [],
    )


def _needs_more_info(
    component: ComponentEnum,
    reason: str,
    missing: list[str] | None = None,
    policy_basis: list[PolicyBasisEntry] | None = None,
) -> DecisionOutput:
    return DecisionOutput(
        decision=DecisionVerdict.NEEDS_MORE_INFO,
        component=component,
        confidence=0.0,
        rationale=reason,
        policy_basis=policy_basis or [],
        missing_or_blocking=missing or [reason],
    )


def _approved(
    component: ComponentEnum,
    policy_basis: list[PolicyBasisEntry],
    rationale: str,
    evidence_used: list[str] | None = None,
) -> DecisionOutput:
    return DecisionOutput(
        decision=DecisionVerdict.APPROVED,
        component=component,
        confidence=1.0,
        rationale=rationale,
        policy_basis=policy_basis,
        evidence_used=evidence_used or [],
    )


# ---------------------------------------------------------------------------
# Helpers for fetching clauses from the retrieved set by id
# ---------------------------------------------------------------------------

def _clause_by_id(retrieved_policy: PolicyResult, clause_id: str) -> Optional[PolicyClause]:
    for c in retrieved_policy.clauses:
        if c.clause_id == clause_id:
            return c
    return None


def _basis_from_id(retrieved_policy: PolicyResult, clause_id: str, applied_as: str) -> Optional[PolicyBasisEntry]:
    """Build a PolicyBasisEntry from a retrieved clause — guaranteed verbatim."""
    clause = _clause_by_id(retrieved_policy, clause_id)
    if clause is None:
        return None
    return PolicyBasisEntry(clause_id=clause_id, quoted_text=clause.text, applied_as=applied_as)


def _valid_entry_for_id(
    valid_citations: list[PolicyBasisEntry],
    retrieved_policy: PolicyResult,
    clause_id: str,
    applied_as: str,
) -> Optional[PolicyBasisEntry]:
    """Return the first valid citation matching clause_id; if none, try to build
    one from the retrieved set so engine-generated deny/approve paths always have
    a citation (the retrieved clause text is always a valid substring of itself)."""
    for e in valid_citations:
        if e.clause_id == clause_id:
            return e
    # Engine builds the citation directly from the retrieved policy (always valid).
    return _basis_from_id(retrieved_policy, clause_id, applied_as)


# ---------------------------------------------------------------------------
# §5.4 — subjective exclusion check (NEVER DENIED, always ESCALATED)
# ---------------------------------------------------------------------------

_SUBJECTIVE_FIELDS_TO_CLAUSE = {
    "corrosion": ("excl.environmental", "subjective corrosion finding; independent corroboration required"),
    "liquid_indicator": ("excl.environmental", "subjective liquid_indicator finding; independent corroboration required"),
    "broken_seal_tampering": ("excl.tampering", "subjective tamper/broken-seal finding; independent corroboration required"),
    "cosmetic_only": ("excl.cosmetic", "subjective cosmetic_only finding; human review required"),
    "debris_infestation": ("excl.debris", "subjective debris/infestation finding; independent corroboration required"),
}


def _has_covered_display_defect(
    latest_ok_report: DamageReportOK, component: ComponentEnum
) -> bool:
    """True iff this LED-display claim's report shows a policy-COVERED display
    defect (dead pixels or total backlight failure — comp.led_display_touchscreen).

    Used so an INCIDENTAL cosmetic_only finding (e.g. surface scuffs / dust on the
    bezel) cannot short-circuit the subjective-exclusion gate and mask the dominant,
    covered defect. When True, the cosmetic exclusion yields and the claim proceeds
    to the touchscreen evidence-type gate (§5.3 / R4), which requires a diagnostic
    test-pattern capture to count dead pixels against the policy's >5 threshold.
    """
    if component != ComponentEnum.LED_DISPLAY_TOUCHSCREEN:
        return False
    cats = latest_ok_report.report.damage_categories
    return cats.dead_pixels.present or cats.backlight_failure.present


def _check_subjective_exclusions(
    latest_ok_report: Optional[DamageReportOK],
    component: ComponentEnum,
    valid_citations: list[PolicyBasisEntry],
    retrieved_policy: PolicyResult,
) -> Optional[DecisionOutput]:
    """§5.4: if any subjective exclusion is present → ESCALATED. Never DENIED.
    Returns a DecisionOutput if an exclusion fires, else None.

    EXCEPTION (cosmetic subordination): a cosmetic_only finding is the WEAKEST
    exclusion ("does not impact functional performance"). When it co-occurs with a
    policy-COVERED functional defect on the SAME component (today: dead pixels /
    backlight on the LED display), the cosmetic finding is subordinate and must NOT
    escalate — the claim yields to the covered-defect path so it reaches the
    touchscreen evidence-type gate (→ NEEDS_MORE_INFO requesting a diagnostic
    capture) instead of a misleading 'cosmetic_only' ESCALATED. The more serious
    exclusions (corrosion / liquid_indicator / tamper / debris) are NOT subordinate
    and always fire.
    """
    if latest_ok_report is None:
        return None
    cats = latest_ok_report.report.damage_categories
    for field_name, (clause_id, reason) in _SUBJECTIVE_FIELDS_TO_CLAUSE.items():
        finding = getattr(cats, field_name)
        if not finding.present:
            continue
        if field_name == "cosmetic_only" and _has_covered_display_defect(
            latest_ok_report, component
        ):
            # Incidental cosmetic alongside a covered display defect → yield.
            continue
        # Build policy_basis from the retrieved clause if available.
        basis_entry = _valid_entry_for_id(valid_citations, retrieved_policy, clause_id, "exclusion")
        basis = [basis_entry] if basis_entry else []
        return _escalated(component, reason, policy_basis=basis)
    return None


# ---------------------------------------------------------------------------
# §5.5 — lightning-vs-fire branch
# ---------------------------------------------------------------------------

def _is_lightning_cause(classified_issue: Optional[Issue]) -> bool:
    if classified_issue is None:
        return False
    cause = classified_issue.get("claimed_cause", "") if isinstance(classified_issue, dict) else ""
    if not cause:
        return False
    return bool(_LIGHTNING_CAUSE_WORDS.search(cause))


def _is_fire_cause(
    classified_issue: Optional[Issue],
    latest_ok_report: Optional[DamageReportOK],
) -> bool:
    """Fire is an objective damage state: burn_fire damage category OR fire keyword in cause."""
    if latest_ok_report is not None:
        if latest_ok_report.report.damage_categories.burn_fire.present:
            return True
    if classified_issue is not None:
        cause = classified_issue.get("claimed_cause", "") if isinstance(classified_issue, dict) else ""
        if cause and _FIRE_CAUSE_WORDS.search(cause):
            return True
    return False


def _lightning_fire_branch(
    classified_issue: Optional[Issue],
    latest_ok_report: Optional[DamageReportOK],
    snapshot: Optional[EntitlementSnapshot],
    component: ComponentEnum,
    valid_citations: list[PolicyBasisEntry],
    retrieved_policy: PolicyResult,
    incident_date: Optional[date] = None,
) -> Optional[DecisionOutput]:
    """§5.5: handle lightning→(approved|denied|escalated).
    Returns DecisionOutput if the lightning branch fires, else None.

    Fire is handled in GATE 2c (objective deny, before the subjective gate) and
    will never reach this function.  This branch is now lightning-only.

    Lightning coverage is CAUSE-based (§5.5): when protector is registry-proven
    present, APPROVED is returned here — BEFORE any component-specific evidence-type
    or diagnostic gates — subject only to window/term math.  Component gates are
    irrelevant for lightning; the environmental/lightning proviso is the controlling rule.
    """
    env_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "excl.environmental", "exclusion")
    env_basis = [env_entry] if env_entry else []

    # G5 — lightning: registry-proven fact gates coverage
    if _is_lightning_cause(classified_issue):
        if snapshot is None:
            return _escalated(component, "surge-protector presence not establishable (no snapshot)", policy_basis=env_basis)
        proof = snapshot.approved_surge_protector
        if proof is None:
            # No proof field at all — unknown → escalate
            return _escalated(component, "surge-protector presence not establishable from registry", policy_basis=env_basis)
        if proof.present is True:
            # Registry-proven protector present: coverage is cause-based (§5.5).
            # Return APPROVED (or DENIED if expired) NOW — before component evidence-type
            # gates, which are irrelevant for lightning claims.
            if incident_date is not None:
                w_state, effective_end = _in_warranty(snapshot, component, incident_date)
                if w_state == _WarrantyState.EXPIRED:
                    exp_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "gen.scope", "exclusion")
                    return _denied(
                        component,
                        policy_basis=[exp_entry] if exp_entry else env_basis,
                        rationale=f"lightning_expired: protector present but outside warranty window "
                                  f"(effective_end={effective_end}) (§5.5/§5.6)",
                    )
                if w_state == _WarrantyState.UNKNOWN:
                    # Clock unestablishable — cannot confirm in-window; fail-closed (§0.7/§5.6)
                    return _escalated(
                        component,
                        "warranty clock not establishable (no activation/manufacture dates or warranty_end); "
                        "cannot confirm lightning claim is in-window (§0.7/§5.6)",
                        policy_basis=env_basis,
                    )
            basis = env_basis[:]
            return _approved(
                component,
                policy_basis=basis or valid_citations[:1],
                rationale="G5: lightning + registry-proven approved surge protector → APPROVED "
                          "(cause-based §5.5; component diagnostic gates not applicable)",
            )
        if proof.present is False:
            # Registry-proven absent → DENIED (objective)
            return _denied(
                component,
                policy_basis=env_basis,
                rationale="lightning_no_protector (registry-proven): approved surge protector not registered (G5)",
            )
        # proof.present is None — not establishable → ESCALATED
        return _escalated(component, "surge-protector presence not establishable from registry", policy_basis=env_basis)

    return None  # no fire/lightning


# ---------------------------------------------------------------------------
# §5.5a — housing structural crack cause gate
# ---------------------------------------------------------------------------

def _is_accidental_cause(classified_issue: Optional[Issue]) -> Optional[bool]:
    """Return True if cause is established-accidental, None if cause unknown/unestablishable,
    False if cause is established as covered (material/workmanship defect).
    None triggers ESCALATED/NEEDS_MORE_INFO (fail-closed, §5.5a)."""
    if classified_issue is None:
        return None  # no issue data → cause not establishable → fail-closed
    cause = (classified_issue.get("claimed_cause", "") or "") if isinstance(classified_issue, dict) else ""
    if not cause:
        return None  # no cause text → not establishable → fail-closed
    if _ACCIDENTAL_CAUSE_WORDS.search(cause):
        return True
    # Non-accidental cause keywords (defect, material, workmanship, manufacturing)
    if re.search(r"\b(defect|material|workmanship|manufacturing|spontaneous)\b", cause, re.IGNORECASE):
        return False  # covered cause
    # Cause present but not clearly classifiable → not establishable
    return None


def _housing_structural_crack_branch(
    classified_issue: Optional[Issue],
    latest_ok_report: Optional[DamageReportOK],
    snapshot: Optional[EntitlementSnapshot],
    component: ComponentEnum,
    valid_citations: list[PolicyBasisEntry],
    retrieved_policy: PolicyResult,
    incident_date: date,
) -> Optional[DecisionOutput]:
    """§5.5a / R8 / R8a / R9: housing structural crack — cause-gated.

    Returns DecisionOutput if housing crack branch fires, else None.
    The branch fires when:
      - component is external_housing, OR
      - validator_report shows structural_crack (reroute from touchscreen R5).
    """
    # Only fire this branch for external_housing component
    if component != ComponentEnum.EXTERNAL_HOUSING:
        return None

    has_structural_crack = (
        latest_ok_report is not None
        and latest_ok_report.report.damage_categories.structural_crack.present
    )

    if not has_structural_crack:
        # No structural crack reported for housing — this branch doesn't apply
        return None

    is_cosmetic = (
        latest_ok_report is not None
        and latest_ok_report.report.damage_categories.cosmetic_only.present
    )

    if is_cosmetic:
        # R9/G6: cosmetic_only is a subjective visual exclusion → ESCALATED
        cosmetic_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "excl.cosmetic", "exclusion")
        return _escalated(
            component,
            "cosmetic_only finding is a subjective visual exclusion (R9/G6); human review required",
            policy_basis=[cosmetic_entry] if cosmetic_entry else [],
        )

    # Cause gate (§5.5a)
    accidental = _is_accidental_cause(classified_issue)

    gen_scope_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "gen.scope", "exclusion")
    housing_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "comp.external_housing", "coverage")

    if accidental is True:
        # R8a: established accidental/customer-caused → DENIED
        # Operative citation: gen.scope (controlling); housing clause for context.
        basis: list[PolicyBasisEntry] = []
        if gen_scope_entry:
            basis.append(gen_scope_entry)
        if housing_entry:
            basis.append(housing_entry)
        return _denied(
            component,
            policy_basis=basis,
            rationale=(
                "accidental_damage: cause established as accidental/customer-caused "
                "(drop/fell/impact); not a material defect under Normal Use (R8a §5.5a). "
                "gen.scope is the controlling citation."
            ),
        )

    if accidental is None:
        # Cause not establishable → ESCALATED / NEEDS_MORE_INFO
        return _escalated(
            component,
            "crack cause not establishable (defect vs accidental); Normal-Use not established (§5.5a)",
            missing_or_blocking=[
                "Normal-Use / cause attestation",
                "clearer structural capture distinguishing crack from cosmetic",
            ],
        )

    # accidental is False → covered cause (material/workmanship defect), continue to window check
    if snapshot is None:
        # No snapshot → clock unestablishable; fail-closed (§0.7)
        return _escalated(
            component,
            "warranty clock not establishable (no entitlement snapshot); "
            "cannot confirm housing crack claim is in-window (§0.7/§5.6)",
        )
    w_state, effective_end = _in_warranty(snapshot, component, incident_date)
    if w_state == _WarrantyState.UNKNOWN:
        return _escalated(
            component,
            "warranty clock not establishable (no activation/manufacture dates or warranty_end); "
            "cannot confirm housing crack claim is in-window (§0.7/§5.6)",
        )
    if w_state == _WarrantyState.EXPIRED:
        exp_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "gen.scope", "exclusion")
        return _denied(
            component,
            policy_basis=[exp_entry] if exp_entry else [],
            rationale=f"expired_entitlement: housing structural crack outside warranty window (effective_end={effective_end})",
        )

    basis_approved: list[PolicyBasisEntry] = []
    if housing_entry:
        basis_approved.append(housing_entry)
    if gen_scope_entry:
        basis_approved.append(gen_scope_entry)
    return _approved(
        component,
        policy_basis=basis_approved,
        rationale="housing structural crack: defect-caused, in-window, covered under R8",
    )


# ---------------------------------------------------------------------------
# Main decide() function — the §5.10 decision-flow diagram
# ---------------------------------------------------------------------------

def decide(
    evidence: AdjudicationEvidence,
    retrieved_policy: PolicyResult,
    *,
    entitlement_snapshot: Optional[EntitlementSnapshot] = None,
    classified_issue: Optional[Issue] = None,
    validator_reports: Optional[list] = None,   # list[VoltEdgeDamageReport]; use latest OK report
    contradictions: Optional[list[str]] = None,
    pinned_versions: Optional[PinnedVersions] = None,
    incident_date: Optional[date] = None,        # default date.today(); callers pass the PINNED date
) -> DecisionOutput:
    """Render the binding verdict.  Pure, deterministic, reproducible.

    The wall clock is NOT a hidden input: the adjudication ("as-of") date is
    resolved ONCE here (``incident_date`` when supplied — callers pass the claim's
    PINNED, persisted date — else ``date.today()`` as a legacy fallback for logs
    that predate the pinned field) and stamped into ``DecisionOutput.as_of_date``.
    Replaying or re-running with the same pinned date yields the same window verdict
    byte-for-byte; the core itself never reads ``date.today()`` again.
    """
    incident = incident_date or date.today()
    result = _decide_core(
        evidence,
        retrieved_policy,
        entitlement_snapshot=entitlement_snapshot,
        classified_issue=classified_issue,
        validator_reports=validator_reports,
        contradictions=contradictions,
        pinned_versions=pinned_versions,
        incident=incident,
    )
    # Stamp the RESOLVED as-of date so the verdict record is self-describing and
    # auditable (round-trips through the DECISION_RENDERED payload's decision dump).
    result.as_of_date = incident.isoformat()
    return result


def _decide_core(
    evidence: AdjudicationEvidence,
    retrieved_policy: PolicyResult,
    *,
    entitlement_snapshot: Optional[EntitlementSnapshot] = None,
    classified_issue: Optional[Issue] = None,
    validator_reports: Optional[list] = None,
    contradictions: Optional[list[str]] = None,
    pinned_versions: Optional[PinnedVersions] = None,
    incident: date,
) -> DecisionOutput:
    """The pure decision-flow diagram (§5.10).  ``incident`` is the resolved as-of
    date — passed in, never read from the clock inside this body.

    Decision order (§5.10 fail-safe diagram):
    1. GATE 1 — citation validity (abstain → NEEDS_MORE_INFO; <1 valid → ESCALATED)
    2. OBJECTIVE auto-DENY facts (void, counterfeit, expired, fire);
       recall_batch is an ESCALATE (safety review), checked here but never auto-denies
    3. SUBJECTIVE visual exclusions → ESCALATED (§0.5 invariant)
    4. LIGHTNING-vs-FIRE branch (§5.5)
    5. CAUSE gate for housing structural crack (§5.5a)
    6. EVIDENCE-TYPE gate per predicate (§5.3)
    7. COMPONENT PREDICATE + WINDOW (§5.2 / §5.6) → APPROVED or DENIED/NEEDS_MORE_INFO
    """

    # Find the latest OK validator report (used for damage_categories checks)
    latest_ok: Optional[DamageReportOK] = None
    if validator_reports:
        for r in reversed(validator_reports):
            if hasattr(r, "status") and r.status == "ok":
                latest_ok = r
                break

    # ------------------------------------------------------------------
    # §2.5/§5.8 — derive the binding component from TYPED evidence only.
    # Derivation order:
    #   1. latest OK validator report's detected_component
    #   2. else classified_issue.component
    #   3. else evidence.component (last resort — no typed source present)
    # If a typed source exists AND evidence.component disagrees → ESCALATED.
    # The LLM's evidence.component MUST NOT select the predicate row when a
    # typed source is available.
    # ------------------------------------------------------------------
    typed_component: Optional[ComponentEnum] = None
    if latest_ok is not None:
        typed_component = latest_ok.report.detected_component
    elif classified_issue is not None:
        ci_comp = classified_issue.get("component") if isinstance(classified_issue, dict) else None
        if ci_comp is not None:
            typed_component = ci_comp

    if typed_component is not None:
        if typed_component != evidence.component:
            # LLM component disagrees with typed evidence → immediate ESCALATED (§2.5/§5.8).
            # The LLM cannot override typed evidence; treat as a contradiction.
            return _escalated(
                typed_component,
                f"component_contradiction: typed evidence says {typed_component!r} but "
                f"evidence.component says {evidence.component!r}; "
                "LLM cannot override typed evidence (§2.5/§5.8)",
            )
        component = typed_component
    else:
        # No typed source — fall back to LLM advisory (last resort, §2.5)
        component = evidence.component

    # ------------------------------------------------------------------
    # GATE 1 — citation validity (§2.7 / §5.10)
    # ------------------------------------------------------------------
    if retrieved_policy.abstain:
        # FAIL-CLOSED on a GENUINE abstain (§4.5/§0.7). With per-aspect MAX scoring an
        # on-target clause clears τ, so an abstain at this gate means NO clause cleared
        # the citation threshold for an otherwise-valid claim — nothing to cite, and
        # re-asking the customer cannot produce a policy clause. Route to human review
        # (ESCALATED, a FINALIZED verdict) instead of looping NEEDS_MORE_INFO.
        return _escalated(
            component,
            "no policy clause cleared the citation threshold; "
            "routing to human review (fail-closed §4.5/§0.7)",
            missing_or_blocking=["policy clause for this claim aspect"],
        )

    valid_citations = validate_citations(evidence, retrieved_policy, pinned_versions=pinned_versions)
    if len(valid_citations) < 1:
        return _escalated(
            component,
            "no valid verbatim citation: all policy_basis quoted_text strings failed "
            "the cite-or-abstain substring gate (§2.7)",
        )

    # ------------------------------------------------------------------
    # GATE 2 — OBJECTIVE auto-DENY facts (snapshot/ledger) — §5.4
    # ------------------------------------------------------------------
    if entitlement_snapshot is not None:
        snapshot = entitlement_snapshot

        # void_serial
        if snapshot.void:
            void_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "gen.scope", "exclusion")
            return _denied(
                component,
                policy_basis=[void_entry] if void_entry else valid_citations[:1],
                rationale="void_serial: entitlement_snapshot.void=True (objective exclusion §5.4)",
            )

        # counterfeit_serial
        if snapshot.counterfeit:
            cf_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "gen.scope", "exclusion")
            return _denied(
                component,
                policy_basis=[cf_entry] if cf_entry else valid_citations[:1],
                rationale="counterfeit_serial: entitlement_snapshot.counterfeit=True (objective exclusion §5.4)",
            )

        # recall_batch — registry-flagged safety recall → ESCALATED (NOT auto-deny).
        # Unlike void/counterfeit (objective DENY of a non-genuine/forfeited device), a
        # recall on a genuine device is a safety condition that must route to a human:
        # never auto-approve, never auto-deny (§0.7 fail-closed; ARCHITECTURE §3.5). It is
        # checked before the expiry gate so a recalled-but-out-of-warranty device still
        # reaches human review rather than a silent expiry DENY.
        if snapshot.recall_batch:
            return _escalated(
                component,
                "recall_batch: entitlement_snapshot.recall_batch=True → human safety review (§3.5)",
            )

        # expired_entitlement — §5.6: canonical window recompute is the SINGLE expiry gate.
        # When activation_date and manufacture_date are both present, recompute the general
        # window as min(activation+24mo, manufacture+26mo) and use that as the authoritative
        # general_end.  warranty_end is audited against it: disagreement → ESCALATED (registry
        # inconsistency), not DENIED.  Only fall back to warranty_end when the dates needed
        # for recompute are absent (fail-closed per §0.7).
        if snapshot.activation_date is not None and snapshot.manufacture_date is not None:
            activation = _parse_date(snapshot.activation_date)
            manufacture = _parse_date(snapshot.manufacture_date)
            recomputed_general_end = min(
                _add_months(activation, 24),
                _add_months(manufacture, 26),
            )
            # Audit warranty_end against recomputed value — mismatch is a registry inconsistency.
            if snapshot.warranty_end is not None:
                stored_end = _parse_date(snapshot.warranty_end)
                if stored_end != recomputed_general_end:
                    return _escalated(
                        component,
                        f"registry_inconsistency: warranty_end {stored_end} disagrees with "
                        f"recomputed general_end {recomputed_general_end} "
                        f"(activation+24mo={_add_months(activation, 24)}, "
                        f"manufacture+26mo={_add_months(manufacture, 26)}) (§5.6)",
                    )
            # General window expiry: deny only if incident is past the RECOMPUTED end.
            if incident > recomputed_general_end:
                exp_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "gen.scope", "exclusion")
                return _denied(
                    component,
                    policy_basis=[exp_entry] if exp_entry else valid_citations[:1],
                    rationale=f"expired_entitlement: incident {incident} after recomputed "
                              f"general_end {recomputed_general_end} (§5.6)",
                )
        elif snapshot.warranty_end is not None:
            # Fallback: activation/manufacture absent — use stored warranty_end (fail-closed §0.7).
            warranty_end_date = _parse_date(snapshot.warranty_end)
            if incident > warranty_end_date:
                exp_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "gen.scope", "exclusion")
                return _denied(
                    component,
                    policy_basis=[exp_entry] if exp_entry else valid_citations[:1],
                    rationale=f"expired_entitlement: incident {incident} after warranty_end "
                              f"{warranty_end_date} (fallback, no activation/manufacture dates) (§5.6)",
                )

    # ------------------------------------------------------------------
    # GATE 2b — CONTRADICTIONS gate (§2.8 / §5.8)
    # Placement: AFTER objective-deny facts (void/counterfeit/expired/fire still DENY)
    # but BEFORE any APPROVED can be returned.  A non-empty union can never yield
    # APPROVED — route to ESCALATED (fail-closed §0.7).
    # Union: the `contradictions` param AND evidence.contradictions (the LLM-populated
    # field).  Both must be checked; relying only on the param allows LLM-surfaced
    # contradictions to slip through to APPROVED.
    # ------------------------------------------------------------------
    _all_contradictions = list(contradictions or []) + list(evidence.contradictions or [])
    if _all_contradictions:
        return _escalated(
            component,
            f"unresolved contradictions present: {_all_contradictions[0]!r}"
            + (f" (and {len(_all_contradictions) - 1} more)" if len(_all_contradictions) > 1 else ""),
        )

    # ------------------------------------------------------------------
    # GATE 2c — FIRE objective auto-DENY (§5.10 / §5.4)
    # Fire is an OBJECTIVE damage fact (burn_fire.present OR fire keyword in
    # claimed_cause).  It must be checked BEFORE the subjective-exclusion gate
    # (GATE 3) so that a concurrent subjective finding (corrosion, liquid_indicator)
    # cannot mask the fire deny and produce ESCALATED instead of DENIED.
    # ------------------------------------------------------------------
    if _is_fire_cause(classified_issue, latest_ok):
        env_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "excl.environmental", "exclusion")
        env_basis = [env_entry] if env_entry else valid_citations[:1]
        return _denied(
            component,
            policy_basis=env_basis,
            rationale="fire/burn damage is an objective exclusion (§5.10 / G4); evaluated before subjective gate",
        )

    # ------------------------------------------------------------------
    # GATE 3 — SUBJECTIVE visual exclusions → ESCALATED (§0.5 / §5.4)
    # ------------------------------------------------------------------
    subjective_result = _check_subjective_exclusions(
        latest_ok, component, valid_citations, retrieved_policy
    )
    if subjective_result is not None:
        return subjective_result

    # ------------------------------------------------------------------
    # GATE 4 — LIGHTNING branch (§5.5)
    # Lightning coverage is cause-based; when protector=True the branch returns
    # APPROVED (or DENIED if expired) directly — before component diagnostic gates.
    # Fire is handled in GATE 2c above; this branch handles lightning only.
    # Lightning with protector=False→DENIED; None→ESCALATED.
    # ------------------------------------------------------------------
    lightning_fire_result = _lightning_fire_branch(
        classified_issue, latest_ok, entitlement_snapshot,
        component, valid_citations, retrieved_policy,
        incident_date=incident,
    )
    if lightning_fire_result is not None:
        return lightning_fire_result

    # ------------------------------------------------------------------
    # GATE 5 — CAUSE gate for housing structural crack (§5.5a)
    # Reroute: if component is LED touchscreen but structural crack is in report,
    # reroute to housing predicate (R5 → R8/R8a/R9).
    # ------------------------------------------------------------------

    # Resolve the effective component for predicate evaluation.
    # R5: touchscreen + structural_crack → reroute to housing
    eval_component = component
    if (
        component == ComponentEnum.LED_DISPLAY_TOUCHSCREEN
        and latest_ok is not None
        and latest_ok.report.damage_categories.structural_crack.present
    ):
        eval_component = ComponentEnum.EXTERNAL_HOUSING

    housing_result = _housing_structural_crack_branch(
        classified_issue, latest_ok, entitlement_snapshot,
        eval_component, valid_citations, retrieved_policy, incident,
    )
    if housing_result is not None:
        return housing_result

    # ------------------------------------------------------------------
    # GATE 6 — EVIDENCE-TYPE gate per predicate (§5.3)
    # ------------------------------------------------------------------
    if eval_component == ComponentEnum.LED_DISPLAY_TOUCHSCREEN:
        # Touchscreen predicates need a guided test-pattern capture to be admissible.
        # Per §5.3/§6.1, dead_pixel_count and backlight_failure are only valid evidence
        # when the report's image_type is "diagnostic_capture"; a casual device_photo
        # is never admissible regardless of what count it carries.  The engine is the
        # binding authority and enforces this itself (the validator may not have been used).
        is_diagnostic = (
            latest_ok is not None
            and latest_ok.report.image_type == "diagnostic_capture"
        )
        has_admissible_dead_pixel_count = (
            is_diagnostic and latest_ok.report.dead_pixel_count is not None
        )
        if not has_admissible_dead_pixel_count:
            # Cite the display coverage clause: its ">5 dead pixels" threshold is WHY
            # a countable diagnostic capture is required, so the request is self-
            # explaining. Cite-or-abstain holds — attached only if the clause was
            # retrieved (else _valid_entry_for_id returns None and we cite nothing).
            ts_coverage_entry = _valid_entry_for_id(
                valid_citations, retrieved_policy, "comp.led_display_touchscreen", "coverage"
            )
            return _needs_more_info(
                component,
                "touchscreen pixel/backlight claim requires a guided test-pattern capture "
                "(image_type='diagnostic_capture'); "
                + (
                    f"report has image_type={latest_ok.report.image_type!r} which is not admissible (§5.3/§6.1 / R4)"
                    if latest_ok is not None
                    else "dead_pixel_count is null (§5.3 / R4)"
                ),
                missing=["guided_test_pattern (DIAGNOSTIC_CAPTURE)"],
                policy_basis=[ts_coverage_entry] if ts_coverage_entry else [],
            )

    # ------------------------------------------------------------------
    # GATE 7 — COMPONENT PREDICATE + WINDOW (§5.2 / §5.6)
    # ------------------------------------------------------------------

    # Check component-specific term cap (for component-capped terms shorter than general window)
    if entitlement_snapshot is not None:
        w_state, effective_end = _in_warranty(entitlement_snapshot, eval_component, incident)
        if w_state == _WarrantyState.EXPIRED:
            exp_entry = _valid_entry_for_id(valid_citations, retrieved_policy, "gen.scope", "exclusion")
            return _denied(
                eval_component,
                policy_basis=[exp_entry] if exp_entry else valid_citations[:1],
                rationale=f"expired_entitlement: incident {incident} outside component-effective window "
                          f"(effective_end={effective_end}, component={eval_component}) (§5.6)",
            )
        if w_state == _WarrantyState.UNKNOWN:
            # Clock unestablishable — missing registry dates are not an objective expiry fact;
            # fail-closed per §0.7: route to ESCALATED, never DENIED.
            return _escalated(
                eval_component,
                "warranty clock not establishable (no activation/manufacture dates or warranty_end); "
                "cannot confirm claim is in-window — needs registry review (§0.7/§5.6)",
            )

    # ------------------------------------------------------------------
    # GATE 7a — VISUAL EVIDENCE gate (§0.6/§2.8/§5.3)
    # The coverage predicate cannot be established by LLM advisory evidence
    # alone.  At least one admissible OK validator report (DamageReportOK)
    # must be present before any APPROVED verdict can be returned from GATE 7.
    # Scope: ONLY this APPROVE path — objective DENYs, subjective→ESCALATED,
    # and the lightning cause-based APPROVED (GATE 4) are all unaffected.
    # ------------------------------------------------------------------
    if latest_ok is None:
        return _needs_more_info(
            eval_component,
            "visual evidence required: at least one device photo (DamageReportOK) must "
            "be present to establish the coverage predicate (§0.6/§2.8/§5.3)",
            missing=["visual evidence of the damage (at least one device photo)"],
        )

    # R1: main_logic_board + material_defect → APPROVED
    if eval_component == ComponentEnum.MAIN_LOGIC_BOARD:
        logic_entry = _valid_entry_for_id(
            valid_citations, retrieved_policy, "comp.main_logic_board", "coverage"
        )
        basis: list[PolicyBasisEntry] = [logic_entry] if logic_entry else valid_citations[:1]
        return _approved(
            eval_component,
            policy_basis=basis,
            rationale="R1: main_logic_board material/workmanship defect, in-window → APPROVED (Full replacement.)",
        )

    # R2/R3: led_display_touchscreen — dead pixels / backlight
    if eval_component == ComponentEnum.LED_DISPLAY_TOUCHSCREEN:
        ts_entry = _valid_entry_for_id(
            valid_citations, retrieved_policy, "comp.led_display_touchscreen", "coverage"
        )
        if latest_ok is not None:
            dead_pixel_count = latest_ok.report.dead_pixel_count
            if dead_pixel_count is not None and dead_pixel_count > 5:
                # R2: APPROVED
                basis = [ts_entry] if ts_entry else valid_citations[:1]
                return _approved(
                    eval_component,
                    policy_basis=basis,
                    rationale=f"R2: dead_pixel_count={dead_pixel_count} > 5 → APPROVED",
                )
            backlight = latest_ok.report.damage_categories.backlight_failure.present
            if backlight:
                # R3: APPROVED (total backlight failure)
                basis = [ts_entry] if ts_entry else valid_citations[:1]
                return _approved(
                    eval_component,
                    policy_basis=basis,
                    rationale="R3: total backlight_failure confirmed → APPROVED",
                )
        # R4: predicate not satisfied → NEEDS_MORE_INFO
        return _needs_more_info(
            eval_component,
            "touchscreen predicate not satisfied: dead_pixel_count ≤ 5 and no total backlight failure (R4)",
        )

    # R6/R7: charging_cable_connector
    if eval_component == ComponentEnum.CHARGING_CABLE_CONNECTOR:
        cable_entry = _valid_entry_for_id(
            valid_citations, retrieved_policy, "comp.charging_cable_connector", "coverage"
        )
        # R7: external sheath cut (§5.2/§5.4) — objective exclusion.
        # A photo can reveal external sheath damage (structural_crack.present=True on the
        # cable).  This is an objective fact: sheath cuts are explicitly excluded by the
        # cable clause ("excludes external sheath cuts").  → DENIED immediately.
        # Internal wiring failure cannot be established from a photo alone; it requires a
        # bench/continuity test (cable_bench_result) which is unavailable at P0.  When
        # there is no visible sheath damage → NEEDS_MORE_INFO.
        if latest_ok is not None and latest_ok.report.damage_categories.structural_crack.present:
            return _denied(
                eval_component,
                policy_basis=[cable_entry] if cable_entry else valid_citations[:1],
                rationale=(
                    "sheath_cut: external sheath damage visible in photo (structural_crack.present=True); "
                    "comp.charging_cable_connector excludes external sheath cuts (R7/§5.2/§5.4)"
                ),
                evidence_used=["structural_crack"],
            )
        return _needs_more_info(
            eval_component,
            "cable internal wiring failure requires cable_bench_result (not a generic photo) (R6/§5.3)",
            missing=["cable_bench_result (bench diagnostic)"],
        )

    # No matching predicate — fail-closed
    # (Lightning with protector=True is now handled entirely in GATE 4 / _lightning_fire_branch)
    return _escalated(
        eval_component,
        "no component predicate matched; fail-closed (§0.7)",
        missing_or_blocking=["component-specific evidence or predicate match"],
    )
