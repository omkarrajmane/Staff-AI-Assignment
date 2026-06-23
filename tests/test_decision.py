"""Decision engine tests (TDD) — ARCHITECTURE.md §5, §2.5–2.7, §10.2, §10.3.

Every test was written BEFORE the corresponding engine code.  The fixture
policy clauses use verbatim texts from §4.3 / sample-policy.md so the
cite-or-abstain substring gate validates byte-for-byte.

Run: .venv/bin/python -m pytest tests/test_decision.py -q
"""

from datetime import date, timedelta
from typing import Optional

import pytest

from app.decision.engine import decide, validate_citations
from app.schemas.adjudication import AdjudicationEvidence, DecisionOutput, PolicyBasisEntry
from app.schemas.damage_report import (
    DamageCategories,
    DamageFinding,
    DamageReportBody,
    DamageReportOK,
)
from app.schemas.entitlement import EntitlementSnapshot, SurgeProtectorProof
from app.schemas.enums import ComponentEnum, DecisionVerdict, SeverityOrdinal
from app.schemas.policy import PolicyClause, PolicyResult
from app.schemas.state import Issue

# ---------------------------------------------------------------------------
# Verbatim clause texts from ARCHITECTURE.md §4.3 / sample-policy.md
# ---------------------------------------------------------------------------
CLAUSE_GEN_SCOPE = (
    'VoltEdge warrants that the hardware components (The "Product") will be free from '
    'material defects in workmanship and materials under "Normal Use."'
)
CLAUSE_COMP_MAIN_LOGIC_BOARD = "Full replacement."
CLAUSE_COMP_LED_DISPLAY_TOUCHSCREEN = "Only covers dead pixels (>5) or total backlight failure."
CLAUSE_COMP_CHARGING_CABLE_CONNECTOR = "Covers internal wiring failure; excludes external sheath cuts."
CLAUSE_COMP_EXTERNAL_HOUSING = "Covers structural cracks; excludes cosmetic scratches/fading."
CLAUSE_EXCL_ENVIRONMENTAL = (
    'Damage caused by submersion in liquid, fire, or "Acts of God" '
    "(lightning strikes are only covered if an approved VoltEdge surge protector was used)."
)
CLAUSE_EXCL_TAMPERING = (
    "Any evidence of the internal seal being broken or screws being replaced by non-authorized parts."
)
CLAUSE_EXCL_COSMETIC = (
    "Scratches, dents, or discoloration that do not impact the functional performance of the device."
)
CLAUSE_EXCL_DEBRIS = (
    'Build-up of "extreme debris" or insect infestation within the cooling vents.'
)


# ---------------------------------------------------------------------------
# Shared fixture factories
# ---------------------------------------------------------------------------

def _make_policy(*clause_tuples) -> PolicyResult:
    """Build a PolicyResult from (clause_id, text, score) tuples."""
    clauses = [PolicyClause(clause_id=cid, text=txt, score=sc) for cid, txt, sc in clause_tuples]
    max_score = max((c.score for c in clauses), default=0.0)
    return PolicyResult(clauses=clauses, max_score=max_score, abstain=(max_score < 0.50))


def _standard_policy() -> PolicyResult:
    """Full policy set used by most tests."""
    return _make_policy(
        ("gen.scope", CLAUSE_GEN_SCOPE, 0.9),
        ("comp.main_logic_board", CLAUSE_COMP_MAIN_LOGIC_BOARD, 0.9),
        ("comp.led_display_touchscreen", CLAUSE_COMP_LED_DISPLAY_TOUCHSCREEN, 0.9),
        ("comp.charging_cable_connector", CLAUSE_COMP_CHARGING_CABLE_CONNECTOR, 0.9),
        ("comp.external_housing", CLAUSE_COMP_EXTERNAL_HOUSING, 0.9),
        ("excl.environmental", CLAUSE_EXCL_ENVIRONMENTAL, 0.9),
        ("excl.tampering", CLAUSE_EXCL_TAMPERING, 0.9),
        ("excl.cosmetic", CLAUSE_EXCL_COSMETIC, 0.9),
        ("excl.debris", CLAUSE_EXCL_DEBRIS, 0.9),
    )


def _add_months(d: date, months: int) -> date:
    import calendar as _cal
    month = d.month - 1 + months
    year = d.year + month // 12
    month = month % 12 + 1
    day = min(d.day, _cal.monthrange(year, month)[1])
    return date(year, month, day)


def _snapshot_in_window(
    activation: date = date(2024, 1, 1),
    manufacture: date = date(2023, 11, 1),
    void: bool = False,
    counterfeit: bool = False,
    recall_batch: bool = False,
    surge_protector: SurgeProtectorProof | None = None,
) -> EntitlementSnapshot:
    warranty_end = min(
        _add_months(activation, 24),
        _add_months(manufacture, 26),
    )
    return EntitlementSnapshot(
        entitlement_id="ENT-001",
        serial="VE-SERIAL-001",
        activation_date=activation.isoformat(),
        manufacture_date=manufacture.isoformat(),
        warranty_end=warranty_end.isoformat(),
        void=void,
        counterfeit=counterfeit,
        recall_batch=recall_batch,
        approved_surge_protector=surge_protector,
    )


def _evidence(
    component: ComponentEnum,
    policy_basis: list[PolicyBasisEntry] | None = None,
) -> AdjudicationEvidence:
    return AdjudicationEvidence(
        component=component,
        rationale="test rationale",
        recommended_action="APPROVED",
        policy_basis=policy_basis or [],
    )


def _ok_report(
    component: ComponentEnum = ComponentEnum.MAIN_LOGIC_BOARD,
    structural_crack: bool = False,
    cosmetic_only: bool = False,
    dead_pixels: bool = False,
    dead_pixel_count: int | None = None,
    corrosion: bool = False,
    liquid_indicator: bool = False,
    broken_seal_tampering: bool = False,
    debris_infestation: bool = False,
    burn_fire: bool = False,
    image_type: str = "device_photo",
) -> DamageReportOK:
    cats = DamageCategories(
        structural_crack=DamageFinding(present=structural_crack, confidence=0.95, severity_ordinal=SeverityOrdinal.HIGH if structural_crack else SeverityOrdinal.NONE),
        cosmetic_only=DamageFinding(present=cosmetic_only, confidence=0.9),
        dead_pixels=DamageFinding(present=dead_pixels, confidence=0.9),
        corrosion=DamageFinding(present=corrosion, confidence=0.86, severity_ordinal=SeverityOrdinal.HIGH if corrosion else SeverityOrdinal.NONE),
        liquid_indicator=DamageFinding(present=liquid_indicator, confidence=0.9),
        broken_seal_tampering=DamageFinding(present=broken_seal_tampering, confidence=0.9),
        debris_infestation=DamageFinding(present=debris_infestation, confidence=0.9),
        burn_fire=DamageFinding(present=burn_fire, confidence=0.95),
    )
    body = DamageReportBody(
        image_type=image_type,
        detected_component=component,
        damage_categories=cats,
        dead_pixel_count=dead_pixel_count,
    )
    return DamageReportOK(report=body)


# ---------------------------------------------------------------------------
# Helper: build today-relative incident dates
# ---------------------------------------------------------------------------
TODAY = date(2025, 6, 22)


# ===========================================================================
# 1. GATE 1 — cite-or-abstain gate
# ===========================================================================

class TestCiteOrAbstainGate:
    """validate_citations returns the list of valid PolicyBasisEntry objects."""

    def test_valid_substring_accepted(self):
        """A quoted_text that IS a substring of a retrieved clause is valid."""
        policy = _standard_policy()
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.main_logic_board",
                quoted_text="Full replacement.",
                applied_as="coverage",
            )],
        )
        valid = validate_citations(ev, policy)
        assert len(valid) >= 1
        assert any(e.clause_id == "comp.main_logic_board" for e in valid)

    def test_fabricated_text_rejected(self):
        """A quoted_text that is NOT a substring of any retrieved clause is rejected."""
        policy = _standard_policy()
        ev = _evidence(
            ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.led_display_touchscreen",
                quoted_text="Touchscreen structural defects are fully covered.",  # fabricated
                applied_as="coverage",
            )],
        )
        valid = validate_citations(ev, policy)
        assert len(valid) == 0

    def test_no_valid_citations_routes_to_escalated(self):
        """If <1 valid citation after gate, decide() returns ESCALATED."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.main_logic_board",
                quoted_text="This text does not appear in any clause.",
                applied_as="coverage",
            )],
        )
        result = decide(
            ev,
            policy,
            entitlement_snapshot=snapshot,
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.ESCALATED

    def test_retriever_abstain_returns_escalated(self):
        """retrieved_policy.abstain=True → ESCALATED, fail-closed (§4.5/§0.7).

        Policy change: a GENUINE abstain (no clause clears τ) is now fail-closed to
        human review, NOT NEEDS_MORE_INFO. With per-aspect MAX scoring an on-target
        clause clears τ, so reaching GATE 1 with abstain=True means there is no clause
        to cite for an otherwise-valid claim — re-asking the customer cannot produce
        one, so the engine escalates to a human instead of looping NEEDS_MORE_INFO.
        """
        policy = PolicyResult(clauses=[], max_score=0.0, abstain=True)
        snapshot = _snapshot_in_window()
        ev = _evidence(ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(ev, policy, entitlement_snapshot=snapshot, incident_date=TODAY)
        assert result.decision == DecisionVerdict.ESCALATED

    def test_all_clause_scores_below_threshold_escalates(self):
        """A truly-abstaining result (clauses present but ALL scores < τ) → ESCALATED.

        Models a genuine no-clause-clears-τ retrieval: clauses ARE in the candidate
        set but every per-clause MAX score sits below the 0.50 threshold, so the
        PolicyResult is constructed with abstain=True (max_score 0.10 < 0.50). GATE 1
        must fail-closed to ESCALATED (human review), NOT NEEDS_MORE_INFO — there is
        no citable clause and re-asking the customer cannot conjure one (§4.5/§0.7).
        """
        policy = PolicyResult(
            clauses=[
                PolicyClause(clause_id="comp.main_logic_board", text=CLAUSE_COMP_MAIN_LOGIC_BOARD, score=0.10),
                PolicyClause(clause_id="gen.scope", text=CLAUSE_GEN_SCOPE, score=0.05),
            ],
            max_score=0.10,
            abstain=True,  # max_score 0.10 < τ 0.50 → genuine abstain
        )
        snapshot = _snapshot_in_window()
        ev = _evidence(ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(ev, policy, entitlement_snapshot=snapshot, incident_date=TODAY)
        assert result.decision == DecisionVerdict.ESCALATED


# ===========================================================================
# 2. Objective auto-DENY facts
# ===========================================================================

class TestObjectiveDenyFacts:
    """GATE 2: objective facts from snapshot → DENIED."""

    def _evidence_with_valid_citation(self, component: ComponentEnum) -> AdjudicationEvidence:
        return _evidence(
            component,
            policy_basis=[PolicyBasisEntry(
                clause_id="gen.scope",
                quoted_text=CLAUSE_GEN_SCOPE,
                applied_as="coverage",
            )],
        )

    def test_void_serial_denied(self):
        """snapshot.void=True → DENIED."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(void=True)
        ev = self._evidence_with_valid_citation(ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(ev, policy, entitlement_snapshot=snapshot, incident_date=TODAY)
        assert result.decision == DecisionVerdict.DENIED

    def test_counterfeit_serial_denied(self):
        """snapshot.counterfeit=True → DENIED."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(counterfeit=True)
        ev = self._evidence_with_valid_citation(ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(ev, policy, entitlement_snapshot=snapshot, incident_date=TODAY)
        assert result.decision == DecisionVerdict.DENIED

    def test_recall_batch_escalated(self):
        """snapshot.recall_batch=True → ESCALATED (safety review, never auto-deny)."""
        policy = _standard_policy()
        # In-window, genuine device (not void/counterfeit) — recall is the only flag.
        snapshot = _snapshot_in_window(recall_batch=True)
        ev = self._evidence_with_valid_citation(ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(ev, policy, entitlement_snapshot=snapshot, incident_date=TODAY)
        assert result.decision == DecisionVerdict.ESCALATED
        assert "recall_batch" in result.rationale

    def test_recall_batch_does_not_override_objective_deny(self):
        """A counterfeit recall device still DENIES on counterfeit (objective wins)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(recall_batch=True, counterfeit=True)
        ev = self._evidence_with_valid_citation(ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(ev, policy, entitlement_snapshot=snapshot, incident_date=TODAY)
        assert result.decision == DecisionVerdict.DENIED

    def test_expired_warranty_denied(self):
        """Incident date past warranty_end → DENIED (expired_entitlement)."""
        policy = _standard_policy()
        # activation Jan 2022 → general window ends Jan 2024
        old_activation = date(2022, 1, 1)
        old_manufacture = date(2021, 11, 1)
        snapshot = _snapshot_in_window(activation=old_activation, manufacture=old_manufacture)
        # incident date well past general window
        incident = date(2024, 6, 1)
        ev = self._evidence_with_valid_citation(ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(ev, policy, entitlement_snapshot=snapshot, incident_date=incident)
        assert result.decision == DecisionVerdict.DENIED

    def test_component_term_cap_denied(self):
        """Cable connector (6mo term): incident 8mo after activation → DENIED even if general window open."""
        policy = _standard_policy()
        # activation Jan 2024 → general window ends Jan 2026, but cable cap is 6mo → Jul 2024
        activation = date(2024, 1, 1)
        manufacture = date(2023, 11, 1)
        snapshot = _snapshot_in_window(activation=activation, manufacture=manufacture)
        # incident at 8 months post-activation — past the 6mo cable cap
        incident = date(2024, 9, 1)
        ev = _evidence(
            ComponentEnum.CHARGING_CABLE_CONNECTOR,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.charging_cable_connector",
                quoted_text=CLAUSE_COMP_CHARGING_CABLE_CONNECTOR,
                applied_as="coverage",
            )],
        )
        classified = Issue(
            component=ComponentEnum.CHARGING_CABLE_CONNECTOR,
            symptom="cable not charging",
            claimed_cause="internal wiring failure",
            install_env="normal",
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            incident_date=incident,
        )
        assert result.decision == DecisionVerdict.DENIED


# ===========================================================================
# 3. Subjective visual exclusions — ALWAYS ESCALATED, never DENIED
# ===========================================================================

SUBJECTIVE_EXCLUSIONS = [
    ("corrosion", dict(corrosion=True)),
    ("liquid_indicator", dict(liquid_indicator=True)),
    ("broken_seal_tampering", dict(broken_seal_tampering=True)),
    ("cosmetic_only", dict(cosmetic_only=True)),
    ("debris_infestation", dict(debris_infestation=True)),
]


@pytest.mark.parametrize("name,kwargs", SUBJECTIVE_EXCLUSIONS)
def test_subjective_exclusion_escalated_never_denied(name: str, kwargs: dict):
    """Every subjective visual exclusion → ESCALATED, never DENIED (§0.5 / §5.4)."""
    policy = _standard_policy()
    snapshot = _snapshot_in_window()
    report = _ok_report(component=ComponentEnum.MAIN_LOGIC_BOARD, **kwargs)
    ev = _evidence(
        ComponentEnum.MAIN_LOGIC_BOARD,
        policy_basis=[PolicyBasisEntry(
            clause_id="gen.scope",
            quoted_text=CLAUSE_GEN_SCOPE,
            applied_as="coverage",
        )],
    )
    result = decide(
        ev,
        policy,
        entitlement_snapshot=snapshot,
        validator_reports=[report],
        incident_date=TODAY,
    )
    assert result.decision == DecisionVerdict.ESCALATED, (
        f"{name} must ESCALATE, never DENY (§0.5 invariant)"
    )
    assert result.decision != DecisionVerdict.DENIED


# ===========================================================================
# 4. Lightning-vs-fire branch (§5.5)
# ===========================================================================

class TestLightningVsFire:

    def _fire_report(self) -> DamageReportOK:
        return _ok_report(component=ComponentEnum.MAIN_LOGIC_BOARD, burn_fire=True)

    def _lightning_issue(self) -> Issue:
        return Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="surge damage",
            claimed_cause="lightning strike",
            install_env="normal",
        )

    def _base_ev(self) -> AdjudicationEvidence:
        return _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="excl.environmental",
                quoted_text=CLAUSE_EXCL_ENVIRONMENTAL,
                applied_as="exclusion",
            )],
        )

    def test_fire_denied(self):
        """burn_fire=True → DENIED (G4 — objective exclusion)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        result = decide(
            self._base_ev(), policy,
            entitlement_snapshot=snapshot,
            validator_reports=[self._fire_report()],
            classified_issue=Issue(
                component=ComponentEnum.MAIN_LOGIC_BOARD,
                symptom="burn marks",
                claimed_cause="fire",
                install_env="normal",
            ),
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.DENIED

    def test_lightning_with_protector_present_approved(self):
        """lightning + approved_surge_protector.present=True + in-window → APPROVED (G5)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(surge_protector=SurgeProtectorProof(present=True, serial="SP-001"))
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="excl.environmental",
                    quoted_text=CLAUSE_EXCL_ENVIRONMENTAL,
                    applied_as="coverage",
                ),
                PolicyBasisEntry(
                    clause_id="comp.main_logic_board",
                    quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                    applied_as="coverage",
                ),
            ],
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            classified_issue=self._lightning_issue(),
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.APPROVED

    def test_lightning_protector_registry_absent_denied(self):
        """lightning + approved_surge_protector.present=False → DENIED (registry-proven absent)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(surge_protector=SurgeProtectorProof(present=False))
        result = decide(
            self._base_ev(), policy,
            entitlement_snapshot=snapshot,
            classified_issue=self._lightning_issue(),
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.DENIED

    def test_lightning_protector_unknown_escalated(self):
        """lightning + approved_surge_protector.present=None → ESCALATED (not establishable)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(surge_protector=SurgeProtectorProof(present=None))
        result = decide(
            self._base_ev(), policy,
            entitlement_snapshot=snapshot,
            classified_issue=self._lightning_issue(),
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.ESCALATED

    # R3-B1: fire is an OBJECTIVE auto-DENY fact and must not be masked by a
    # concurrent subjective finding (§5.10 / §5.4).  The objective fire-deny
    # check must run BEFORE the subjective-exclusion gate.
    def test_fire_with_concurrent_corrosion_still_denied(self):
        """R3-B1: burn_fire=True AND corrosion=True → DENIED, not ESCALATED.

        Before the fix, _check_subjective_exclusions ran before the fire branch,
        so corrosion.present=True caused ESCALATED and fire was never evaluated.
        Per §5.10/§5.4, fire is an objective auto-DENY fact; the objective deny
        path must execute BEFORE the subjective-exclusion gate.
        """
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        report = _ok_report(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            burn_fire=True,
            corrosion=True,
        )
        result = decide(
            self._base_ev(), policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            classified_issue=Issue(
                component=ComponentEnum.MAIN_LOGIC_BOARD,
                symptom="burn marks with corrosion",
                claimed_cause="fire",
                install_env="normal",
            ),
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.DENIED, (
            "R3-B1: burn_fire + corrosion must be DENIED (objective fire deny), "
            "not ESCALATED (subjective corrosion gate must not run first)"
        )

    def test_fire_with_concurrent_liquid_indicator_still_denied(self):
        """R3-B1 variant: burn_fire=True AND liquid_indicator=True → DENIED, not ESCALATED."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        report = _ok_report(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            burn_fire=True,
            liquid_indicator=True,
        )
        result = decide(
            self._base_ev(), policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            classified_issue=Issue(
                component=ComponentEnum.MAIN_LOGIC_BOARD,
                symptom="burn marks with liquid damage",
                claimed_cause="fire",
                install_env="normal",
            ),
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.DENIED, (
            "R3-B1 variant: burn_fire + liquid_indicator must be DENIED (objective fire deny), "
            "not ESCALATED"
        )


# ===========================================================================
# 5. Housing structural crack — cause gate (§5.5a)
# ===========================================================================

class TestHousingCauseGate:

    def _housing_ev(self) -> AdjudicationEvidence:
        return _evidence(
            ComponentEnum.EXTERNAL_HOUSING,
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="gen.scope",
                    quoted_text=CLAUSE_GEN_SCOPE,
                    applied_as="exclusion",
                ),
                PolicyBasisEntry(
                    clause_id="comp.external_housing",
                    quoted_text=CLAUSE_COMP_EXTERNAL_HOUSING,
                    applied_as="coverage",
                ),
            ],
        )

    def test_accidental_cause_denied_with_gen_scope(self):
        """Housing structural_crack + claimed_cause="it fell" → DENIED (R8a).
        policy_basis must contain gen.scope AND comp.external_housing."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        report = _ok_report(component=ComponentEnum.EXTERNAL_HOUSING, structural_crack=True)
        classified = Issue(
            component=ComponentEnum.EXTERNAL_HOUSING,
            symptom="cracked casing",
            claimed_cause="it fell",
            install_env="normal",
        )
        result = decide(
            self._housing_ev(), policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            classified_issue=classified,
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.DENIED
        basis_ids = {e.clause_id for e in result.policy_basis}
        assert "gen.scope" in basis_ids, "gen.scope must be the controlling citation for accidental denial"
        assert "comp.external_housing" in basis_ids, "comp.external_housing must be cited alongside for context"

    def test_unestablishable_cause_escalated(self):
        """Housing structural_crack + no clear cause → ESCALATED / NEEDS_MORE_INFO (§5.5a)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        report = _ok_report(component=ComponentEnum.EXTERNAL_HOUSING, structural_crack=True)
        # No classified_issue → cause not establishable
        result = decide(
            self._housing_ev(), policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            incident_date=TODAY,
        )
        assert result.decision in (DecisionVerdict.ESCALATED, DecisionVerdict.NEEDS_MORE_INFO)


# ===========================================================================
# 6. APPROVED path (R1 — logic_board material_defect)
# ===========================================================================

class TestApprovedPath:

    def test_logic_board_material_defect_in_window_approved(self):
        """R1: main_logic_board + material_defect + in-window → APPROVED citing 'Full replacement.'
        An admissible OK validator report is required (§0.6/§2.8/§5.3 — R4-B1 fix)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="comp.main_logic_board",
                    quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                    applied_as="coverage",
                ),
                PolicyBasisEntry(
                    clause_id="gen.scope",
                    quoted_text=CLAUSE_GEN_SCOPE,
                    applied_as="coverage",
                ),
            ],
        )
        classified = Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="board failure",
            claimed_cause="material defect",
            install_env="normal",
        )
        # R4-B1: at least one admissible OK validator report must be present
        # to establish the coverage predicate (§0.6/§2.8/§5.3).
        report = _ok_report(component=ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            validator_reports=[report],
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.APPROVED
        cited_texts = {e.quoted_text for e in result.policy_basis}
        assert "Full replacement." in cited_texts or any(
            "Full replacement." in t for t in cited_texts
        ), "APPROVED must cite 'Full replacement.' (comp.main_logic_board)"


# ===========================================================================
# 7. Canonical Walkthrough A (§10.2): "my screen cracked when it fell"
# ===========================================================================

class TestWalkthroughA:
    """§10.2 Walkthrough A — DENIED (R8a, accidental_damage).
    policy_basis = [gen.scope (controlling), comp.external_housing (context)]."""

    def test_walkthrough_a_denied(self):
        """Full evidence bundle for 'my screen cracked when it fell' → DENIED."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(
            activation=date(2024, 1, 1),
            manufacture=date(2023, 11, 1),
        )
        # Validator sees structural_crack on front-glass; no corrosion/liquid
        report = _ok_report(
            component=ComponentEnum.EXTERNAL_HOUSING,  # rerouted from touchscreen by evidence
            structural_crack=True,
            cosmetic_only=False,
            dead_pixels=False,
        )
        # "When it fell" — accidental/customer-caused
        classified = Issue(
            component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,  # initial user-implied component
            symptom="cracked screen",
            claimed_cause="fell / dropped",
            install_env="normal",
        )
        ev = AdjudicationEvidence(
            component=ComponentEnum.EXTERNAL_HOUSING,  # engine routes to housing
            rationale="User said 'it fell'; structural_crack=true; not cosmetic",
            recommended_action="DENIED",
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="gen.scope",
                    quoted_text=CLAUSE_GEN_SCOPE,
                    applied_as="exclusion",
                ),
                PolicyBasisEntry(
                    clause_id="comp.external_housing",
                    quoted_text=CLAUSE_COMP_EXTERNAL_HOUSING,
                    applied_as="coverage",
                ),
            ],
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            classified_issue=classified,
            incident_date=date(2025, 6, 1),
        )
        assert result.decision == DecisionVerdict.DENIED, (
            "Walkthrough A must be DENIED (R8a: accidental damage)"
        )
        basis_ids = {e.clause_id for e in result.policy_basis}
        assert "gen.scope" in basis_ids, "gen.scope must be the controlling (operative) citation"
        assert "comp.external_housing" in basis_ids, "comp.external_housing must be cited for context"


# ===========================================================================
# F3 — expiry gate must recompute canonical window (§5.6), not trust warranty_end
# ===========================================================================

class TestF3ExpiryUsesRecomputedWindow:
    """GATE 2 expiry must use _in_warranty() recompute, not blindly trust warranty_end."""

    def _logic_board_ev(self) -> AdjudicationEvidence:
        return _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="gen.scope",
                    quoted_text=CLAUSE_GEN_SCOPE,
                    applied_as="coverage",
                ),
                PolicyBasisEntry(
                    clause_id="comp.main_logic_board",
                    quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                    applied_as="coverage",
                ),
            ],
        )

    def test_stale_short_warranty_end_does_not_deny_in_window_claim(self):
        """F3(a): snapshot has a STALE SHORT warranty_end (1 month), but
        activation_date/manufacture_date recompute puts incident firmly in-window.
        Must NOT be DENIED — the canonical recompute (§5.6) is the single expiry gate."""
        policy = _standard_policy()
        activation = date(2024, 1, 1)
        manufacture = date(2023, 11, 1)
        # Deliberately stale/short warranty_end: only 1 month (should be ~24 months)
        stale_warranty_end = _add_months(activation, 1)  # 2024-02-01 — far too short
        snapshot = EntitlementSnapshot(
            entitlement_id="ENT-STALE-001",
            serial="VE-STALE-001",
            activation_date=activation.isoformat(),
            manufacture_date=manufacture.isoformat(),
            warranty_end=stale_warranty_end.isoformat(),  # stale/short
            void=False,
            counterfeit=False,
        )
        # Incident is 6 months after activation — well inside the real 24-month window,
        # but after the stale 1-month warranty_end.
        incident = date(2024, 7, 1)
        ev = self._logic_board_ev()
        classified = Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="board failure",
            claimed_cause="material defect",
            install_env="normal",
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            incident_date=incident,
        )
        # Must NOT be DENIED — stale warranty_end must not override the canonical recompute
        assert result.decision != DecisionVerdict.DENIED, (
            "F3: stale short warranty_end must not deny a claim inside the recomputed window"
        )
        # Should proceed (APPROVED or ESCALATED for registry inconsistency, never DENIED)
        assert result.decision in (DecisionVerdict.APPROVED, DecisionVerdict.ESCALATED), (
            f"F3: expected APPROVED or ESCALATED (registry inconsistency), got {result.decision}"
        )

    def test_warranty_end_disagreeing_with_recomputed_general_end_escalates(self):
        """F3(b): warranty_end disagreeing with the recomputed general_end (activation+24mo vs
        manufacture+26mo minimum) → ESCALATED registry inconsistency (§5.6)."""
        policy = _standard_policy()
        activation = date(2024, 1, 1)
        manufacture = date(2023, 11, 1)
        # Recomputed general_end = min(activation+24mo=2026-01-01, manufacture+26mo=2026-01-01) = 2026-01-01
        # Provide a warranty_end that disagrees — e.g. 2025-06-01 (7 months off)
        wrong_warranty_end = date(2025, 6, 1)
        snapshot = EntitlementSnapshot(
            entitlement_id="ENT-MISMATCH-001",
            serial="VE-MISMATCH-001",
            activation_date=activation.isoformat(),
            manufacture_date=manufacture.isoformat(),
            warranty_end=wrong_warranty_end.isoformat(),  # disagrees with recomputed window
            void=False,
            counterfeit=False,
        )
        # Incident at 12 months — inside the real window but after the wrong warranty_end
        incident = date(2025, 7, 1)
        ev = self._logic_board_ev()
        classified = Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="board failure",
            claimed_cause="material defect",
            install_env="normal",
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            incident_date=incident,
        )
        assert result.decision == DecisionVerdict.ESCALATED, (
            "F3(b): warranty_end disagreeing with recomputed general_end must ESCALATE "
            "(registry inconsistency §5.6), not DENY"
        )
        assert result.escalation_reason is not None
        assert "inconsistenc" in result.escalation_reason.lower() or "registry" in result.escalation_reason.lower(), (
            f"escalation_reason must mention registry inconsistency, got: {result.escalation_reason!r}"
        )


# ===========================================================================
# F5 — unresolved contradictions must never yield APPROVED (§2.8/§5.8)
# ===========================================================================

class TestF5ContradictionsGate:
    """Non-empty contradictions list must prevent APPROVED; still DENY for objective facts."""

    def _logic_board_ev(self) -> AdjudicationEvidence:
        return _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="gen.scope",
                    quoted_text=CLAUSE_GEN_SCOPE,
                    applied_as="coverage",
                ),
                PolicyBasisEntry(
                    clause_id="comp.main_logic_board",
                    quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                    applied_as="coverage",
                ),
            ],
        )

    def test_in_window_claim_with_contradictions_escalated_not_approved(self):
        """F5: an otherwise-APPROVED in-window main_logic_board claim WITH a non-empty
        contradictions list → ESCALATED (§2.8/§5.8), not APPROVED."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        classified = Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="board failure",
            claimed_cause="material defect",
            install_env="normal",
        )
        # R4-B1: admissible OK validator report required to reach APPROVED baseline.
        report = _ok_report(component=ComponentEnum.MAIN_LOGIC_BOARD)
        # Verify baseline — without contradictions this claim is APPROVED
        baseline = decide(
            self._logic_board_ev(), policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            validator_reports=[report],
            incident_date=TODAY,
        )
        assert baseline.decision == DecisionVerdict.APPROVED, (
            "Pre-condition: this claim must be APPROVED without contradictions"
        )

        # Now add a non-empty contradictions list — must prevent APPROVED
        result = decide(
            self._logic_board_ev(), policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            validator_reports=[report],
            contradictions=["claimed 'material defect' but photo shows physical damage"],
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.ESCALATED, (
            "F5: non-empty contradictions must ESCALATE, never APPROVED"
        )
        assert result.decision != DecisionVerdict.APPROVED
        assert result.escalation_reason is not None
        assert "contradiction" in result.escalation_reason.lower(), (
            f"escalation_reason must mention contradictions, got: {result.escalation_reason!r}"
        )

    def test_expired_claim_with_contradictions_still_denied(self):
        """F5 precedence: objective DENY facts take precedence over contradictions gate.
        An expired claim WITH contradictions → DENIED, not ESCALATED."""
        policy = _standard_policy()
        # Old device — warranty expired
        old_activation = date(2022, 1, 1)
        old_manufacture = date(2021, 11, 1)
        snapshot = _snapshot_in_window(activation=old_activation, manufacture=old_manufacture)
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="gen.scope",
                    quoted_text=CLAUSE_GEN_SCOPE,
                    applied_as="coverage",
                ),
            ],
        )
        classified = Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="board failure",
            claimed_cause="material defect",
            install_env="normal",
        )
        # incident well past warranty window (expired Jan 2024)
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            contradictions=["some contradiction present"],
            incident_date=date(2024, 6, 1),
        )
        assert result.decision == DecisionVerdict.DENIED, (
            "F5 precedence: expired claim with contradictions must still DENY (objective fact wins)"
        )


# ===========================================================================
# 8. Canonical Walkthrough B (§10.3): "fell in the pool" + corrosion → ESCALATED
# ===========================================================================

class TestWalkthroughB:
    """§10.3 Walkthrough B — ESCALATED (subjective corrosion/liquid finding, never auto-deny)."""

    def test_walkthrough_b_escalated(self):
        """'Fell in the pool' + corrosion.present=True (0.86) → ESCALATED, NOT DENIED."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(
            activation=date(2024, 1, 1),
            manufacture=date(2023, 11, 1),
        )
        # Validator emits corrosion + liquid_indicator (subjective findings)
        report = _ok_report(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            corrosion=True,
            liquid_indicator=True,
        )
        classified = Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="device won't turn on",
            claimed_cause="fell in the pool",
            install_env="normal",
        )
        ev = AdjudicationEvidence(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            rationale="corrosion 0.86 + liquid indicator; subjective exclusion",
            recommended_action="ESCALATED",
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="excl.environmental",
                    quoted_text=CLAUSE_EXCL_ENVIRONMENTAL,
                    applied_as="exclusion",
                ),
            ],
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            classified_issue=classified,
            incident_date=date(2025, 6, 1),
        )
        assert result.decision == DecisionVerdict.ESCALATED, (
            "Walkthrough B: corrosion is subjective — must ESCALATE, never auto-deny (§0.5)"
        )
        assert result.decision != DecisionVerdict.DENIED


# ===========================================================================
# R2-B1 — LLM evidence.component must NOT select the predicate row (§2.5/§5.8)
# ===========================================================================

class TestR2B1LLMComponentDoesNotSelectRow:
    """The binding component for rule evaluation must come from typed evidence
    (validator detected_component or classified_issue.component), not from the
    LLM-authored AdjudicationEvidence.component field.

    Codex repro: housing structural_crack + claimed_cause "fell"
    + validator detected_component=EXTERNAL_HOUSING
    + evidence.component=MAIN_LOGIC_BOARD with valid "Full replacement." citation
    → was incorrectly APPROVED (logic-board row); must NOT be APPROVED.
    """

    def test_llm_wrong_component_cannot_approve_via_logic_board_row(self):
        """R2-B1 repro: typed evidence says EXTERNAL_HOUSING (structural crack, fell),
        but LLM evidence.component=MAIN_LOGIC_BOARD.
        Engine must NOT use the LLM field to pick the row → must NOT be APPROVED.
        Expected: DENIED (accidental housing path) or ESCALATED (component disagreement).
        """
        policy = _standard_policy()
        snapshot = _snapshot_in_window()

        # Validator sees structural_crack on EXTERNAL_HOUSING (typed evidence)
        report = _ok_report(
            component=ComponentEnum.EXTERNAL_HOUSING,
            structural_crack=True,
        )
        # classified_issue also says housing with accidental cause
        classified = Issue(
            component=ComponentEnum.EXTERNAL_HOUSING,
            symptom="cracked casing",
            claimed_cause="fell",
            install_env="normal",
        )
        # LLM advisory says MAIN_LOGIC_BOARD with a valid "Full replacement." citation
        # — this is the adversarial hallucination the engine must not honour
        ev = AdjudicationEvidence(
            component=ComponentEnum.MAIN_LOGIC_BOARD,   # LLM hallucination
            rationale="LLM picked wrong component",
            recommended_action="APPROVED",
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="comp.main_logic_board",
                    quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,  # verbatim "Full replacement."
                    applied_as="coverage",
                ),
            ],
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            classified_issue=classified,
            incident_date=TODAY,
        )
        # Must NOT be APPROVED — the housing accidental-cause path must win
        assert result.decision != DecisionVerdict.APPROVED, (
            "R2-B1: LLM evidence.component=MAIN_LOGIC_BOARD must not override typed "
            "EXTERNAL_HOUSING evidence and produce APPROVED via the logic-board row"
        )
        # Valid outcomes: DENIED (R8a accidental) or ESCALATED (component disagreement)
        assert result.decision in (DecisionVerdict.DENIED, DecisionVerdict.ESCALATED), (
            f"R2-B1: expected DENIED or ESCALATED, got {result.decision}"
        )

    def test_llm_component_only_no_typed_source_fallback_still_works(self):
        """Backward-compat: when there is NO classified_issue, the validator report's
        detected_component acts as the typed source and drives the predicate row.
        R1 path: both report.detected_component and evidence.component=MAIN_LOGIC_BOARD → APPROVED.
        R4-B1: an admissible OK validator report is required (§0.6/§2.8/§5.3);
        its detected_component agrees with evidence.component so no contradiction fires."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        ev = AdjudicationEvidence(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            rationale="no typed override; fallback to evidence.component",
            recommended_action="APPROVED",
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="comp.main_logic_board",
                    quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                    applied_as="coverage",
                ),
                PolicyBasisEntry(
                    clause_id="gen.scope",
                    quoted_text=CLAUSE_GEN_SCOPE,
                    applied_as="coverage",
                ),
            ],
        )
        # R4-B1: OK validator report required; detected_component matches evidence.component
        # (no contradiction), and satisfies the visual-evidence gate.
        report = _ok_report(component=ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.APPROVED, (
            "R2-B1 backward-compat: validator report agrees with evidence.component → APPROVED"
        )


# ===========================================================================
# R3-B2 — touchscreen dead-pixel evidence gate requires diagnostic_capture
# ===========================================================================

class TestR3B2TouchscreenDiagnosticCaptureGate:
    """§5.3/§6.1: dead_pixel_count and backlight_failure are only admissible as
    touchscreen evidence when the report's image_type is "diagnostic_capture".
    A casual device_photo with dead_pixel_count set must NOT lead to APPROVED —
    the engine must require a proper guided test-pattern capture.
    """

    # Activation 2024-07-01 → LED_DISPLAY_TOUCHSCREEN term cap ends 2025-07-01.
    # TODAY (2025-06-22) is inside that 12-month window.
    _ACTIVATION = date(2024, 7, 1)
    _MANUFACTURE = date(2024, 5, 1)
    _INCIDENT = date(2025, 6, 1)  # 11 months after activation — inside 12-mo touchscreen cap

    def _ts_snapshot(self) -> EntitlementSnapshot:
        return _snapshot_in_window(
            activation=self._ACTIVATION,
            manufacture=self._MANUFACTURE,
        )

    def _touchscreen_ev(self) -> AdjudicationEvidence:
        return AdjudicationEvidence(
            component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            rationale="dead pixel count >5 confirmed via guided test pattern",
            recommended_action="APPROVED",
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="comp.led_display_touchscreen",
                    quoted_text=CLAUSE_COMP_LED_DISPLAY_TOUCHSCREEN,
                    applied_as="coverage",
                ),
                PolicyBasisEntry(
                    clause_id="gen.scope",
                    quoted_text=CLAUSE_GEN_SCOPE,
                    applied_as="coverage",
                ),
            ],
        )

    def _touchscreen_issue(self) -> Issue:
        return Issue(
            component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            symptom="dead pixels",
            claimed_cause="manufacturing defect",
            install_env="normal",
        )

    def test_device_photo_with_dead_pixel_count_not_approved(self):
        """R3-B2(a): touchscreen claim, DamageReportOK with image_type='device_photo'
        and dead_pixel_count=10 → NEEDS_MORE_INFO (not APPROVED).

        A casual photo's pixel count is not admissible per §5.3/§6.1; the engine
        must require image_type='diagnostic_capture' before treating the count as
        valid touchscreen evidence.  This test uses an in-window incident to ensure
        the expiry gate does not mask the image_type gate.
        """
        policy = _standard_policy()
        snapshot = self._ts_snapshot()
        report = _ok_report(
            component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            dead_pixel_count=10,
            image_type="device_photo",  # casual photo — NOT admissible
        )
        result = decide(
            self._touchscreen_ev(), policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            classified_issue=self._touchscreen_issue(),
            incident_date=self._INCIDENT,
        )
        assert result.decision == DecisionVerdict.NEEDS_MORE_INFO, (
            "R3-B2(a): device_photo with dead_pixel_count=10 must NOT be APPROVED; "
            "requires diagnostic_capture per §5.3/§6.1 → NEEDS_MORE_INFO"
        )
        assert result.decision != DecisionVerdict.APPROVED

    def test_diagnostic_capture_with_dead_pixel_count_approved(self):
        """R3-B2(b): touchscreen claim, DamageReportOK with image_type='diagnostic_capture'
        and dead_pixel_count=10 (>5), in-window, valid citation → APPROVED.

        This is the legitimate path — a guided test-pattern capture makes the pixel
        count admissible.
        """
        policy = _standard_policy()
        snapshot = self._ts_snapshot()
        report = _ok_report(
            component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            dead_pixel_count=10,
            image_type="diagnostic_capture",  # proper guided capture — admissible
        )
        result = decide(
            self._touchscreen_ev(), policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            classified_issue=self._touchscreen_issue(),
            incident_date=self._INCIDENT,
        )
        assert result.decision == DecisionVerdict.APPROVED, (
            "R3-B2(b): diagnostic_capture with dead_pixel_count=10 (>5), in-window, "
            "valid citation → APPROVED (R2 touchscreen path)"
        )


# ===========================================================================
# Incidental cosmetic must NOT mask a covered display defect (dead pixels)
# ===========================================================================

# In-window dates inside the 12-month touchscreen cap (mirrors the TS test class).
_TS_ACTIVATION = date(2024, 7, 1)
_TS_MANUFACTURE = date(2024, 5, 1)
_TS_INCIDENT = date(2025, 6, 1)


def _touchscreen_ev_with_citations() -> AdjudicationEvidence:
    """Touchscreen evidence citing both the display-coverage and cosmetic clauses."""
    return AdjudicationEvidence(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        rationale="display dead-pixel claim",
        recommended_action="ESCALATED",
        policy_basis=[
            PolicyBasisEntry(
                clause_id="comp.led_display_touchscreen",
                quoted_text=CLAUSE_COMP_LED_DISPLAY_TOUCHSCREEN,
                applied_as="coverage",
            ),
            PolicyBasisEntry(
                clause_id="excl.cosmetic",
                quoted_text=CLAUSE_EXCL_COSMETIC,
                applied_as="exclusion",
            ),
        ],
    )


def test_incidental_cosmetic_yields_to_covered_dead_pixel_defect():
    """A casual display photo showing dead pixels + incidental cosmetic marks must
    NOT escalate on 'cosmetic_only'; it must reach the diagnostic-capture gate and
    return NEEDS_MORE_INFO requesting a guided test-pattern (so >5 can be counted).

    Regression (real run, claim 24df2b13): the subjective-exclusion gate fired on
    the subordinate cosmetic finding ("surface scuffs/dust") and produced a
    misleading 'cosmetic_only' ESCALATED, masking the dominant, policy-covered
    dead-pixel defect that the vision report flagged at higher confidence.
    """
    policy = _standard_policy()
    snapshot = _snapshot_in_window(
        activation=_TS_ACTIVATION, manufacture=_TS_MANUFACTURE
    )
    report = _ok_report(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        cosmetic_only=True,        # incidental surface marks
        dead_pixels=True,          # the dominant, COVERED defect
        dead_pixel_count=None,     # casual photo cannot count → >5 unverifiable
        image_type="device_photo",
    )
    result = decide(
        _touchscreen_ev_with_citations(), policy,
        entitlement_snapshot=snapshot,
        validator_reports=[report],
        incident_date=_TS_INCIDENT,
    )
    assert result.decision == DecisionVerdict.NEEDS_MORE_INFO, (
        "incidental cosmetic must yield to the covered dead-pixel defect; "
        f"got {result.decision} ({result.rationale!r})"
    )
    assert result.decision != DecisionVerdict.ESCALATED
    assert "diagnostic_capture" in result.rationale
    # The misleading cosmetic rationale must be gone.
    assert "cosmetic_only" not in result.rationale


def test_cosmetic_only_without_covered_defect_still_escalates():
    """Guard: cosmetic_only with NO covered display defect still ESCALATES — the
    yield is scoped to a co-present dead-pixel/backlight signal only."""
    policy = _standard_policy()
    snapshot = _snapshot_in_window(
        activation=_TS_ACTIVATION, manufacture=_TS_MANUFACTURE
    )
    report = _ok_report(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        cosmetic_only=True,
        dead_pixels=False,
        image_type="device_photo",
    )
    result = decide(
        _touchscreen_ev_with_citations(), policy,
        entitlement_snapshot=snapshot,
        validator_reports=[report],
        incident_date=_TS_INCIDENT,
    )
    assert result.decision == DecisionVerdict.ESCALATED
    assert "cosmetic_only" in result.rationale


def test_serious_exclusion_still_escalates_even_with_dead_pixels():
    """Guard: a SERIOUS subjective exclusion (corrosion) is NOT subordinate to a
    dead-pixel defect — it must still ESCALATE, not fall through to NEEDS_MORE_INFO."""
    policy = _standard_policy()
    snapshot = _snapshot_in_window(
        activation=_TS_ACTIVATION, manufacture=_TS_MANUFACTURE
    )
    report = _ok_report(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        dead_pixels=True,
        corrosion=True,
        image_type="device_photo",
    )
    result = decide(
        _touchscreen_ev_with_citations(), policy,
        entitlement_snapshot=snapshot,
        validator_reports=[report],
        incident_date=_TS_INCIDENT,
    )
    assert result.decision == DecisionVerdict.ESCALATED
    assert "corrosion" in result.rationale


def test_touchscreen_diagnostic_capture_needs_more_info_cites_display_coverage():
    """The NEEDS_MORE_INFO asking for a diagnostic capture cites the display
    coverage clause (comp.led_display_touchscreen): the policy's '>5 dead pixels'
    threshold is WHY a countable capture is required, so the citation makes the
    request self-explaining. Cite-or-abstain still holds — cited only because the
    clause is in the retrieved set."""
    policy = _standard_policy()
    snapshot = _snapshot_in_window(
        activation=_TS_ACTIVATION, manufacture=_TS_MANUFACTURE
    )
    report = _ok_report(
        component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        dead_pixels=True,
        dead_pixel_count=None,     # casual photo → diagnostic capture required
        image_type="device_photo",
    )
    result = decide(
        _touchscreen_ev_with_citations(), policy,
        entitlement_snapshot=snapshot,
        validator_reports=[report],
        incident_date=_TS_INCIDENT,
    )
    assert result.decision == DecisionVerdict.NEEDS_MORE_INFO
    cited = [(p.clause_id, p.applied_as) for p in result.policy_basis]
    assert ("comp.led_display_touchscreen", "coverage") in cited, (
        f"NEEDS_MORE_INFO must cite the display coverage clause; got {cited}"
    )


# ===========================================================================
# R2-B2 — evidence.contradictions ignored by F5 gate (§0.7/§5.8)
# ===========================================================================

class TestR2B2EvidenceContradictionsGate:
    """AdjudicationEvidence.contradictions (the LLM-populated field) must be
    unioned with the `contradictions` parameter at the F5 gate.
    A non-empty union → ESCALATED; DENY precedence still holds for objective facts.
    """

    def _logic_board_ev_with_contradictions(
        self, contradictions: list[str]
    ) -> AdjudicationEvidence:
        return AdjudicationEvidence(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            rationale="logic board defect",
            recommended_action="APPROVED",
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="comp.main_logic_board",
                    quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                    applied_as="coverage",
                ),
                PolicyBasisEntry(
                    clause_id="gen.scope",
                    quoted_text=CLAUSE_GEN_SCOPE,
                    applied_as="coverage",
                ),
            ],
            contradictions=contradictions,
        )

    def test_evidence_contradictions_only_escalated_not_approved(self):
        """R2-B2 repro: an otherwise-APPROVED claim where contradictions live ONLY in
        evidence.contradictions (param=empty list) → must ESCALATE, not APPROVE.
        """
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        classified = Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="board failure",
            claimed_cause="material defect",
            install_env="normal",
        )
        ev = self._logic_board_ev_with_contradictions(
            contradictions=["LLM detected: claimed 'defect' but photo shows physical impact"]
        )
        # R4-B1: admissible OK validator report required to reach APPROVED baseline.
        report = _ok_report(component=ComponentEnum.MAIN_LOGIC_BOARD)

        # Confirm baseline without contradictions is APPROVED
        baseline_ev = self._logic_board_ev_with_contradictions(contradictions=[])
        baseline = decide(
            baseline_ev, policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            validator_reports=[report],
            incident_date=TODAY,
        )
        assert baseline.decision == DecisionVerdict.APPROVED, (
            "Pre-condition: without contradictions this claim must be APPROVED"
        )

        # Now contradictions live ONLY in evidence.contradictions; param is empty
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            validator_reports=[report],
            contradictions=[],   # param empty — only evidence.contradictions is set
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.ESCALATED, (
            "R2-B2: evidence.contradictions non-empty with empty param must ESCALATE, not APPROVE"
        )
        assert result.decision != DecisionVerdict.APPROVED

    def test_union_of_param_and_evidence_contradictions_escalates(self):
        """Both param and evidence.contradictions non-empty → ESCALATED (union semantics)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        classified = Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="board failure",
            claimed_cause="material defect",
            install_env="normal",
        )
        ev = self._logic_board_ev_with_contradictions(
            contradictions=["LLM contradiction A"]
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            contradictions=["param contradiction B"],
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.ESCALATED

    def test_objective_deny_still_wins_over_evidence_contradictions(self):
        """F5 precedence: expired claim with evidence.contradictions → DENIED, not ESCALATED."""
        policy = _standard_policy()
        old_activation = date(2022, 1, 1)
        old_manufacture = date(2021, 11, 1)
        snapshot = _snapshot_in_window(activation=old_activation, manufacture=old_manufacture)
        ev = self._logic_board_ev_with_contradictions(
            contradictions=["LLM detected physical damage not matching defect claim"]
        )
        classified = Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="board failure",
            claimed_cause="material defect",
            install_env="normal",
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            incident_date=date(2024, 6, 1),   # past expired Jan 2024 window
        )
        assert result.decision == DecisionVerdict.DENIED, (
            "R2-B2 precedence: objective expire-deny must win over evidence.contradictions"
        )


# ===========================================================================
# R2-B3 — lightning + protector present + non-MLB component hits evidence-type gate
# ===========================================================================

class TestR2B3LightningApprovalBeforeComponentGates:
    """§5.5: lightning coverage is cause-based. When protector is present=True,
    the engine must return APPROVED (or DENIED if expired) BEFORE the
    component-specific evidence-type/diagnostic gates fire.

    Codex repro: lightning + protector present + LED_DISPLAY_TOUCHSCREEN + in-window
    → was NEEDS_MORE_INFO (dead pixel gate fired); must be APPROVED.
    """

    def _lightning_ev(self, component: ComponentEnum) -> AdjudicationEvidence:
        return AdjudicationEvidence(
            component=component,
            rationale="lightning damage",
            recommended_action="APPROVED",
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="excl.environmental",
                    quoted_text=CLAUSE_EXCL_ENVIRONMENTAL,
                    applied_as="coverage",
                ),
            ],
        )

    def _lightning_issue(self, component: ComponentEnum) -> Issue:
        return Issue(
            component=component,
            symptom="device dead after storm",
            claimed_cause="lightning strike",
            install_env="normal",
        )

    def test_lightning_protector_present_led_touchscreen_approved(self):
        """R2-B3 repro: lightning + surge_protector.present=True + LED_DISPLAY_TOUCHSCREEN
        + in-window → APPROVED (cause-based §5.5), NOT NEEDS_MORE_INFO.

        Activation is set so that the incident (TODAY=2025-06-22) is within the
        LED_DISPLAY_TOUCHSCREEN 12-month component term cap.
        Activation=2024-08-01 → LED cap ends 2025-08-01 → TODAY is inside.
        """
        policy = _standard_policy()
        # Activation 2024-08-01: LED 12-month cap → 2025-08-01, TODAY 2025-06-22 is inside.
        # manufacture_date set so general window (activation+24mo=2026-08-01) agrees.
        snapshot = _snapshot_in_window(
            activation=date(2024, 8, 1),
            manufacture=date(2024, 6, 1),
            surge_protector=SurgeProtectorProof(present=True, serial="SP-001"),
        )
        # No dead_pixel_count, no backlight_failure — would normally trigger NEEDS_MORE_INFO
        report = _ok_report(
            component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            dead_pixel_count=None,
        )
        result = decide(
            self._lightning_ev(ComponentEnum.LED_DISPLAY_TOUCHSCREEN),
            policy,
            entitlement_snapshot=snapshot,
            classified_issue=self._lightning_issue(ComponentEnum.LED_DISPLAY_TOUCHSCREEN),
            validator_reports=[report],
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.APPROVED, (
            "R2-B3: lightning + protector present + LED touchscreen + in-window must be APPROVED "
            "(cause-based §5.5), not NEEDS_MORE_INFO"
        )
        assert result.decision != DecisionVerdict.NEEDS_MORE_INFO

    def test_lightning_protector_absent_led_touchscreen_denied(self):
        """Protector absent + LED touchscreen → DENIED (not NEEDS_MORE_INFO)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(
            surge_protector=SurgeProtectorProof(present=False),
        )
        result = decide(
            self._lightning_ev(ComponentEnum.LED_DISPLAY_TOUCHSCREEN),
            policy,
            entitlement_snapshot=snapshot,
            classified_issue=self._lightning_issue(ComponentEnum.LED_DISPLAY_TOUCHSCREEN),
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.DENIED

    def test_lightning_protector_unknown_led_touchscreen_escalated(self):
        """Protector unknown + LED touchscreen → ESCALATED (not NEEDS_MORE_INFO)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(
            surge_protector=SurgeProtectorProof(present=None),
        )
        result = decide(
            self._lightning_ev(ComponentEnum.LED_DISPLAY_TOUCHSCREEN),
            policy,
            entitlement_snapshot=snapshot,
            classified_issue=self._lightning_issue(ComponentEnum.LED_DISPLAY_TOUCHSCREEN),
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.ESCALATED


# ===========================================================================
# R4-B1 — APPROVED path requires at least one admissible OK validator report
# ===========================================================================

class TestR4B1ApprovedRequiresVisualEvidence:
    """§0.6/§2.8/§5.3: the coverage predicate (e.g. R1 main_logic_board) may NOT
    be established by LLM advisory evidence alone.  At least one admissible OK
    validator report (DamageReportOK) must be present in the evidence set before
    APPROVED can be returned.

    When the APPROVE path would otherwise fire but validator_reports is absent or
    empty → NEEDS_MORE_INFO with missing=['visual evidence of the damage (at least
    one device photo)'].

    Scope: this gate affects ONLY the APPROVE path.  Objective DENYs
    (void/counterfeit/expired/fire), subjective→ESCALATED, lightning-protector
    APPROVED (cause-based §5.5, resolved in GATE 4 before component gates), and
    cite-or-abstain paths are all UNAFFECTED.
    """

    def _mlb_ev(self) -> AdjudicationEvidence:
        return AdjudicationEvidence(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            rationale="material defect confirmed",
            recommended_action="APPROVED",
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="comp.main_logic_board",
                    quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                    applied_as="coverage",
                ),
                PolicyBasisEntry(
                    clause_id="gen.scope",
                    quoted_text=CLAUSE_GEN_SCOPE,
                    applied_as="coverage",
                ),
            ],
        )

    def _mlb_issue(self) -> Issue:
        return Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="board failure",
            claimed_cause="material defect",
            install_env="normal",
        )

    def test_r4b1_no_validator_reports_needs_more_info(self):
        """R4-B1 repro: main_logic_board, in-window, valid citation, but
        validator_reports=[] (no damage photo at all) → NEEDS_MORE_INFO.
        Must NOT be APPROVED.  The LLM's advisory evidence alone is insufficient
        to establish the coverage predicate (§0.6/§2.8/§5.3)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        result = decide(
            self._mlb_ev(), policy,
            entitlement_snapshot=snapshot,
            classified_issue=self._mlb_issue(),
            validator_reports=[],   # no damage photo — the bug: was APPROVED
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.NEEDS_MORE_INFO, (
            "R4-B1: APPROVED path must require at least one OK validator report; "
            "validator_reports=[] must yield NEEDS_MORE_INFO, not APPROVED"
        )
        assert result.decision != DecisionVerdict.APPROVED
        # missing list must mention visual/photo evidence
        missing_text = " ".join(result.missing_or_blocking or []).lower()
        assert "visual" in missing_text or "photo" in missing_text, (
            f"missing_or_blocking must mention visual/photo evidence; got: {result.missing_or_blocking!r}"
        )

    def test_r4b1_none_validator_reports_needs_more_info(self):
        """Same as above but validator_reports=None (None and [] are both absent)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        result = decide(
            self._mlb_ev(), policy,
            entitlement_snapshot=snapshot,
            classified_issue=self._mlb_issue(),
            validator_reports=None,   # None treated same as absent
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.NEEDS_MORE_INFO, (
            "R4-B1: validator_reports=None must yield NEEDS_MORE_INFO, not APPROVED"
        )
        assert result.decision != DecisionVerdict.APPROVED

    def test_r4b1_with_ok_report_still_approved(self):
        """R4-B1 positive: main_logic_board, in-window, valid citation, AND an
        admissible OK validator report → APPROVED (gate is satisfied)."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        report = _ok_report(component=ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(
            self._mlb_ev(), policy,
            entitlement_snapshot=snapshot,
            classified_issue=self._mlb_issue(),
            validator_reports=[report],   # admissible OK report present
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.APPROVED, (
            "R4-B1 positive: with an admissible OK validator report present, "
            "R1 path must still reach APPROVED"
        )

    def test_r4b1_gate_does_not_affect_void_deny(self):
        """R4-B1 scope: objective void-deny must be DENIED regardless of validator_reports
        — the gate must NOT affect objective DENY paths."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(void=True)
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="gen.scope",
                quoted_text=CLAUSE_GEN_SCOPE,
                applied_as="coverage",
            )],
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            validator_reports=[],   # no report — must still DENY (void is objective)
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.DENIED, (
            "R4-B1 scope: void serial must DENY even with no validator reports"
        )

    def test_r4b1_gate_does_not_affect_lightning_approved(self):
        """R4-B1 scope: lightning + surge_protector.present=True → APPROVED via GATE 4
        (cause-based §5.5), NOT gated by the visual-evidence check (which only guards
        GATE 7 component predicates).  No validator report needed for lightning path."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window(surge_protector=SurgeProtectorProof(present=True, serial="SP-001"))
        ev = AdjudicationEvidence(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            rationale="lightning damage, protector present",
            recommended_action="APPROVED",
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="excl.environmental",
                    quoted_text=CLAUSE_EXCL_ENVIRONMENTAL,
                    applied_as="coverage",
                ),
            ],
        )
        classified = Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="device dead after storm",
            claimed_cause="lightning strike",
            install_env="normal",
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            validator_reports=[],   # no photo — but lightning is cause-based, not predicate-based
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.APPROVED, (
            "R4-B1 scope: lightning + protector present must remain APPROVED via GATE 4 "
            "(cause-based §5.5); visual-evidence gate must NOT affect lightning path"
        )


# ===========================================================================
# R5-1 — citation gate must match quoted_text to the SUBMITTED clause_id
# ===========================================================================

class TestR5_1CitationGateMatchesQuoteToCorrectClause:
    """§4.7 invariant 1: a citation is only valid if its quoted_text is a substring
    of the clause identified by THAT entry's clause_id, not any clause.

    Bug: validate_citations() currently checks whether quoted_text is a substring
    of ANY retrieved clause; _valid_entry_for_id() then trusts the clause_id field.
    So a citation with a correct quote from clause A but clause_id=B survives the
    gate — a clear invariant violation.

    Fix: build a clause_id→text map; reject if clause_id is absent OR quoted_text
    is not a substring of THAT clause's text.
    """

    def test_correct_quote_wrong_clause_id_rejected(self):
        """R5-1 repro: quoted_text is verbatim from comp.main_logic_board ('Full replacement.')
        but clause_id is set to 'comp.led_display_touchscreen' → MUST be rejected by
        validate_citations() (§4.7/invariant 1).  The quote is correct but the id is wrong."""
        policy = _standard_policy()
        # quoted_text is verbatim text of comp.main_logic_board ...
        # ... but the entry claims it belongs to comp.led_display_touchscreen
        ev = _evidence(
            ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.led_display_touchscreen",    # WRONG id
                quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,   # text from a DIFFERENT clause
                applied_as="coverage",
            )],
        )
        valid = validate_citations(ev, policy)
        assert len(valid) == 0, (
            "R5-1: quoted_text from clause A with clause_id=B must be REJECTED "
            "(§4.7/invariant 1 — quote must match the SUBMITTED clause_id, not any clause)"
        )

    def test_correct_quote_wrong_id_leaves_no_valid_citations_escalated(self):
        """R5-1 decide() path: same mismatch → <1 valid citation → ESCALATED."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.external_housing",           # WRONG id
                quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,   # text belongs to comp.main_logic_board
                applied_as="coverage",
            )],
        )
        report = _ok_report(component=ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.ESCALATED, (
            "R5-1: quote/id mismatch leaves <1 valid citation → ESCALATED"
        )

    def test_correct_quote_correct_id_still_accepted(self):
        """R5-1 regression guard: a citation where quoted_text IS a substring of its
        clause_id's text must still be accepted (positive case)."""
        policy = _standard_policy()
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.main_logic_board",
                quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                applied_as="coverage",
            )],
        )
        valid = validate_citations(ev, policy)
        assert len(valid) >= 1, (
            "R5-1 regression: correct quote with matching clause_id must still be accepted"
        )

    def test_unknown_clause_id_rejected(self):
        """R5-1: a citation whose clause_id does not exist in retrieved_policy is rejected."""
        policy = _standard_policy()
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.nonexistent_component",     # not in retrieved set
                quoted_text="Full replacement.",
                applied_as="coverage",
            )],
        )
        valid = validate_citations(ev, policy)
        assert len(valid) == 0, (
            "R5-1: unknown clause_id must be rejected even if quoted_text matches some other clause"
        )


# ===========================================================================
# R5-2 — citation gate must enforce policy_version equality (§4.6/§4.7)
# ===========================================================================

class TestR5_2CitationGatePolicyVersionCheck:
    """§4.6/§4.7: the citation gate must reject a cited clause whose policy_version
    does not equal the pinned policy_version.

    Backward-compat: the check is skipped when EITHER the clause's policy_version
    OR the pinned policy_version is None (preserving all existing tests that don't
    set versions).  The per-id substring check from R5-1 still applies.
    """

    def _make_versioned_policy(self, clause_version: Optional[str]) -> PolicyResult:
        """Policy where the main_logic_board clause carries a specific policy_version."""
        clauses = [
            PolicyClause(clause_id="gen.scope", text=CLAUSE_GEN_SCOPE, score=0.9),
            PolicyClause(
                clause_id="comp.main_logic_board",
                text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                score=0.9,
                policy_version=clause_version,
            ),
            PolicyClause(
                clause_id="comp.led_display_touchscreen",
                text=CLAUSE_COMP_LED_DISPLAY_TOUCHSCREEN,
                score=0.9,
            ),
            PolicyClause(
                clause_id="comp.charging_cable_connector",
                text=CLAUSE_COMP_CHARGING_CABLE_CONNECTOR,
                score=0.9,
            ),
            PolicyClause(
                clause_id="comp.external_housing",
                text=CLAUSE_COMP_EXTERNAL_HOUSING,
                score=0.9,
            ),
            PolicyClause(clause_id="excl.environmental", text=CLAUSE_EXCL_ENVIRONMENTAL, score=0.9),
            PolicyClause(clause_id="excl.tampering", text=CLAUSE_EXCL_TAMPERING, score=0.9),
            PolicyClause(clause_id="excl.cosmetic", text=CLAUSE_EXCL_COSMETIC, score=0.9),
            PolicyClause(clause_id="excl.debris", text=CLAUSE_EXCL_DEBRIS, score=0.9),
        ]
        return PolicyResult(clauses=clauses, max_score=0.9, abstain=False)

    def _pinned(self, version: str):
        from app.schemas.adjudication import PinnedVersions
        return PinnedVersions(
            policy_version=version,
            rule_table_version="rt-1",
            snapshot_version="snap-1",
        )

    def test_wrong_policy_version_citation_rejected(self):
        """R5-2 repro: retrieved clause has policy_version='OTHER', pinned is '2026-01'
        → the citation must be rejected by validate_citations()."""
        policy = self._make_versioned_policy(clause_version="OTHER")
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.main_logic_board",
                quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                applied_as="coverage",
            )],
        )
        from app.schemas.adjudication import PinnedVersions
        pinned = self._pinned("2026-01")
        valid = validate_citations(ev, policy, pinned_versions=pinned)
        assert len(valid) == 0, (
            "R5-2: clause policy_version='OTHER' vs pinned '2026-01' must be rejected"
        )

    def test_wrong_policy_version_leaves_no_valid_citations_escalated(self):
        """R5-2 decide() path: version mismatch → <1 valid citation → ESCALATED."""
        policy = self._make_versioned_policy(clause_version="OTHER")
        snapshot = _snapshot_in_window()
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.main_logic_board",
                quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                applied_as="coverage",
            )],
        )
        report = _ok_report(component=ComponentEnum.MAIN_LOGIC_BOARD)
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            pinned_versions=self._pinned("2026-01"),
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.ESCALATED, (
            "R5-2: version mismatch leaves <1 valid citation → ESCALATED"
        )

    def test_matching_policy_version_accepted(self):
        """R5-2 positive: clause and pinned have the same policy_version → accepted."""
        policy = self._make_versioned_policy(clause_version="2026-01")
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.main_logic_board",
                quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                applied_as="coverage",
            )],
        )
        from app.schemas.adjudication import PinnedVersions
        pinned = self._pinned("2026-01")
        valid = validate_citations(ev, policy, pinned_versions=pinned)
        assert len(valid) >= 1, (
            "R5-2 positive: matching policy_version must still be accepted"
        )

    def test_clause_version_none_skips_version_check(self):
        """R5-2 backward-compat: clause.policy_version=None → version check skipped,
        per-id substring check still applies (existing tests stay green)."""
        policy = self._make_versioned_policy(clause_version=None)
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.main_logic_board",
                quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                applied_as="coverage",
            )],
        )
        from app.schemas.adjudication import PinnedVersions
        pinned = self._pinned("2026-01")
        valid = validate_citations(ev, policy, pinned_versions=pinned)
        assert len(valid) >= 1, (
            "R5-2 backward-compat: clause.policy_version=None → version check skipped"
        )

    def test_pinned_version_none_skips_version_check(self):
        """R5-2 backward-compat: pinned_versions=None → version check skipped entirely."""
        policy = self._make_versioned_policy(clause_version="OTHER")
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.main_logic_board",
                quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                applied_as="coverage",
            )],
        )
        # No pinned_versions → version check must be skipped
        valid = validate_citations(ev, policy, pinned_versions=None)
        assert len(valid) >= 1, (
            "R5-2 backward-compat: pinned_versions=None → version check skipped"
        )


# ===========================================================================
# R5-3 — R7 external sheath cut on cable → DENIED (objective exclusion)
# ===========================================================================

class TestR5_3CableSheatCutDenied:
    """§5.2 R7 / §5.4: charging_cable_connector + structural_crack (visible external
    sheath damage) is an OBJECTIVE exclusion → DENIED, citing comp.charging_cable_connector.

    The internal-wiring path (no structural finding visible in photo; requires bench
    continuity test) remains NEEDS_MORE_INFO.
    """

    def _cable_ev(self) -> AdjudicationEvidence:
        return _evidence(
            ComponentEnum.CHARGING_CABLE_CONNECTOR,
            policy_basis=[PolicyBasisEntry(
                clause_id="comp.charging_cable_connector",
                quoted_text=CLAUSE_COMP_CHARGING_CABLE_CONNECTOR,
                applied_as="coverage",
            )],
        )

    def _cable_issue(self, cause: str = "cable not charging") -> Issue:
        return Issue(
            component=ComponentEnum.CHARGING_CABLE_CONNECTOR,
            symptom="cable not charging",
            claimed_cause=cause,
            install_env="normal",
        )

    def test_cable_structural_crack_denied_sheath_cut(self):
        """R5-3 repro: charging_cable_connector + structural_crack.present=True
        (external sheath damage visible in photo) → DENIED (R7/§5.4 objective exclusion).
        rationale must mention sheath_cut; policy_basis must cite comp.charging_cable_connector.

        Use an incident date inside the cable's 6-month component-term cap so the
        term-cap DENIED path does not fire first and mask the sheath-cut DENIED.
        activation=2025-01-01; incident=2025-04-01 (3 months — inside 6mo cap).
        """
        policy = _standard_policy()
        activation = date(2025, 1, 1)
        manufacture = date(2024, 11, 1)
        snapshot = _snapshot_in_window(activation=activation, manufacture=manufacture)
        incident = date(2025, 4, 1)   # 3 months after activation — inside 6mo cable cap
        report = _ok_report(
            component=ComponentEnum.CHARGING_CABLE_CONNECTOR,
            structural_crack=True,   # external sheath damage visible
        )
        result = decide(
            self._cable_ev(), policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            classified_issue=self._cable_issue("cable physically damaged"),
            incident_date=incident,
        )
        assert result.decision == DecisionVerdict.DENIED, (
            "R5-3: cable + structural_crack.present=True must be DENIED "
            "(R7 sheath_cut, objective exclusion §5.4); was falling through to NEEDS_MORE_INFO"
        )
        cited_ids = {e.clause_id for e in result.policy_basis}
        assert "comp.charging_cable_connector" in cited_ids, (
            "R5-3: DENIED for sheath_cut must cite comp.charging_cable_connector"
        )
        assert "sheath" in result.rationale.lower() or "sheath_cut" in result.rationale.lower(), (
            f"R5-3: rationale must mention sheath cut; got: {result.rationale!r}"
        )

    def test_cable_no_structural_crack_still_needs_more_info(self):
        """R5-3 regression: cable without structural_crack (internal wiring claim,
        no photo-visible sheath damage) → NEEDS_MORE_INFO (bench test required).
        Must NOT be DENIED.

        Use an incident date inside the cable's 6-month component-term cap so the
        term-cap DENIED path does not mask the bench-result gate.
        activation=2025-01-01; incident=2025-04-01 (3 months in — inside 6mo cap).
        """
        policy = _standard_policy()
        # Keep incident well inside the 6-month cable component-term cap
        activation = date(2025, 1, 1)
        manufacture = date(2024, 11, 1)
        snapshot = _snapshot_in_window(activation=activation, manufacture=manufacture)
        incident = date(2025, 4, 1)   # 3 months after activation — inside 6mo cable cap
        report = _ok_report(
            component=ComponentEnum.CHARGING_CABLE_CONNECTOR,
            structural_crack=False,  # no visible external damage
        )
        result = decide(
            self._cable_ev(), policy,
            entitlement_snapshot=snapshot,
            validator_reports=[report],
            classified_issue=self._cable_issue("internal wiring failure"),
            incident_date=incident,
        )
        assert result.decision == DecisionVerdict.NEEDS_MORE_INFO, (
            "R5-3 regression: cable without structural_crack must remain NEEDS_MORE_INFO "
            "(internal wiring requires bench diagnostic, not a photo)"
        )


# ===========================================================================
# R6-1 — missing registry dates must ESCALATE, not DENY (§0.7 / §5.6)
# ===========================================================================

class TestR6_1MissingRegistryDatesEscalate:
    """R6-1 (BLOCKER): when activation_date AND manufacture_date are both absent
    AND no warranty_end fallback is present, the warranty clock is UNKNOWN.
    UNKNOWN must route to ESCALATED (unestablishable warranty clock), NEVER DENIED.

    §0.7 fail-closed: only EXPIRED (objectively established) may produce DENIED
    on the expiry path; UNKNOWN must never auto-deny.
    """

    def _logic_board_ev(self) -> AdjudicationEvidence:
        return _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[
                PolicyBasisEntry(
                    clause_id="gen.scope",
                    quoted_text=CLAUSE_GEN_SCOPE,
                    applied_as="coverage",
                ),
                PolicyBasisEntry(
                    clause_id="comp.main_logic_board",
                    quoted_text=CLAUSE_COMP_MAIN_LOGIC_BOARD,
                    applied_as="coverage",
                ),
            ],
        )

    def test_no_dates_no_warranty_end_escalates_not_denied(self):
        """R6-1(a): snapshot has no activation_date, no manufacture_date, and no
        warranty_end → warranty clock UNKNOWN → ESCALATED, NEVER DENIED (§0.7/§5.6)."""
        policy = _standard_policy()
        snapshot = EntitlementSnapshot(
            entitlement_id="ENT-NODATES-001",
            serial="VE-NODATES-001",
            activation_date=None,
            manufacture_date=None,
            warranty_end=None,
            void=False,
            counterfeit=False,
        )
        classified = Issue(
            component=ComponentEnum.MAIN_LOGIC_BOARD,
            symptom="board failure",
            claimed_cause="material defect",
            install_env="normal",
        )
        result = decide(
            self._logic_board_ev(), policy,
            entitlement_snapshot=snapshot,
            classified_issue=classified,
            incident_date=TODAY,
        )
        assert result.decision != DecisionVerdict.DENIED, (
            "R6-1(a): UNKNOWN warranty clock (no dates, no warranty_end) must ESCALATE, "
            "never DENY — missing registry dates are not an objective expiry fact (§0.7/§5.6)"
        )
        assert result.decision == DecisionVerdict.ESCALATED, (
            f"R6-1(a): expected ESCALATED for unknown warranty clock, got {result.decision}"
        )
        assert result.escalation_reason is not None, (
            "R6-1(a): escalation_reason must be set for unknown warranty clock"
        )

    def test_present_past_dates_still_denied(self):
        """R6-1(b): regression — when activation_date AND manufacture_date ARE present
        and the incident is past the computed window, must still DENY (expired)."""
        policy = _standard_policy()
        old_activation = date(2022, 1, 1)
        old_manufacture = date(2021, 11, 1)
        snapshot = EntitlementSnapshot(
            entitlement_id="ENT-EXPIRED-001",
            serial="VE-EXPIRED-001",
            activation_date=old_activation.isoformat(),
            manufacture_date=old_manufacture.isoformat(),
            warranty_end=_add_months(old_activation, 24).isoformat(),
            void=False,
            counterfeit=False,
        )
        # incident well past the computed Jan-2024 end
        incident = date(2024, 6, 1)
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="gen.scope",
                quoted_text=CLAUSE_GEN_SCOPE,
                applied_as="coverage",
            )],
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            incident_date=incident,
        )
        assert result.decision == DecisionVerdict.DENIED, (
            "R6-1(b): present-but-past dates must still DENY (expired_entitlement)"
        )

    def test_warranty_end_only_past_denied(self):
        """R6-1(c): no activation_date/manufacture_date but warranty_end IS present
        and the incident is past it → DENIED via the existing fallback (§5.6)."""
        policy = _standard_policy()
        snapshot = EntitlementSnapshot(
            entitlement_id="ENT-WEONLY-001",
            serial="VE-WEONLY-001",
            activation_date=None,
            manufacture_date=None,
            warranty_end="2023-01-01",   # past
            void=False,
            counterfeit=False,
        )
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="gen.scope",
                quoted_text=CLAUSE_GEN_SCOPE,
                applied_as="coverage",
            )],
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            incident_date=TODAY,
        )
        assert result.decision == DecisionVerdict.DENIED, (
            "R6-1(c): no activation/manufacture but past warranty_end present "
            "→ fallback DENIED (expired; warranty clock objectively past)"
        )

    def test_warranty_end_only_future_proceeds(self):
        """R6-1(d): no activation_date/manufacture_date but warranty_end IS present
        and the incident is before it → not DENIED (warranty clock says in-window)."""
        policy = _standard_policy()
        snapshot = EntitlementSnapshot(
            entitlement_id="ENT-WEFUTURE-001",
            serial="VE-WEFUTURE-001",
            activation_date=None,
            manufacture_date=None,
            warranty_end="2030-01-01",   # future
            void=False,
            counterfeit=False,
        )
        ev = _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="gen.scope",
                quoted_text=CLAUSE_GEN_SCOPE,
                applied_as="coverage",
            )],
        )
        result = decide(
            ev, policy,
            entitlement_snapshot=snapshot,
            incident_date=TODAY,
        )
        assert result.decision != DecisionVerdict.DENIED, (
            "R6-1(d): future warranty_end with no activation/manufacture must not DENY"
        )
        assert result.decision != DecisionVerdict.DENIED


# ===========================================================================
# Pinned adjudication ("as-of") date — reproducibility (FIX: clock pinning)
# ===========================================================================

class TestPinnedAsOfDate:
    """The adjudication date is a PINNED input, stamped into the verdict.

    ARCHITECTURE.md §5.7: a verdict is "replayable byte-for-byte … the engine is a
    pure function of [pinned versions + clauses + snapshot + typed evidence]". The
    clock must NOT be a hidden input: decide() resolves the as-of date ONCE from the
    explicit incident_date and records it on DecisionOutput.as_of_date, so re-running
    on a later day with the SAME pinned date yields the SAME verdict + same as_of.
    """

    def _evidence_main_logic_board(self) -> AdjudicationEvidence:
        return _evidence(
            ComponentEnum.MAIN_LOGIC_BOARD,
            policy_basis=[PolicyBasisEntry(
                clause_id="gen.scope",
                quoted_text=CLAUSE_GEN_SCOPE,
                applied_as="coverage",
            )],
        )

    def test_decision_stamps_resolved_as_of_date(self):
        """decide(incident_date=D) stamps DecisionOutput.as_of_date == D.isoformat()."""
        policy = _standard_policy()
        snapshot = _snapshot_in_window()
        ev = self._evidence_main_logic_board()
        pinned = date(2025, 6, 22)
        result = decide(ev, policy, entitlement_snapshot=snapshot, incident_date=pinned)
        assert result.as_of_date == pinned.isoformat()

    def test_rerun_on_later_date_with_pinned_date_is_reproducible(self):
        """A near-window-edge claim re-adjudicated on a SIMULATED later day yields the
        SAME verdict + SAME as_of when the PINNED date is reused — even though today()
        would have flipped IN_WINDOW→EXPIRED."""
        policy = _standard_policy()
        ev = self._evidence_main_logic_board()

        # General window: min(activation+24mo, manufacture+26mo).
        # activation 2023-07-01 → +24mo = 2025-07-01 (the effective general_end).
        activation = date(2023, 7, 1)
        manufacture = date(2023, 5, 1)  # +26mo = 2025-07-01 — same end
        snapshot = _snapshot_in_window(activation=activation, manufacture=manufacture)
        general_end = date(2025, 7, 1)

        # A device photo (DamageReportOK) is required for the APPROVE path (GATE 7a).
        reports = [_ok_report(ComponentEnum.MAIN_LOGIC_BOARD)]

        # PIN the as-of date ON the last in-window day. This is the date captured at
        # claim creation and reused on every re-run.
        pinned = general_end  # 2025-07-01, exactly IN_WINDOW (incident <= end)
        # A "later day" PAST the window — what date.today() would be on re-run.
        later_day = date(2025, 9, 1)  # past general_end → would EXPIRE

        first = decide(
            ev, policy, entitlement_snapshot=snapshot,
            validator_reports=reports, incident_date=pinned,
        )
        assert first.decision == DecisionVerdict.APPROVED, (
            f"pinned in-window edge must APPROVE, got {first.decision} "
            f"({first.rationale})"
        )

        # Re-run with the SAME pinned date (the reproducibility guarantee).
        second = decide(
            ev, policy, entitlement_snapshot=snapshot,
            validator_reports=reports, incident_date=pinned,
        )
        assert second.decision == first.decision
        assert second.as_of_date == first.as_of_date == pinned.isoformat()

        # CONTROL: had the engine read the wall clock (later_day) instead of the
        # pinned date, the SAME claim would have flipped to DENIED (expired). This
        # proves the pinned date — not today() — is what makes it reproducible.
        would_flip = decide(
            ev, policy, entitlement_snapshot=snapshot,
            validator_reports=reports, incident_date=later_day,
        )
        assert would_flip.decision == DecisionVerdict.DENIED, (
            "control: with the later wall-clock date the edge claim must EXPIRE — "
            "confirming the pinned date is load-bearing for reproducibility"
        )
