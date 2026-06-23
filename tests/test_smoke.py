"""Smoke tests: prove the scaffold imports and the contracts are coherent.

These pass on the scaffold alone (no API keys, no network) and guard against
import/contract regressions as feature code lands.
"""

from fastapi.testclient import TestClient

from app.main import app
from app.schemas.adjudication import DecisionOutput
from app.schemas.damage_report import DamageReportOK, DamageReportBody
from app.schemas.enums import ComponentEnum, DecisionVerdict


def test_healthz():
    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_damage_report_contract_builds():
    body = DamageReportBody(
        image_type="device_photo",
        detected_component=ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
    )
    ok = DamageReportOK(report=body)
    assert ok.status == "ok"
    assert ok.report.damage_categories.structural_crack.present is False


def test_decision_output_contract_builds():
    out = DecisionOutput(
        decision=DecisionVerdict.ESCALATED,
        component=ComponentEnum.UNKNOWN,
        rationale="scaffold",
    )
    assert out.decision is DecisionVerdict.ESCALATED
    assert out.policy_basis == []
