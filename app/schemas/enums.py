"""Canonical enums (ARCHITECTURE.md §1 ComponentEnum, §3 state machine, §5).

`ComponentEnum` is the single source of truth for component identity and is used
verbatim by the visual validator (`detected_component`), the RAG retriever
(clause routing), and the decision engine (component term caps).
"""

from enum import Enum


class ComponentEnum(str, Enum):
    """Spec §1 — verbatim. `unknown` is first-class and must route to
    clarification, never a guess (ARCHITECTURE.md §6.2)."""

    MAIN_LOGIC_BOARD = "main_logic_board"
    LED_DISPLAY_TOUCHSCREEN = "led_display_touchscreen"
    CHARGING_CABLE_CONNECTOR = "charging_cable_connector"
    EXTERNAL_HOUSING = "external_housing"
    BATTERY = "battery"
    INTERNAL_BOARD = "internal_board"
    PORT_CONNECTOR = "port_connector"
    ACCESSORY = "accessory"
    UNKNOWN = "unknown"


# Component warranty term caps in months (ARCHITECTURE.md §3.4 / §5).
# The decision engine intersects entitlement_snapshot.warranty_end with these.
COMPONENT_TERM_MONTHS: dict[ComponentEnum, int] = {
    ComponentEnum.LED_DISPLAY_TOUCHSCREEN: 12,
    ComponentEnum.CHARGING_CABLE_CONNECTOR: 6,
    ComponentEnum.MAIN_LOGIC_BOARD: 24,
    ComponentEnum.EXTERNAL_HOUSING: 36,
    # TODO(impl): confirm terms for battery / internal_board / port_connector /
    # accessory against the §5 predicate table before relying on them.
}


class CanonicalStage(str, Enum):
    """The single canonical claim state machine (ARCHITECTURE.md §1.3/§2/§3)."""

    INTAKE = "INTAKE"
    ENTITLEMENT_CHECK = "ENTITLEMENT_CHECK"
    COLLECT_ARTIFACTS = "COLLECT_ARTIFACTS"
    FRAUD_CORRELATION = "FRAUD_CORRELATION"
    IMAGE_VALIDATION = "IMAGE_VALIDATION"
    DIAGNOSTIC_CAPTURE = "DIAGNOSTIC_CAPTURE"   # conditional
    POLICY_LOOKUP = "POLICY_LOOKUP"
    NORMAL_USE_ATTESTATION = "NORMAL_USE_ATTESTATION"
    CROSS_REFERENCE = "CROSS_REFERENCE"
    DECISION = "DECISION"
    FULFILLMENT = "FULFILLMENT"


class DecisionVerdict(str, Enum):
    """The four terminal outcomes (ARCHITECTURE.md §2.6/§5).

    Auto-DENY is allowed ONLY on objective facts; every subjective visual
    exclusion and every degraded path routes to ESCALATED (fail-closed).
    """

    APPROVED = "APPROVED"
    DENIED = "DENIED"
    ESCALATED = "ESCALATED"
    NEEDS_MORE_INFO = "NEEDS_MORE_INFO"


class SeverityOrdinal(str, Enum):
    """Ordinal severity — NEVER a metric / fake-precision value
    (ARCHITECTURE.md §6.1/§6.2)."""

    NONE = "none"
    LOW = "low"
    MED = "med"
    HIGH = "high"
