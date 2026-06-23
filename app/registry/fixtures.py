"""Fixture entitlement records for the P0 registry seam.

Every record in ``FIXTURE_RECORDS`` is keyed by a canonical demo identifier
tuple ``(order_id, serial, email)``. The lookup module consults each field
independently, so a caller only needs ONE matching identifier. (A "policy" is
VoltEdge's own warranty terms document — the RAG corpus — NOT a customer-held
identifier; the customer holds an order number, a device serial, and an email.)

DEMO IDENTIFIERS — use these in the chat UI or test scripts to drive each case:

+------------------------+------------------+----------------------------+-------------------------+--------------------------------------+
| Case                   | order_id         | serial                     | email                   | Expected outcome                     |
+========================+==================+============================+=========================+======================================+
| ok-valid               | ORD-1001         | SN-VALID-0001              | valid@example.com       | APPROVED path (in-warranty)          |
| ok-expired             | ORD-1002         | SN-EXPIRED-0002            | expired@example.com     | DENIED (expired_entitlement)         |
| void                   | ORD-1003         | SN-VOID-0003               | void@example.com        | DENIED (void=True, objective deny)   |
| counterfeit            | ORD-1004         | SN-FAKE-0004               | counterfeit@example.com | DENIED (counterfeit=True, obj. deny) |
| recall_batch           | ORD-1005         | SN-RECALL-0005             | recall@example.com      | ESCALATED (recall_batch gate)        |
| surge-protector-present| ORD-1006         | SN-SURGE-0006              | surge@example.com       | APPROVED lightning path              |
+------------------------+------------------+----------------------------+-------------------------+--------------------------------------+

The ``ok-valid`` record is the golden path for driving an APPROVED verdict:
  order_id = "ORD-1001"
  serial   = "SN-VALID-0001"
  email    = "valid@example.com"
"""

from typing import TypedDict, Optional

from app.schemas.entitlement import EntitlementSnapshot, SurgeProtectorProof
from app.schemas.enums import ComponentEnum


class _FixtureRecord(TypedDict, total=False):
    """Internal shape stored in FIXTURE_RECORDS; maps 1-to-1 to EntitlementSnapshot fields."""
    entitlement_id: str
    serial: str
    sku: Optional[str]
    activation_date: Optional[str]
    manufacture_date: Optional[str]
    warranty_end: Optional[str]
    components_present: list
    void: bool
    counterfeit: bool
    recall_batch: bool
    prior_claims: list
    ownership_transfer_chain: list
    source_status: str
    snapshot_version: Optional[str]
    approved_surge_protector: Optional[SurgeProtectorProof]
    # Internal lookup keys — NOT part of EntitlementSnapshot
    _order_id: str
    _email: str


# Each entry is a plain dict whose keys match EntitlementSnapshot fields plus
# private lookup keys (_order_id, _email).  The `serial` field doubles as both
# the EntitlementSnapshot.serial and the lookup key.
FIXTURE_RECORDS: list[dict] = [
    {
        # ok-valid: golden path — drives APPROVED verdict.
        # warranty_end MUST equal the §5.6 clock min(activation+24mo, manufacture+26mo)
        # = min(2027-03-15, 2027-05-01) = 2027-03-15, else the engine fails closed on
        # `registry_inconsistency`. Window is in the future so a present-day incident is
        # in-window and a covered defect can reach APPROVED.
        "_order_id": "ORD-1001",
        "_email": "valid@example.com",
        "entitlement_id": "ENT-001",
        "serial": "SN-VALID-0001",
        "sku": "VE-PRO-X1",
        "activation_date": "2025-03-15",
        "manufacture_date": "2025-03-01",
        "warranty_end": "2027-03-15",
        "components_present": [
            ComponentEnum.MAIN_LOGIC_BOARD,
            ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            ComponentEnum.BATTERY,
            ComponentEnum.CHARGING_CABLE_CONNECTOR,
            ComponentEnum.EXTERNAL_HOUSING,
        ],
        "void": False,
        "counterfeit": False,
        "recall_batch": False,
        "prior_claims": [],
        "ownership_transfer_chain": [],
        "source_status": "ok",
        "snapshot_version": "snap-2026-001",
        "approved_surge_protector": None,
    },
    {
        # ok-expired: warranty period has lapsed.
        # warranty_end = §5.6 clock min(2024-03-10, 2024-05-01) = 2024-03-10 (consistent,
        # so the engine does NOT escalate on registry_inconsistency). A present-day
        # incident is past this window → DENIED (expired_entitlement).
        "_order_id": "ORD-1002",
        "_email": "expired@example.com",
        "entitlement_id": "ENT-002",
        "serial": "SN-EXPIRED-0002",
        "sku": "VE-STD-X1",
        "activation_date": "2022-03-10",
        "manufacture_date": "2022-03-01",
        "warranty_end": "2024-03-10",
        "components_present": [
            ComponentEnum.MAIN_LOGIC_BOARD,
            ComponentEnum.BATTERY,
        ],
        "void": False,
        "counterfeit": False,
        "recall_batch": False,
        "prior_claims": [],
        "ownership_transfer_chain": [],
        "source_status": "ok",
        "snapshot_version": "snap-2026-002",
        "approved_surge_protector": None,
    },
    {
        # void: warranty explicitly voided
        "_order_id": "ORD-1003",
        "_email": "void@example.com",
        "entitlement_id": "ENT-003",
        "serial": "SN-VOID-0003",
        "sku": "VE-PRO-X1",
        "activation_date": "2024-06-01",
        "manufacture_date": "2024-05-15",
        "warranty_end": "2026-06-01",
        "components_present": [ComponentEnum.MAIN_LOGIC_BOARD],
        "void": True,
        "counterfeit": False,
        "recall_batch": False,
        "prior_claims": ["CLM-VOID-PRIOR"],
        "ownership_transfer_chain": [],
        "source_status": "ok",
        "snapshot_version": "snap-2026-003",
        "approved_surge_protector": None,
    },
    {
        # counterfeit: device identified as counterfeit
        "_order_id": "ORD-1004",
        "_email": "counterfeit@example.com",
        "entitlement_id": "ENT-004",
        "serial": "SN-FAKE-0004",
        "sku": None,
        "activation_date": None,
        "manufacture_date": None,
        "warranty_end": "2027-01-01",
        "components_present": [],
        "void": False,
        "counterfeit": True,
        "recall_batch": False,
        "prior_claims": [],
        "ownership_transfer_chain": [],
        "source_status": "ok",
        "snapshot_version": "snap-2026-004",
        "approved_surge_protector": None,
    },
    {
        # recall_batch: device is part of a recall batch.
        # Dates are consistent (warranty_end = §5.6 clock min(2027-01-20, 2027-03-10)
        # = 2027-01-20) and in-window, so the sole reason this record escalates is the
        # recall_batch gate in the decision engine → ESCALATED (human safety review).
        "_order_id": "ORD-1005",
        "_email": "recall@example.com",
        "entitlement_id": "ENT-005",
        "serial": "SN-RECALL-0005",
        "sku": "VE-PRO-X1-BATCH-B",
        "activation_date": "2025-01-20",
        "manufacture_date": "2025-01-10",
        "warranty_end": "2027-01-20",
        "components_present": [
            ComponentEnum.MAIN_LOGIC_BOARD,
            ComponentEnum.BATTERY,
        ],
        "void": False,
        "counterfeit": False,
        "recall_batch": True,
        "prior_claims": [],
        "ownership_transfer_chain": [],
        "source_status": "ok",
        "snapshot_version": "snap-2026-005",
        "approved_surge_protector": None,
    },
    {
        # surge-protector-present: ok + approved surge protector registered.
        # Dates are consistent (warranty_end = §5.6 clock min(2027-02-01, 2027-03-20)
        # = 2027-02-01) and in-window, so a lightning claim + the registered surge
        # protector drives the G5 lightning APPROVED path (§5.5).
        "_order_id": "ORD-1006",
        "_email": "surge@example.com",
        "entitlement_id": "ENT-006",
        "serial": "SN-SURGE-0006",
        "sku": "VE-PRO-X1",
        "activation_date": "2025-02-01",
        "manufacture_date": "2025-01-20",
        "warranty_end": "2027-02-01",
        "components_present": [
            ComponentEnum.MAIN_LOGIC_BOARD,
            ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
            ComponentEnum.BATTERY,
            ComponentEnum.CHARGING_CABLE_CONNECTOR,
            ComponentEnum.EXTERNAL_HOUSING,
        ],
        "void": False,
        "counterfeit": False,
        "recall_batch": False,
        "prior_claims": [],
        "ownership_transfer_chain": [],
        "source_status": "ok",
        "snapshot_version": "snap-2026-006",
        "approved_surge_protector": SurgeProtectorProof(
            present=True,
            serial="SP-REG-0006",
        ),
    },
]

def normalize_id(value: str) -> str:
    """Normalize an order_id / serial for lookup.

    Order numbers and device serials are case-insensitive and may arrive with
    stray surrounding whitespace from conversational entry, so we upper-case and
    strip. This is a *matching* convenience only — it does NOT weaken the trust
    boundary: the value still only SELECTS a seeded record, never sets a flag.
    """
    return value.strip().upper()


def normalize_email(value: str) -> str:
    """Normalize an email for case-insensitive lookup."""
    return value.strip().lower()


# Build lookup indices keyed by each identifier type, using the SAME normalization
# the lookup applies to the query, so `ord-1001` matches the seeded `ORD-1001`.
# These are populated once at import time.
_BY_ORDER_ID: dict[str, dict] = {}
_BY_SERIAL: dict[str, dict] = {}
_BY_EMAIL: dict[str, dict] = {}

for _rec in FIXTURE_RECORDS:
    _BY_ORDER_ID[normalize_id(_rec["_order_id"])] = _rec
    _BY_SERIAL[normalize_id(_rec["serial"])] = _rec
    _BY_EMAIL[normalize_email(_rec["_email"])] = _rec


def _unavailable_snapshot(reason: str) -> EntitlementSnapshot:
    """Return an unavailable placeholder so the core fail-closes to ESCALATE."""
    return EntitlementSnapshot(
        entitlement_id="NOT-FOUND",
        serial="NOT-FOUND",
        source_status="unavailable",
        snapshot_version=None,
    )


def record_to_snapshot(record: dict) -> EntitlementSnapshot:
    """Build an EntitlementSnapshot from a fixture record.

    All gate flags and dates come exclusively from the RECORD — never from
    what the user claimed.
    """
    return EntitlementSnapshot(
        entitlement_id=record["entitlement_id"],
        serial=record["serial"],
        sku=record.get("sku"),
        activation_date=record.get("activation_date"),
        manufacture_date=record.get("manufacture_date"),
        warranty_end=record.get("warranty_end"),
        components_present=record.get("components_present", []),
        void=record.get("void", False),
        counterfeit=record.get("counterfeit", False),
        recall_batch=record.get("recall_batch", False),
        prior_claims=record.get("prior_claims", []),
        ownership_transfer_chain=record.get("ownership_transfer_chain", []),
        source_status=record.get("source_status", "ok"),
        snapshot_version=record.get("snapshot_version"),
        approved_surge_protector=record.get("approved_surge_protector"),
    )
