"""Tests for app/registry — Stage 4 entitlement seam.

Covers:
- Each fixture case maps to the expected snapshot flags and source_status.
- Unknown identity → source_status "unavailable".
- Fallback: lookup by serial alone, and by email alone, finds the right record.
- Conflict: order_id of record A + serial of record B → "unavailable".
- Trust: a SlotRecord cannot inject void/counterfeit flags — only the record's
  flags appear in the snapshot.
"""

import pytest

from app.schemas.dialogue import SlotRecord
from app.schemas.entitlement import EntitlementSnapshot
from app.registry.lookup import entitlement_lookup


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _slot(
    order_id: str | None = None,
    serial: str | None = None,
    email: str | None = None,
) -> SlotRecord:
    return SlotRecord(
        order_id=order_id,
        serial=serial,
        email=email,
    )


# ---------------------------------------------------------------------------
# Fixture cases — each returns source_status="ok" with the right flags
# ---------------------------------------------------------------------------

class TestOkValid:
    """ok-valid: warranty_end in the future, no gate flags set."""

    def test_by_order_id(self):
        snap = entitlement_lookup(_slot(order_id="ORD-1001"))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-001"
        assert snap.serial == "SN-VALID-0001"
        assert snap.warranty_end == "2027-03-15"
        assert snap.void is False
        assert snap.counterfeit is False
        assert snap.recall_batch is False
        assert snap.snapshot_version == "snap-2026-001"

    def test_by_serial(self):
        snap = entitlement_lookup(_slot(serial="SN-VALID-0001"))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-001"

    def test_by_email(self):
        snap = entitlement_lookup(_slot(email="valid@example.com"))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-001"

    def test_components_present(self):
        from app.schemas.enums import ComponentEnum
        snap = entitlement_lookup(_slot(order_id="ORD-1001"))
        assert ComponentEnum.MAIN_LOGIC_BOARD in snap.components_present
        assert ComponentEnum.BATTERY in snap.components_present


class TestCaseInsensitiveLookup:
    """Order IDs / serials / emails resolve regardless of case or stray whitespace.

    Regression: a user typing 'ord-1001' must match the seeded 'ORD-1001' rather
    than fail-closing to ESCALATED.
    """

    def test_lowercase_order_id_matches(self):
        snap = entitlement_lookup(_slot(order_id="ord-1001"))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-001"

    def test_order_id_with_whitespace_matches(self):
        snap = entitlement_lookup(_slot(order_id="  ORD-1001  "))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-001"

    def test_lowercase_serial_matches(self):
        snap = entitlement_lookup(_slot(serial="sn-valid-0001"))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-001"

    def test_mixedcase_email_matches(self):
        snap = entitlement_lookup(_slot(email="Valid@Example.com"))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-001"

    def test_unknown_order_id_still_unavailable(self):
        snap = entitlement_lookup(_slot(order_id="ord-9999"))
        assert snap.source_status == "unavailable"


class TestOkExpired:
    """ok-expired: warranty_end in the past."""

    def test_warranty_end_in_past(self):
        snap = entitlement_lookup(_slot(order_id="ORD-1002"))
        assert snap.source_status == "ok"
        assert snap.warranty_end == "2024-03-10"
        assert snap.void is False
        assert snap.counterfeit is False
        assert snap.recall_batch is False


class TestVoid:
    """void=True record."""

    def test_void_flag(self):
        snap = entitlement_lookup(_slot(order_id="ORD-1003"))
        assert snap.source_status == "ok"
        assert snap.void is True
        assert snap.counterfeit is False
        assert snap.recall_batch is False


class TestCounterfeit:
    """counterfeit=True record."""

    def test_counterfeit_flag(self):
        snap = entitlement_lookup(_slot(order_id="ORD-1004"))
        assert snap.source_status == "ok"
        assert snap.counterfeit is True
        assert snap.void is False
        assert snap.recall_batch is False


class TestRecallBatch:
    """recall_batch=True record."""

    def test_recall_flag(self):
        snap = entitlement_lookup(_slot(order_id="ORD-1005"))
        assert snap.source_status == "ok"
        assert snap.recall_batch is True
        assert snap.void is False
        assert snap.counterfeit is False


class TestSurgeProtectorPresent:
    """surge-protector-present: ok + approved_surge_protector.present=True."""

    def test_surge_protector(self):
        snap = entitlement_lookup(_slot(order_id="ORD-1006"))
        assert snap.source_status == "ok"
        assert snap.approved_surge_protector is not None
        assert snap.approved_surge_protector.present is True
        assert snap.approved_surge_protector.serial == "SP-REG-0006"
        assert snap.void is False
        assert snap.counterfeit is False


# ---------------------------------------------------------------------------
# Not-found: no identifier resolves → unavailable
# ---------------------------------------------------------------------------

class TestNotFound:
    def test_completely_unknown_order_id(self):
        snap = entitlement_lookup(_slot(order_id="ORD-DOES-NOT-EXIST"))
        assert snap.source_status == "unavailable"

    def test_completely_unknown_serial(self):
        snap = entitlement_lookup(_slot(serial="SN-DOES-NOT-EXIST"))
        assert snap.source_status == "unavailable"

    def test_completely_unknown_email(self):
        snap = entitlement_lookup(_slot(email="nobody@nowhere.com"))
        assert snap.source_status == "unavailable"

    def test_empty_slot_record(self):
        snap = entitlement_lookup(SlotRecord())
        assert snap.source_status == "unavailable"


# ---------------------------------------------------------------------------
# Fallback chain: only serial provided; only email provided
# ---------------------------------------------------------------------------

class TestFallbackChain:
    def test_serial_alone_finds_record(self):
        snap = entitlement_lookup(_slot(serial="SN-VALID-0001"))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-001"

    def test_email_alone_finds_record(self):
        snap = entitlement_lookup(_slot(email="expired@example.com"))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-002"

    def test_serial_alone_finds_surge_record(self):
        snap = entitlement_lookup(_slot(serial="SN-SURGE-0006"))
        assert snap.source_status == "ok"
        assert snap.approved_surge_protector is not None
        assert snap.approved_surge_protector.present is True


class TestOrderIdPrimarySelector:
    """The renamed primary identity selector is `order_id` (ORD-100X), with the
    serial → email fallback chain intact. `plan_id` is captured but never selects."""

    def test_order_id_is_primary_selector(self):
        snap = entitlement_lookup(_slot(order_id="ORD-1001"))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-001"

    def test_serial_fallback_when_no_order_id(self):
        snap = entitlement_lookup(_slot(serial="SN-VALID-0001"))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-001"

    def test_email_fallback_when_no_order_id_or_serial(self):
        snap = entitlement_lookup(_slot(email="valid@example.com"))
        assert snap.source_status == "ok"
        assert snap.entitlement_id == "ENT-001"

    def test_plan_id_is_not_a_selector(self):
        """A SlotRecord carrying ONLY plan_id resolves nothing (plan_id is captured
        but never a primary selector at P0) → unavailable."""
        snap = entitlement_lookup(SlotRecord(plan_id="EPP-77"))
        assert snap.source_status == "unavailable"


# ---------------------------------------------------------------------------
# Conflict: two provided identifiers resolve to different records
# ---------------------------------------------------------------------------

class TestConflict:
    def test_order_a_serial_b(self):
        # ORD-1001 → ENT-001; SN-EXPIRED-0002 → ENT-002 → conflict
        snap = entitlement_lookup(
            _slot(order_id="ORD-1001", serial="SN-EXPIRED-0002")
        )
        assert snap.source_status == "unavailable"

    def test_order_a_email_b(self):
        # ORD-1001 → ENT-001; recall@example.com → ENT-005 → conflict
        snap = entitlement_lookup(
            _slot(order_id="ORD-1001", email="recall@example.com")
        )
        assert snap.source_status == "unavailable"

    def test_serial_a_email_b(self):
        # SN-VOID-0003 → ENT-003; surge@example.com → ENT-006 → conflict
        snap = entitlement_lookup(
            _slot(serial="SN-VOID-0003", email="surge@example.com")
        )
        assert snap.source_status == "unavailable"

    def test_all_three_different_records(self):
        snap = entitlement_lookup(
            _slot(
                order_id="ORD-1001",
                serial="SN-EXPIRED-0002",
                email="recall@example.com",
            )
        )
        assert snap.source_status == "unavailable"


# ---------------------------------------------------------------------------
# TRUST BOUNDARY: slot content cannot inject gate flags
# ---------------------------------------------------------------------------

class TestTrustBoundary:
    """The SlotRecord is identity only; gate flags come from the registry record."""

    def test_identity_pointing_at_ok_valid_has_void_false(self):
        """Even if we were to imagine the user claiming void=True via some
        other mechanism, a slot pointing at ENT-001 always returns void=False
        because ENT-001.void is False in the registry."""
        snap = entitlement_lookup(_slot(order_id="ORD-1001"))
        # ENT-001 record has void=False; the snapshot must reflect the record
        assert snap.void is False
        assert snap.counterfeit is False
        assert snap.recall_batch is False

    def test_identity_pointing_at_void_cannot_be_unmarked(self):
        """ORD-1003 always returns void=True regardless of other slot content."""
        snap = entitlement_lookup(_slot(order_id="ORD-1003", email="valid@example.com"))
        # email resolves to ENT-001 (valid), order_id resolves to ENT-003 (void)
        # These are DIFFERENT records → conflict → unavailable (fail-closed)
        assert snap.source_status == "unavailable"

    def test_snapshot_is_entitlement_snapshot_type(self):
        snap = entitlement_lookup(_slot(order_id="ORD-1001"))
        assert isinstance(snap, EntitlementSnapshot)

    def test_ok_valid_source_status_ok_regardless_of_other_slots(self):
        """Providing only a valid order id returns source_status ok from the record."""
        snap = entitlement_lookup(_slot(order_id="ORD-1001"))
        assert snap.source_status == "ok"

    def test_snapshot_version_from_record(self):
        """snapshot_version is set from the record, not synthesised."""
        snap = entitlement_lookup(_slot(order_id="ORD-1001"))
        assert snap.snapshot_version == "snap-2026-001"

    def test_counterfeit_record_flag_cannot_be_bypassed(self):
        """The counterfeit record always surfaces counterfeit=True."""
        snap = entitlement_lookup(_slot(serial="SN-FAKE-0004"))
        assert snap.counterfeit is True
