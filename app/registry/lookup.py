"""Registry entitlement lookup (Stage 4 — ARCHITECTURE.md §3.3).

TRUST BOUNDARY
--------------
Chat-collected identity (SlotRecord) SELECTS a registry record.
Warranty validity — void/counterfeit/recall_batch/warranty_end/dates — comes
from the RECORD ONLY.  The caller cannot inject gate flags via slot content.

RESOLUTION RULES
----------------
1. Primary key:  order_id
2. Secondary key: serial
3. Fallback key:  email

``plan_id`` (the extended protection-plan number) is CAPTURED on the SlotRecord
but is NOT a primary selector at P0 — it never participates in record resolution.

If two provided identifiers resolve to DIFFERENT records → CONFLICT →
return source_status="unavailable" so the core fail-closes to ESCALATE.

If no identifier matches any record → NOT FOUND →
return source_status="unavailable".
"""

from app.schemas.dialogue import SlotRecord
from app.schemas.entitlement import EntitlementSnapshot
from app.registry.fixtures import (
    _BY_ORDER_ID,
    _BY_SERIAL,
    _BY_EMAIL,
    _unavailable_snapshot,
    normalize_id,
    normalize_email,
    record_to_snapshot,
)


def entitlement_lookup(identity: SlotRecord) -> EntitlementSnapshot:
    """Look up the entitlement record that matches the provided identity slots.

    Parameters
    ----------
    identity:
        The slot record accumulated by the conversational intake loop.
        Only ``order_id``, ``serial``, and ``email`` are examined. ``plan_id`` is
        captured but is NOT a primary selector at P0.

    Returns
    -------
    EntitlementSnapshot
        source_status="ok"          — clean single-record match.
        source_status="unavailable" — no match, or conflicting identifiers.
    """
    candidates: list[tuple[str, dict]] = []  # (identifier-kind, record)

    if identity.order_id:
        rec = _BY_ORDER_ID.get(normalize_id(identity.order_id))
        if rec is not None:
            candidates.append(("order_id", rec))

    if identity.serial:
        rec = _BY_SERIAL.get(normalize_id(identity.serial))
        if rec is not None:
            candidates.append(("serial", rec))

    if identity.email:
        rec = _BY_EMAIL.get(normalize_email(identity.email))
        if rec is not None:
            candidates.append(("email", rec))

    # No identifier resolved → not found
    if not candidates:
        return _unavailable_snapshot("not_found")

    # Conflict check: all resolved records must be the same object
    unique_ids = {r["entitlement_id"] for _, r in candidates}
    if len(unique_ids) > 1:
        return _unavailable_snapshot("conflict")

    # Clean single-record match — build snapshot from the RECORD, not from slots
    _, matched_record = candidates[0]
    return record_to_snapshot(matched_record)
