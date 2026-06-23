"""Registry entitlement seam (Stage 4 — ARCHITECTURE.md §3.3).

Bridges chat-collected identity (SlotRecord) to a fixture-backed
EntitlementSnapshot. In production this package wraps the live Device
Registry; at P0 it returns fixture records so the conversational path
can reach a real verdict without a live backend.

Public API::

    from app.registry.lookup import entitlement_lookup
"""
