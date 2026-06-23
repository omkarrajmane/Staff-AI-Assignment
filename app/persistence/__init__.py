"""Durable per-claim event store (v2 re-engineering).

Stage 2 of the conversational re-engineering: an append-only JSONL log per claim
plus the rehydration adapter that folds those events back into a ``ClaimState``.
See ``app.persistence.event_store`` for the public API.
"""
