"""VoltEdge Automated Warranty & Claims Agent (P0 prototype).

Implements the P0 core loop from ARCHITECTURE.md:
agent state machine -> RAG (cite-or-abstain) -> visual validator ->
deterministic decision engine. Registry / anti-fraud / fulfillment-ledger
subsystems are architecture-only at P0 (stubbed; see module docstrings).
"""
