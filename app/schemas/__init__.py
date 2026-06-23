"""Typed contracts, lifted verbatim from ARCHITECTURE.md §2.2/§3.3/§5/§6.

These are the load-bearing data contracts of the system. Keep them faithful to
the architecture doc — adjacent subsystems (RAG, vision, decision) depend on the
exact field names and enum values.
"""

from app.schemas.enums import (
    CanonicalStage,
    ComponentEnum,
    DecisionVerdict,
    SeverityOrdinal,
)

__all__ = [
    "CanonicalStage",
    "ComponentEnum",
    "DecisionVerdict",
    "SeverityOrdinal",
]
