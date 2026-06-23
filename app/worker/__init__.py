"""Durable async worker (Stage 5).

This package owns the SINGLE adjudication entrypoint (:func:`process_claim`) and
the in-process async queue + lifecycle that drives it off the request path. The
deterministic adjudication core (:func:`app.agent.orchestrator.run_claim`) is
unchanged; the worker only sequences event-store reads/writes around it.
"""

from app.worker.processor import (
    enqueue,
    process_claim,
    recover_pending,
    start_worker,
    stop_worker,
    worker_loop,
)

__all__ = [
    "process_claim",
    "enqueue",
    "recover_pending",
    "start_worker",
    "stop_worker",
    "worker_loop",
]
