"""Shared pytest fixtures.

HERMETICITY: the conversational event store (v2 re-engineering) persists per-claim
logs under ``Settings.claims_event_root`` (default ``data/claims``). Tests must
NEVER write to the real ``data/claims`` tree. The autouse fixture below points
that root at a fresh tmp dir per test and clears the ``get_settings`` lru_cache so
every test sees an isolated, empty event store.

The override is applied via the ``CLAIMS_EVENT_ROOT`` environment variable
(pydantic-settings reads env on ``Settings()`` construction), so it survives the
existing per-test pattern where suites build their own ``Settings(...)`` and patch
``app.config.get_settings`` (see tests/test_api.py). Clearing the lru_cache before
AND after each test keeps the cached singleton from leaking the real root across
tests.

CAPLOG WIRING: app/main.py attaches an explicit StreamHandler to the "app" logger
with propagate=False so that records surface in `docker compose logs` independent
of uvicorn's handler topology. This means caplog — which attaches to the root
logger by default — misses app.* records. The _wire_caplog_to_app_logger autouse
fixture below bridges the gap: it attaches caplog's capture handler directly to
the "app" logger for every test that would otherwise miss those records.
"""

import logging

import app.config as cfg_mod
import app.llm.openrouter_client as or_mod
import pytest


def _clear_settings_cache() -> None:
    """Best-effort clear of the get_settings lru_cache."""
    try:
        cfg_mod.get_settings.cache_clear()
    except AttributeError:
        pass


def _clear_client_cache() -> None:
    """Best-effort clear of the _client lru_cache so monkeypatching OpenAI works per-test."""
    try:
        or_mod._client.cache_clear()
    except AttributeError:
        pass


@pytest.fixture(autouse=True)
def _hermetic_event_store(tmp_path, monkeypatch):
    """Point the event-store root at a fresh per-test tmp dir; isolate settings cache."""
    event_root = tmp_path / "claims"
    event_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("CLAIMS_EVENT_ROOT", str(event_root))

    # Ensure no stale cached Settings or OpenAI client leaks across tests.
    _clear_settings_cache()
    _clear_client_cache()
    yield
    _clear_settings_cache()
    _clear_client_cache()


@pytest.fixture(autouse=True)
def _wire_caplog_to_app_logger(caplog):
    """Attach caplog's handler directly to the "app" logger for every test.

    app/main.py sets propagate=False on the "app" logger so that app.* records
    go to their own stdout StreamHandler inside the container rather than relying
    on the root logger (which uvicorn leaves handler-less). As a side-effect,
    caplog — which by default captures via the root logger — misses those records.

    This fixture runs for every test (autouse) and bridges that gap by adding
    caplog's capture handler directly to the "app" logger, then removing it
    afterward. It is idempotent: if caplog.handler is already attached (e.g.
    because a test manually attached it) the double-add is safe (Python's logging
    module allows duplicate handlers but we guard with a membership check).
    """
    app_logger = logging.getLogger("app")
    if caplog.handler not in app_logger.handlers:
        app_logger.addHandler(caplog.handler)
    try:
        yield
    finally:
        try:
            app_logger.removeHandler(caplog.handler)
        except Exception:  # noqa: BLE001 — teardown must never raise
            pass
