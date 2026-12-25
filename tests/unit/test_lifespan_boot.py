"""Lifespan boot-order smoke tests.

Three smoke cases pinned by the spec:

1. Module import with minimal env causes no side-effect crash -- nothing in
   ``gubbi.main`` may call ``init_pool`` / ``aioredis.from_url`` / HTTP at
   import time. ``importlib.reload`` is used so module init re-runs and
   regressions where a side-effect is added to the import path surface.
2. Lifespan startup populates every typed ``app.state.*`` field expected
   by the typed accessors in ``gubbi.app_state`` BEFORE any request is
   served.
3. Shutdown does not surface a 500 with stack trace on a late request.

Heavy dependencies (Postgres pool, Redis pool, OAuth SQLite, MCP session
manager, FastAPIInstrumentor) are stubbed -- this is a structural smoke
test for the lifespan wiring, not an integration test of the underlying
backends.
"""

from __future__ import annotations

import importlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import structlog
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

import gubbi.main
from gubbi.app_context import AppContext
from gubbi.app_state import (
    require_app_ctx,
    require_auth_strategies,
    require_redis_client,
)
from gubbi.config import get_settings

_MINIMAL_ENV_KEEP: frozenset[str] = frozenset(
    {
        "JOURNAL_API_KEY",
        "JOURNAL_OPERATOR_EMAIL",
        "JOURNAL_DB_APP_URL",
        "JOURNAL_TRANSPORT",
        "JOURNAL_SERVER_URL",
        "JOURNAL_DATA_DIR",
        "JOURNAL_PASSWORD_HASH",
    }
)
"""Env vars required for ``Settings`` validation.

The ``conftest._set_env`` autouse fixture sets these. Test A ("minimal env")
must KEEP these so ``Settings`` can resolve, but DELETE every optional
variable that gates side-effect-prone code paths (Hydra, gateway HMAC,
Redis URL, custom host).
"""


_MINIMAL_ENV_DROP: tuple[str, ...] = (
    "JOURNAL_DB_ADMIN_URL",
    "JOURNAL_REDIS_URL",
    "JOURNAL_HOST",
    "JOURNAL_TRUST_GATEWAY",
    "JOURNAL_GUBBI_GATEWAY_SECRET",
    "JOURNAL_GATEWAY_REQUIRE_SIGNATURE",
    "JOURNAL_HYDRA_ADMIN_URL",
    "JOURNAL_HYDRA_PUBLIC_ISSUER_URL",
    "JOURNAL_HYDRA_PUBLIC_URL",
    "JOURNAL_API_KEY_SCOPES",
    "JOURNAL_OPERATOR_USER_ID",
    "JOURNAL_HEALTH_BIND_PUBLIC",
)
"""Optional env vars to delete so the import path runs through its default
configured-disabled branches (no Hydra, no trust gateway, no admin pool)."""


def _drop_optional_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the optional JOURNAL_* env vars listed in ``_MINIMAL_ENV_DROP``."""
    for var in _MINIMAL_ENV_DROP:
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------
# Case A: import has no side-effect crash with minimal env.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_module_import_has_no_side_effects_with_minimal_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reloading ``gubbi.main`` under minimal env must not trigger I/O.

    The reload exercises module-level code a second time -- catches
    regressions where import init re-runs side-effect-bearing setup
    (pool init, Redis connect, HTTP fetch) that should only run inside
    the lifespan context. Brittle in pytest collection but the better
    signal: a once-only ``import`` cache would mask any new init logic.
    """
    _drop_optional_env(monkeypatch)

    # Patch the side-effecting symbols at the module path used by lifespan.
    # If anything at IMPORT time touches them, the call_count assertion
    # below catches it.
    init_pool_mock = AsyncMock()
    monkeypatch.setattr("gubbi.main.init_pool", init_pool_mock)

    redis_from_url = MagicMock()
    monkeypatch.setattr(
        "redis.asyncio.ConnectionPool.from_url",
        redis_from_url,
    )

    # Do not patch httpx.AsyncClient -- the symbol is shared with the test
    # client used by Cases B/C, and patching it globally breaks those.
    # Importing ``gubbi.main`` only imports the httpx module; it does not
    # call ``httpx.AsyncClient(...)`` at module level (only inside the
    # lifespan when Hydra is wired).

    # Reload triggers re-execution of every top-level statement in main.py.
    reloaded = importlib.reload(gubbi.main)

    assert init_pool_mock.call_count == 0, (
        "Importing gubbi.main must not call init_pool -- pool creation belongs to lifespan."
    )
    assert redis_from_url.call_count == 0, (
        "Importing gubbi.main must not open a Redis connection pool."
    )

    # ``server`` is now a CorrelationIDMiddleware-wrapped ASGI chain (the
    # ContextVar must populate BEFORE the FastAPIInstrumentor's
    # OpenTelemetryMiddleware opens its span -- see the rationale block at
    # the bottom of gubbi.main). The inner FastAPI is exposed as
    # ``app`` for tests / introspection that need the FastAPI surface
    # (state, routes, decorators).
    assert isinstance(reloaded.app, FastAPI), (
        "Reloaded gubbi.main must expose a FastAPI app via the ``app`` symbol."
    )
    # ``app_ctx`` is written by lifespan startup; it must NOT be set after
    # mere import. Test asserts the field is absent or None.
    assert getattr(reloaded.app.state, "app_ctx", None) is None, (
        "app.state.app_ctx must be unset after import alone -- lifespan has not run."
    )


# ---------------------------------------------------------------------------
# Shared lifespan stubs for Cases B and C.
# ---------------------------------------------------------------------------


# Stub app-pool max size returned by ``pool.get_max_size()`` in the lifespan
# stubs. The lifespan's #138 WARNING reads the LIVE pool max via
# ``get_max_size()`` (not a constant), so the stub must answer with a real
# int. Kept distinct from the production ``APP_POOL_SIZE_MAX`` so the test
# pins the live-read contract, not a particular configured size.
_STUB_APP_POOL_MAX = 12


def _build_stub_app_ctx() -> tuple[Any, Any, Any, Any]:
    """Return ``(app_ctx, pool, admin_pool, mcp)`` mimicking ``_build_app_ctx``.

    Each value is a minimal stand-in -- enough for the lifespan body to
    write it to ``app.state`` and call ``mcp.session_manager.run()`` /
    ``mcp.streamable_http_app()`` / ``pool.close()`` at shutdown.
    """
    pool = MagicMock()
    pool.close = AsyncMock()
    # The #138 WARNING reads the live per-pod pool max via get_max_size();
    # a bare MagicMock would return a MagicMock (not an int) and break the
    # arithmetic. Answer with a real int.
    pool.get_max_size = MagicMock(return_value=_STUB_APP_POOL_MAX)

    # PgLogProbe (when not stubbed by the runner) reaches into the pool
    # via ``async with pool.acquire() as conn: await conn.fetchval(...)``.
    # MagicMock's default would return Mock objects; the probe's STRICT
    # predicate treats non-None Mock returns as unsafe and the probe
    # fails. Stub the connection to fetchval=None so the probe sees
    # "GUC not set" and returns OK -- the safe default for these
    # smoke tests.
    conn_stub = MagicMock()
    conn_stub.fetchval = AsyncMock(return_value=None)
    acquire_cm = MagicMock()
    acquire_cm.__aenter__ = AsyncMock(return_value=conn_stub)
    acquire_cm.__aexit__ = AsyncMock(return_value=None)
    pool.acquire = MagicMock(return_value=acquire_cm)

    admin_pool = None  # exercises the no-admin-pool branch

    mcp_app = MagicMock()  # ASGI handler stand-in
    mcp = MagicMock()
    mcp.streamable_http_app = MagicMock(return_value=mcp_app)

    @asynccontextmanager
    async def _session_run() -> Any:
        yield None

    mcp.session_manager = MagicMock()
    mcp.session_manager.run = _session_run

    app_ctx = MagicMock(spec=AppContext)
    app_ctx.operator_user_id = None  # unbound -- valid configured-disabled state
    return app_ctx, pool, admin_pool, mcp


def _patch_lifespan_dependencies(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Mock every heavy dep the lifespan touches. Returns the mock handles."""
    app_ctx, pool, _admin_pool, mcp = _build_stub_app_ctx()

    build_app_ctx_mock = AsyncMock(return_value=(app_ctx, pool, None, mcp))
    monkeypatch.setattr("gubbi.main._build_app_ctx", build_app_ctx_mock)

    # Redis: stub the pool + the client object so .aclose() awaits succeed.
    redis_pool_stub = MagicMock()
    redis_pool_stub.aclose = AsyncMock()
    redis_client_stub = MagicMock()
    redis_client_stub.aclose = AsyncMock()
    # The lifespan PINGs Redis after client creation as a fail-fast probe.
    # Default the stub to "PONG"; tests that exercise the PING-failure
    # path override this attribute on the returned handle.
    redis_client_stub.ping = AsyncMock(return_value=b"PONG")

    monkeypatch.setattr(
        "redis.asyncio.ConnectionPool.from_url",
        MagicMock(return_value=redis_pool_stub),
    )
    monkeypatch.setattr(
        "redis.asyncio.Redis",
        MagicMock(return_value=redis_client_stub),
    )

    # Arq pool: stub arq_create_pool so it does not attempt a real Redis
    # connection.  The returned stub needs .close() to be awaitable for the
    # lifespan teardown path.
    arq_pool_stub = MagicMock()
    arq_pool_stub.close = AsyncMock()
    arq_create_pool_mock = AsyncMock(return_value=arq_pool_stub)
    monkeypatch.setattr("gubbi.main.arq_create_pool", arq_create_pool_mock)

    # Do NOT patch httpx.AsyncClient -- the test client transport in
    # Cases B/C uses the same symbol. The lifespan only constructs an
    # AsyncClient when JOURNAL_HYDRA_ADMIN_URL is set, which the
    # minimal-env override below disables.

    # OAuth: stub setup_oauth to skip SQLite + route registration.
    # setup_oauth is async def, so AsyncMock is required; MagicMock would
    # return a plain tuple and `await setup_oauth(...)` would raise
    # TypeError: 'tuple' object can't be awaited.
    oauth_storage_stub = MagicMock()
    oauth_storage_stub.close = AsyncMock()
    setup_oauth_mock = AsyncMock(return_value=(oauth_storage_stub, None))
    monkeypatch.setattr("gubbi.main.setup_oauth", setup_oauth_mock)

    # OTel + structlog initializers must be inert -- production wires the
    # SDK + log file handler; the test fixtures already configured logging.
    monkeypatch.setattr("gubbi.main.configure_otel", MagicMock())
    monkeypatch.setattr("gubbi.main.initialize_logger", MagicMock())

    # StartupRunner: stub to a no-op runner so probes don't execute
    # their real .run() calls in the smoke-test fixture. The lifespan
    # still constructs the probe list (so tests that pin order via
    # RecordingProbeRunner work), but no probe issues real I/O against
    # the stub pool / Redis client. Tests that need real probe behavior
    # (e.g. the PgLogProbe + StartupRunner integration test) override
    # this patch in place.
    class _NoopRunner:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        async def run(self, probes: object, **kwargs: object) -> tuple[()]:
            del probes, kwargs
            return ()

    monkeypatch.setattr("gubbi.main.StartupRunner", _NoopRunner)

    # The probe outcome counter helper is bound at import time; tests
    # that don't care about counter emission need a no-op so the runner
    # callback path is inert.
    monkeypatch.setattr("gubbi.main.record_startup_probe_outcome", MagicMock())

    return {
        "app_ctx": app_ctx,
        "pool": pool,
        "redis_pool": redis_pool_stub,
        "redis_client": redis_client_stub,
        "arq_pool": arq_pool_stub,
        "arq_create_pool": arq_create_pool_mock,
        "oauth_storage": oauth_storage_stub,
        "build_app_ctx": build_app_ctx_mock,
    }


# ---------------------------------------------------------------------------
# Case B: lifespan startup populates every typed app.state.* field.
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_lifespan_populates_app_state_before_first_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Driving the lifespan to the yield point must leave every typed field set.

    Asserts that every accessor in ``gubbi.app_state`` returns either a
    populated value or its valid configured-disabled state by the time
    the lifespan yields. This is the contract the rest of the app
    depends on: handlers may safely call ``require_app_ctx(request)``,
    ``require_auth_strategies(request)`` etc. after lifespan startup.
    """
    _drop_optional_env(monkeypatch)
    handles = _patch_lifespan_dependencies(monkeypatch)

    app = FastAPI(lifespan=gubbi.main.lifespan)

    async with LifespanManager(app):
        # All required fields must be populated.
        assert app.state.app_ctx is handles["app_ctx"]
        assert isinstance(app.state.auth_strategies, list)
        # Minimal env (api-key + operator_email, no Hydra / trust-gateway)
        # must produce at least one strategy -- ApiKeyStrategy.
        assert len(app.state.auth_strategies) >= 1
        assert app.state.redis_client is handles["redis_client"]

        # Optional fields: present on app.state, value may be None per
        # the contract.
        assert hasattr(app.state, "hydra_introspector")
        assert app.state.hydra_introspector is None  # no JOURNAL_HYDRA_ADMIN_URL

        assert hasattr(app.state, "selfhost_token_validator")
        # token_validator may be None when setup_oauth returns None.

        assert hasattr(app.state, "operator_user_id")
        # operator_user_id is None in this stub (build_stub_app_ctx).

        assert hasattr(app.state, "gubbi_gateway_secret")
        # None is a valid configured-disabled state.

        # require_*() accessors must NOT raise for the populated fields.
        scope = {"type": "http", "app": app, "headers": []}
        request = httpx.Request("GET", "http://testserver/")
        starlette_request = MagicMock()
        starlette_request.app = app
        # Use a real-enough Request shape -- accessors only touch request.app.state.
        starlette_request.app.state = app.state
        del request  # silence unused-var linters

        assert require_app_ctx(starlette_request) is handles["app_ctx"]
        assert require_auth_strategies(starlette_request) is app.state.auth_strategies
        assert require_redis_client(starlette_request) is handles["redis_client"]

        del scope  # silence unused-var linters

    # After exit: pool + redis cleanup awaited.
    handles["pool"].close.assert_awaited_once()
    handles["redis_client"].aclose.assert_awaited_once()
    handles["redis_pool"].aclose.assert_awaited_once()
    handles["arq_pool"].close.assert_awaited_once()
    handles["oauth_storage"].close.assert_called_once()


# ---------------------------------------------------------------------------
# Case C: late requests after shutdown do not surface a 500 with stack trace.
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_post_shutdown_request_is_not_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request issued AFTER lifespan shutdown must not crash with a 500.

    Acceptable outcomes:
      - 503 with Retry-After (graceful-degradation path).
      - ASGI lifespan-shutdown error raised before the handler runs.
      - any exception that is NOT a ``500 Internal Server Error`` with
        stack trace.

    The CRITICAL invariant is no uncaught exception escaping into the
    handler post-teardown.
    """
    _drop_optional_env(monkeypatch)
    _patch_lifespan_dependencies(monkeypatch)

    app = FastAPI(lifespan=gubbi.main.lifespan)

    @app.get("/late")
    async def _late_route() -> dict[str, str]:
        # Touches a torn-down resource on purpose. After shutdown, the
        # pool/redis stubs have been ``aclose()``-d. Reading app.state.app_ctx
        # is harmless on its own; the test below sends the request via
        # AsyncClient AFTER the lifespan context exits.
        return {"hello": "world"}

    transport = httpx.ASGITransport(app=app)

    async with (
        LifespanManager(app),
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        warmup = await client.get("/late")
        assert warmup.status_code in {
            200,
            503,
        }, "Pre-shutdown request must succeed cleanly, not crash with 500."

    # Lifespan has now exited. Sending a fresh request via the same
    # transport drives the ASGI app post-teardown. We do not require a
    # specific status -- only that the failure mode is NOT a 500 with
    # an unhandled exception payload.
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        try:
            response = await client.get("/late")
        except Exception as exc:
            # PT017 would prefer pytest.raises(), but the test contract
            # accepts EITHER an exception OR a non-500 response. The
            # `assert ... not in` guards the failure-mode invariant
            # without committing to a specific exception type.
            assert "500 Internal Server Error" not in repr(exc), (  # noqa: PT017
                f"Post-shutdown request raised a 500-style error: {exc!r}"
            )
        else:
            # If we got a response back, the critical invariant is no 500.
            assert response.status_code != 500, (
                f"Post-shutdown request returned 500: body={response.text!r}"
            )


# ---------------------------------------------------------------------------
# Case D: lifespan PINGs Redis and aborts startup on PING failure.
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_lifespan_aborts_when_redis_ping_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redis PING failure during lifespan startup must propagate.

    Without this, gubbi would yield a half-open service whose first SSE,
    arq, or budget call discovers Redis is down at request time. The
    fail-open audit fallback also depends on Redis-backed
    components; a silent boot against a dead Redis would erase that
    contract too.

    After T1 the PING is the body of :class:`RedisPingProbe`; a raise
    inside the probe surfaces as :class:`ProbeFailure` from the runner.
    The lifespan's outer ``finally`` still invokes
    :func:`teardown_lifespan_resources` so OAuth / Redis / DB pool all
    close in the unwind path.
    """
    import redis.exceptions as redis_exc
    from gubbi_common.bootstrap import ProbeFailure, StartupRunner

    _drop_optional_env(monkeypatch)
    handles = _patch_lifespan_dependencies(monkeypatch)
    # Override the default PONG stub: simulate Redis unreachable. The
    # message string is intentionally distinctive so the assertion below
    # can pin the exact propagation chain (no swallowing, no rewrap into
    # a generic RuntimeError).
    handles["redis_client"].ping = AsyncMock(
        side_effect=redis_exc.ConnectionError("simulated_redis_unreachable")
    )
    # Restore the real StartupRunner so RedisPingProbe actually invokes
    # client.ping(); the fixture defaults to a no-op runner for the
    # other smoke tests.
    monkeypatch.setattr("gubbi.main.StartupRunner", StartupRunner)

    app = FastAPI(lifespan=gubbi.main.lifespan)

    with pytest.raises(ProbeFailure):
        async with LifespanManager(app):
            pass

    # PING was attempted exactly once.
    handles["redis_client"].ping.assert_awaited_once()
    # arq pool creation must not have run -- it sits AFTER the runner.
    # Asserting the patched factory was never awaited (rather than reading
    # the stub's close-await count) is the tight contract: the stub exists
    # before the lifespan body runs, so its own close-count is not a sound
    # proxy for "arq init never happened".
    handles["arq_create_pool"].assert_not_awaited()
    # The on-failure cleanup must close the resources opened pre-runner:
    # OAuth storage, Redis client (with pool), and the DB pool. These
    # are the "resource leak guard" the lifespan's outer finally provides.
    handles["oauth_storage"].close.assert_awaited_once()
    handles["redis_client"].aclose.assert_awaited_once()
    handles["pool"].close.assert_awaited_once()


# ---------------------------------------------------------------------------
# Case E: replica-count over-provisioning WARN + alertable counter (#138).
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_lifespan_warns_and_increments_counter_when_replicas_gt_1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JOURNAL_REPLICA_COUNT=2 -> ReplicaCountWarnProbe WARN + counter.

    gubbi's DB connection pool is per-pod; at N replicas the cluster
    carries N * pool_max from gubbi alone and the cloud-api startup
    budget guard does not see it. After T1 the WARN is emitted by
    :class:`ReplicaCountWarnProbe` via the runner's structured-log
    pipeline (event ``startup.probe.warn`` carrying ``name=replica_count``
    plus the per-pod / effective fields under ``diagnostic``); the
    alertable ``gateway.replica_count_warning`` counter still fires
    from inside the probe.
    """
    from gubbi_common.bootstrap import StartupRunner

    _drop_optional_env(monkeypatch)
    _patch_lifespan_dependencies(monkeypatch)
    monkeypatch.setenv("JOURNAL_REPLICA_COUNT", "2")
    # Reset the cached Settings so the new env value is read this test.
    from gubbi.config import get_settings

    get_settings.cache_clear()

    # Patch the counter helper so we assert the alertable signal fired
    # without standing up a real OTel meter provider in this smoke test.
    record_mock = MagicMock()
    monkeypatch.setattr(
        "gubbi.bootstrap.probes.replica_count.record_replica_count_warning",
        record_mock,
    )
    # Restore the real StartupRunner so the probe actually runs.
    monkeypatch.setattr("gubbi.main.StartupRunner", StartupRunner)

    app = FastAPI(lifespan=gubbi.main.lifespan)

    with structlog.testing.capture_logs() as logs:
        async with LifespanManager(app):
            pass

    # Counter incremented exactly once. The emitter ("gubbi") is
    # distinguished via the service.name RESOURCE attribute set in
    # configure_otel(app), not via a metric attribute -- the helper
    # takes only replica_count.
    record_mock.assert_called_once_with(replica_count=2)

    # The runner's structured WARN event carries the over-provisioning
    # fields under the diagnostic.
    warnings = [
        log
        for log in logs
        if log.get("event") == "startup.probe.warn"
        and log.get("name") == "replica_count"
        and log.get("log_level") == "warning"
    ]
    assert len(warnings) == 1, f"expected one ReplicaCountWarnProbe WARN, got {warnings}"
    diagnostic = warnings[0]["diagnostic"]
    assert diagnostic["replica_count"] == 2
    # admin_pool is None in this stub -> per-pod footprint is the live
    # app pool max (read via get_max_size(), here _STUB_APP_POOL_MAX).
    assert diagnostic["pool_max_per_pod"] == _STUB_APP_POOL_MAX
    assert diagnostic["pool_max_total"] == _STUB_APP_POOL_MAX * 2, (
        "effective DB connections must be POOL_MAX_PER_POD * REPLICA_COUNT"
    )

    get_settings.cache_clear()


@pytest.mark.unit
async def test_lifespan_silent_at_default_replica_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default (unset) JOURNAL_REPLICA_COUNT=1 -> no WARN, no counter.

    Single-instance dev (the default) must not warn -- the over-
    provisioning gap only exists at > 1 replicas.
    """
    from gubbi_common.bootstrap import StartupRunner

    _drop_optional_env(monkeypatch)
    _patch_lifespan_dependencies(monkeypatch)
    monkeypatch.delenv("JOURNAL_REPLICA_COUNT", raising=False)

    from gubbi.config import get_settings

    get_settings.cache_clear()

    record_mock = MagicMock()
    monkeypatch.setattr(
        "gubbi.bootstrap.probes.replica_count.record_replica_count_warning",
        record_mock,
    )
    monkeypatch.setattr("gubbi.main.StartupRunner", StartupRunner)

    app = FastAPI(lifespan=gubbi.main.lifespan)

    with structlog.testing.capture_logs() as logs:
        async with LifespanManager(app):
            pass

    record_mock.assert_not_called()
    assert not [
        log
        for log in logs
        if log.get("event") == "startup.probe.warn" and log.get("name") == "replica_count"
    ], "default single-replica deploy must stay silent"

    get_settings.cache_clear()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "expected_match"),
    [
        ("abc", "Input should be a valid integer"),
        ("0", "greater than or equal to 1"),
        ("-3", "greater than or equal to 1"),
    ],
)
def test_settings_rejects_invalid_replica_count(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    expected_match: str,
) -> None:
    """A non-integer or < 1 ``JOURNAL_REPLICA_COUNT`` fails Settings construction.

    After T1 the parse + range guard moved from the lifespan helper
    onto the ``Settings.replica_count`` field (default 1, ge=1). A bad
    value surfaces as :class:`pydantic.ValidationError` at Settings
    construction -- well before the lifespan body runs.
    """
    import pydantic

    from gubbi.config import Settings, get_settings

    _drop_optional_env(monkeypatch)
    monkeypatch.setenv("JOURNAL_REPLICA_COUNT", value)
    get_settings.cache_clear()

    with pytest.raises(pydantic.ValidationError, match=expected_match):
        Settings()


# ---------------------------------------------------------------------------
# Auth-strategy fail-fast: JOURNAL_API_KEY + JOURNAL_TRUST_GATEWAY conflict.
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_lifespan_raises_when_api_key_and_trust_gateway_both_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trust-gateway deploy with JOURNAL_API_KEY still set must fail-fast.

    Trust-gateway mode authenticates via gateway-signed headers only; an
    API key in env is dead config. The lifespan guard raises ``ValueError``
    at startup so a Mode-2 -> Mode-3 cutover that forgot to unset
    ``JOURNAL_API_KEY`` exits non-zero rather than silently dropping the
    key (Kamal's deploy-fails-fast contract).
    """
    from gubbi.config import get_settings

    _drop_optional_env(monkeypatch)
    _patch_lifespan_dependencies(monkeypatch)

    # JOURNAL_API_KEY is set by the autouse conftest fixture; pin trust_gateway
    # on. Defaults: app_env=dev (non-deployed) so the Settings-level
    # gateway_require_signature validator stays permissive.
    monkeypatch.setenv("JOURNAL_TRUST_GATEWAY", "true")
    monkeypatch.setenv("JOURNAL_GATEWAY_REQUIRE_SIGNATURE", "false")
    get_settings.cache_clear()

    app = FastAPI(lifespan=gubbi.main.lifespan)

    with pytest.raises(ValueError, match="JOURNAL_API_KEY is set but JOURNAL_TRUST_GATEWAY"):
        async with LifespanManager(app):
            pass

    get_settings.cache_clear()

    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Data directory: created at startup, and nothing else inside it.
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_startup_creates_a_missing_data_dir_and_leaves_it_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """SQLite opens ``oauth.db`` in this directory and does not create parents."""
    _drop_optional_env(monkeypatch)
    data_dir = tmp_path / "fresh" / "journal"
    monkeypatch.setenv("JOURNAL_DATA_DIR", str(data_dir))
    get_settings.cache_clear()
    monkeypatch.setattr("gubbi.main.init_pool", AsyncMock())
    monkeypatch.setattr("gubbi.main.scaffold_operator", AsyncMock())
    monkeypatch.setattr("gubbi.main.EmbeddingService", MagicMock())
    monkeypatch.setattr("gubbi.main._resolve_operator_user_id", AsyncMock(return_value=None))
    monkeypatch.setattr("gubbi.main._build_content_cipher", AsyncMock())
    monkeypatch.setattr("gubbi.main.create_mcp_server", MagicMock())
    logger = MagicMock(info=AsyncMock(), warning=AsyncMock())

    await gubbi.main._build_app_ctx(get_settings(), logger)

    assert data_dir.is_dir()
    assert list(data_dir.iterdir()) == []
