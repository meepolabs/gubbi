"""The AI client name of an authenticated request reaches the entry it saves.

Requests go through the MCP server and middleware chain production mounts. The
name is supplied only by the auth strategy, so a tool that ran in a context
copied before the request, or from another request, would store the wrong one.
One test uses the production gateway strategy with real signatures; the others
use a stand-in that isolates how the name is carried.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

import httpx
import pytest
import structlog
from gubbi_common.auth.gateway_signature import build_signature

from gubbi.app_context import AppContext
from gubbi.auth.strategies import AuthResult, TrustGatewayStrategy
from gubbi.bootstrap._mcp import build_mcp_middleware
from gubbi.config import get_settings
from gubbi.main import create_mcp_server
from gubbi.storage.embedding_service import EmbeddingService

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    import asyncpg
    from starlette.requests import Request
    from starlette.types import ASGIApp, Receive, Scope, Send

    from gubbi.auth.strategies import AuthStrategy
    from gubbi.crypto.cipher import ContentCipher
    from tests.fixtures.tenants import TenantSeed

pytestmark = [pytest.mark.asyncio(loop_scope="session"), pytest.mark.integration]

_NAME_HEADER = "x-test-client"
_GATEWAY_SECRET = b"g" * 32


class _FixedEmbeddingService(EmbeddingService):
    def encode(self, text: str) -> list[float]:
        return [1.0] + [0.0] * 383


class _TestHeaderStrategy:
    """Authenticate as one user and take the client name from a test-only header."""

    name = "test_header"

    def __init__(self, user_id: UUID) -> None:
        self._user_id = user_id

    async def authenticate(self, request: Request) -> AuthResult:
        return AuthResult(
            user_id=self._user_id,
            scopes=frozenset({"journal"}),
            client_name=request.headers.get(_NAME_HEADER),
        )


@asynccontextmanager
async def _mcp_client(
    app_pool: asyncpg.Pool,
    cipher: ContentCipher,
    strategy: AuthStrategy,
    wrap: Callable[[ASGIApp], ASGIApp] = lambda app: app,
) -> AsyncIterator[httpx.AsyncClient]:
    settings = get_settings()
    mcp = create_mcp_server(
        AppContext(
            pool=app_pool,
            embedding_service=_FixedEmbeddingService(),
            settings=settings,
            logger=structlog.get_logger("test"),
            cipher=cipher,
        )
    )
    app = build_mcp_middleware(
        wrap(mcp.streamable_http_app()),
        strategies=[strategy],
        protected_resource_metadata_url=None,
        allowed_origins=settings.server.allowed_origins,
    )
    async with (
        mcp.session_manager.run(),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


async def _append(client: httpx.AsyncClient, topic: str, client_name: str | None) -> int:
    headers = {} if client_name is None else {_NAME_HEADER: client_name}
    return await _append_with_headers(client, topic, headers)


async def _append_with_headers(
    client: httpx.AsyncClient, topic: str, auth_headers: dict[str, str]
) -> int:
    """Call journal_append_entry over MCP and return the new entry id."""
    response = await client.post(
        "/",
        headers={"Accept": "application/json, text/event-stream", **auth_headers},
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "journal_append_entry",
                "arguments": {"topic": topic, "content": "saved by an app"},
            },
        },
    )
    assert response.status_code == 200, response.text
    data = next(line for line in response.text.splitlines() if line.startswith("data: {"))
    result: dict[str, Any] = json.loads(json.loads(data[6:])["result"]["content"][0]["text"])
    assert result["status"] == "appended", result
    return int(result["entry_id"])


async def _stored_clients(admin_pool: asyncpg.Pool, entry_ids: list[int]) -> list[str | None]:
    async with admin_pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id, client FROM entries WHERE id = ANY($1::int[])", entry_ids
        )
    by_id = {row["id"]: row["client"] for row in rows}
    return [by_id[entry_id] for entry_id in entry_ids]


async def test_each_successive_request_stores_its_own_name_or_null(
    app_pool: asyncpg.Pool,
    admin_pool: asyncpg.Pool,
    cipher: ContentCipher,
    seeded_a: TenantSeed,
) -> None:
    names = ["claude_ai", None, "cursor", "some_new_app", None]

    async with _mcp_client(app_pool, cipher, _TestHeaderStrategy(seeded_a.user_id)) as client:
        entry_ids = [await _append(client, seeded_a.topic_path, name) for name in names]

    assert await _stored_clients(admin_pool, entry_ids) == names


async def test_overlapping_requests_each_store_their_own_name(
    app_pool: asyncpg.Pool,
    admin_pool: asyncpg.Pool,
    cipher: ContentCipher,
    seeded_a: TenantSeed,
) -> None:
    names = ["claude_ai", "chatgpt", None]
    all_authenticated = asyncio.Barrier(len(names))

    def hold_until_all_authenticated(app: ASGIApp) -> ASGIApp:
        async def held(scope: Scope, receive: Receive, send: Send) -> None:
            await all_authenticated.wait()
            await app(scope, receive, send)

        return held

    async with (
        asyncio.timeout(30),
        _mcp_client(
            app_pool, cipher, _TestHeaderStrategy(seeded_a.user_id), hold_until_all_authenticated
        ) as client,
    ):
        entry_ids = await asyncio.gather(
            *(_append(client, seeded_a.topic_path, name) for name in names)
        )

    assert await _stored_clients(admin_pool, entry_ids) == names


def _gateway_headers(user_id: UUID, *, signed: bool, client_name: str | None) -> dict[str, str]:
    headers = {"X-Auth-User-Id": str(user_id), "X-Auth-Scopes": "journal:read journal:write"}
    if client_name is not None:
        headers["X-Auth-Client-Name"] = client_name
    if signed:
        timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        headers |= {
            "X-Auth-Contract-Version": "1",
            "X-Auth-Timestamp": timestamp,
            "X-Auth-Signature": build_signature(
                _GATEWAY_SECRET,
                headers["X-Auth-User-Id"],
                headers["X-Auth-Scopes"],
                timestamp,
                "POST",
                "/",
                client=client_name,
            ),
        }
    return headers


@pytest.mark.parametrize(
    ("signed", "client_name", "stored"),
    [
        pytest.param(True, "claude_code", "claude_code", id="signed_name"),
        pytest.param(True, None, None, id="signer_sends_no_name"),
        pytest.param(False, "claude_code", None, id="unsigned_request"),
    ],
)
async def test_gateway_request_stores_only_a_signed_name(
    app_pool: asyncpg.Pool,
    admin_pool: asyncpg.Pool,
    cipher: ContentCipher,
    seeded_a: TenantSeed,
    signed: bool,
    client_name: str | None,
    stored: str | None,
) -> None:
    strategy = TrustGatewayStrategy(
        gateway_secret=_GATEWAY_SECRET, gateway_require_signature=signed
    )
    headers = _gateway_headers(seeded_a.user_id, signed=signed, client_name=client_name)

    async with _mcp_client(app_pool, cipher, strategy) as client:
        entry_id = await _append_with_headers(client, seeded_a.topic_path, headers)

    assert await _stored_clients(admin_pool, [entry_id]) == [stored]
