"""The AI client name of an authenticated request reaches the entry it saves.

Requests go through the MCP server and middleware chain production mounts. The
name is supplied only by the auth strategy, so a tool that ran in a context
copied before the request, or from another request, would store the wrong one.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from uuid import UUID

import httpx
import pytest
import structlog

from gubbi.app_context import AppContext
from gubbi.auth.strategies import AuthResult
from gubbi.bootstrap._mcp import build_mcp_middleware
from gubbi.config import get_settings
from gubbi.main import create_mcp_server
from gubbi.storage.embedding_service import EmbeddingService

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    import asyncpg
    from starlette.requests import Request
    from starlette.types import ASGIApp, Receive, Scope, Send

    from gubbi.crypto.cipher import ContentCipher
    from tests.fixtures.tenants import TenantSeed

pytestmark = [pytest.mark.asyncio(loop_scope="session"), pytest.mark.integration]

_NAME_HEADER = "x-test-client"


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
    user_id: UUID,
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
        strategies=[_TestHeaderStrategy(user_id)],
        protected_resource_metadata_url=None,
        allowed_origins=settings.server.allowed_origins,
    )
    async with (
        mcp.session_manager.run(),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


async def _append(client: httpx.AsyncClient, topic: str, client_name: str | None) -> int:
    """Call journal_append_entry over MCP and return the new entry id."""
    headers = {"Accept": "application/json, text/event-stream"}
    if client_name is not None:
        headers[_NAME_HEADER] = client_name
    response = await client.post(
        "/",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "journal_append_entry",
                "arguments": {"topic": topic, "content": f"saved by {client_name}"},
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

    async with _mcp_client(app_pool, cipher, seeded_a.user_id) as client:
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
        _mcp_client(app_pool, cipher, seeded_a.user_id, hold_until_all_authenticated) as client,
    ):
        entry_ids = await asyncio.gather(
            *(_append(client, seeded_a.topic_path, name) for name in names)
        )

    assert await _stored_clients(admin_pool, entry_ids) == names
