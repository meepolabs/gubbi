"""Integration test for the conversation ingest endpoint.

Tests the full flow: send a batch via HTTP, verify it was saved, then
verify an identical re-send is skipped.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import asyncpg
import pytest
import pytest_asyncio
import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient

from gubbi.api.v1.ingest import IngestConversationResponse
from gubbi.api.v1.ingest import router as ingest_router
from gubbi.app_context import AppContext
from gubbi.auth.strategies import TrustGatewayStrategy
from gubbi.config import Settings
from gubbi.crypto.cipher import ContentCipher
from gubbi.storage.embedding_service import EmbeddingService

pytestmark = pytest.mark.asyncio(loop_scope="session")

API_PREFIX = "/api/v1"
ENDPOINT = f"{API_PREFIX}/ingest/conversations"

TEST_USER_ID = UUID("11111111-1111-1111-1111-111111111111")


def _build_conv_payload(
    platform_id: str,
    platform: str = "chatgpt",
    title: str = "",
    msg_count: int = 2,
) -> dict[str, Any]:
    """Build a single conversation payload dict."""
    now = datetime.now(UTC)
    return {
        "platform": platform,
        "platform_id": platform_id,
        "title": title,
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
        "messages": [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Message {i}"}
            for i in range(msg_count)
        ],
    }


@pytest_asyncio.fixture
async def test_app(
    pool: asyncpg.Pool,
    clean_pool: asyncpg.Pool,
    tmp_path: Path,
) -> AsyncIterator[FastAPI]:
    """Create a minimal FastAPI app with AppContext backed by the test pool."""
    # The ingest flow auto-creates the "inbox" topic for the authenticated
    # user; topics.user_id FKs to users, so TEST_USER_ID must exist. clean_pool
    # does not TRUNCATE users, so a single idempotent insert is enough.
    async with clean_pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO users (id, email, timezone, created_at, updated_at)
            VALUES ($1, 'ingest-e2e@test.local', 'UTC', now(), now())
            ON CONFLICT (id) DO NOTHING
            """,
            TEST_USER_ID,
        )
    settings = Settings(
        db={"app_url": ""},
        auth={
            "api_key": "test-api-key-for-unit-tests-only",
            "operator_email": "operator@test.local",
            "trust_gateway": True,
        },
        server={"url": "http://localhost:8100"},
        data_dir=str(tmp_path),
    )
    cipher = ContentCipher({1: bytes([1]) * 32})
    app_ctx = AppContext(
        pool=pool,
        embedding_service=EmbeddingService(),
        settings=settings,
        logger=structlog.get_logger("test"),
        admin_pool=None,
        operator_user_id=TEST_USER_ID,
        cipher=cipher,
    )
    app = FastAPI()
    app.state.app_ctx = app_ctx
    app.state.auth_strategies = [
        TrustGatewayStrategy(gateway_secret=None, gateway_require_signature=False),
    ]
    app.include_router(ingest_router, prefix=API_PREFIX)

    @app.exception_handler(Exception)
    async def _handler(request: Request, exc: Exception) -> JSONResponse:
        raise exc

    yield app

    # clean_pool does NOT TRUNCATE users; remove the seeded user so a later test
    # that asserts an empty users table (e.g. the Mode 3 fresh-DB migration test)
    # is not polluted by this fixture's seed.
    async with clean_pool.acquire() as conn:
        await conn.execute("DELETE FROM users WHERE id = $1", TEST_USER_ID)


@pytest_asyncio.fixture
async def client(test_app: FastAPI) -> AsyncClient:
    """Async HTTP client against the test app."""
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


class TestIngestEndpoint:
    """End-to-end tests for the ingest endpoint."""

    async def test_save_conversations(self, client: AsyncClient) -> None:
        """POST a valid batch, verify conversations_saved > 0."""
        payload = {
            "source": "extension_chatgpt",
            "conversations": [
                _build_conv_payload("conv-save-001", title="First chat"),
                _build_conv_payload("conv-save-002", title="Second chat"),
            ],
        }
        resp = await client.post(
            ENDPOINT,
            json=payload,
            headers={"X-Auth-User-Id": str(TEST_USER_ID)},
        )
        assert resp.status_code == 200, resp.text
        data = IngestConversationResponse.model_validate(resp.json())
        assert data.conversations_saved == 2
        assert data.conversations_skipped_dedupe == 0

    async def test_dedupe_skips_duplicates(self, client: AsyncClient) -> None:
        """Re-sending the same payload adds no message and is skipped."""
        conv = _build_conv_payload("conv-dedup-001", title="Dedup test")
        payload = {
            "source": "extension_claude",
            "conversations": [conv],
        }

        resp1 = await client.post(
            ENDPOINT,
            json=payload,
            headers={"X-Auth-User-Id": str(TEST_USER_ID)},
        )
        assert resp1.status_code == 200
        data1 = IngestConversationResponse.model_validate(resp1.json())
        assert data1.conversations_saved == 1
        assert data1.conversations_skipped_dedupe == 0

        resp2 = await client.post(
            ENDPOINT,
            json=payload,
            headers={"X-Auth-User-Id": str(TEST_USER_ID)},
        )
        assert resp2.status_code == 200
        data2 = IngestConversationResponse.model_validate(resp2.json())
        assert data2.conversations_saved == 0
        assert data2.conversations_skipped_dedupe == 1

    async def test_save_and_read_back(
        self,
        client: AsyncClient,
        pool: asyncpg.Pool,
    ) -> None:
        """Save a conversation and verify it exists in the DB."""
        conv = _build_conv_payload(
            "conv-readback-001",
            platform="claude",
            title="Readback conversation",
            msg_count=3,
        )
        payload = {
            "source": "zip_upload",
            "conversations": [conv],
        }
        resp = await client.post(
            ENDPOINT,
            json=payload,
            headers={"X-Auth-User-Id": str(TEST_USER_ID)},
        )
        assert resp.status_code == 200

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT platform, platform_id, id FROM conversations"
                " WHERE platform = $1 AND platform_id = $2",
                "claude",
                "conv-readback-001",
            )
            assert row is not None, "Conversation not found in DB"
            assert row["platform"] == "claude"
            assert row["platform_id"] == "conv-readback-001"
            assert row["id"] is not None

    @pytest.mark.parametrize(
        ("platform_id", "raw_title", "is_kept"),
        [
            pytest.param("conv-title-ja", "ガーデンの計画", True, id="japanese"),
            pytest.param("conv-title-emoji", "\U0001f389\U0001f680", False, id="emoji_only"),
        ],
    )
    async def test_synced_title_is_kept_or_falls_back(
        self,
        client: AsyncClient,
        pool: asyncpg.Pool,
        platform_id: str,
        raw_title: str,
        is_kept: bool,
    ) -> None:
        payload = _build_conv_payload(platform_id, title=raw_title)
        response = await client.post(
            ENDPOINT,
            json={"source": "zip_upload", "conversations": [payload]},
            headers={"X-Auth-User-Id": str(TEST_USER_ID)},
        )
        assert response.status_code == 200

        row = await pool.fetchrow(
            "SELECT title_encrypted, title_nonce, slug FROM conversations WHERE platform_id = $1",
            platform_id,
        )
        cipher = ContentCipher({1: bytes([1]) * 32})
        title = cipher.decrypt(row["title_encrypted"], row["title_nonce"])
        if is_kept:
            assert title == raw_title
            assert row["slug"] == raw_title
        else:
            assert title.startswith("Conversation 20")
            assert row["slug"].startswith("conversation-20")

    async def test_message_ids_are_stored_with_their_messages(
        self,
        client: AsyncClient,
        pool: asyncpg.Pool,
    ) -> None:
        conv = _build_conv_payload("conv-ids-001", platform="claude")
        for i, message in enumerate(conv["messages"]):
            message["message_id"] = f"src-{i}"

        resp = await client.post(
            ENDPOINT,
            json={"source": "extension_claude", "conversations": [conv]},
            headers={"X-Auth-User-Id": str(TEST_USER_ID)},
        )

        assert resp.status_code == 200, resp.text
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT m.position, m.source_message_id FROM messages m"
                " JOIN conversations c ON c.id = m.conversation_id"
                " WHERE c.platform = $1 AND c.platform_id = $2 ORDER BY m.position",
                "claude",
                "conv-ids-001",
            )
        assert [(r["position"], r["source_message_id"]) for r in rows] == [
            (0, "src-0"),
            (1, "src-1"),
        ]

    async def test_unauthenticated_request_rejected(self, client: AsyncClient) -> None:
        """Request without auth header should return 401."""
        payload = {
            "source": "extension_chatgpt",
            "conversations": [_build_conv_payload("no-auth-conv")],
        }
        resp = await client.post(ENDPOINT, json=payload)
        assert resp.status_code == 401

    async def test_validation_error_returns_422(self, client: AsyncClient) -> None:
        """Request with empty messages list should return 422 (Pydantic validation)."""
        payload = {
            "source": "extension_chatgpt",
            "conversations": [
                {
                    "platform": "chatgpt",
                    "platform_id": "bad-conv",
                    "created_at": datetime.now(UTC).isoformat(),
                    "messages": [],
                }
            ],
        }
        resp = await client.post(
            ENDPOINT,
            json=payload,
            headers={"X-Auth-User-Id": str(TEST_USER_ID)},
        )
        assert resp.status_code == 422


class TestIngestRoleFilter:
    """Non-conversation turns are dropped server-side, never rejected."""

    async def test_system_turns_accepted_and_not_stored(
        self,
        client: AsyncClient,
        pool: asyncpg.Pool,
    ) -> None:
        conv = _build_conv_payload("conv-role-mixed-001", platform="claude")
        conv["messages"] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Tool context injected mid-thread."},
            {"role": "assistant", "content": "Hi there"},
        ]
        payload = {"source": "extension_claude", "conversations": [conv]}

        resp = await client.post(
            ENDPOINT,
            json=payload,
            headers={"X-Auth-User-Id": str(TEST_USER_ID)},
        )

        assert resp.status_code == 200, resp.text
        data = IngestConversationResponse.model_validate(resp.json())
        assert data.conversations_saved == 1
        async with pool.acquire() as conn:
            roles = await conn.fetch(
                "SELECT m.role FROM messages m"
                " JOIN conversations c ON c.id = m.conversation_id"
                " WHERE c.platform = $1 AND c.platform_id = $2"
                " ORDER BY m.position",
                "claude",
                "conv-role-mixed-001",
            )
        assert [r["role"] for r in roles] == ["user", "assistant"]

    async def test_system_only_conversation_not_saved_or_enqueued(
        self,
        client: AsyncClient,
        pool: asyncpg.Pool,
    ) -> None:
        empty_conv = _build_conv_payload("conv-role-system-only-001")
        empty_conv["messages"] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "   "},
        ]
        control_conv = _build_conv_payload("conv-role-control-001")
        payload = {"source": "extension_chatgpt", "conversations": [empty_conv, control_conv]}

        resp = await client.post(
            ENDPOINT,
            json=payload,
            headers={"X-Auth-User-Id": str(TEST_USER_ID)},
        )

        assert resp.status_code == 200, resp.text
        data = IngestConversationResponse.model_validate(resp.json())
        assert data.conversations_saved == 1
        assert data.conversations_skipped_dedupe == 0
        async with pool.acquire() as conn:
            saved_ids = await conn.fetch(
                "SELECT platform_id FROM conversations WHERE platform = $1",
                "chatgpt",
            )
            job_conv_ids = await conn.fetch(
                "SELECT c.platform_id FROM extraction_jobs j"
                " JOIN conversations c ON c.id = j.conversation_id"
                " WHERE j.user_id = $1",
                TEST_USER_ID,
            )
        assert [r["platform_id"] for r in saved_ids] == ["conv-role-control-001"]
        assert [r["platform_id"] for r in job_conv_ids] == ["conv-role-control-001"]
