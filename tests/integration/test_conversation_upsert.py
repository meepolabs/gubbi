"""Integration test for ``is_update`` tracking via the ``xmax`` RETURNING trick."""

from __future__ import annotations

from uuid import UUID

import pytest
from gubbi_common.db.user_scoped import user_scoped_connection

from gubbi.crypto.cipher import ContentCipher
from gubbi.models.conversation import Message
from gubbi.storage.repositories import conversations as conv_repo
from gubbi.storage.repositories import topics as topic_repo

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_upsert_is_update_tracking(
    app_pool,  #: asyncpg.Pool (RLS-enforced)
    cipher: ContentCipher,
    tenant_a: UUID,
) -> None:
    """``_upsert_conversation_record`` must report ``is_update`` correctly
    for both insert and update paths via the single-round-trip xmax
    derivation."""
    async with user_scoped_connection(app_pool, user_id=tenant_a) as conn:
        await topic_repo.create(conn, topic="upsert-test", title="Upsert Test")

        messages = [
            Message(role="user", content="Hello", timestamp=None),
            Message(role="assistant", content="Hi there", timestamp=None),
        ]

        first = await conv_repo.save_conversation(
            conn,
            cipher,
            topic="upsert-test",
            title="Same Chat",
            messages=messages,
            summary="First summary",
        )
        assert first.is_update is False, "first save should report is_update=False"

        messages_v2 = [
            *messages,
            Message(role="user", content="Follow up", timestamp=None),
            Message(role="assistant", content="Sure thing", timestamp=None),
        ]
        second = await conv_repo.save_conversation(
            conn,
            cipher,
            topic="upsert-test",
            title="Same Chat",
            messages=messages_v2,
            summary="Updated summary",
        )
        assert second.is_update is True, "re-save should report is_update=True"
