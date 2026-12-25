"""The worker's logs of a run against real PostgreSQL name no topic, finished or failed."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from gubbi.storage.repositories import entries as entry_repo
from gubbi.storage.repositories import topics as topic_repo
from tests.fixtures.arq_worker import run_extraction_job
from tests.fixtures.extraction_db import SeedMessage, job_ctx, seed_conversation, seed_job
from tests.fixtures.extraction_job import ScriptedProvider, chunk_output, entry

if TYPE_CHECKING:
    from uuid import UUID

    import asyncpg

    from gubbi.crypto.cipher import ContentCipher
    from tests.fixtures.log_capture import LogCapture

pytestmark = [pytest.mark.asyncio(loop_scope="session"), pytest.mark.integration]

# In both the path and the title, and never part of a UUID or a log field name.
_MARKER = "qz7"
_TOPIC = f"{_MARKER}-area/{_MARKER}-subject"
_TITLE = f"{_MARKER} title"
_SPOKEN_AT = datetime(2026, 5, 10, 9, 0, tzinfo=UTC)


async def _add_topic(admin_pool: asyncpg.Pool, user_id: UUID) -> None:
    await admin_pool.execute(
        "INSERT INTO topics (path, title, user_id) VALUES ($1, $2, $3)", _TOPIC, _TITLE, user_id
    )


async def _drop_topic(admin_pool: asyncpg.Pool, user_id: UUID) -> None:
    await admin_pool.execute("DELETE FROM topics WHERE user_id = $1 AND path = $2", user_id, _TOPIC)


async def _seed(
    app_pool: asyncpg.Pool, admin_pool: asyncpg.Pool, cipher: ContentCipher, user_id: UUID
) -> tuple[dict[str, Any], int, str]:
    messages = [
        SeedMessage("user", "Let me tell you about my training block.", _SPOKEN_AT),
        SeedMessage("assistant", "Go on.", _SPOKEN_AT),
    ]
    conv_id = await seed_conversation(admin_pool, cipher, user_id, messages, platform="chatgpt")
    job_id = await seed_job(app_pool, user_id, conv_id)
    output = {**chunk_output(_TOPIC, [entry("Started a block")]), "topic_title": _TITLE}
    return job_ctx(app_pool, cipher, ScriptedProvider([output])), conv_id, str(job_id)


async def test_a_persisted_run_is_logged_without_its_topic(
    app_pool: asyncpg.Pool,
    admin_pool: asyncpg.Pool,
    cipher: ContentCipher,
    tenant_a: UUID,
    log_capture: LogCapture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ctx, conv_id, job_id = await _seed(app_pool, admin_pool, cipher, tenant_a)

    worker = await run_extraction_job(ctx, conv_id, str(tenant_a), job_id)

    stored = await admin_pool.fetchval(
        "SELECT title FROM topics WHERE user_id = $1 AND path = $2", tenant_a, _TOPIC
    )
    assert (worker.jobs_complete, stored) == (1, _TITLE)
    (complete,) = [line for line in log_capture.lines if "Extraction complete" in line]
    assert json.loads(complete)["conversation_id"] == conv_id
    assert _MARKER not in f"{log_capture.text}\n{caplog.text}".lower()


async def test_a_topic_deleted_during_the_run_fails_it_without_being_logged(
    app_pool: asyncpg.Pool,
    admin_pool: asyncpg.Pool,
    cipher: ContentCipher,
    tenant_a: UUID,
    log_capture: LogCapture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ctx, conv_id, job_id = await _seed(app_pool, admin_pool, cipher, tenant_a)
    await _add_topic(admin_pool, tenant_a)
    real_append = entry_repo.append

    async def _append_after_a_delete(*args: Any, **kwargs: Any) -> int:
        await _drop_topic(admin_pool, tenant_a)
        return await real_append(*args, **kwargs)

    with patch.object(entry_repo, "append", new=_append_after_a_delete):
        worker = await run_extraction_job(ctx, conv_id, str(tenant_a), job_id)

    logs = f"{log_capture.text}\n{caplog.text}"
    assert worker.jobs_failed == 1
    assert "error_type=TopicNotFoundError" in logs
    assert _MARKER not in logs.lower()


async def test_a_topic_created_then_deleted_by_others_fails_the_run_without_being_logged(
    app_pool: asyncpg.Pool,
    admin_pool: asyncpg.Pool,
    cipher: ContentCipher,
    tenant_a: UUID,
    log_capture: LogCapture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ctx, conv_id, job_id = await _seed(app_pool, admin_pool, cipher, tenant_a)
    real_get_id = topic_repo.get_id
    lookups = 0

    async def _get_id_amid_other_writers(conn: asyncpg.Connection, topic: str) -> int:
        nonlocal lookups
        lookups += 1
        if lookups > 1:
            await _drop_topic(admin_pool, tenant_a)
        try:
            return await real_get_id(conn, topic)
        finally:
            if lookups == 1:
                await _add_topic(admin_pool, tenant_a)

    with patch.object(topic_repo, "get_id", new=_get_id_amid_other_writers):
        worker = await run_extraction_job(ctx, conv_id, str(tenant_a), job_id)

    logs = f"{log_capture.text}\n{caplog.text}"
    assert (worker.jobs_failed, lookups) == (1, 2)
    assert "error_type=TopicNotFoundError db_sqlstate=23505" in logs
    assert _MARKER not in logs.lower()
