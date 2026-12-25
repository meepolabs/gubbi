"""The extraction worker logs its runs without the topic, arq's own lines included."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest

from gubbi.extraction.persist import ensure_topic
from gubbi.storage.repositories import topics as topic_repo
from tests.fixtures.arq_worker import run_extraction_job
from tests.fixtures.extraction_job import (
    CONVERSATION_ID,
    JOB_ID,
    USER_ID,
    ConnectionTracker,
    ScriptedProvider,
    chunk_output,
    make_ctx,
    patched_job,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from tests.fixtures.log_capture import LogCapture

pytestmark = pytest.mark.unit

# In both the path and the title, and never part of a UUID or a log field name.
_MARKER = "qz7"
_TOPIC = f"{_MARKER}-area/{_MARKER}-subject"
_TITLE = f"{_MARKER} title"


def _ctx() -> dict[str, Any]:
    return make_ctx(ScriptedProvider([{**chunk_output(_TOPIC), "topic_title": _TITLE}]))


def _all_logs(log_capture: LogCapture, caplog: pytest.LogCaptureFixture) -> str:
    """Both renderings: ``caplog`` holds the stdlib tracebacks ``log_capture`` does not."""
    return f"{log_capture.text}\n{caplog.text}"


async def test_a_successful_run_is_logged_without_its_topic(
    log_capture: LogCapture, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = _ctx()

    with patched_job(ConnectionTracker()):
        worker = await run_extraction_job(ctx, CONVERSATION_ID, USER_ID, JOB_ID)

    assert worker.jobs_complete == 1
    (complete,) = [line for line in log_capture.lines if "Extraction complete" in line]
    assert json.loads(complete)["conversation_id"] == CONVERSATION_ID
    arq_lines = [r.getMessage() for r in caplog.records if r.name == "arq.worker"]
    assert any(f"\u2190 {JOB_ID}:extract_conversation" in line for line in arq_lines)
    assert _MARKER not in _all_logs(log_capture, caplog).lower()
    _channel, event = ctx["redis"].publish.await_args.args
    assert json.loads(event)["topic_path"] == _TOPIC


def _conn(*rows: object) -> MagicMock:
    conn = MagicMock()
    conn.fetchrow = AsyncMock(side_effect=rows)
    conn.transaction.return_value.__aexit__.return_value = False
    return conn


def _path_taken() -> asyncpg.UniqueViolationError:
    exc = asyncpg.UniqueViolationError("duplicate key value violates unique constraint")
    exc.detail = f"Key (user_id, path)=({USER_ID}, {_TOPIC}) already exists."
    return exc


async def _topic_gone(*_args: object) -> None:
    await topic_repo.get_id(_conn(None), _TOPIC)


async def _topic_gone_after_a_lost_insert(*_args: object) -> None:
    await ensure_topic(_conn(None, _path_taken(), None), _TOPIC, _TITLE)


async def _cancelled_after_a_lost_insert(*_args: object) -> None:
    await ensure_topic(_conn(None, _path_taken(), asyncio.CancelledError()), _TOPIC, _TITLE)


async def _cancelled_while_failing(*_args: object) -> None:
    try:
        await _topic_gone()
    finally:
        await _conn(asyncio.CancelledError()).fetchrow()


async def _database_error(*_args: object) -> None:
    raise _path_taken()


@pytest.mark.parametrize(
    ("persist", "logged"),
    [
        pytest.param(_topic_gone, ["TopicNotFoundError", "in get_id"], id="topic-gone"),
        pytest.param(
            _topic_gone_after_a_lost_insert,
            ["TopicNotFoundError", "23505", "in ensure_topic"],
            id="topic-gone-after-a-lost-insert",
        ),
        pytest.param(
            _cancelled_after_a_lost_insert, ["CancelledError"], id="cancelled-after-a-lost-insert"
        ),
        pytest.param(_cancelled_while_failing, ["CancelledError"], id="cancelled-while-failing"),
        pytest.param(
            _database_error,
            ["UniqueViolationError", "23505", "in _database_error"],
            id="database-error",
        ),
    ],
)
async def test_a_failed_run_is_logged_with_its_error_class_and_without_its_topic(
    log_capture: LogCapture,
    caplog: pytest.LogCaptureFixture,
    persist: Callable[..., Awaitable[None]],
    logged: list[str],
) -> None:
    with patched_job(ConnectionTracker()) as mocks:
        mocks.persist.side_effect = persist
        worker = await run_extraction_job(_ctx(), CONVERSATION_ID, USER_ID, JOB_ID)

    assert worker.jobs_failed == 1
    (failure,) = [r for r in caplog.records if r.name == "arq.worker" and r.exc_info]
    assert f"{JOB_ID}:extract_conversation failed" in failure.getMessage()
    logs = _all_logs(log_capture, caplog)
    assert [text for text in logged if text not in logs] == []
    assert _MARKER not in logs.lower()


async def test_a_failure_that_names_no_topic_keeps_its_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with patched_job(ConnectionTracker()) as mocks:
        mocks.persist.side_effect = RuntimeError("disk full")
        await run_extraction_job(_ctx(), CONVERSATION_ID, USER_ID, JOB_ID)

    assert "failed, RuntimeError: disk full" in caplog.text


async def test_model_output_that_fails_validation_is_logged_without_its_values(
    log_capture: LogCapture, caplog: pytest.LogCaptureFixture
) -> None:
    output = {**chunk_output(_TOPIC), "topic_title": [_TITLE], _MARKER: _TOPIC}

    with patched_job(ConnectionTracker()):
        await run_extraction_job(
            make_ctx(ScriptedProvider([output])), CONVERSATION_ID, USER_ID, JOB_ID
        )

    logs = _all_logs(log_capture, caplog)
    assert "output failed schema validation" in logs
    assert _MARKER not in logs.lower()
