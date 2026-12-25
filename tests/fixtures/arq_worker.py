"""Run one job through a real arq ``Worker`` built from ``WorkerSettings``.

Only the Redis connection is a double: it hands the worker the serialized job
and accepts the bookkeeping writes. Arq's own job runner, timeout and logging
are the real ones.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from arq.jobs import serialize_job
from arq.utils import timestamp_ms
from arq.worker import Worker, create_worker

from gubbi.extraction.worker import WorkerSettings

__all__: list[str] = ["run_extraction_job"]

_FIRST_TRY = 1


async def run_extraction_job(
    ctx: dict[str, Any], conversation_id: int, user_id: str, job_id: str
) -> Worker:
    """Run ``extract_conversation`` as the deployed worker would; returns the finished worker."""
    now = timestamp_ms()
    payload = serialize_job(
        "extract_conversation", (conversation_id, user_id, job_id), {}, None, now
    )
    pipe = MagicMock()
    pipe.execute = AsyncMock(return_value=(payload, _FIRST_TRY, True))
    redis_pool = MagicMock()
    redis_pool.pipeline.return_value.__aenter__.return_value = pipe
    worker = create_worker(WorkerSettings, redis_pool=redis_pool, ctx=ctx, handle_signals=False)
    await worker.run_job(job_id, now)
    return worker
