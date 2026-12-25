"""Arq job: extract dated journal entries from a saved conversation.

See ``extract_conversation`` function docstring for the CALLER CONTRACT
(security-critical).

Connection-split design:
  Phase 1 -- conn1: idempotency check, role-filtered load of the unread slice.
  Phase 2 -- LLM pipeline, then embeddings: NO database connection held.
  Phase 3 -- conn2: persistence under an explicit nested SAVEPOINT transaction.

This ensures the database connection is released during the LLM calls
(which can take minutes for a long conversation), so the pool is not
exhausted when max_jobs concurrent workers are all mid-LLM.
"""

from __future__ import annotations

import asyncio
import functools
import json
import time
from dataclasses import dataclass, replace
from datetime import date
from typing import TYPE_CHECKING, Any, Final, cast
from uuid import UUID, uuid4

import structlog
from gubbi_common.audit.targets import TargetKind
from gubbi_common.db.user_scoped import user_scoped_connection
from opentelemetry import trace

from gubbi.audit import record_audit
from gubbi.config import get_settings
from gubbi.constants import EXTRACTION_JOB_DEADLINE_SECS, EXTRACTION_VERSION
from gubbi.extraction.charging import record_charge, record_unmetered, settle_attempt
from gubbi.extraction.dedupe import embed_texts
from gubbi.extraction.failure_metrics import record_job_failures
from gubbi.extraction.llm.provider import (
    LLMProviderError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMSchemaError,
    LLMTruncatedError,
    LLMUsage,
)
from gubbi.extraction.persist import (
    ExtractionToPersist,
    persist_extraction,
    sanitize_candidates,
)
from gubbi.extraction.pipeline import (
    PipelineDeadlineError,
    PipelineFailure,
    PipelineOutcome,
    PipelineSpend,
    run_pipeline,
)
from gubbi.extraction.retry_policy import ErrorCode
from gubbi.extraction.slice_run import RunSlice, advance_or_raise, load_run_slice, skip_reason
from gubbi.storage.exceptions import ConversationNotFoundError, TopicNotFoundError
from gubbi.storage.repositories import conversations as conv_repo
from gubbi.storage.repositories import extraction_jobs
from gubbi.storage.repositories import topics as topic_repo
from gubbi.telemetry.attrs import (
    _NS_PER_MS,
    _TRACER_NAME,
    SpanNames,
    safe_set_attributes,
)
from gubbi.telemetry.sanitized_errors import (
    _chain,
    is_driver_caused,
    record_exception_sanitized,
    safe_error_fields,
)
from gubbi.validation import harden_llm_topic_path, local_today

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    import asyncpg

    from gubbi.crypto.cipher import ContentCipher
    from gubbi.extraction.context import ExtractionContext
    from gubbi.storage.repositories.conversations import ExtractionState

__all__: list[str] = ["extract_conversation"]

logger = structlog.get_logger(__name__)


# Arq enforces its job timeout by cancelling the task, so a cancelled job is
# recorded as having run out of time.
_CANCELLED_ERROR_CODE: Final = ErrorCode.DEADLINE_EXCEEDED
# Arq waits for a cancelled job to finish, so the cancellation cleanup is kept
# short and bounded.
_CANCEL_CLEANUP_TIMEOUT_SECS: Final = 10.0
# Holds cancellation cleanups when the context carries no registry of its own,
# so the event loop does not garbage-collect one before it finishes.
_DETACHED_CLEANUPS: set[asyncio.Task[None]] = set()


# ---------------------------------------------------------------------------
# Value types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Spend:
    """Token usage and estimated cost of every model call the job made.

    ``unmetered_calls`` counts the calls whose usage the upstream never
    reported, so ``usage`` and the charge undercount them.
    """

    usage: LLMUsage
    llm_calls: int
    chunks: int
    cents: int
    unmetered_calls: int = 0


_NO_SPEND = _Spend(usage=LLMUsage(), llm_calls=0, chunks=0, cents=0)


@dataclass
class _Ledger:
    """What one job attempt has spent so far.

    ``spend`` is replaced after every model call, so a cancellation at any
    point records the calls already made.
    """

    spend: _Spend = _NO_SPEND


@dataclass(frozen=True)
class _Job:
    """Identity of one job attempt; ``job_uuid`` is None when there is no job row."""

    pool: asyncpg.Pool
    cipher: ContentCipher
    user_uuid: UUID
    conversation_id: int
    job_uuid: UUID | None
    extraction_attempt_id: str
    log: structlog.stdlib.AsyncBoundLogger
    ledger: _Ledger


@dataclass(frozen=True)
class _Loaded:
    """Phase 1 output: role-filtered slice, topic catalog and extraction state."""

    slice: RunSlice
    existing_topics: tuple[str, ...]
    state: ExtractionState


@dataclass(frozen=True)
class _Extracted:
    """Phase 2 output: the pipeline outcome, its hardened topic, and what it cost."""

    outcome: PipelineOutcome
    topic_path: str | None
    spend: _Spend


def _result(
    topic_path: str | None, entries_created: int, spend: _Spend, *, skipped: bool
) -> dict[str, Any]:
    return {
        "topic_path": topic_path,
        "entries_created": entries_created,
        "input_tokens": spend.usage.input,
        "output_tokens": spend.usage.output,
        "cents_spent": spend.cents,
        "skipped": skipped,
    }


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------


_ERROR_CODES: tuple[tuple[type[Exception], ErrorCode], ...] = (
    (PipelineDeadlineError, ErrorCode.DEADLINE_EXCEEDED),
    (LLMRefusalError, ErrorCode.LLM_REFUSED),
    (LLMTruncatedError, ErrorCode.LLM_TRUNCATED),
    (LLMSchemaError, ErrorCode.LLM_SCHEMA),
    (LLMRateLimitError, ErrorCode.LLM_RATE_LIMITED),
    (LLMProviderError, ErrorCode.LLM_PROVIDER_ERROR),
)


def _classify_error(exc: BaseException) -> ErrorCode:
    """Map an exception to the short error_code stored on the failed job row.

    A :class:`PipelineFailure` is classified by its cause. Uses the
    provider-agnostic LLM* hierarchy so this layer imports no vendor SDK.
    """
    cause = exc.error if isinstance(exc, PipelineFailure) else exc
    for error_class, code in _ERROR_CODES:
        if isinstance(cause, error_class):
            return code
    return ErrorCode.INTERNAL_ERROR


class ExtractionRunError(Exception):
    """A failed run, named by the class and SQLSTATE of its error instead of its text."""


def _loggable(exc: BaseException) -> BaseException:
    """The error to hand to Arq, which logs its text, its traceback and its chain.

    A database or missing-topic error, or one with either in its chain, is
    replaced by an unchained stand-in with the same stack frames; a
    cancellation stays a cancellation. Any other error is returned as it is.
    """
    if not is_driver_caused(exc) and not any(
        isinstance(link, TopicNotFoundError) for link in _chain(exc)
    ):
        return exc
    stand_in: BaseException
    if isinstance(exc, asyncio.CancelledError):
        stand_in = asyncio.CancelledError(*exc.args)
    else:
        fields = safe_error_fields(exc)
        stand_in = ExtractionRunError(" ".join(f"{key}={value}" for key, value in fields.items()))
    return stand_in.with_traceback(exc.__traceback__)


def _raises_loggable_errors[**P, T](job: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
    """Make ``job`` raise every error as :func:`_loggable` returns it."""

    @functools.wraps(job)
    async def run(*args: P.args, **kwargs: P.kwargs) -> T:
        try:
            return await job(*args, **kwargs)
        except (Exception, asyncio.CancelledError) as exc:
            failure = _loggable(exc)
        # Raised outside the except block so the original error is not its context.
        raise failure

    return run


# ---------------------------------------------------------------------------
# Phase 1 -- load
# ---------------------------------------------------------------------------


async def _check_idempotent(
    conn: asyncpg.Connection,
    conversation_id: int,
    user_id: str,
    log: structlog.stdlib.AsyncBoundLogger,
) -> bool:
    """Return True when the conversation was already processed (caller short-circuits)."""
    already_processed = await conv_repo.get_processed_at(conn, conversation_id)
    if already_processed is not None:
        await log.info(
            "Conversation already processed, skipping",
            user_id=user_id,
            conversation_id=conversation_id,
        )
        return True
    return False


async def _claim_job(conn: asyncpg.Connection, job: _Job) -> bool:
    """Claim the job row; False when another execution of the same job owns or finished it.

    A job without a row is always claimed. An unclaimed row is left alone,
    so this execution makes no model call.
    """
    if job.job_uuid is None:
        return True
    if await extraction_jobs.mark_running(conn, job.job_uuid):
        return True
    await job.log.info(
        "extraction_job_not_claimed",
        conversation_id=job.conversation_id,
        job_id=str(job.job_uuid),
    )
    return False


async def _load_conversation(conn: asyncpg.Connection, job: _Job) -> _Loaded:
    """Load the role-filtered slice, the topic catalog and the extraction state."""
    try:
        run_slice = await load_run_slice(conn, job.cipher, job.conversation_id)
        state = await conv_repo.get_extraction_state(conn, job.conversation_id)
        if state is None:
            raise ConversationNotFoundError(f"Conversation id {job.conversation_id} not found")
    except Exception:
        await job.log.error(
            "Failed to load conversation",
            user_id=str(job.user_uuid),
            conversation_id=job.conversation_id,
            exc_info=True,
        )
        raise
    existing_topic_metas, _ = await topic_repo.list_all(conn)
    return _Loaded(
        slice=run_slice,
        existing_topics=tuple(t.topic for t in existing_topic_metas),
        state=state,
    )


# ---------------------------------------------------------------------------
# Phase 2 -- LLM pipeline and embeddings (no connection held)
# ---------------------------------------------------------------------------


def _spend_of(ctx: ExtractionContext, spend: PipelineSpend | PipelineOutcome) -> _Spend:
    return _Spend(
        usage=spend.usage,
        llm_calls=spend.llm_calls,
        chunks=spend.chunks,
        cents=ctx["extraction_service"].estimate_cost_cents(spend.usage),
        unmetered_calls=spend.unmetered_calls,
    )


def _track_spend(ctx: ExtractionContext, ledger: _Ledger, spend: PipelineSpend) -> None:
    ledger.spend = _spend_of(ctx, spend)


async def _extract(
    ctx: ExtractionContext, job: _Job, loaded: _Loaded, started: float
) -> _Extracted:
    """Run the extraction pipeline and harden the topic it chose."""
    settings = get_settings()
    outcome = await run_pipeline(
        ctx["extraction_service"],
        loaded.slice.messages,
        existing_topics=loaded.existing_topics,
        conversation_created=loaded.state.created_at.date(),
        deadline=started + EXTRACTION_JOB_DEADLINE_SECS,
        today=date.fromisoformat(local_today(settings.timezone)),
        mode=settings.llm.extraction_mode,
        triage_enabled=settings.llm.extraction_triage,
        on_spend=functools.partial(_track_spend, ctx, job.ledger),
        context_count=loaded.slice.context_count,
        prior_entries=loaded.slice.prior_entries,
    )
    spend = _spend_of(ctx, outcome)
    job.ledger.spend = spend
    return _Extracted(
        outcome=outcome,
        topic_path=harden_llm_topic_path(outcome.topic_path) if outcome.topic_path else None,
        spend=spend,
    )


# ---------------------------------------------------------------------------
# Terminal states
# ---------------------------------------------------------------------------


async def _complete_without_entries(job: _Job, run_slice: RunSlice, spend: _Spend) -> None:
    """Mark the conversation processed and the job completed with nothing recorded.

    Uses its own short connection. Moves the watermark past the slice and
    records its hash so the same content is not sent to the model again at
    this extractor version; a watermark another run moved first raises and
    writes nothing. The attempt is charged for ``spend`` in the same transaction.
    """
    settled = None
    async with user_scoped_connection(job.pool, user_id=job.user_uuid) as conn:
        await advance_or_raise(conn, job.conversation_id, run_slice.base, run_slice.target)
        await conv_repo.mark_processed(conn, job.conversation_id)
        await conv_repo.set_extraction_state(
            conn, job.conversation_id, run_slice.content_hash, EXTRACTION_VERSION
        )
        if job.job_uuid is None:
            return
        updated = await extraction_jobs.mark_completed(
            conn,
            job.job_uuid,
            topics_created=0,
            entries_created=0,
            cents_spent=spend.cents,
            **_usage_kwargs(spend),
        )
        if updated:
            await _audit_completed_without_entries(conn, job)
            settled = await settle_attempt(conn, job.job_uuid, spend.usage, completed=True)
    record_charge(settled)
    record_unmetered(settled, spend.unmetered_calls)


async def _complete_processed_job(conn: asyncpg.Connection, job: _Job) -> None:
    """Close the job row of a conversation already processed; no model call, so no charge.

    The dispatched row would otherwise stay pending and hold a dispatch slot.
    A row this execution cannot claim is left alone.
    """
    if job.job_uuid is None or not await extraction_jobs.mark_running(conn, job.job_uuid):
        return
    if await extraction_jobs.mark_completed(
        conn, job.job_uuid, topics_created=0, entries_created=0, cents_spent=0
    ):
        await _audit_completed_without_entries(conn, job)


async def _audit_completed_without_entries(conn: asyncpg.Connection, job: _Job) -> None:
    await record_audit(
        conn,
        action="extraction_job.completed",
        actor_type="user",
        actor_id=str(job.user_uuid),
        target_kind=TargetKind.EXTRACTION_JOB,
        target_id=str(job.job_uuid),
        metadata={"conversation_id": job.conversation_id, "entries_created": 0},
    )


def _usage_kwargs(spend: _Spend) -> dict[str, int]:
    return {
        "input_tokens": spend.usage.input,
        "output_tokens": spend.usage.output,
        "cached_input_tokens": spend.usage.cached_input,
        "reasoning_tokens": spend.usage.reasoning,
        "llm_calls": spend.llm_calls,
        "chunks": spend.chunks,
    }


async def _mark_job_failed(
    pool: asyncpg.Pool,
    user_uuid: UUID,
    job_id: str,
    conversation_id: int,
    error_code: ErrorCode,
    spend: _Spend = _NO_SPEND,
) -> None:
    """Open a fresh user_scoped_connection to write the failed terminal state.

    Called from the outer except block AFTER the SAVEPOINT has already been
    poisoned (rolled back). Must NOT reuse any existing connection or be
    called inside an existing transaction context. ``spend`` covers every
    model call made before the failure; the attempt is charged for it in the
    same transaction as the failure.

    Does NOT re-raise -- callers must re-raise the original exception themselves.
    """
    try:
        settled = None
        async with user_scoped_connection(pool, user_id=user_uuid) as conn:
            outcome = await extraction_jobs.mark_failed(
                conn,
                UUID(job_id),
                error_code=error_code,
                cents_spent=spend.cents,
                **_usage_kwargs(spend),
            )
            if outcome is not None:
                await record_audit(
                    conn,
                    action="extraction_job.failed",
                    actor_type="user",
                    actor_id=str(user_uuid),
                    target_kind=TargetKind.EXTRACTION_JOB,
                    target_id=str(job_id),
                    metadata={"error_code": str(error_code), "conversation_id": conversation_id},
                )
                settled = await settle_attempt(conn, UUID(job_id), spend.usage, completed=False)
        if outcome is not None:
            record_job_failures(error_code, outcome)
            await logger.warning(
                "extraction_job_failed",
                job_id=job_id,
                conversation_id=conversation_id,
                error_code=str(error_code),
                outcome=str(outcome),
                unmetered_calls=spend.unmetered_calls,
            )
        record_charge(settled)
        record_unmetered(settled, spend.unmetered_calls)
    except Exception as exc:
        # Swallow secondary failure -- the original exception is what Arq needs.
        # The job row may remain in 'running' until the orphan sweep fails it.
        #
        # A failing ``record_audit`` above can be a PostgreSQL rejection whose
        # message and DETAIL quote the audit row's actor id, IP and User-Agent,
        # so only bounded safe fields are logged, never the exception text.
        await logger.warning(
            "mark_job_failed_secondary_error",
            user_id=str(user_uuid),
            job_id=job_id,
            conversation_id=conversation_id,
            error_code=str(error_code),
            **safe_error_fields(exc),
        )


async def _fail_job(job: _Job, error_code: ErrorCode) -> None:
    """Write the failed job state with the spend so far; nothing to write without a job row."""
    if job.job_uuid is not None:
        await _mark_job_failed(
            job.pool,
            job.user_uuid,
            str(job.job_uuid),
            job.conversation_id,
            error_code,
            job.ledger.spend,
        )


async def _fail_cancelled(ctx: ExtractionContext, job: _Job) -> None:
    """Fail a cancelled job, bounded so the cancellation is not held up.

    The cleanup is shielded: a second cancellation stops the wait, not the
    cleanup, which stays in the context's ``cancel_cleanups`` registry until
    it finishes so worker shutdown can wait for it. One that outlasts the
    bound is cancelled and left to the orphan sweep.
    """
    cleanup = asyncio.create_task(_fail_job(job, _CANCELLED_ERROR_CODE))
    registry = ctx.get("cancel_cleanups", _DETACHED_CLEANUPS)
    registry.add(cleanup)
    cleanup.add_done_callback(registry.discard)
    try:
        await asyncio.wait_for(asyncio.shield(cleanup), _CANCEL_CLEANUP_TIMEOUT_SECS)
    except TimeoutError:
        cleanup.cancel()
        await job.log.warning(
            "extraction_cancel_cleanup_timed_out", conversation_id=job.conversation_id
        )
    except asyncio.CancelledError:
        pass


async def _publish_progress(
    redis: Any,
    user_id: str,
    conversation_id: int,
    job_id: str,
    topic_path: str | None,
    entries_created: int,
    log: structlog.stdlib.AsyncBoundLogger,
) -> None:
    """Publish the extraction completion event on the user's Redis channel; non-fatal."""
    event = {
        "topic_path": topic_path,
        "entries_created": entries_created,
        "job_id": job_id,
        "conversation_id": conversation_id,
    }
    try:
        channel = f"extraction:user:{user_id}:job:{job_id}"
        await redis.publish(channel, json.dumps(event))
    except Exception:
        await log.warning(
            "Failed to publish extraction event to Redis",
            user_id=user_id,
            conversation_id=conversation_id,
            exc_info=True,
        )


# ---------------------------------------------------------------------------
# Phase 3 -- persist
# ---------------------------------------------------------------------------


async def _persist(
    ctx: ExtractionContext,
    job: _Job,
    loaded: _Loaded,
    extracted: _Extracted,
    topic_path: str,
    embeddings: Sequence[Sequence[float]],
) -> int | None:
    """Write the run under a SAVEPOINT; None when a concurrent worker already did.

    The conversation row is locked before its processed_at is read, so of two
    workers racing here exactly one sees it unprocessed and writes.
    """
    run = ExtractionToPersist(
        user_id=job.user_uuid,
        conversation_id=job.conversation_id,
        job_id=job.job_uuid,
        extraction_attempt_id=job.extraction_attempt_id,
        client=loaded.state.platform,
        topic_path=topic_path,
        topic_title=extracted.outcome.topic_title,
        candidates=extracted.outcome.candidates,
        embeddings=embeddings,
        content_hash=loaded.slice.content_hash,
        usage=extracted.spend.usage,
        llm_calls=extracted.spend.llm_calls,
        chunks=extracted.spend.chunks,
        cents_spent=extracted.spend.cents,
        watermark_base=loaded.slice.base,
        watermark_target=loaded.slice.target,
    )
    async with user_scoped_connection(job.pool, user_id=job.user_uuid) as conn2:  # noqa: SIM117
        async with conn2.transaction():
            if await conv_repo.lock_processed_at(conn2, job.conversation_id) is not None:
                await job.log.info(
                    "Conversation processed by a concurrent worker, skipping",
                    user_id=str(job.user_uuid),
                    conversation_id=job.conversation_id,
                )
                return None
            persisted = await persist_extraction(conn2, job.cipher, ctx["embedding_service"], run)
    record_charge(persisted.settled)
    record_unmetered(persisted.settled, extracted.spend.unmetered_calls)
    return len(persisted.entry_ids)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


@_raises_loggable_errors
async def extract_conversation(
    ctx: ExtractionContext,
    conversation_id: int,
    user_id: str,
    job_id: str = "unknown",
) -> dict[str, Any]:
    """Arq job: extract a conversation's topic and dated entries and persist them.

    CALLER CONTRACT (security-critical):
    The caller MUST authenticate that ``user_id`` owns ``conversation_id``
    BEFORE enqueueing this job. Today this is the ingest endpoint -- it
    derives user_id from the authenticated request and only enqueues against
    conversations that belong to that user.

    The job runs under user_scoped_connection(user_id=...), so all reads
    and writes are RLS-protected. A wrong user_id at enqueue time reads zero
    rows and the load fails. Never run it through the admin pool.

    Flow: idempotency check; role-filtered load of the messages above the
    extraction watermark, a context tail before them and the entries earlier
    runs drew from the conversation; rule-based skips on the new messages (no
    text, trivial user text, nothing new above the watermark, or with no
    watermark unchanged content at this extractor version); the extraction
    pipeline (chunked, optional triage, single or two-call mode); embeddings;
    persistence with dedupe. A conversation with nothing worth recording
    completes with ``entries_created=0`` and creates no topic. Every
    completion moves the watermark to the highest position loaded in the
    transaction that completes the job; a failure leaves it where it was.

    Lifecycle UPDATEs:
      mark_running   -- Phase 1, after the idempotency check. A row it cannot
                        claim is not admitted, backed off, or owned or finished
                        by another execution, so this one returns without a
                        model call. A conversation already processed has its
                        row claimed and completed at once, charging nothing.
      mark_completed -- inside the Phase 3 SAVEPOINT, or on a short dedicated
                        connection when nothing is recorded.
      mark_failed    -- on a FRESH connection in the outer except block, with
                        the usage of every model call made before the failure;
                        on cancellation (Arq's timeout) with ``deadline_exceeded``.

    Budget: each attempt is charged to the user's wallet from the usage the
    provider reported, in the transaction of its mark_completed or
    mark_failed; an attempt with no usage (a rule skip, an already processed
    conversation) is not charged. A completed attempt whose conversation was
    saved again while it ran queues a follow-up job. Nothing here touches
    Redis.

    Args:
        ctx: Arq worker context (pool, cipher, extraction_service,
            embedding_service, redis injected by on_startup).
        conversation_id: Database integer ID of the conversation to process.
        user_id: UUID string of the owning user (RLS scoping and pub/sub channel).
        job_id: UUID string of the extraction_jobs row created by ingest, passed
            as the 4th positional argument by the ingest enqueue. ``_job_id=`` is
            arq-internal and is NOT forwarded here. Defaults to "unknown", in
            which case no job row is transitioned.

    Returns:
        Summary dict with topic_path, entries_created, input_tokens,
        output_tokens, cents_spent, and skipped (True when nothing was
        persisted: already processed, a rule skip, or nothing to record).

    Raises:
        ExtractionRunError: in place of a database or missing-topic error.
            Every other error is raised as it is.
    """
    user_uuid = user_id if isinstance(user_id, UUID) else UUID(user_id)
    extraction_attempt_id = str(uuid4())
    job = _Job(
        pool=ctx["pool"],
        cipher=cast("ContentCipher", ctx["cipher"]),
        user_uuid=user_uuid,
        conversation_id=conversation_id,
        job_uuid=None if job_id == "unknown" else UUID(job_id),
        extraction_attempt_id=extraction_attempt_id,
        log=cast(
            "structlog.stdlib.AsyncBoundLogger",
            logger.bind(
                component="extract_conversation", extraction_attempt_id=extraction_attempt_id
            ),
        ),
        ledger=_Ledger(),
    )

    span_name = SpanNames.EXTRACTION_JOB
    span_start_ns = time.monotonic_ns()
    success = True
    failure_reason: ErrorCode | None = None

    with trace.get_tracer(_TRACER_NAME).start_as_current_span(
        span_name,
        record_exception=False,
        set_status_on_exception=False,
    ) as job_span:
        safe_set_attributes(
            span_name,
            job_span,
            {
                "job_id": str(job_id),
                "user_id": str(user_id),
                "conversation_id": int(conversation_id),
            },
        )
        try:
            return await _run_job(ctx, job, str(user_id), str(job_id))
        except asyncio.CancelledError:
            success = False
            failure_reason = _CANCELLED_ERROR_CODE
            raise
        except Exception as exc:
            success = False
            failure_reason = _classify_error(exc)
            # A failing audit write inside this job propagates here, and a
            # PostgreSQL rejection's message and DETAIL quote the audit row's
            # actor id, IP and User-Agent. Sanitized for that case, SDK-default
            # for anything this codebase raises itself. The span's two
            # auto-record flags are off so the context exit cannot re-add the
            # raw event; the bare raise still ends the span and propagates.
            record_exception_sanitized(job_span, exc)
            raise
        finally:
            latency_ms = (time.monotonic_ns() - span_start_ns) / _NS_PER_MS
            final_attrs: dict[str, Any] = {
                "success": success,
                "latency_ms": round(latency_ms, 2),
            }
            if failure_reason is not None:
                final_attrs["failure_reason"] = failure_reason.value
            safe_set_attributes(span_name, job_span, final_attrs)


async def _run_job(ctx: ExtractionContext, job: _Job, user_id: str, job_id: str) -> dict[str, Any]:
    started = time.monotonic()
    try:
        async with user_scoped_connection(job.pool, user_id=job.user_uuid) as conn1:
            if await _check_idempotent(conn1, job.conversation_id, user_id, job.log):
                await _complete_processed_job(conn1, job)
                return _result(None, 0, _NO_SPEND, skipped=True)
            if not await _claim_job(conn1, job):
                return _result(None, 0, _NO_SPEND, skipped=True)
            loaded = await _load_conversation(conn1, job)
        # conn1 released here -- pool slot returned before any LLM call.
        if await _skip_by_rule(job, loaded):
            return _result(None, 0, _NO_SPEND, skipped=True)
        extracted = await _extract(ctx, job, loaded, started)
        result = await _record(ctx, job, loaded, extracted)
    except asyncio.CancelledError:
        await _fail_cancelled(ctx, job)
        raise
    except Exception as exc:
        # The SAVEPOINT (if any) is already rolled back; the failed state is
        # written on a FRESH connection.
        await _fail_job(job, _classify_error(exc))
        raise
    if not result["skipped"]:
        await _publish_progress(
            ctx["redis"],
            user_id,
            job.conversation_id,
            job_id,
            result["topic_path"],
            result["entries_created"],
            job.log,
        )
        await job.log.info(
            "Extraction complete",
            user_id=user_id,
            conversation_id=job.conversation_id,
            entries_created=result["entries_created"],
            unmetered_calls=job.ledger.spend.unmetered_calls,
        )
    return result


async def _skip_by_rule(job: _Job, loaded: _Loaded) -> bool:
    """Complete the job, charging nothing, when a rule says there is nothing to extract."""
    reason = skip_reason(loaded.slice, loaded.state)
    if reason is None:
        return False
    await job.log.info(
        "extraction_skipped", conversation_id=job.conversation_id, reason=str(reason)
    )
    await _complete_without_entries(job, loaded.slice, _NO_SPEND)
    return True


async def _record(
    ctx: ExtractionContext, job: _Job, loaded: _Loaded, extracted: _Extracted
) -> dict[str, Any]:
    """Persist what the pipeline found, or complete the job with nothing to record."""
    spent = extracted.spend
    candidates = sanitize_candidates(extracted.outcome.candidates)
    if dropped := len(extracted.outcome.candidates) - len(candidates):
        await job.log.warning(
            "extraction_candidates_dropped",
            conversation_id=job.conversation_id,
            candidates_dropped=dropped,
        )
    topic_path = extracted.topic_path
    if topic_path is None or not candidates:
        await job.log.info(
            "extraction_nothing_to_record",
            conversation_id=job.conversation_id,
            topic_usable=topic_path is not None,
            unmetered_calls=spent.unmetered_calls,
        )
        await _complete_without_entries(job, loaded.slice, spent)
        return _result(None, 0, spent, skipped=True)
    extracted = replace(extracted, outcome=replace(extracted.outcome, candidates=candidates))
    embeddings = await embed_texts(
        ctx["embedding_service"], [candidate.content for candidate in candidates]
    )
    entries_created = await _persist(ctx, job, loaded, extracted, topic_path, embeddings)
    if entries_created is None:
        return _result(None, 0, spent, skipped=True)
    return _result(topic_path, entries_created, spent, skipped=False)
