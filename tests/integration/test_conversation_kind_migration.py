"""Schema, data and constraint contract for the conversation-kind revision.

The round trip runs on a throwaway database on the working cluster, so a
downgrade never disturbs the shared ``journal_test``; so do the lock cases. The
constraint cases run on the shared RLS database through the admin pool.
"""

from __future__ import annotations

import asyncio
import subprocess
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from uuid import UUID

import asyncpg
import pytest
import pytest_asyncio

from tests.fixtures.db_invariants import VerifierRun, tags_mentioning, verifier_run
from tests.integration.test_extraction_queue_columns_migration import (
    _alembic_off_the_loop,
    _run_alembic,
    _scratch_database,
)

pytestmark = [pytest.mark.integration]

_REVISION = "0008_conversation_kind"
_PREVIOUS_REVISION = "0007_continued_threads"
_NONCE = b"\x00" * 12

_KIND_CONSTRAINT = "conversations_kind_check"
_KIND_DEFINITION = "CHECK (((kind IS NULL) OR ((kind = 'page'::text) AND (platform_id IS NULL))))"
_TITLE_INDEX = "conversations_topic_id_slug_mcp_key"
_NULLABLE_TEXT = ("text", "YES", None)

# Only bounds a migration that waits for the lock forever; one that gives up
# finishes long before this.
_BLOCKED_MIGRATION_LIMIT_S = 60


@dataclass(frozen=True)
class TableSnapshot:
    """Every column, constraint and index of ``conversations``, by name."""

    columns: dict[str, tuple[str, str, str | None]]
    constraints: dict[str, str]
    indexes: dict[str, str]


@dataclass(frozen=True)
class RoundTrip:
    before: TableSnapshot
    after_first_upgrade: TableSnapshot
    after_downgrade: TableSnapshot
    after_second_upgrade: TableSnapshot
    planted: frozenset[str]
    kinds_after_first_upgrade: dict[str, str | None]
    archive_paths_after_downgrade: dict[str, str | None]
    kinds_after_second_upgrade: dict[str, str | None]
    verifier_before: VerifierRun
    verifier_after: VerifierRun


async def _snapshot(conn: asyncpg.Connection) -> TableSnapshot:
    columns = await conn.fetch(
        "SELECT column_name, data_type, is_nullable, column_default"
        " FROM information_schema.columns"
        " WHERE table_schema = 'public' AND table_name = 'conversations'"
    )
    constraints = await conn.fetch(
        "SELECT conname, pg_get_constraintdef(oid) AS definition FROM pg_constraint"
        " WHERE conrelid = 'public.conversations'::regclass"
    )
    indexes = await conn.fetch(
        "SELECT indexname, indexdef FROM pg_indexes"
        " WHERE schemaname = 'public' AND tablename = 'conversations'"
    )
    return TableSnapshot(
        columns={
            r["column_name"]: (r["data_type"], r["is_nullable"], r["column_default"])
            for r in columns
        },
        constraints={r["conname"]: r["definition"] for r in constraints},
        indexes={r["indexname"]: r["indexdef"] for r in indexes},
    )


async def _insert_user_topic(conn: asyncpg.Connection) -> tuple[UUID, int]:
    user_id = await conn.fetchval(
        "INSERT INTO users (id, email) VALUES (gen_random_uuid(), $1) RETURNING id",
        f"kind-{uuid.uuid4().hex}@test.local",
    )
    return user_id, await _insert_topic(conn, user_id)


async def _insert_topic(conn: asyncpg.Connection, user_id: UUID) -> int:
    topic_id = await conn.fetchval(
        "INSERT INTO topics (path, title, user_id) VALUES ('kinds/topic', 'Kinds', $1)"
        " RETURNING id",
        user_id,
    )
    return int(topic_id)


async def _insert_conversation(
    conn: asyncpg.Connection,
    user_id: UUID,
    topic_id: int,
    slug: str,
    **extra: str | None,
) -> None:
    """Insert one row; ``extra`` names the columns that vary between revisions."""
    names = "".join(f", {name}" for name in extra)
    values = "".join(f", ${n}" for n in range(5, 5 + len(extra)))
    await conn.execute(
        "INSERT INTO conversations (topic_id, user_id, slug, title_encrypted, title_nonce,"  # noqa: S608 -- column names are literals at the call sites
        f" summary_encrypted, summary_nonce{names})"
        f" VALUES ($1, $2, $3, '\\x00', $4, '\\x00', $4{values})",
        topic_id,
        user_id,
        slug,
        _NONCE,
        *extra.values(),
    )


async def _column_by_slug(conn: asyncpg.Connection, column: str) -> dict[str, str | None]:
    # Read through to_jsonb so a missing column is an absent key, not a query error.
    rows = await conn.fetch(
        "SELECT slug, to_jsonb(c) ? $1 AS present, to_jsonb(c) ->> $1 AS value"
        " FROM conversations c",
        column,
    )
    return {r["slug"]: r["value"] if r["present"] else "<no column>" for r in rows}


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def round_trip() -> AsyncIterator[RoundTrip]:
    """Plant rows at the previous revision, then upgrade, downgrade and upgrade again."""
    async with _scratch_database() as dsn:
        await _alembic_off_the_loop(dsn, "upgrade", _PREVIOUS_REVISION)
        conn = await asyncpg.connect(dsn, timeout=5)
        try:
            user_id, topic_id = await _insert_user_topic(conn)
            await _insert_conversation(conn, user_id, topic_id, "saved", json_path="saved.json")
            await _insert_conversation(
                conn, user_id, topic_id, "synced", platform="claude", platform_id="thread-a"
            )
            before = await _snapshot(conn)
            verifier_before = await asyncio.to_thread(verifier_run, dsn)

            await _alembic_off_the_loop(dsn, "upgrade", _REVISION)
            after_first_upgrade = await _snapshot(conn)
            kinds_after_first_upgrade = await _column_by_slug(conn, "kind")
            if "kind" in after_first_upgrade.columns:
                await _insert_conversation(conn, user_id, topic_id, "page", kind="page")

            await _alembic_off_the_loop(dsn, "downgrade", _PREVIOUS_REVISION)
            after_downgrade = await _snapshot(conn)
            archive_paths = await _column_by_slug(conn, "json_path")

            await _alembic_off_the_loop(dsn, "upgrade", _REVISION)
            after_second_upgrade = await _snapshot(conn)
            kinds_after_second_upgrade = await _column_by_slug(conn, "kind")
            verifier_after = await asyncio.to_thread(verifier_run, dsn)
        finally:
            await conn.close()
        yield RoundTrip(
            before=before,
            after_first_upgrade=after_first_upgrade,
            after_downgrade=after_downgrade,
            after_second_upgrade=after_second_upgrade,
            planted=frozenset({"saved", "synced"}),
            kinds_after_first_upgrade=kinds_after_first_upgrade,
            archive_paths_after_downgrade=archive_paths,
            kinds_after_second_upgrade=kinds_after_second_upgrade,
            verifier_before=verifier_before,
            verifier_after=verifier_after,
        )


@pytest.mark.parametrize("stage", ["after_first_upgrade", "after_second_upgrade"])
def test_upgrade_adds_kind_drops_the_archive_path_and_changes_nothing_else(
    round_trip: RoundTrip, stage: str
) -> None:
    before = round_trip.before
    kept_columns = {name: spec for name, spec in before.columns.items() if name != "json_path"}

    assert before.columns["json_path"] == _NULLABLE_TEXT
    assert _TITLE_INDEX in before.indexes
    assert getattr(round_trip, stage) == TableSnapshot(
        columns={**kept_columns, "kind": _NULLABLE_TEXT},
        constraints={**before.constraints, _KIND_CONSTRAINT: _KIND_DEFINITION},
        indexes=before.indexes,
    )


def test_existing_rows_keep_a_null_kind(round_trip: RoundTrip) -> None:
    assert round_trip.kinds_after_first_upgrade == dict.fromkeys(round_trip.planted)


def test_downgrade_restores_the_previous_table_with_an_empty_archive_path(
    round_trip: RoundTrip,
) -> None:
    assert round_trip.after_downgrade == round_trip.before
    assert round_trip.archive_paths_after_downgrade == dict.fromkeys(round_trip.planted | {"page"})


def test_a_page_survives_a_downgrade_but_loses_its_label(round_trip: RoundTrip) -> None:
    assert round_trip.kinds_after_second_upgrade == dict.fromkeys(round_trip.planted | {"page"})


def test_the_invariant_script_reports_nothing_new_after_the_upgrade(
    round_trip: RoundTrip,
) -> None:
    # A bare test database lacks some deploy-time grants, so the script already
    # reports those before the upgrade; none of them may concern this table.
    assert _KIND_CONSTRAINT in round_trip.after_second_upgrade.constraints
    assert round_trip.verifier_after.tags == round_trip.verifier_before.tags
    assert not tags_mentioning(round_trip.verifier_after.tags, "conversations")


async def _recorded_revision(conn: asyncpg.Connection) -> str:
    return str(await conn.fetchval("SELECT version_num FROM alembic_version"))


async def _migrate_while_table_is_in_use(
    dsn: str, command: str, target: str
) -> subprocess.CompletedProcess[str]:
    """Run alembic while an open transaction holds the lock a plain read takes."""
    reader = await asyncpg.connect(dsn, timeout=5)
    try:
        async with reader.transaction():
            await reader.execute("LOCK TABLE conversations IN ACCESS SHARE MODE")
            migration = asyncio.create_task(asyncio.to_thread(_run_alembic, dsn, command, target))
            await asyncio.wait({migration}, timeout=_BLOCKED_MIGRATION_LIMIT_S)
        return await migration
    finally:
        await reader.close()


@pytest.mark.parametrize(
    ("command", "start", "target"),
    [
        pytest.param("upgrade", _PREVIOUS_REVISION, _REVISION, id="upgrade"),
        pytest.param("downgrade", _REVISION, _PREVIOUS_REVISION, id="downgrade"),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_migration_blocked_by_an_open_transaction_fails_cleanly_and_can_be_rerun(
    command: str, start: str, target: str
) -> None:
    async with _scratch_database() as dsn:
        await _alembic_off_the_loop(dsn, "upgrade", start)
        conn = await asyncpg.connect(dsn, timeout=5)
        try:
            before = await _snapshot(conn)

            blocked = await _migrate_while_table_is_in_use(dsn, command, target)

            assert blocked.returncode != 0, "the migration waited for the lock"
            assert "canceling statement due to lock timeout" in blocked.stderr
            assert await _recorded_revision(conn) == start
            assert await _snapshot(conn) == before

            await _alembic_off_the_loop(dsn, command, target)

            assert await _recorded_revision(conn) == target
            assert await _snapshot(conn) != before
        finally:
            await conn.close()


@pytest.mark.parametrize(
    ("kind", "platform_id"),
    [
        pytest.param("page", None, id="page"),
        pytest.param(None, None, id="unlabeled"),
        pytest.param(None, "thread-a", id="synced"),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_page_or_an_unlabeled_conversation_is_accepted(
    admin_pool: asyncpg.Pool, tenant_a: UUID, kind: str | None, platform_id: str | None
) -> None:
    async with admin_pool.acquire() as conn:
        topic_id = await _insert_topic(conn, tenant_a)

        await _insert_conversation(
            conn, tenant_a, topic_id, "row", kind=kind, platform_id=platform_id
        )

        stored = await conn.fetchrow(
            "SELECT kind, platform_id FROM conversations WHERE topic_id = $1", topic_id
        )
    assert tuple(stored) == (kind, platform_id)


@pytest.mark.parametrize(
    ("kind", "platform_id"),
    [
        pytest.param("page", "thread-a", id="page-with-platform-id"),
        pytest.param("legacy", None, id="other-value"),
        pytest.param("synced", "thread-a", id="other-value-with-platform-id"),
        pytest.param("Page", None, id="wrong-case"),
        pytest.param("", None, id="empty"),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_any_other_kind_or_a_synced_page_is_refused(
    admin_pool: asyncpg.Pool, tenant_a: UUID, kind: str, platform_id: str | None
) -> None:
    async with admin_pool.acquire() as conn:
        topic_id = await _insert_topic(conn, tenant_a)

        with pytest.raises(asyncpg.CheckViolationError, match=_KIND_CONSTRAINT):
            await _insert_conversation(
                conn, tenant_a, topic_id, "row", kind=kind, platform_id=platform_id
            )
