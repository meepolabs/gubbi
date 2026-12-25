"""PostgreSQL conversation storage -- module-level async functions.

All functions take an asyncpg.Connection as the first argument.
The ConversationMixin class is removed; DatabaseStorage inheritance is no longer needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC
from datetime import date as date_cls
from datetime import datetime as datetime_cls
from typing import TYPE_CHECKING, Any, NamedTuple

import structlog

from gubbi.constants import MAX_ENTRY_CONTENT_CHARS
from gubbi.crypto.cipher import (
    ContentCipher,
    DecryptionError,
    decrypt_or_raise,
)
from gubbi.crypto.cipher import (
    decrypt_content_field as _decrypt_content_field,
)
from gubbi.models.conversation import ConversationKind, ConversationMeta, Message
from gubbi.storage.exceptions import ConversationNotFoundError
from gubbi.storage.repositories.base import _escape_like
from gubbi.storage.repositories.topics import get_id as get_topic_id
from gubbi.validation import slugify, truncate_with_marker, validate_title, validate_topic

if TYPE_CHECKING:
    from collections.abc import Sequence

    import asyncpg

__all__: list[str] = [
    "DECRYPTION_FAILED_SENTINEL",
    "ExtractionState",
    "LinkedEntry",
    "SaveConversationResult",
    "count_conversations",
    "get_conversation",
    "get_extraction_state",
    "get_processed_at",
    "get_title_summary",
    "get_titles_summaries",
    "list_conversations",
    "lock_processed_at",
    "mark_processed",
    "read_conversation",
    "read_conversation_by_id",
    "read_conversation_by_id_paginated",
    "save_conversation",
    "set_extraction_state",
    "upsert_linked_entry",
]

logger = structlog.get_logger(__name__)

# The one derivation of ``ConversationKind``. Like every fragment below, it
# expects ``conversations`` aliased as ``c``.
_KIND_SQL = """CASE
        WHEN c.platform_id IS NOT NULL THEN 'synced'
        WHEN c.kind = 'page' THEN 'page'
        ELSE 'legacy'
    END"""

# Every column ``_row_to_meta`` reads; expects ``topics`` aliased as ``t``.
_META_COLUMNS_SQL = f"""c.id, c.title_encrypted, c.title_nonce, c.source,
    c.summary_encrypted, c.summary_nonce, c.tags,
    c.participants, c.message_count,
    c.created_at, c.updated_at, t.path AS topic,
    {_KIND_SQL} AS kind,
    CASE WHEN c.platform_id IS NOT NULL THEN c.platform END AS platform"""

_READ_META_BY_ID_SQL = f"""
    SELECT {_META_COLUMNS_SQL}
    FROM conversations c
    JOIN topics t ON t.id = c.topic_id
    WHERE c.id = $1
"""  # noqa: S608 -- interpolates module constants only


def _parse_ts(ts: str | None) -> datetime_cls | None:
    """Convert an ISO 8601 timestamp string to a datetime object, or return None.

    Used when inserting messages into the TIMESTAMPTZ column so asyncpg
    receives a typed datetime rather than a plain string.
    """
    if ts is None:
        return None
    try:
        return datetime_cls.fromisoformat(ts)
    except ValueError:
        return None


def _row_to_meta(
    cipher: ContentCipher, row: asyncpg.Record, *, soft_fail: bool = False
) -> ConversationMeta:
    """Map a conversation row to ``ConversationMeta``, decrypting title/summary.

    ``soft_fail=False`` (default, MCP path): a decryption failure raises
    ``RuntimeError`` / ``DecryptionError`` so a corrupt row surfaces loudly.

    ``soft_fail=True`` (web read path): a decryption failure yields the
    ``DECRYPTION_FAILED_SENTINEL`` in place of plaintext and sets
    ``decryption_failed=True`` on the returned meta, so one corrupt row does not
    fail the whole response.
    """
    if soft_fail:
        soft_title, title_failed = _decrypt_field_soft(
            cipher, row, "title_encrypted", "title_nonce"
        )
        soft_summary, summary_failed = _decrypt_field_soft(
            cipher, row, "summary_encrypted", "summary_nonce"
        )
        return ConversationMeta(
            id=row["id"],
            source=row["source"],
            kind=row["kind"],
            platform=row["platform"],
            title=soft_title,
            topic=row["topic"],
            tags=list(row["tags"] or []),
            created=row["created_at"].date().isoformat(),
            updated=row["updated_at"].date().isoformat(),
            summary=soft_summary,
            participants=list(row["participants"] or []),
            message_count=row["message_count"],
            decryption_failed=title_failed or summary_failed,
        )
    title = _decrypt_content_field(cipher, row, "title_encrypted", "title_nonce")
    summary = _decrypt_content_field(cipher, row, "summary_encrypted", "summary_nonce")
    if title is None or summary is None:
        raise RuntimeError(
            "Conversation title/summary decrypted to None; schema invariant violated"
        )
    return ConversationMeta(
        id=row["id"],
        source=row["source"],
        kind=row["kind"],
        platform=row["platform"],
        title=title,
        topic=row["topic"],
        tags=list(row["tags"] or []),
        created=row["created_at"].date().isoformat(),
        updated=row["updated_at"].date().isoformat(),
        summary=summary,
        participants=list(row["participants"] or []),
        message_count=row["message_count"],
    )


def _decrypt_message_content(
    cipher: ContentCipher,
    row: Any,
) -> str:
    """Return decrypted message content.

    Requires both ciphertext and nonce to be present. ``messages.content_encrypted``
    and ``messages.content_nonce`` are NOT NULL post-0008, so both-NULL and
    half-NULL alike indicate row corruption and raise ``DecryptionError``.
    """
    ct = row["content_encrypted"]
    nonce = row["content_nonce"]
    if ct is not None and nonce is not None:
        return decrypt_or_raise(cipher, bytes(ct), bytes(nonce))
    raise DecryptionError("message content_encrypted and content_nonce must both be present")


# Surfaced in place of plaintext on the soft-fail (web) read path when a row
# cannot be decrypted. Matches the web decryption helper's sentinel so the
# contract is uniform across resources.
DECRYPTION_FAILED_SENTINEL: str = "[decryption failed]"


def _decrypt_field_soft(
    cipher: ContentCipher,
    row: asyncpg.Record,
    encrypted_key: str,
    nonce_key: str,
) -> tuple[str, bool]:
    """Decrypt a title/summary column pair without raising on bad data.

    Returns ``(plaintext, False)`` on success (treating a legitimately-empty
    column as ``""``) and ``(DECRYPTION_FAILED_SENTINEL, True)`` when the stored
    value cannot be decrypted.
    """
    try:
        value = _decrypt_content_field(cipher, row, encrypted_key, nonce_key)
        return (value or "", False)
    except DecryptionError:
        return (DECRYPTION_FAILED_SENTINEL, True)


def _decrypt_message_content_soft(cipher: ContentCipher, row: Any) -> tuple[str, bool]:
    """Decrypt message content without raising; returns ``(content, failed)``.

    On the soft-fail (web) read path a corrupt message yields the sentinel and
    ``failed=True`` so one bad message does not fail the whole transcript page.
    """
    try:
        return (_decrypt_message_content(cipher, row), False)
    except DecryptionError:
        return (DECRYPTION_FAILED_SENTINEL, True)


# -- Save ----------------------------------------------------------------------


class LinkedEntry(NamedTuple):
    """The entry that stands for a conversation, with its content as stored."""

    id: int
    content: str


class SaveConversationResult(NamedTuple):
    """Result of ``save_conversation``."""

    conversation_id: int
    summary: str
    is_update: bool
    linked_entry: LinkedEntry


async def save_conversation(
    conn: asyncpg.Connection,
    cipher: ContentCipher,
    topic: str,
    title: str,
    messages: list[Message],
    summary: str,
    source: str = "claude",
    tags: Sequence[str] | None = None,
    date: str | None = None,
) -> SaveConversationResult:
    """Save a conversation. Idempotent -- same topic+title overwrites.

    Only conversations without a ``platform_id`` are matched by title; a
    synced conversation with the same title in the topic is never overwritten.

    Transaction contract: the caller MUST wrap any multi-statement
    write method in ``conn.transaction()``. Multi-statement methods
    assert ``conn.is_in_transaction()`` at entry and raise
    AssertionError in non-prod if called outside a transaction.
    Single-statement read methods do not require a transaction.
    """
    transaction_required = "conversations.save_conversation: caller must wrap in conn.transaction()"
    assert conn.is_in_transaction(), transaction_required  # noqa: S101
    topic = validate_topic(topic)
    title = validate_title(title)
    slug = slugify(title)
    conversation_date = date or date_cls.today().isoformat()
    now = datetime_cls.now(UTC)
    participants = sorted({m.role for m in messages})

    topic_id = await get_topic_id(conn, topic)
    conv_id, is_update = await _upsert_conversation_record(
        conn,
        cipher,
        topic_id,
        title,
        slug,
        source,
        summary,
        tags or [],
        participants,
        messages,
        conversation_date,
    )

    # Always rewrite messages on save (insert or update).
    # DELETE is a no-op for new conversations (no messages yet) and ensures
    # updated conversations reflect the current message content regardless
    # of whether the count changed.
    await conn.execute("DELETE FROM messages WHERE conversation_id = $1", conv_id)
    await _insert_messages(conn, cipher, conv_id, messages)
    linked_entry = await upsert_linked_entry(
        conn, cipher, topic_id, conv_id, title, summary, conversation_date, now
    )

    await conn.execute(
        "UPDATE topics SET updated_at = $1 WHERE id = $2",
        now,
        topic_id,
    )

    return SaveConversationResult(
        conversation_id=conv_id,
        summary=summary,
        is_update=is_update,
        linked_entry=linked_entry,
    )


async def _upsert_conversation_record(
    conn: asyncpg.Connection,
    cipher: ContentCipher,
    topic_id: int,
    title: str,
    slug: str,
    source: str,
    summary: str,
    tags: Sequence[str],
    participants: Sequence[str],
    messages: list[Message],
    conversation_date: str,
) -> tuple[int, bool]:
    """Insert or update the conversations row.

    Returns (conversation_id, is_update).

    Uses ON CONFLICT DO UPDATE (race-safe upsert).
    is_update is detected via (xmax != 0) in the RETURNING clause.
    created_at is preserved on conflict (not included in DO UPDATE).
    """
    now = datetime_cls.now(UTC)
    title_ct, title_nonce = cipher.encrypt(title)
    summary_ct, summary_nonce = cipher.encrypt(summary)
    vector_text = f"{title} {summary}".strip()
    row = await conn.fetchrow(
        """
        INSERT INTO conversations
            (topic_id, title_encrypted, title_nonce, slug, source,
             summary_encrypted, summary_nonce, tags, participants,
             message_count, user_id, created_at, updated_at, search_vector)
        VALUES (
            $1, $2, $3, $4, $5,
            $6, $7, $8, $9, $10,
            (SELECT NULLIF(current_setting('app.current_user_id', true), '')::uuid),
            $11, $12, to_tsvector('english', $13)
        )
        ON CONFLICT (topic_id, slug) WHERE platform_id IS NULL DO UPDATE
            SET source        = excluded.source,
                title_encrypted = excluded.title_encrypted,
                title_nonce   = excluded.title_nonce,
                summary_encrypted = excluded.summary_encrypted,
                summary_nonce = excluded.summary_nonce,
                tags          = excluded.tags,
                participants  = excluded.participants,
                message_count = excluded.message_count,
                updated_at    = excluded.updated_at,
                search_vector = excluded.search_vector
        RETURNING id, (xmax != 0) AS was_update
        """,
        topic_id,
        title_ct,
        title_nonce,
        slug,
        source,
        summary_ct,
        summary_nonce,
        tags,
        participants,
        len(messages),
        datetime_cls.fromisoformat(conversation_date).replace(tzinfo=UTC),
        now,
        vector_text,
    )
    if row is None:
        raise RuntimeError("INSERT/UPDATE conversations failed: no row returned")

    conv_id = int(row["id"])
    is_update = bool(row["was_update"]) if row["was_update"] is not None else False
    return conv_id, is_update


async def _insert_messages(
    conn: asyncpg.Connection,
    cipher: ContentCipher,
    conv_id: int,
    messages: list[Message],
) -> None:
    """Insert all messages for a conversation."""
    rows: list[tuple[int, str, datetime_cls | None, int, bytes, bytes, str]] = []
    for i, m in enumerate(messages):
        content_ct, content_nonce = cipher.encrypt(m.content)
        rows.append(
            (
                conv_id,
                m.role,
                _parse_ts(m.timestamp),
                i,
                content_ct,
                content_nonce,
                m.content,
            )
        )
    await conn.executemany(
        """
        INSERT INTO messages
            (conversation_id, role, timestamp, position,
             content_encrypted, content_nonce, search_vector, user_id)
        VALUES (
            $1, $2, $3, $4, $5, $6, to_tsvector('english', $7),
            (SELECT NULLIF(current_setting('app.current_user_id', true), '')::uuid)
        )
        """,
        rows,
    )


async def upsert_linked_entry(
    conn: asyncpg.Connection,
    cipher: ContentCipher,
    topic_id: int,
    conv_id: int,
    title: str,
    summary: str,
    entry_date: str,
    now: datetime_cls,
) -> LinkedEntry:
    """Upsert a linked entry so the conversation appears in journal_read_topic + timeline.

    The entry holds the title and as much of ``summary`` as the entry content
    limit allows. Returns the id and the stored content, so callers can embed
    that same text after the transaction commits.
    """
    content = truncate_with_marker(
        f"Conversation saved: {title}\n\n{summary}", MAX_ENTRY_CONTENT_CHARS
    )
    content_ct, content_nonce = cipher.encrypt(content)
    entry_date_val = date_cls.fromisoformat(entry_date)
    existing = await conn.fetchrow(
        "SELECT id FROM entries WHERE conversation_id = $1",
        conv_id,
    )

    if existing:
        # reasoning_encrypted/reasoning_nonce reset to NULL: linked entries
        # never have reasoning, and clearing them explicitly prevents stale
        # ciphertext from persisting if that invariant is ever relaxed.
        await conn.execute(
            "UPDATE entries SET content_encrypted = $1, content_nonce = $2,"
            " search_vector = to_tsvector('english', $3), reasoning_encrypted = NULL,"
            " reasoning_nonce = NULL, updated_at = $4, date = $5, indexed_at = NULL"
            " WHERE id = $6",
            content_ct,
            content_nonce,
            content,
            now,
            entry_date_val,
            int(existing["id"]),
        )
        return LinkedEntry(int(existing["id"]), content)
    row = await conn.fetchrow(
        """
        INSERT INTO entries
            (topic_id, date, content_encrypted, content_nonce, search_vector,
             conversation_id, tags, user_id, created_at, updated_at)
        VALUES (
            $1, $2, $3, $4, to_tsvector('english', $5), $6, $7,
            (SELECT NULLIF(current_setting('app.current_user_id', true), '')::uuid),
            $8, $8
        )
        RETURNING id
        """,
        topic_id,
        entry_date_val,
        content_ct,
        content_nonce,
        content,
        conv_id,
        ["conversation"],
        now,
    )
    if row is None:
        raise RuntimeError("INSERT linked entry failed: no row returned")
    return LinkedEntry(int(row["id"]), content)


# -- List / Read ---------------------------------------------------------------


# Shared by the page query and its fallback count, so both see the same rows.
_LIST_FILTER_SQL = f"""
    FROM conversations c
    JOIN topics t ON t.id = c.topic_id
    WHERE ($1::text IS NULL OR t.path LIKE $1::text ESCAPE '!')
      AND ($2::text IS NULL OR {_KIND_SQL} = $2::text)
"""

_COUNT_CONVERSATIONS_SQL = f"SELECT COUNT(*) {_LIST_FILTER_SQL}"

_LIST_CONVERSATIONS_SQL = f"""
    SELECT {_META_COLUMNS_SQL},
           COUNT(*) OVER() AS total_count
    {_LIST_FILTER_SQL}
    ORDER BY c.created_at DESC, c.id DESC
    LIMIT $3::bigint OFFSET $4::bigint
"""


def _topic_like_pattern(topic_prefix: str | None) -> str | None:
    """Validate ``topic_prefix`` and return its LIKE pattern, or None for no filter."""
    if not topic_prefix:
        return None
    return _escape_like(validate_topic(topic_prefix)) + "%"


async def count_conversations(
    conn: asyncpg.Connection,
    topic_prefix: str | None = None,
    kind: ConversationKind | None = None,
) -> int:
    """Return total conversation count, optionally filtered by topic prefix and kind."""
    like_pattern = _topic_like_pattern(topic_prefix)
    return int(await conn.fetchval(_COUNT_CONVERSATIONS_SQL, like_pattern, kind) or 0)


async def list_conversations(
    conn: asyncpg.Connection,
    cipher: ContentCipher,
    topic_prefix: str | None = None,
    limit: int | None = None,
    offset: int = 0,
    *,
    kind: ConversationKind | None = None,
    soft_fail: bool = False,
) -> tuple[list[ConversationMeta], int]:
    """List conversations, optionally filtered by topic prefix and kind.

    Returns (conversations, total_count).
    total_count reflects the full filtered set before LIMIT -- use for pagination.

    ``soft_fail=False`` (default, MCP path) raises on a corrupt row.
    ``soft_fail=True`` (web read path) surfaces the decryption sentinel +
    ``decryption_failed`` per meta instead, so one bad row does not fail the
    whole list.
    """
    like_pattern = _topic_like_pattern(topic_prefix)
    rows = await conn.fetch(_LIST_CONVERSATIONS_SQL, like_pattern, kind, limit, offset)
    if rows:
        total = int(rows[0]["total_count"])
    else:
        # Empty page (e.g. offset past the end): COUNT(*) OVER() yields no row,
        # so fall back to the dedicated COUNT over the same filters.
        total = await count_conversations(conn, topic_prefix=topic_prefix, kind=kind)
    return [_row_to_meta(cipher, r, soft_fail=soft_fail) for r in rows], total


async def get_conversation(
    conn: asyncpg.Connection,
    cipher: ContentCipher,
    topic: str,
    title: str,
) -> tuple[ConversationMeta, list[Message]]:
    """Read a conversation by topic + title slug.

    Only conversations without a ``platform_id`` are addressable by title;
    synced conversations are not, since several may share one title.

    Returns (ConversationMeta, messages). Raises ConversationNotFoundError if not found.
    """
    transaction_required = "conversations.get_conversation: caller must wrap in conn.transaction()"
    assert conn.is_in_transaction(), transaction_required  # noqa: S101
    topic = validate_topic(topic)
    slug = slugify(title)

    row = await conn.fetchrow(
        f"""
        SELECT {_META_COLUMNS_SQL}
        FROM conversations c
        JOIN topics t ON t.id = c.topic_id
        WHERE t.path = $1 AND c.slug = $2 AND c.platform_id IS NULL
        """,  # noqa: S608 -- interpolates a module constant only
        topic,
        slug,
    )
    if not row:
        msg = f"Conversation '{title}' not found under '{topic}'"
        raise ConversationNotFoundError(msg)

    meta = _row_to_meta(cipher, row)
    msg_rows = await conn.fetch(
        "SELECT role, content_encrypted, content_nonce, timestamp FROM messages"
        " WHERE conversation_id = $1 ORDER BY position ASC",
        int(row["id"]),
    )
    return meta, [
        Message(
            role=r["role"],
            content=_decrypt_message_content(cipher, r),
            timestamp=r["timestamp"].isoformat() if r["timestamp"] else None,
        )
        for r in msg_rows
    ]


# Deprecated alias kept for one release during the code-org rename.
# `get_conversation` is the canonical name; `read_conversation` was inconsistent
# with the `get_*` verb used elsewhere in this module.
read_conversation = get_conversation


async def read_conversation_by_id(
    conn: asyncpg.Connection,
    cipher: ContentCipher,
    conversation_id: int,
    preview: bool = False,
) -> tuple[ConversationMeta, list[Message], int]:
    """Read a conversation by its stable integer ID.

    Args:
        conversation_id: Database primary key.
        preview: If True, return only first 3 and last 3 messages.

    Returns (ConversationMeta, messages, total_messages).
    Raises ConversationNotFoundError if not found.
    """
    transaction_required = (
        "conversations.read_conversation_by_id: caller must wrap in conn.transaction()"
    )
    assert conn.is_in_transaction(), transaction_required  # noqa: S101
    row = await conn.fetchrow(
        _READ_META_BY_ID_SQL,
        conversation_id,
    )
    if not row:
        msg = f"Conversation id {conversation_id} not found"
        raise ConversationNotFoundError(msg)

    meta = _row_to_meta(cipher, row)
    total_messages = int(row["message_count"]) if row["message_count"] is not None else 0

    msg_rows = await conn.fetch(
        "SELECT role, content_encrypted, content_nonce, timestamp FROM messages"
        " WHERE conversation_id = $1 ORDER BY position ASC",
        conversation_id,
    )
    messages = [
        Message(
            role=r["role"],
            content=_decrypt_message_content(cipher, r),
            timestamp=r["timestamp"].isoformat() if r["timestamp"] else None,
        )
        for r in msg_rows
    ]
    if preview and len(messages) > 6:
        messages = messages[:3] + messages[-3:]
    return meta, messages, total_messages


async def read_conversation_by_id_paginated(
    conn: asyncpg.Connection,
    cipher: ContentCipher,
    conversation_id: int,
    messages_limit: int,
    messages_offset: int = 0,
    *,
    soft_fail: bool = False,
) -> tuple[ConversationMeta, list[Message], int]:
    """Read a conversation with pagination on messages (no preview).

    Pushes LIMIT and OFFSET into the SQL query so only the requested
    page of messages is decrypted and returned.

    Args:
        conversation_id: Database primary key.
        messages_limit: Max messages to return.
        messages_offset: Messages to skip before returning.
        soft_fail: When False (default, MCP path) a corrupt title/summary or
            message raises. When True (web read path) corruption surfaces the
            decryption sentinel + per-row ``decryption_failed`` instead, so one
            bad row does not fail the whole response.

    Returns (ConversationMeta, paged_messages, total_messages).
    Raises ConversationNotFoundError if not found.
    """
    transaction_required = (
        "conversations.read_conversation_by_id_paginated: caller must wrap in conn.transaction()"
    )
    assert conn.is_in_transaction(), transaction_required  # noqa: S101
    row = await conn.fetchrow(
        _READ_META_BY_ID_SQL,
        conversation_id,
    )
    if not row:
        msg = f"Conversation id {conversation_id} not found"
        raise ConversationNotFoundError(msg)

    meta = _row_to_meta(cipher, row, soft_fail=soft_fail)
    total_messages = int(row["message_count"]) if row["message_count"] is not None else 0

    msg_rows = await conn.fetch(
        "SELECT role, content_encrypted, content_nonce, timestamp FROM messages"
        " WHERE conversation_id = $1 ORDER BY position ASC"
        " LIMIT $2 OFFSET $3",
        conversation_id,
        messages_limit,
        messages_offset,
    )
    messages = [_message_from_row(cipher, r, soft_fail=soft_fail) for r in msg_rows]
    return meta, messages, total_messages


def _message_from_row(cipher: ContentCipher, row: Any, *, soft_fail: bool) -> Message:
    """Build a ``Message`` from a row, loud or soft-fail per ``soft_fail``."""
    timestamp = row["timestamp"].isoformat() if row["timestamp"] else None
    if soft_fail:
        content, failed = _decrypt_message_content_soft(cipher, row)
        return Message(
            role=row["role"], content=content, timestamp=timestamp, decryption_failed=failed
        )
    return Message(
        role=row["role"], content=_decrypt_message_content(cipher, row), timestamp=timestamp
    )


async def get_title_summary(
    conn: asyncpg.Connection,
    cipher: ContentCipher,
    conversation_id: int,
) -> tuple[str, str] | None:
    """Decrypt and return (title, summary) for a conversation, or None if not found."""
    row = await conn.fetchrow(
        "SELECT title_encrypted, title_nonce, summary_encrypted, summary_nonce "
        "FROM conversations WHERE id = $1",
        conversation_id,
    )
    if not row:
        return None
    title = _decrypt_content_field(cipher, row, "title_encrypted", "title_nonce")
    summary = _decrypt_content_field(cipher, row, "summary_encrypted", "summary_nonce")
    if title is None or summary is None:
        raise RuntimeError(
            "Conversation title/summary decrypted to None; schema invariant violated"
        )
    return title, summary


async def get_processed_at(
    conn: asyncpg.Connection,
    conversation_id: int,
) -> datetime_cls | None:
    """Return the conversations.processed_at timestamp, or None if NULL."""
    return await conn.fetchval(  # type: ignore[no-any-return]
        "SELECT processed_at FROM conversations WHERE id = $1",
        conversation_id,
    )


async def lock_processed_at(
    conn: asyncpg.Connection,
    conversation_id: int,
) -> datetime_cls | None:
    """Lock the conversation row until the transaction ends; return its processed_at.

    Must run inside a transaction. A concurrent caller blocks here until the
    holder commits, then reads the committed processed_at, so at most one
    transaction sees it NULL and goes on to write.
    """
    return await conn.fetchval(  # type: ignore[no-any-return]
        "SELECT processed_at FROM conversations WHERE id = $1 FOR UPDATE",
        conversation_id,
    )


async def mark_processed(
    conn: asyncpg.Connection,
    conversation_id: int,
) -> None:
    """Set conversations.processed_at = now() WHERE id = $conversation_id AND processed_at IS NULL.

    Idempotent under retry: if processed_at is already set this becomes a no-op (UPDATE 0).
    Safe to call from concurrent workers -- the last-write-wins race is prevented by the
    WHERE predicate; only one winner will observe rowcount == 1.
    """
    await conn.execute(
        "UPDATE conversations SET processed_at = now() WHERE id = $1 AND processed_at IS NULL",
        conversation_id,
    )


@dataclass(frozen=True)
class ExtractionState:
    """What extraction needs to know about a conversation before it runs.

    ``extracted_content_hash`` and ``extraction_version`` record the content and
    extractor version of the last completed extraction; both are None until one
    completes.
    """

    platform: str | None
    source: str
    created_at: datetime_cls
    extracted_content_hash: str | None
    extraction_version: int | None


async def get_extraction_state(
    conn: asyncpg.Connection,
    conversation_id: int,
) -> ExtractionState | None:
    """Return the conversation's ExtractionState, or None if it is missing or another user's."""
    row = await conn.fetchrow(
        "SELECT platform, source, created_at, extracted_content_hash, extraction_version"
        " FROM conversations WHERE id = $1",
        conversation_id,
    )
    if row is None:
        return None
    return ExtractionState(
        platform=row["platform"],
        source=row["source"],
        created_at=row["created_at"],
        extracted_content_hash=row["extracted_content_hash"],
        extraction_version=row["extraction_version"],
    )


async def set_extraction_state(
    conn: asyncpg.Connection,
    conversation_id: int,
    content_hash: str,
    version: int,
) -> bool:
    """Record the content hash and extractor version of a completed extraction.

    Returns True iff the conversation was updated; False when it is missing or
    another user's (RLS).
    """
    result = await conn.execute(
        "UPDATE conversations SET extracted_content_hash = $2, extraction_version = $3"
        " WHERE id = $1",
        conversation_id,
        content_hash,
        version,
    )
    return str(result) == "UPDATE 1"


async def get_titles_summaries(
    conn: asyncpg.Connection,
    cipher: ContentCipher,
    conversation_ids: list[int],
) -> dict[int, tuple[str, str]]:
    """Return {conv_id: (title, summary)} for all conversations in conversation_ids.

    Missing ids are silently omitted.
    Uses WHERE id = ANY($1) for a single round-trip.
    """
    if not conversation_ids:
        return {}
    rows = await conn.fetch(
        "SELECT id,"
        " title_encrypted, title_nonce, summary_encrypted, summary_nonce "
        "FROM conversations WHERE id = ANY($1)",
        conversation_ids,
    )
    result: dict[int, tuple[str, str]] = {}
    for r in rows:
        cid = int(r["id"])
        try:
            title = _decrypt_content_field(cipher, r, "title_encrypted", "title_nonce")
            summary = _decrypt_content_field(cipher, r, "summary_encrypted", "summary_nonce")
            if title is None or summary is None:
                await logger.warning(
                    "Skipping conversation: title/summary decrypted to None",
                    conversation_id=cid,
                )
                continue
            result[cid] = (title, summary)
        except DecryptionError as exc:
            await logger.warning(
                "Skipping conversation: decryption failed",
                conversation_id=cid,
                error_type=type(exc).__name__,
            )
    return result
