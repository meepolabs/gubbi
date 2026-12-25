"""Integration tests for MCP tools -- end-to-end through the tool layer."""

import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID

import asyncpg
import pytest
import pytest_asyncio
import structlog
from gubbi_common.db.user_scoped import user_scoped_connection
from mcp.server.fastmcp import FastMCP

from gubbi.app_context import AppContext
from gubbi.auth_context import current_token_scopes, current_user_id
from gubbi.config import get_settings
from gubbi.constants import (
    MAX_ENTRY_CONTENT_CHARS,
    MAX_ENTRY_REASONING_CHARS,
    MAX_TITLE_CHARS,
    MSG_TRUNCATION_MARKER,
)
from gubbi.crypto.cipher import ContentCipher
from gubbi.storage.repositories import entries as entry_repo
from gubbi.tools.constants import LIST_SUMMARY_PREVIEW_CHARS
from gubbi.tools.registry import register_tools

pytestmark = pytest.mark.asyncio(loop_scope="session")

_TOOLS_USER_ID = UUID("cccccccc-cccc-cccc-cccc-cccccccccccc")


class _StubEmbeddingService:
    """Minimal stub for EmbeddingService in tool tests.

    encode() returns a zero vector; store/search do nothing.
    This keeps tool tests fast and free of ONNX model downloads.
    """

    def encode(self, text: str) -> list[float]:
        return [0.0] * 384

    async def store(self, conn: Any, entry_id: int, text: str) -> None:
        pass

    async def search(
        self,
        conn: Any,
        text: str,
        limit: int = 10,
        topic_prefix: str | None = None,
    ) -> list[dict]:
        return []

    async def search_by_vector(
        self,
        conn: Any,
        embedding: list[float],
        limit: int = 10,
        topic_prefix: str | None = None,
        date_from: Any = None,
        date_to: Any = None,
        min_similarity: float | None = None,
    ) -> list[dict]:
        return []


@pytest.fixture
def mcp_server(clean_pool: asyncpg.Pool, tmp_journal: Path) -> FastMCP:
    """Create an MCP server with all tools registered against a test pool."""
    settings = get_settings()
    app_ctx = AppContext(
        pool=clean_pool,
        embedding_service=_StubEmbeddingService(),  # type: ignore[arg-type]
        settings=settings,
        logger=structlog.get_logger("test"),
        cipher=ContentCipher({1: bytes([1]) * 32}),
    )
    mcp = FastMCP("test-gubbi")
    register_tools(mcp, app_ctx)
    return mcp


@pytest.fixture
def tools(mcp_server: FastMCP) -> dict:
    """Extract tool functions from the MCP server for direct calling."""
    tool_map = {}
    for name, tool in mcp_server._tool_manager._tools.items():
        tool_map[name] = tool.fn
    return tool_map


@pytest_asyncio.fixture(autouse=True)
async def _auth_context(clean_pool: asyncpg.Pool) -> AsyncIterator[None]:
    """Set the ContextVars BearerAuthMiddleware would install in production.

    Each tool handler is wrapped by ``require_scope`` (defense-in-depth scope
    gate); without ``current_token_scopes`` set, every call returns an
    insufficient-scope ``CallToolResult`` instead of running the handler. The
    handlers also read ``current_user_id`` for user-scoped queries, so seed a
    real users row (clean_pool does not TRUNCATE users) to satisfy the FK on
    topics / entries / conversations.
    """
    async with clean_pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO users (id, email, timezone, created_at, updated_at)
            VALUES ($1, 'tools-e2e@test.local', 'UTC', now(), now())
            ON CONFLICT (id) DO NOTHING
            """,
            _TOOLS_USER_ID,
        )
    user_token = current_user_id.set(_TOOLS_USER_ID)
    scope_token = current_token_scopes.set(frozenset({"journal"}))
    try:
        yield
    finally:
        current_token_scopes.reset(scope_token)
        current_user_id.reset(user_token)
        # clean_pool does NOT TRUNCATE users; remove the seeded user so a later
        # test that asserts an empty users table is not polluted by this seed.
        async with clean_pool.acquire() as conn:
            await conn.execute("DELETE FROM users WHERE id = $1", _TOOLS_USER_ID)


class TestAppendAndRead:
    """journal_append_entry and journal_read_topic round-trip."""

    async def test_append_and_read(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="work/acme", title="Acme Corp Notes")
        result = await tools["journal_append_entry"](
            topic="work/acme",
            content="Got the offer today.",
            tags=["decision", "milestone"],
            date="2025-06-01",
        )
        assert result["status"] == "appended"
        assert "entry_id" in result

        result = await tools["journal_read_topic"](topic="work/acme")
        assert result["total"] == 1
        assert "Got the offer today." in result["entries"][0]["content"]
        assert result["entries"][0]["id"] is not None

    async def test_append_and_update_keep_tags_in_any_script(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="work/tags", title="Tags")
        appended = await tools["journal_append_entry"](
            topic="work/tags",
            content="First draft.",
            tags=["計画", "cafe\u0301", "\U0001f389"],
        )
        assert "1 tag(s) dropped" in appended["note"]
        read = await tools["journal_read_topic"](topic="work/tags")
        assert read["entries"][0]["tags"] == ["計画", "café"]

        updated = await tools["journal_update_entry"](
            entry_id=appended["entry_id"], tags=["हिन्दी", "re\u0301sume\u0301"]
        )
        assert updated["status"] == "updated"
        read = await tools["journal_read_topic"](topic="work/tags")
        assert read["entries"][0]["tags"] == ["हिन्दी", "résumé"]

    async def test_append_with_reasoning(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="work/decision", title="Work Decisions")
        result = await tools["journal_append_entry"](
            topic="work/decision",
            content="Chose PostgreSQL as canonical storage.",
            reasoning="SQLite had no async driver; PostgreSQL enables concurrency.",
            tags=["decision"],
        )
        assert result["status"] == "appended"

        read = await tools["journal_read_topic"](topic="work/decision")
        assert (
            read["entries"][0]["reasoning"]
            == "SQLite had no async driver; PostgreSQL enables concurrency."
        )

    async def test_read_recent_entries(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="test/recent", title="Test Recent")
        await tools["journal_append_entry"](
            topic="test/recent", content="Entry 1", date="2024-01-01"
        )
        await tools["journal_append_entry"](
            topic="test/recent", content="Entry 2", date="2024-06-01"
        )
        await tools["journal_append_entry"](
            topic="test/recent", content="Entry 3", date="2025-01-01"
        )

        result = await tools["journal_read_topic"](topic="test/recent", limit=2)
        assert len(result["entries"]) == 2
        assert result["total"] == 3


async def _entry_row(pool: asyncpg.Pool, entry_id: int) -> dict[str, Any]:
    async with user_scoped_connection(pool, user_id=_TOOLS_USER_ID) as conn:
        row = await conn.fetchrow("SELECT * FROM entries WHERE id = $1", entry_id)
    assert row is not None
    return dict(row)


class TestEntryTextLimits:
    """Entry text caps and cleaning on the stored result."""

    @pytest.mark.parametrize(
        ("field", "cap"),
        [("content", MAX_ENTRY_CONTENT_CHARS), ("reasoning", MAX_ENTRY_REASONING_CHARS)],
    )
    async def test_append_mode_caps_the_joined_text(
        self, tools: dict, clean_pool: asyncpg.Pool, field: str, cap: int
    ) -> None:
        await tools["journal_create_topic"](topic="work/limits", title="Limits")
        old = {"content": "headline", "reasoning": "because"}
        entry_id = (await tools["journal_append_entry"](topic="work/limits", **old))["entry_id"]
        before = await _entry_row(clean_pool, entry_id)
        fits = "x" * (cap - len(f"{old[field]}\n\n"))

        rejected = await tools["journal_update_entry"](
            entry_id=entry_id, mode="append", **{field: fits + "x"}
        )
        after_rejection = await _entry_row(clean_pool, entry_id)
        accepted = await tools["journal_update_entry"](
            entry_id=entry_id, mode="append", **{field: fits}
        )

        assert rejected["error_code"] == "VALIDATION_ERROR"
        assert rejected["success"] is False
        assert f"{field} exceeds {cap} characters" in rejected["error"]
        assert "combined" in rejected["error"]
        assert after_rejection == before
        assert accepted["status"] == "updated"
        read = await tools["journal_read_topic"](topic="work/limits")
        assert read["entries"][0][field] == f"{old[field]}\n\n{fits}"

    @pytest.mark.parametrize(
        ("field", "value"), [("date", "2025-06-01"), ("tags", ["later"])], ids=["date", "tags"]
    )
    async def test_entry_already_over_the_caps_accepts_an_update_without_text(
        self, tools: dict, clean_pool: asyncpg.Pool, cipher: ContentCipher, field: str, value: Any
    ) -> None:
        await tools["journal_create_topic"](topic="work/long", title="Long")
        long_content = "c" * (MAX_ENTRY_CONTENT_CHARS + 1)
        long_reasoning = "r" * (MAX_ENTRY_REASONING_CHARS + 1)
        async with user_scoped_connection(clean_pool, user_id=_TOOLS_USER_ID) as conn:
            entry_id = await entry_repo.append(
                conn, cipher, topic="work/long", content=long_content, reasoning=long_reasoning
            )

        result = await tools["journal_update_entry"](entry_id=entry_id, **{field: value})

        assert result["status"] == "updated"
        entry = (await tools["journal_read_topic"](topic="work/long"))["entries"][0]
        assert entry[field] == value
        assert (entry["content"], entry["reasoning"]) == (long_content, long_reasoning)

    async def test_lone_surrogates_are_stored_as_the_replacement_character(
        self, tools: dict
    ) -> None:
        await tools["journal_create_topic"](topic="work/text", title="Text")

        appended = await tools["journal_append_entry"](
            topic="work/text", content="a\ud83d", reasoning="b\udc00"
        )
        after_append = await tools["journal_read_topic"](topic="work/text")
        await tools["journal_update_entry"](
            entry_id=appended["entry_id"], content="c\ud83d", reasoning="d\udc00"
        )
        after_update = await tools["journal_read_topic"](topic="work/text")

        stored = [
            (read["entries"][0]["content"], read["entries"][0]["reasoning"])
            for read in (after_append, after_update)
        ]
        assert stored == [("a\ufffd", "b\ufffd"), ("c\ufffd", "d\ufffd")]


class TestSearch:
    """journal_search."""

    async def test_search_finds_entry(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="work/acme", title="Acme Corp Notes")
        await tools["journal_append_entry"](
            topic="work/acme",
            content="Promotion confirmed for Q3.",
            date="2025-06-01",
        )

        result = await tools["journal_search"](query="promotion Q3")
        assert result["total"] >= 1
        assert any("work/acme" in r["topic"] for r in result["results"])

    async def test_search_no_results(self, tools: dict) -> None:
        result = await tools["journal_search"](query="xyznonexistent123")
        assert result["total"] == 0

    async def test_search_rejects_invalid_date_from(self, tools: dict) -> None:
        result = await tools["journal_search"](query="anything", date_from="not-a-date")
        assert result.get("error_code") == "INVALID_DATE"

    async def test_search_rejects_invalid_date_to(self, tools: dict) -> None:
        result = await tools["journal_search"](query="anything", date_to="2025-13-01")
        assert result.get("error_code") == "INVALID_DATE"

    async def test_search_limit_is_capped(self, tools: dict) -> None:
        result = await tools["journal_search"](query="anything", limit=99999)
        assert isinstance(result["results"], list)


class TestConversationFlow:
    """journal_save_conversation end-to-end."""

    async def test_save_and_list(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="work/acme", title="Acme Corp Notes")
        result = await tools["journal_save_conversation"](
            topic="work/acme",
            title="Q3 Planning Session",
            messages=[
                {"role": "user", "content": "What should we focus on?"},
                {"role": "assistant", "content": "Focus on impact."},
            ],
            summary="Discussed Q3 planning priorities.",
            tags=["work"],
        )
        assert result["status"] == "saved"
        assert result["summary"]

        listed = await tools["journal_list_conversations"](topic_prefix="work")
        assert listed["total"] == 1

    async def test_save_keeps_only_user_and_assistant_turns(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="test/roles", title="Role Filter")
        result = await tools["journal_save_conversation"](
            topic="test/roles",
            title="Mixed Roles",
            messages=[
                {"role": "system", "content": "SYSTEM-PROMPT-MARKER"},
                {"role": "user", "content": "USER-TURN-MARKER"},
                {"role": "tool", "content": "TOOL-OUTPUT-MARKER"},
                {"role": "assistant", "content": "   "},
                {"role": "assistant", "content": "ASSISTANT-TURN-MARKER"},
                {"role": "user", "content": ""},
            ],
            summary="Mixed roles.",
        )

        read = await tools["journal_read_conversation"](conversation_id=result["conversation_id"])

        content = read["content"]
        assert read["metadata"]["message_count"] == 2
        assert read["messages_total"] == 2
        assert content.index("USER-TURN-MARKER") < content.index("ASSISTANT-TURN-MARKER")
        assert "SYSTEM-PROMPT-MARKER" not in content
        assert "TOOL-OUTPUT-MARKER" not in content

    async def test_save_returns_conversation_id(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="hobbies/running", title="Running")
        result = await tools["journal_save_conversation"](
            topic="hobbies/running",
            title="Training Plan",
            messages=[
                {"role": "user", "content": "How should I train?"},
                {"role": "assistant", "content": "Start with intervals."},
            ],
            summary="Training plan discussion.",
        )
        assert "conversation_id" in result
        assert isinstance(result["conversation_id"], int)

    async def test_resave_updates(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="test/resave", title="Test Resave")
        msgs_v1 = [
            {"role": "user", "content": "V1 question"},
            {"role": "assistant", "content": "V1 answer"},
        ]
        msgs_v2 = [
            *msgs_v1,
            {"role": "user", "content": "V2 followup"},
            {"role": "assistant", "content": "V2 answer"},
        ]

        r1 = await tools["journal_save_conversation"](
            "test/resave", "Same Chat", msgs_v1, summary="V1 chat."
        )
        assert r1["status"] == "saved"

        r2 = await tools["journal_save_conversation"](
            "test/resave", "Same Chat", msgs_v2, summary="V2 chat."
        )
        assert r2["status"] == "updated"

        conv_id = r2["conversation_id"]
        read = await tools["journal_read_conversation"](conversation_id=conv_id)
        assert read["metadata"]["message_count"] == 4

    async def test_resave_same_count_different_content(self, tools: dict) -> None:
        """Regression: resaving same topic+title with same message count but
        different content must reflect the new messages, not stale ones."""
        await tools["journal_create_topic"](topic="test/stale-resave", title="Stale Resave Test")
        msgs_v1 = [
            {"role": "user", "content": "V1 question"},
            {"role": "assistant", "content": "V1 answer"},
        ]
        msgs_v2 = [
            {"role": "user", "content": "V2 edited question"},
            {"role": "assistant", "content": "V2 edited answer"},
        ]

        r1 = await tools["journal_save_conversation"](
            "test/stale-resave", "Same Title", msgs_v1, summary="V1 summary."
        )
        assert r1["status"] == "saved"

        r2 = await tools["journal_save_conversation"](
            "test/stale-resave", "Same Title", msgs_v2, summary="V2 summary."
        )
        assert r2["status"] == "updated"
        conv_id = r2["conversation_id"]

        read = await tools["journal_read_conversation"](conversation_id=conv_id)
        content = read["content"]

        # Must contain V2 content
        assert "V2 edited question" in content
        assert "V2 edited answer" in content
        # Must NOT contain stale V1 content
        assert "V1 question" not in content
        assert "V1 answer" not in content

    async def test_save_and_resave_leave_the_data_dir_empty(
        self, tools: dict, tmp_journal: Path
    ) -> None:
        assert get_settings().data_dir == tmp_journal
        await tools["journal_create_topic"](topic="test/data-dir", title="Data Dir")

        statuses = []
        for content in ("First version", "Second version"):
            result = await tools["journal_save_conversation"](
                topic="test/data-dir",
                title="Same Chat",
                messages=[{"role": "user", "content": content}],
                summary="Data dir check.",
            )
            statuses.append(result["status"])

        assert statuses == ["saved", "updated"]
        assert list(tmp_journal.rglob("*")) == []

    async def test_list_truncates_long_summary(self, tools: dict) -> None:
        """journal_list_conversations truncates summaries exceeding LIST_SUMMARY_PREVIEW_CHARS."""
        long_summary = "Long summary. " * 100  # ~1500 chars, well over LIST_SUMMARY_PREVIEW_CHARS
        assert len(long_summary) > LIST_SUMMARY_PREVIEW_CHARS
        await tools["journal_create_topic"](topic="test/truncation", title="Truncation Test")
        result = await tools["journal_save_conversation"](
            topic="test/truncation",
            title="Long Chat",
            messages=[{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}],
            summary=long_summary,
        )
        assert result["status"] == "saved"

        listed = await tools["journal_list_conversations"](topic_prefix="test/truncation")
        assert listed["total"] >= 1
        conv = listed["conversations"][0]
        assert len(conv["summary"]) == LIST_SUMMARY_PREVIEW_CHARS
        assert conv["summary_truncated"] is True

    async def test_linked_entry_is_capped_and_the_conversation_keeps_its_summary(
        self, tools: dict, clean_pool: asyncpg.Pool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One capped text is stored, indexed for search and embedded, on save and re-save."""
        embedded: list[str] = []

        def encode(_self: _StubEmbeddingService, text: str) -> list[float]:
            embedded.append(text)
            return [0.0] * 384

        monkeypatch.setattr(_StubEmbeddingService, "encode", encode)
        await tools["journal_create_topic"](topic="test/linked", title="Linked")
        for opening in ("apricot", "blueberry"):
            summary = f"{opening} {'x' * MAX_ENTRY_CONTENT_CHARS} zucchini"

            saved = await tools["journal_save_conversation"](
                topic="test/linked",
                title="Long chat",
                messages=[{"role": "user", "content": "Hi"}],
                summary=summary,
            )

            assert saved["summary"] == summary
            read = await tools["journal_read_conversation"](saved["conversation_id"])
            assert read["metadata"]["summary"] == summary
            (entry,) = (await tools["journal_read_topic"](topic="test/linked"))["entries"]
            start = f"Conversation saved: Long chat\n\n{opening} x"
            assert entry["content"].startswith(start)
            assert entry["content"].endswith("x" + MSG_TRUNCATION_MARKER)
            assert len(entry["content"]) == MAX_ENTRY_CONTENT_CHARS
            assert embedded[-1] == entry["content"]
            async with clean_pool.acquire() as conn:
                indexed = await conn.fetchval(
                    "SELECT search_vector = to_tsvector('english', $2) FROM entries WHERE id = $1",
                    entry["id"],
                    entry["content"],
                )
            assert indexed is True

    async def test_list_short_summary_not_truncated(self, tools: dict) -> None:
        """Short summaries are returned as-is with summary_truncated=False."""
        await tools["journal_create_topic"](topic="test/short-summary", title="Short Summary Test")
        short_summary = "Brief."
        await tools["journal_save_conversation"](
            topic="test/short-summary",
            title="Short Chat",
            messages=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey"}],
            summary=short_summary,
        )
        listed = await tools["journal_list_conversations"](topic_prefix="test/short-summary")
        assert listed["total"] >= 1
        conv = listed["conversations"][0]
        assert conv["summary"] == short_summary
        assert conv["summary_truncated"] is False

    @pytest.mark.parametrize(
        ("platform", "platform_id", "stored_kind", "expected_kind"),
        [
            pytest.param("chatgpt", "thread-1", None, "synced", id="synced"),
            pytest.param(None, None, "page", "page", id="page"),
            pytest.param(None, None, None, "legacy", id="legacy"),
        ],
    )
    async def test_list_and_read_return_kind_and_platform(
        self,
        tools: dict,
        clean_pool: asyncpg.Pool,
        platform: str | None,
        platform_id: str | None,
        stored_kind: str | None,
        expected_kind: str,
    ) -> None:
        """List and both read modes label the row; the field set is pinned."""
        await tools["journal_create_topic"](topic="test/kinds", title="Kinds")
        cipher = ContentCipher({1: bytes([1]) * 32})
        conv_id = await clean_pool.fetchval(
            """
            INSERT INTO conversations
                (topic_id, user_id, title_encrypted, title_nonce, slug, source,
                 summary_encrypted, summary_nonce, tags, participants, message_count,
                 created_at, updated_at, search_vector, platform, platform_id, kind)
            SELECT id, user_id, $1, $2, 'labeled', 'claude', $3, $4, '{}', '{}', 0,
                   now(), now(), to_tsvector('english', 'labeled'), $5, $6, $7
            FROM topics WHERE path = 'test/kinds'
            RETURNING id
            """,
            *cipher.encrypt("Labeled"),
            *cipher.encrypt("A summary."),
            platform,
            platform_id,
            stored_kind,
        )

        listed = await tools["journal_list_conversations"](topic_prefix="test/kinds")
        read = await tools["journal_read_conversation"](conversation_id=conv_id)
        preview = await tools["journal_read_conversation"](conversation_id=conv_id, preview=True)

        metadata_fields = {
            "id",
            "source",
            "kind",
            "platform",
            "title",
            "topic",
            "tags",
            "created",
            "updated",
            "summary",
            "participants",
            "message_count",
            "decryption_failed",
        }
        assert set(listed) == {"conversations", "total", "limit", "offset"}
        assert set(listed["conversations"][0]) == metadata_fields | {"summary_truncated"}
        assert set(read) == {"metadata", "content", "preview", "messages_shown", "messages_total"}
        assert set(read["metadata"]) == metadata_fields
        for record in (listed["conversations"][0], read["metadata"], preview["metadata"]):
            assert record["id"] == conv_id
            assert record["kind"] == expected_kind
            assert record["platform"] == platform


class TestTopicManagement:
    """journal_list_topics and journal_create_topic."""

    async def test_create_and_list(self, tools: dict) -> None:
        await tools["journal_create_topic"](
            topic="projects/alpha",
            title="Project Alpha",
            description="First project.",
        )
        await tools["journal_create_topic"](
            topic="projects/beta",
            title="Project Beta",
            description="Second project.",
        )

        result = await tools["journal_list_topics"](topic_prefix="projects")
        assert result["total"] == 2

    async def test_create_keeps_a_japanese_title(self, tools: dict) -> None:
        created = await tools["journal_create_topic"](
            topic="hobbies/garden", title="ガーデンの計画 2025"
        )
        assert created["status"] == "created"

        listed = await tools["journal_list_topics"]()
        assert [topic["title"] for topic in listed["topics"]] == ["ガーデンの計画 2025"]

    async def test_create_cuts_a_title_to_the_limit(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="test/title", title="t" * (MAX_TITLE_CHARS + 1))

        listed = await tools["journal_list_topics"]()
        assert [topic["title"] for topic in listed["topics"]] == ["t" * MAX_TITLE_CHARS]


class TestTimeline:
    """journal_timeline and journal_briefing."""

    async def test_timeline_this_week(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="test/timeline", title="Test Timeline")
        await tools["journal_append_entry"](topic="test/timeline", content="Today's entry.")

        result = await tools["journal_timeline"](period="this-week")
        assert result["count"] >= 1

    async def test_briefing(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="work/acme", title="Acme Corp Notes")
        await tools["journal_append_entry"](topic="work/acme", content="Working on the project.")

        result = await tools["journal_briefing"]()
        assert result["topic_count"] >= 1
        assert "stats" in result

    async def test_briefing_nonempty_omits_seed_instructions(self, tools: dict) -> None:
        await tools["journal_create_topic"](topic="work/acme", title="Acme Corp Notes")
        await tools["journal_append_entry"](topic="work/acme", content="Working on the project.")

        result = await tools["journal_briefing"]()

        assert "seed_instructions" not in result

    async def test_briefing_empty_adds_seed_instructions(self, tools: dict) -> None:
        result = await tools["journal_briefing"]()

        assert result["topic_count"] == 0
        assert result["stats"]["total_documents"] == 0
        seed = result.get("seed_instructions")
        assert isinstance(seed, str)
        assert seed.strip()
        assert "journal_create_topic" in seed
        assert "journal_append_entry" in seed
        assert set(re.findall(r"journal_\w+", seed)) <= tools.keys()
        assert seed.isascii()

        banned = [
            "journey",
            "reflection",
            "seamlessly",
            "effortlessly",
            "empower",
            "intelligent",
            "ai-powered",
            "unleash",
            "revolutionize",
            "magical",
            "curate",
            "insights",
            "your thoughts",
        ]
        lowered = seed.lower()
        for word in banned:
            assert word not in lowered, f"banned word in seed_instructions: {word}"
