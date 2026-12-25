"""The tag-count limit on the MCP tools that take tags."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from gubbi_common.db.user_scoped import MissingUserIdError

from gubbi.auth_context import current_user_id
from gubbi.constants import MAX_TAGS
from gubbi.tools.conversations import _journal_save_conversation
from gubbi.tools.entries import _journal_append_entry, _journal_update_entry

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    TagTool = Callable[..., Awaitable[dict[str, Any]]]

pytestmark = pytest.mark.unit

_TOOLS = [
    pytest.param(partial(_journal_append_entry, topic="work", content="x"), id="append"),
    pytest.param(partial(_journal_update_entry, entry_id=1), id="update"),
    pytest.param(
        partial(
            _journal_save_conversation,
            topic="work",
            title="Chat",
            messages=[{"role": "user", "content": "hi"}],
            summary="s",
        ),
        id="save_conversation",
    ),
]


@pytest.fixture(autouse=True)
def _no_user() -> Iterator[None]:
    token = current_user_id.set(None)
    yield
    current_user_id.reset(token)


@pytest.fixture
def app_ctx() -> MagicMock:
    ctx = MagicMock()
    ctx.settings.timezone = "UTC"
    return ctx


@pytest.mark.parametrize("tool", _TOOLS)
async def test_refuses_more_tags_than_the_limit(tool: TagTool, app_ctx: MagicMock) -> None:
    result = await tool(app_ctx, tags=["t"] * (MAX_TAGS + 1))

    assert result["success"] is False
    assert result["error_code"] == "VALIDATION_ERROR"
    assert result["error"] == f"Too many tags: max {MAX_TAGS}, got {MAX_TAGS + 1}"


@pytest.mark.parametrize("tool", _TOOLS)
async def test_takes_as_many_tags_as_the_limit(tool: TagTool, app_ctx: MagicMock) -> None:
    # The user check is the first step after validation.
    with pytest.raises(MissingUserIdError):
        await tool(app_ctx, tags=["t"] * MAX_TAGS)
