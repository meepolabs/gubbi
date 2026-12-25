"""Unit tests for response-size safety net."""

import pytest

from gubbi.tools.response_size import check_response_size

pytestmark = pytest.mark.unit


def test_ok_payload_returns_none() -> None:
    result = check_response_size({"entries": [{"id": "1"}]})
    assert result is None


def test_large_payload_returns_error_dict() -> None:
    huge = {"entries": [{"content": "x" * 100_000}]}
    result = check_response_size(huge)
    assert result is not None
    assert result["error"] == "response_too_large"
    assert "current_size_chars" in result
    assert "suggested_max_limit" in result


def test_custom_threshold() -> None:
    payload = {"x": "a" * 200}
    assert check_response_size(payload, error_threshold_chars=100) is not None
    assert check_response_size(payload, error_threshold_chars=10_000) is None


def test_japanese_text_within_character_limit_passes() -> None:
    payload = {"entries": [{"content": "日" * 20_000}]}
    assert check_response_size(payload) is None


def test_japanese_text_over_character_limit_reports_character_count() -> None:
    payload = {"entries": [{"content": "日" * 80_001}]}
    result = check_response_size(payload)
    assert result is not None
    assert result["error"] == "response_too_large"
    assert result["current_size_chars"] == 80_001 + len('{"entries": [{"content": ""}]}')


def test_lone_surrogate_is_counted_without_raising() -> None:
    payload = {"content": "\ud800" * 200}
    assert check_response_size(payload, error_threshold_chars=1_000) is None
    result = check_response_size(payload, error_threshold_chars=100)
    assert result is not None
    assert result["current_size_chars"] == 200 + len('{"content": ""}')


def test_telemetry_records_the_unescaped_character_count(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[tuple[int, str]] = []
    monkeypatch.setattr(
        "gubbi.telemetry.metrics.record_tool_response_size",
        lambda size, tool_name: recorded.append((size, tool_name)),
    )
    check_response_size({"content": "日" * 10}, tool_name="journal_search")
    assert recorded == [(10 + len('{"content": ""}'), "journal_search")]


def test_unserializable_passes_through() -> None:
    class NotSerializable:
        pass

    # json.dumps raises TypeError for non-serializable objects
    result = check_response_size({"obj": NotSerializable()})
    assert result is None


def test_simple_payload_fits_threshold() -> None:
    small = {"msg": "hello", "count": 42}
    result = check_response_size(small)
    assert result is None


# ---------------------------------------------------------------------------
# Conversations-shaped oversized payload
# ---------------------------------------------------------------------------


def test_conversations_too_large_returns_error() -> None:
    """Verify guard fires for an oversized journal_list_conversations response."""
    huge = {
        "conversations": [
            {
                "id": 1,
                "title": "x",
                "summary": "y" * 100_000,
                "summary_truncated": False,
            }
        ],
        "total": 1,
        "limit": 20,
        "offset": 0,
    }
    result = check_response_size(huge, tool_name="journal_list_conversations")
    assert result is not None
    assert result["error"] == "response_too_large"
    assert "current_size_chars" in result
    assert "suggested_max_limit" in result


def test_conversations_normal_fits() -> None:
    small = {
        "conversations": [{"id": 1, "title": "x", "summary": "y", "summary_truncated": False}],
        "total": 1,
        "limit": 20,
        "offset": 0,
    }
    result = check_response_size(small, tool_name="journal_list_conversations")
    assert result is None


# ---------------------------------------------------------------------------
# Topics-shaped oversized payload
# ---------------------------------------------------------------------------


def test_topics_too_large_returns_error() -> None:
    """Verify guard fires for an oversized journal_list_topics response."""
    huge = {
        "topics": [
            {
                "topic": "x/y",
                "title": "X" * 100_000,
                "description": "desc",
            }
        ],
        "total": 1,
        "offset": 0,
        "limit": 20,
    }
    result = check_response_size(huge, tool_name="journal_list_topics")
    assert result is not None
    assert result["error"] == "response_too_large"
    assert "current_size_chars" in result
    assert "suggested_max_limit" in result


def test_topics_normal_fits() -> None:
    small = {
        "topics": [{"topic": "x/y", "title": "X", "description": "desc"}],
        "total": 1,
        "offset": 0,
        "limit": 20,
    }
    result = check_response_size(small, tool_name="journal_list_topics")
    assert result is None
