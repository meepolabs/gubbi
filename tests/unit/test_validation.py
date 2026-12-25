"""Tests for input validation, sanitization, and path traversal prevention."""

import unicodedata

import pytest
from pydantic import ValidationError

import gubbi.constants
import gubbi.tools.constants
from gubbi.constants import MAX_MSG_CHARS, MSG_TRUNCATION_MARKER
from gubbi.validation import (
    clean_capped_text,
    clean_tags,
    harden_llm_topic_path,
    sanitize_freetext,
    sanitize_label,
    slugify,
    truncate_synced_message,
    validate_title,
    validate_topic,
)

# One title per script. Each is already NFC and holds only title characters.
_TITLES_BY_SCRIPT = [
    pytest.param("Résumé über Straße", id="accented_latin"),
    pytest.param("Tiếng Việt", id="stacked_accents"),
    pytest.param("हिन्दी बातचीत", id="hindi"),
    pytest.param("ประชุมที่บ้าน", id="thai"),
    pytest.param("اجتماعٌ ٣", id="arabic_with_vowel_mark_and_digit"),
    pytest.param("ガーデンの計画 2025", id="japanese"),
    pytest.param("한국어", id="korean"),
]


class TestTopicValidation:
    """Topic path validation."""

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param("notes", id="valid_single_level"),
            pytest.param("work/acme", id="valid_two_levels"),
            pytest.param("projects/my-app", id="valid_with_hyphens"),
        ],
    )
    def test_valid_topic_returned_unchanged(self, raw: str) -> None:
        assert validate_topic(raw) == raw

    def test_lowercase_uppercase(self) -> None:
        assert validate_topic("Work/Acme") == "work/acme"
        assert validate_topic("HEALTH") == "health"

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param("../../etc/passwd", id="reject_path_traversal"),
            pytest.param("/etc/passwd", id="reject_absolute_path"),
            pytest.param("a/b/c", id="reject_three_levels"),
            pytest.param("work/acme@corp", id="reject_special_chars"),
            pytest.param("work/my job", id="reject_spaces"),
            pytest.param("", id="reject_empty"),
            pytest.param("../secrets", id="reject_dot_dot"),
            pytest.param("work/", id="reject_trailing_slash"),
            pytest.param("café", id="reject_accented_letter"),
            pytest.param("計画", id="reject_non_latin_letters"),
        ],
    )
    def test_invalid_topic_raises(self, raw: str) -> None:
        with pytest.raises(ValueError):
            validate_topic(raw)


class TestTitleValidation:
    """Conversation title validation."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("Q3 Planning Session", "Q3 Planning Session", id="valid_title"),
            pytest.param("Day-1 Setup Notes", "Day-1 Setup Notes", id="valid_with_hyphens"),
            pytest.param("X", "X", id="valid_single_char"),
            pytest.param(" Leading space", "Leading space", id="strips_leading_space"),
        ],
    )
    def test_sanitized_title(self, raw: str, expected: str) -> None:
        assert validate_title(raw) == expected

    def test_strips_punctuation(self) -> None:
        assert validate_title("Q3 Planning (2025)") == "Q3 Planning 2025"
        assert validate_title("Project: Alpha") == "Project Alpha"
        assert validate_title("Team's Decision") == "Teams Decision"

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param("", id="reject_empty"),
            pytest.param("!!!", id="reject_all_punctuation"),
        ],
    )
    def test_unsanitizable_title_raises(self, raw: str) -> None:
        with pytest.raises(ValueError):
            validate_title(raw)

    def test_truncates_too_long(self) -> None:
        result = validate_title("A" * 200)
        assert len(result) <= 100

    @pytest.mark.parametrize("raw", _TITLES_BY_SCRIPT)
    def test_keeps_titles_in_any_script(self, raw: str) -> None:
        assert unicodedata.is_normalized("NFC", raw)
        assert validate_title(raw) == raw

    @pytest.mark.parametrize("raw", _TITLES_BY_SCRIPT)
    def test_decomposed_spelling_gives_the_composed_title(self, raw: str) -> None:
        assert validate_title(unicodedata.normalize("NFD", raw)) == raw

    @pytest.mark.parametrize(
        "removed",
        [
            pytest.param("\x00", id="nul"),
            pytest.param("\x1b", id="escape"),
            pytest.param("\x85", id="c1_control"),
            pytest.param("\u200b", id="zero_width_space"),
            pytest.param("\u200c", id="zero_width_non_joiner"),
            pytest.param("\u200d", id="zero_width_joiner"),
            pytest.param("\ufeff", id="byte_order_mark"),
            pytest.param("\u202e", id="bidi_override"),
            pytest.param("\u2067", id="bidi_isolate"),
            pytest.param("\u034f", id="grapheme_joiner"),
            pytest.param("\u3164", id="hangul_filler"),
            pytest.param("\ufe0f", id="variation_selector"),
            pytest.param("\U000e0100", id="supplementary_variation_selector"),
            pytest.param("\ud800", id="lone_surrogate"),
        ],
    )
    def test_removes_control_and_invisible_characters(self, removed: str) -> None:
        assert validate_title(f"ab{removed}cd") == "abcd"
        with pytest.raises(ValueError):
            validate_title(removed)

    def test_composes_a_pair_left_adjacent_by_a_removal(self) -> None:
        assert validate_title("cafe\u200b\u0301") == "café"

    def test_removed_symbol_leaves_no_mark_in_either_spelling(self) -> None:
        # The not-equal sign decomposes to an equals sign plus a combining mark.
        assert validate_title("a\u2260b") == "ab"
        assert validate_title("a=\u0338b") == "ab"

    def test_title_may_end_in_a_combining_mark(self) -> None:
        title = "हिन्दी"
        assert unicodedata.category(title[-1]) == "Mc"
        assert validate_title(title) == title

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("\u0301abc", "abc", id="at_the_start"),
            pytest.param("Plan 1\ufe0f\u20e3", "Plan 1\u20e3", id="kept_on_its_digit"),
            pytest.param("Top #\ufe0f\u20e3 picks", "Top picks", id="base_was_removed"),
        ],
    )
    def test_drops_marks_without_a_base_character(self, raw: str, expected: str) -> None:
        assert validate_title(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param("\u0301", id="mark_only"),
            pytest.param("\U0001f389\U0001f680", id="emoji_only"),
            pytest.param("#\ufe0f\u20e3", id="keycap_emoji_only"),
            pytest.param("-abc", id="leading_hyphen"),
            pytest.param("_\u0301abc", id="leading_underscore_with_mark"),
            pytest.param("abc-", id="trailing_hyphen"),
        ],
    )
    def test_refuses_title_without_a_letter_or_digit_at_the_start_or_an_open_end(
        self, raw: str
    ) -> None:
        with pytest.raises(ValueError):
            validate_title(raw)

    @pytest.mark.parametrize("separator", [" ", "-", "_"])
    def test_cut_that_lands_on_a_separator_is_trimmed(self, separator: str) -> None:
        assert validate_title("計" * 99 + separator + "画" * 20) == "計" * 99

    def test_length_is_counted_after_composition(self) -> None:
        assert validate_title("e\u0301" * 100) == "é" * 100

    @pytest.mark.parametrize(
        "raw",
        [
            *_TITLES_BY_SCRIPT,
            pytest.param("e\u0301" * 150, id="cut"),
            pytest.param("a - _ b", id="separators"),
        ],
    )
    def test_second_pass_returns_same_title(self, raw: str) -> None:
        first = validate_title(raw)
        assert validate_title(first) == first


class TestSanitizeLabel:
    """Label sanitization for frontmatter-safe values."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("claude-3.5", "claude-3.5", id="normal_label_unchanged"),
            pytest.param("test\x00tag", "testtag", id="strips_control_chars"),
            pytest.param("hello@world!", "helloworld", id="strips_unsafe_chars"),
            pytest.param(
                "my_tag.v2-beta", "my_tag.v2-beta", id="preserves_dots_hyphens_underscores"
            ),
            pytest.param("a" * 100, "a" * 50, id="enforces_max_length"),
            pytest.param("!@#$%", "", id="empty_after_strip_returns_empty"),
            pytest.param("", "", id="empty_string_returns_empty"),
            pytest.param("   ", "", id="whitespace_only_returns_empty"),
        ],
    )
    def test_sanitized_label(self, raw: str, expected: str) -> None:
        assert sanitize_label(raw) == expected

    def test_custom_max_length(self) -> None:
        assert sanitize_label("a" * 200, max_len=100) == "a" * 100

    @pytest.mark.parametrize("raw", _TITLES_BY_SCRIPT)
    def test_both_spellings_in_any_script_give_the_composed_label(self, raw: str) -> None:
        assert sanitize_label(raw) == raw
        assert sanitize_label(unicodedata.normalize("NFD", raw)) == raw

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("計\u200b画\u202e", "計画", id="invisible_characters"),
            pytest.param("\U0001f389 計画 \U0001f680", "計画", id="spaces_around_removed_emoji"),
            pytest.param("#\ufe0f\u20e3 top", "top", id="mark_whose_base_was_removed"),
            pytest.param("cafe\u200b\u0301", "café", id="pair_left_adjacent_by_a_removal"),
            pytest.param("\U0001f389\U0001f680", "", id="emoji_only"),
            pytest.param("a  b", "a  b", id="inner_spaces_kept"),
            pytest.param("计" * 49 + " 划划", "计" * 49, id="cut_that_lands_on_a_space"),
            pytest.param("e\u0301" * 50, "é" * 50, id="length_counted_after_composition"),
        ],
    )
    def test_cleaned_label_is_unchanged_by_a_second_pass(self, raw: str, expected: str) -> None:
        first = sanitize_label(raw)
        assert first == expected
        assert sanitize_label(first) == first


class TestSanitizeFreetext:
    """Free-text sanitization for markdown content."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("hello\nworld", "hello\nworld", id="preserves_newlines"),
            pytest.param("col1\tcol2", "col1\tcol2", id="preserves_tabs"),
            pytest.param("line\r\n", "line\r\n", id="preserves_carriage_return"),
            pytest.param("test\x00content", "testcontent", id="strips_null_bytes"),
            pytest.param("test\x1bcontent", "testcontent", id="strips_escape_chars"),
            pytest.param(
                "hello \U0001f30d world", "hello \U0001f30d world", id="unicode_preserved"
            ),
        ],
    )
    def test_sanitized_freetext(self, raw: str, expected: str) -> None:
        assert sanitize_freetext(raw) == expected

    def test_enforces_max_length(self) -> None:
        result = sanitize_freetext("a" * 2_000_000)
        assert len(result) == 1_000_000

    def test_custom_max_length(self) -> None:
        result = sanitize_freetext("a" * 1000, max_len=500)
        assert len(result) == 500


_OVER_LIMIT = "a" * (MAX_MSG_CHARS + 1)
_TRUNCATED_OVER_LIMIT = "a" * (MAX_MSG_CHARS - len(MSG_TRUNCATION_MARKER)) + MSG_TRUNCATION_MARKER

_SYNCED_MESSAGE_CASES = [
    pytest.param("hello world", "hello world", False, id="under_limit_unchanged"),
    pytest.param("a" * MAX_MSG_CHARS, "a" * MAX_MSG_CHARS, False, id="at_limit_unchanged"),
    pytest.param(_OVER_LIMIT, _TRUNCATED_OVER_LIMIT, True, id="limit_plus_one_truncated"),
    pytest.param("a\x00b\x1bc\x7fd\n", "abcd\n", False, id="control_chars_stripped"),
    pytest.param("hi \ud800 there \udfff", "hi \ufffd there \ufffd", False, id="lone_surrogate"),
    pytest.param(
        "\U0001f600" * MAX_MSG_CHARS,
        "\U0001f600" * MAX_MSG_CHARS,
        False,
        id="astral_counts_as_one_code_point",
    ),
]


class TestTruncateSyncedMessage:
    """Sanitize, surrogate-repair and cut synced message text."""

    @pytest.mark.parametrize(("raw", "expected", "expected_cut"), _SYNCED_MESSAGE_CASES)
    def test_cleans_and_cuts(self, raw: str, expected: str, expected_cut: bool) -> None:
        text, was_truncated = truncate_synced_message(raw)

        text.encode("utf-8")
        assert text == expected
        assert was_truncated is expected_cut
        assert len(text) <= MAX_MSG_CHARS
        if expected_cut:
            assert text.endswith(MSG_TRUNCATION_MARKER)

    @pytest.mark.parametrize(("raw", "expected", "expected_cut"), _SYNCED_MESSAGE_CASES)
    def test_second_pass_returns_same_text(
        self, raw: str, expected: str, expected_cut: bool
    ) -> None:
        first, _ = truncate_synced_message(raw)

        second, second_cut = truncate_synced_message(first)

        assert second == first
        assert second_cut is False

    @pytest.mark.parametrize(
        "name", ["MAX_MSG_CHARS", "MAX_ENTRY_CONTENT_CHARS", "MAX_ENTRY_REASONING_CHARS"]
    )
    def test_tool_layer_reexports_the_same_cap(self, name: str) -> None:
        assert getattr(gubbi.tools.constants, name) is getattr(gubbi.constants, name)


class TestCleanCappedText:
    """Text that is rejected, never cut, when it is over its cap."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("", "", id="empty"),
            pytest.param("x" * 10, "x" * 10, id="exactly_at_cap"),
            pytest.param("\U0001f600" * 10, "\U0001f600" * 10, id="cap_counts_characters"),
            pytest.param("a\x00\tb\nc", "a\tb\nc", id="control_characters_removed"),
            pytest.param("a\ud83db\udc00", "a\ufffdb\ufffd", id="lone_surrogates_replaced"),
        ],
    )
    def test_returns_cleaned_text(self, raw: str, expected: str) -> None:
        assert clean_capped_text("content", raw, 10) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param("x" * 11, id="one_over"),
            pytest.param("\x00" * 11, id="over_only_before_cleaning"),
        ],
    )
    def test_rejects_raw_text_over_the_cap(self, raw: str) -> None:
        with pytest.raises(ValueError, match=r"^reasoning exceeds 10 characters$"):
            clean_capped_text("reasoning", raw, 10)

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param('<parameter name="x">', id="plain"),
            pytest.param("</para\x00meter>", id="visible_only_after_cleaning"),
        ],
    )
    def test_rejects_tool_call_syntax(self, raw: str) -> None:
        with pytest.raises(ValueError, match="unparsed tool-call syntax"):
            clean_capped_text("content", raw, 100)


class TestCleanTags:
    """Tag lists: labels are cleaned, and the ones left empty are counted."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param([], ([], 0), id="empty_list"),
            pytest.param(["a!", "\u0939\u093f"], (["a", "\u0939\u093f"], 0), id="all_kept"),
            pytest.param(["!!", "work", "\ud800"], (["work"], 2), id="some_dropped"),
        ],
    )
    def test_cleans_and_counts_dropped(
        self, raw: list[str], expected: tuple[list[str], int]
    ) -> None:
        assert clean_tags(raw) == expected


class TestSlugify:
    """Title to filename slug conversion."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("Q3 Planning Session", "q3-planning-session", id="basic"),
            pytest.param(
                "Release v2.0 \u2014 Launch Day #1", "release-v2-0-launch-day-1", id="special_chars"
            ),
            pytest.param("a   b   c", "a-b-c", id="multiple_spaces"),
            pytest.param("  hello world  ", "hello-world", id="strips_edges"),
        ],
    )
    def test_slugify(self, raw: str, expected: str) -> None:
        assert slugify(raw) == expected

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("Été à Paris", "été-à-paris", id="accented_latin"),
            pytest.param("ガーデンの 計画", "ガーデンの-計画", id="japanese"),
            pytest.param("हिन्दी बात", "हिन्दी-बात", id="hindi_keeps_marks"),
        ],
    )
    def test_keeps_letters_of_any_script(self, raw: str, expected: str) -> None:
        assert slugify(raw) == expected

    @pytest.mark.parametrize("raw", _TITLES_BY_SCRIPT)
    def test_both_spellings_give_the_same_non_empty_slug(self, raw: str) -> None:
        slug = slugify(raw)
        assert slug
        assert slugify(unicodedata.normalize("NFD", raw)) == slug

    @pytest.mark.parametrize(
        "raw",
        [
            *_TITLES_BY_SCRIPT,
            # Lowercase j with caron exists precomposed; the uppercase does not.
            pytest.param("J\u030c", id="composes_only_once_lowercased"),
            pytest.param("İstanbul", id="lowercases_to_two_characters"),
        ],
    )
    def test_slug_is_nfc_and_stable(self, raw: str) -> None:
        slug = slugify(raw)
        assert unicodedata.is_normalized("NFC", slug)
        assert slugify(slug) == slug


class TestHardenLLMTopicPath:
    """Validation + sanitization of LLM-sourced topic paths."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (None, None),
            ("", None),
            ("a" * 257, None),
            ("a" * 256, "a" * 256),
            ("work\x00/acme", "work/acme"),
            ("../etc/passwd", None),
            ("Work/Acme", "work/acme"),
            ("  work/acme  ", "work/acme"),
            ("\t\n\r", None),
            # Interior whitespace stripped (LLM-glitch tolerance).
            ("work / acme", "work/acme"),
            ("work\t/acme", "work/acme"),
            ("work \t/ \nacme", "work/acme"),
            # Unicode survives the ASCII-only strip and falls to validate_topic
            # which rejects non-ASCII via [a-z0-9-/] regex.
            ("work\u200b/acme", None),
        ],
    )
    def test_contract(self, raw: str | None, expected: str | None) -> None:
        assert harden_llm_topic_path(raw) == expected

    def test_custom_max_len(self) -> None:
        short_path = "a" * 10
        assert harden_llm_topic_path(short_path, max_len=5) is None
        assert harden_llm_topic_path(short_path, max_len=10) == short_path


class TestTagsMaxLen:
    """Pydantic input validation rejects tags exceeding 128 characters."""

    def test_conversation_accepts_128_char_tag(self) -> None:
        from gubbi.models.conversation import ConversationMeta

        long_ok = "a" * 128
        meta = ConversationMeta(title="t", topic="x", created="2025-01-01", updated="2025-01-01")
        meta.tags = [long_ok]
        assert meta.tags[-1] == long_ok

    def test_conversation_rejects_129_char_tag(self) -> None:
        from gubbi.models.conversation import ConversationMeta

        with pytest.raises(ValidationError):
            ConversationMeta(
                title="t",
                topic="x",
                created="2025-01-01",
                updated="2025-01-01",
                tags=["a" * 129],
            )

    def test_entry_accepts_128_char_tag(self) -> None:
        from gubbi.models.journal import Entry

        e = Entry(id=1, date="2025-01-01", content="hi")
        long_ok = "b" * 128
        e.tags = [long_ok]
        assert e.tags[-1] == long_ok

    def test_entry_rejects_129_char_tag(self) -> None:
        from gubbi.models.journal import Entry

        with pytest.raises(ValidationError):
            Entry(id=1, date="2025-01-01", content="hi", tags=["b" * 129])
