"""Tests for input validation, sanitization, and path traversal prevention."""

import timeit
import unicodedata
from collections.abc import Callable, Iterator, Sequence

import pytest
from pydantic import ValidationError

import gubbi.constants
import gubbi.tools.constants
from gubbi.constants import MAX_MSG_CHARS, MAX_TAGS, MSG_TRUNCATION_MARKER
from gubbi.validation import (
    clean_capped_text,
    clean_tags,
    harden_llm_topic_path,
    sanitize_freetext,
    sanitize_label,
    slugify,
    tag_labels,
    truncate_synced_message,
    truncate_with_marker,
    validate_title,
    validate_topic,
)

# One title per script. Each is already NFC and holds only title characters.
_TITLES_BY_SCRIPT = [
    pytest.param("Garden plan 2025", id="english"),
    pytest.param("Reunión del año en Málaga", id="spanish"),
    pytest.param("Größe der Straße in Köln", id="german_sharp_s_and_umlauts"),
    pytest.param("Мой новый дневник", id="russian_short_i"),
    pytest.param("花园计划", id="chinese"),
    pytest.param("Résumé über Straße", id="accented_latin"),
    pytest.param("Tiếng Việt", id="stacked_accents"),
    pytest.param("हिन्दी बातचीत", id="hindi"),
    pytest.param("ประชุมที่บ้าน", id="thai"),
    pytest.param("اجتماعٌ ٣", id="arabic_with_vowel_mark_and_digit"),
    pytest.param("ガーデンの計画 2025", id="japanese"),
    pytest.param("한국어", id="korean"),
]

# A separator between two words, per script, and the text with one plain space there.
_SEPARATED_WORDS = [
    pytest.param("work,home", "work home", id="english_comma"),
    pytest.param("work;home", "work home", id="english_semicolon"),
    pytest.param("1,000 users", "1 000 users", id="comma_inside_a_number"),
    pytest.param("2024,2025", "2024 2025", id="comma_between_years"),
    pytest.param("ideas,¿qué más?", "ideas qué más", id="spanish_comma"),
    pytest.param("Größe,Maß", "Größe Maß", id="german_comma"),
    pytest.param("мой,твой", "мой твой", id="russian_comma"),
    pytest.param("work\thome", "work home", id="tab"),
    pytest.param("work\nhome", "work home", id="line_feed"),
    pytest.param("work\rhome", "work home", id="carriage_return"),
    pytest.param("work\u00a0home", "work home", id="no_break_space"),
    pytest.param("work\u2028home", "work home", id="line_separator"),
    pytest.param("work\u2029home", "work home", id="paragraph_separator"),
    pytest.param("計画\u3000会議", "計画 会議", id="japanese_ideographic_space"),
    pytest.param("計画\u3001会議", "計画 会議", id="japanese_ideographic_comma"),
    pytest.param("計画\uff64会議", "計画 会議", id="japanese_half_width_comma"),
    pytest.param("ガーデン\u30fb計画", "ガーデン 計画", id="japanese_middle_dot"),
    pytest.param("ガーデン\uff65計画", "ガーデン 計画", id="japanese_half_width_middle_dot"),
    pytest.param("工作\uff0c家庭", "工作 家庭", id="chinese_full_width_comma"),
    pytest.param("工作\uff1b家庭", "工作 家庭", id="chinese_full_width_semicolon"),
    pytest.param("工作\ufe50家庭", "工作 家庭", id="chinese_small_comma"),
    pytest.param("工作\ufe51家庭", "工作 家庭", id="chinese_small_ideographic_comma"),
    pytest.param("工作\ufe54家庭", "工作 家庭", id="chinese_small_semicolon"),
    pytest.param("工作\ufe10家庭", "工作 家庭", id="chinese_vertical_comma"),
    pytest.param("工作\ufe11家庭", "工作 家庭", id="chinese_vertical_ideographic_comma"),
    pytest.param("工作\ufe14家庭", "工作 家庭", id="chinese_vertical_semicolon"),
    pytest.param("عمل\u060cبيت", "عمل بيت", id="arabic_comma"),
    pytest.param("عمل\u061bبيت", "عمل بيت", id="arabic_semicolon"),
    pytest.param("کار\u060cخانه", "کار خانه", id="persian_comma"),
    pytest.param("کام\u060cگھر", "کام گھر", id="urdu_comma"),
    pytest.param("ڪم\u2e41گھر", "ڪم گھر", id="sindhi_reversed_comma"),
    pytest.param("ڪم\u204fگھر", "ڪم گھر", id="sindhi_reversed_semicolon"),
    pytest.param("काम,घर", "काम घर", id="hindi_comma"),
    pytest.param("වැඩ,ගෙදර", "වැඩ ගෙදර", id="sinhala_comma"),
    pytest.param("งาน,บ้าน", "งาน บ้าน", id="thai_comma"),
    pytest.param("\u0561\u055d\u0562", "\u0561 \u0562", id="armenian_comma"),
    pytest.param("\u07ca\u07f8\u07cb", "\u07ca \u07cb", id="nko_comma"),
    pytest.param("\u1230\u1361\u1208", "\u1230 \u1208", id="ethiopic_wordspace"),
    pytest.param("\u1230\u1363\u1208", "\u1230 \u1208", id="ethiopic_comma"),
    pytest.param("\u1230\u1364\u1208", "\u1230 \u1208", id="ethiopic_semicolon"),
    pytest.param("\u1820\u1802\u1821", "\u1820 \u1821", id="mongolian_comma"),
    pytest.param("\u1820\u1808\u1821", "\u1820 \u1821", id="mongolian_manchu_comma"),
    pytest.param("\ua4d0\ua4fe\ua4d1", "\ua4d0 \ua4d1", id="lisu_comma"),
    pytest.param("\ua500\ua60d\ua501", "\ua500 \ua501", id="vai_comma"),
    pytest.param("\ua6a0\ua6f5\ua6a1", "\ua6a0 \ua6a1", id="bamum_comma"),
    pytest.param("\ua6a0\ua6f6\ua6a1", "\ua6a0 \ua6a1", id="bamum_semicolon"),
    pytest.param("\U0001140e\U0001144d\U0001140f", "\U0001140e \U0001140f", id="newa_comma"),
    pytest.param("\U00016e40\U00016e97\U00016e41", "\U00016e40 \U00016e41", id="medefaidrin_comma"),
]

# The Tibetan dot between syllables stays inside a word and goes everywhere else.
_TSHEG_CASES = [
    pytest.param("བཀྲ\u0f0bཤིས", "བཀྲ\u0f0bཤིས", id="tibetan_between_syllables"),
    pytest.param("བཀྲ\u0f0cཤིས", "བཀྲ\u0f0bཤིས", id="tibetan_non_breaking_form"),
    pytest.param("ལོ\u0f0b༢༠", "ལོ\u0f0b༢༠", id="tibetan_before_a_digit"),
    pytest.param("ཀ\u0f0b\u0f0bཁ", "ཀ\u0f0bཁ", id="tibetan_run_of_dots"),
    pytest.param("\u0f0bབཀྲ\u0f0bཤིས\u0f0b", "བཀྲ\u0f0bཤིས", id="tibetan_at_both_ends"),
    pytest.param("ཤིས\u0f0b བདེ", "ཤིས བདེ", id="tibetan_before_a_space"),
    pytest.param("ང\u0f0b\u0f0d བདེ", "ང བདེ", id="tibetan_neighbor_removed"),
]

# Malayalam final letters typed in the older three-character way.
_LEGACY_CHILLUS = [
    pytest.param("അവന\u0d4d\u200d", "അവ\u0d7b", id="malayalam_n_at_the_end"),
    pytest.param("ആണ\u0d4d\u200dകുട്ടി", "ആ\u0d7aകുട്ടി", id="malayalam_nn_inside_a_word"),
    pytest.param("ചേര\u0d4d\u200dത്തല", "ചേ\u0d7cത്തല", id="malayalam_rr_inside_a_word"),
    pytest.param("പാല\u0d4d\u200d കട", "പാ\u0d7d കട", id="malayalam_l_before_a_space"),
    pytest.param("അവള\u0d4d\u200d", "അവ\u0d7e", id="malayalam_ll_at_the_end"),
]

# Words whose spelling needs an invisible joiner; every one is kept as typed.
_JOINER_SPELLINGS = [
    pytest.param("می\u200cخواهم", id="persian"),
    pytest.param("کتاب\u200cها", id="persian_plural"),
    pytest.param("می\u200cخواهم\u200cها", id="persian_two_in_one_word"),
    pytest.param("خوب\u200cصورت", id="urdu"),
    pytest.param("مُ\u200cخ", id="mark_before_the_joiner"),
    pytest.param("م\u200c\u064fخ", id="mark_after_the_joiner"),
    pytest.param("क्\u200cष", id="hindi_explicit_virama"),
    pytest.param("क्\u200dष", id="hindi_half_form"),
    pytest.param("ශ්\u200dරී ලංකා", id="sinhala"),
    pytest.param("র\u200d\u09cd\u09afাম", id="bengali_ya_phalaa_after_ra"),
    pytest.param("ক্\u200cষ", id="bengali_explicit_virama"),
    pytest.param("ന്\u200cമ", id="malayalam_explicit_virama"),
    pytest.param("ज\u093c्\u200dय", id="hindi_letter_with_a_dot"),
    pytest.param("\ua800\ua806\u200d\ua807", id="syloti_nagri"),
]

# A joiner that changes no spelling, and the text without it.
_STRAY_JOINERS = [
    pytest.param("wo\u200crk", "work", id="non_joiner_between_latin_letters"),
    pytest.param("wo\u200drk", "work", id="joiner_between_latin_letters"),
    pytest.param("計\u200c画", "計画", id="non_joiner_between_han_letters"),
    pytest.param("می\u200dخواهم", "میخواهم", id="joiner_between_arabic_letters"),
    pytest.param("می\u200cab", "میab", id="non_joiner_before_a_latin_letter"),
    pytest.param("ab\u200cمی", "abمی", id="non_joiner_after_a_latin_letter"),
    pytest.param("می\u200c٣", "می٣", id="non_joiner_before_a_digit"),
    pytest.param("क\u200cष", "कष", id="non_joiner_without_a_virama"),
    pytest.param("क\u200dष", "कष", id="joiner_without_a_virama"),
    pytest.param("क्\u200d३", "क्३", id="joiner_after_virama_before_a_digit"),
    pytest.param("\u200cمی", "می", id="at_the_start"),
    pytest.param("می\u200c", "می", id="at_the_end"),
    pytest.param("क्\u200d", "क्", id="after_virama_at_the_end"),
    pytest.param("می\u200c خواهم", "می خواهم", id="before_a_space"),
    pytest.param("می \u200cخواهم", "می خواهم", id="after_a_space"),
    pytest.param("می \u200c\u064fخ", "می خ", id="after_a_space_with_a_mark"),
    pytest.param("می\u200c\u060cخواهم", "می خواهم", id="before_a_separator"),
    pytest.param("می\u200c\U0001f389 خ", "می خ", id="next_to_a_removed_emoji"),
    pytest.param("a \U0001f468\u200d\U0001f4bb b", "a  b", id="in_an_emoji_sequence"),
    pytest.param("می\u200c\u200cخواهم", "می\u200cخواهم", id="second_of_two"),
    pytest.param("می\u200c\u064f\u200cخ", "می\u200c\u064fخ", id="second_around_a_mark"),
    pytest.param("می\u200c\u200bخ", "می\u200cخ", id="only_the_removed_neighbor_goes"),
    pytest.param("a्\u200db", "a्b", id="joiner_after_virama_between_latin_letters"),
    pytest.param("a्\u200cष", "a्ष", id="after_virama_on_a_latin_letter"),
    pytest.param("क्\u200db", "क्b", id="after_virama_before_a_latin_letter"),
    pytest.param("क्\u200dক", "क्ক", id="after_virama_before_another_indic_script"),
    pytest.param("क\u09cd\u200dष", "क\u09cdष", id="after_virama_of_another_script"),
    pytest.param("ก\u0e3a\u200dข", "ก\u0e3aข", id="after_a_mark_that_never_joins"),
    pytest.param("র\u200d\u09cda", "র\u09cda", id="bengali_before_a_latin_letter"),
    pytest.param("ক\u200d\u09cd\u09af", "ক\u09cd\u09af", id="bengali_not_after_ra"),
    pytest.param("র\u200d\u09afক", "র\u09afক", id="bengali_without_a_virama"),
    pytest.param("র\u200d\u09cd", "র\u09cd", id="bengali_virama_at_the_end"),
    pytest.param("র\u200d\u09cd\u0964 ক", "র\u09cd ক", id="bengali_neighbor_removed"),
    pytest.param("ക\u0d4d\u200d", "ക\u0d4d", id="malayalam_k_has_no_legacy_form"),
    # The removed joiner lets the marks reorder, which parts the second from its virama.
    pytest.param("क\u0951\u200c्\u200dष", "क्\u0951ष", id="virama_moves_away"),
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
            pytest.param("\u1160", id="hangul_vowel_filler"),
            pytest.param("\U0001107f", id="brahmi_number_joiner"),
            pytest.param("\U00013440", id="hieroglyph_mirror_control"),
            pytest.param("\U00013441", id="hieroglyph_full_blank"),
            pytest.param("\U00013442", id="hieroglyph_half_blank"),
            pytest.param("\U00016fe4", id="khitan_filler"),
            pytest.param("\U0001bc9d", id="duployan_letter_selector"),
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

    @pytest.mark.parametrize(("raw", "expected"), _SEPARATED_WORDS)
    def test_separator_between_words_becomes_a_space(self, raw: str, expected: str) -> None:
        assert validate_title(raw) == expected

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            *_LEGACY_CHILLUS,
            *_TSHEG_CASES,
            pytest.param("¿Qué hacer mañana?", "Qué hacer mañana", id="spanish_opening_question"),
            pytest.param("¡Feliz año!", "Feliz año", id="spanish_opening_exclamation"),
            pytest.param(
                "ബ" * 99 + "ന\u0d4d\u200d", "ബ" * 99 + "\u0d7b", id="chillu_fits_the_limit"
            ),
        ],
    )
    def test_script_specific_spelling(self, raw: str, expected: str) -> None:
        title = validate_title(raw)
        assert title == expected
        assert validate_title(title) == title

    @pytest.mark.parametrize("raw", _JOINER_SPELLINGS)
    def test_keeps_a_joiner_that_changes_spelling(self, raw: str) -> None:
        assert validate_title(raw) == raw
        assert validate_title(unicodedata.normalize("NFD", raw)) == raw

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("ب" * 99 + "\u200cخ", "ب" * 99, id="cut_after_the_joiner"),
            pytest.param(
                "ক" * 98 + "র\u200d\u09cd\u09af", "ক" * 98 + "র", id="cut_after_a_bengali_joiner"
            ),
            pytest.param("ཀ" * 99 + "\u0f0bཁ", "ཀ" * 99, id="cut_after_a_tsheg"),
            pytest.param("ب" * 98 + "\u200c\u064fخ", "ب" * 98 + "\u064f", id="cut_after_a_mark"),
            pytest.param("क" * 98 + "्\u200dष", "क" * 98 + "्", id="cut_after_a_virama_joiner"),
            pytest.param(
                "ب" * 97 + "ا\u200c\u0653خ",
                "ب" * 97 + "\u0622",
                id="cut_leaves_a_pair_that_composes",
            ),
        ],
    )
    def test_cut_leaves_no_joiner_without_its_letter(self, raw: str, expected: str) -> None:
        title = validate_title(raw)
        assert title == expected
        assert validate_title(title) == title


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

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            *_SEPARATED_WORDS,
            *_STRAY_JOINERS,
            pytest.param("a, b", "a b", id="separator_before_a_space"),
            pytest.param("a ,b", "a b", id="separator_after_a_space"),
            pytest.param("a,\u3001\u3000b", "a b", id="run_of_separators"),
            pytest.param("a\r\nb", "a b", id="line_break_pair"),
            pytest.param("a,  b", "a  b", id="inner_run_of_spaces_after_a_separator"),
            pytest.param("\u3000,a;\u3001", "a", id="separators_at_both_ends"),
            pytest.param("a,\u0301b", "a b", id="mark_on_a_separator"),
            pytest.param("a:b's [c]", "abs c", id="other_punctuation_removed"),
            *_LEGACY_CHILLUS,
            *_TSHEG_CASES,
            pytest.param("\u1361\u1230\u1361", "\u1230", id="ethiopic_wordspace_at_both_ends"),
            pytest.param("ཀ" * 49 + "\u0f0bཁ", "ཀ" * 49, id="cut_after_a_tsheg"),
            pytest.param("ب" * 49 + "\u200cخ", "ب" * 49, id="cut_after_a_joiner"),
        ],
    )
    def test_separators_and_stray_joiners_are_cleaned_in_one_pass(
        self, raw: str, expected: str
    ) -> None:
        first = sanitize_label(raw)
        assert first == expected
        assert unicodedata.is_normalized("NFC", first)
        assert sanitize_label(first) == first
        assert sanitize_label(unicodedata.normalize("NFD", raw)) == expected

    @pytest.mark.parametrize("raw", _JOINER_SPELLINGS)
    def test_keeps_a_joiner_that_changes_spelling(self, raw: str) -> None:
        assert sanitize_label(raw) == raw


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


# A long run of flag letters, then flags that joiners tie to it.
_JOINED_FLAGS = (
    "Conversation saved: T\n\n" + "\U0001f1e6" * 600 + "\u200d\U0001f1e6\U0001f1e6" * 126
)


class TestTruncateWithMarker:
    """Text cut to a cap between two characters as a reader sees them."""

    @pytest.mark.parametrize("raw", ["", "a" * 30, "e\u0301" * 15])
    def test_text_within_the_cap_is_unchanged(self, raw: str) -> None:
        assert truncate_with_marker(raw, 30) == raw

    def test_longer_text_fills_the_cap_and_ends_in_the_marker(self) -> None:
        assert truncate_with_marker("a" * 31, 30) == "a" * 19 + MSG_TRUNCATION_MARKER

    @pytest.mark.parametrize(
        "character",
        [
            pytest.param("e\u0301", id="combining_mark"),
            pytest.param("e\u0323\u0301", id="two_combining_marks"),
            pytest.param("\u0939\u093f", id="hindi_vowel_sign"),
            pytest.param("\u0915\u094d\u0937", id="hindi_conjunct"),
            pytest.param("\u0915\u094d\u200d\u0937", id="hindi_half_form"),
            pytest.param("\u1112\u1161\u11ab", id="korean_in_separate_letters"),
            pytest.param("\u0e19\u0e49\u0e33", id="thai_vowel_am"),
            pytest.param("\uff76\uff9e", id="half_width_voiced_kana"),
            pytest.param("\u2764\ufe0f", id="emoji_with_variation_selector"),
            pytest.param("\U0001f44d\U0001f3fd", id="emoji_with_skin_tone"),
            pytest.param("\U0001f468\u200d\U0001f4bb", id="joined_emoji"),
            pytest.param("1\ufe0f\u20e3", id="keycap"),
            pytest.param("\U0001f1ef\U0001f1f5", id="flag"),
            pytest.param("\U0001f3f4\U000e0067\U000e007f", id="flag_of_a_region"),
        ],
    )
    def test_drops_a_character_the_cut_would_split(self, character: str) -> None:
        room = 30 - len(MSG_TRUNCATION_MARKER)
        for inside in range(1, len(character)):
            before = "a" * (room - inside)
            cut = truncate_with_marker(before + character + "b" * 30, 30)
            assert cut == before + MSG_TRUNCATION_MARKER

    def test_keeps_whole_flags_before_the_cut(self) -> None:
        flags = "\U0001f1ef\U0001f1f5" * 20
        assert truncate_with_marker(flags, 30) == flags[:18] + MSG_TRUNCATION_MARKER

    def test_steps_back_over_joined_flags_to_a_whole_flag(self) -> None:
        cut = truncate_with_marker(_JOINED_FLAGS, 1_000)
        assert cut == _JOINED_FLAGS[: 23 + 598] + MSG_TRUNCATION_MARKER

    def test_joined_flags_cost_about_as_much_as_other_joined_text(self) -> None:
        # Both cuts step back over hundreds of characters.
        joined = "a" + "\u200d" * (len(_JOINED_FLAGS) - 1)

        def seconds(text: str) -> float:
            return min(timeit.repeat(lambda: truncate_with_marker(text, 1_000), number=1, repeat=7))

        assert seconds(_JOINED_FLAGS) < 20 * seconds(joined)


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

    def test_accepts_a_list_at_the_limit(self) -> None:
        raw = [f"tag {number}" for number in range(MAX_TAGS)]
        assert clean_tags(raw) == (raw, 0)

    @pytest.mark.parametrize("clean", [clean_tags, tag_labels])
    def test_refuses_a_longer_list_without_reading_a_tag(
        self, clean: Callable[[Sequence[str]], object]
    ) -> None:
        class UnreadableTags(list[str]):
            def __iter__(self) -> Iterator[str]:
                raise AssertionError("a tag was read")

        with pytest.raises(ValueError, match=rf"^Too many tags: max {MAX_TAGS}, got 51$"):
            clean(UnreadableTags(["work"] * 51))

    def test_labels_keep_the_place_of_a_tag_with_nothing_left(self) -> None:
        assert tag_labels(["a!", "!!", "b"]) == ["a", "", "b"]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param(
                unicodedata.normalize("NFD", "\u1f82" * 50),
                ["\u1f82" * 50],
                id="full_label_in_its_longest_spelling",
            ),
            pytest.param("!" * 196 + "work", ["work"], id="padding_inside_the_raw_limit"),
            pytest.param("!" * 200 + "work", [], id="padding_past_the_raw_limit"),
        ],
    )
    def test_reads_a_bounded_part_of_each_tag(self, raw: str, expected: list[str]) -> None:
        assert clean_tags([raw])[0] == expected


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
            pytest.param("Garden Plan, 2025", "garden-plan-2025", id="english"),
            pytest.param("¿Qué hacer mañana?", "qué-hacer-mañana", id="spanish"),
            pytest.param("Größe der Straße", "größe-der-straße", id="german"),
            pytest.param("Gro\u0308\u00dfe", "größe", id="german_umlaut_as_two_characters"),
            pytest.param("Мой Дневник", "мой-дневник", id="russian"),
            pytest.param("Мои\u0306", "мой", id="russian_short_i_as_two_characters"),
            pytest.param("اجتماع\u060cعمل", "اجتماع-عمل", id="arabic"),
            pytest.param("工作\uff0c家庭", "工作-家庭", id="chinese"),
            pytest.param("1,000 users", "1-000-users", id="comma_inside_a_number"),
            pytest.param("\u1230\u1361\u1208", "\u1230-\u1208", id="ethiopic_wordspace"),
            pytest.param("བཀྲ\u0f0cཤིས\u0f0b", "བཀྲ-ཤིས", id="tibetan"),
            pytest.param("Été à Paris", "été-à-paris", id="accented_latin"),
            pytest.param("ガーデンの 計画", "ガーデンの-計画", id="japanese"),
            pytest.param("हिन्दी बात", "हिन्दी-बात", id="hindi_keeps_marks"),
        ],
    )
    def test_keeps_letters_of_any_script(self, raw: str, expected: str) -> None:
        assert slugify(raw) == expected

    @pytest.mark.parametrize(("legacy", "single_letter"), _LEGACY_CHILLUS)
    def test_both_malayalam_spellings_give_the_same_slug(
        self, legacy: str, single_letter: str
    ) -> None:
        assert slugify(legacy) == slugify(single_letter) == single_letter.replace(" ", "-")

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

    @pytest.mark.parametrize(
        "raw",
        [
            *_JOINER_SPELLINGS,
            pytest.param("ا\u200c\u0653ب", id="pair_composes_without_the_joiner"),
        ],
    )
    def test_joiner_makes_no_difference_to_the_slug(self, raw: str) -> None:
        without = raw.replace("\u200c", "").replace("\u200d", "")
        assert slugify(validate_title(raw)) == slugify(without)
        assert slugify(raw) == unicodedata.normalize("NFC", without).replace(" ", "-")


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
