"""Input validation and sanitization utilities."""

import re
import unicodedata
from collections.abc import Iterable, Sequence
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from gubbi.constants import MAX_MSG_CHARS, MAX_TAGS, MAX_TITLE_CHARS, MSG_TRUNCATION_MARKER

__all__: list[str] = [
    "clean_capped_text",
    "clean_tags",
    "harden_llm_topic_path",
    "is_future_date",
    "local_today",
    "reject_tool_call_syntax",
    "sanitize_freetext",
    "sanitize_label",
    "slugify",
    "tag_labels",
    "truncate_synced_message",
    "truncate_with_marker",
    "validate_date",
    "validate_title",
    "validate_topic",
]

# Sanitization
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_freetext(value: str, max_len: int = 1_000_000) -> str:
    """Sanitize free-text content.

    Strips control characters (null bytes, escape codes, etc.) but
    preserves tabs, newlines, and carriage returns for markdown.
    """
    return _CONTROL_CHARS.sub("", value)[:max_len]


# Lone surrogates survive json.loads and Pydantic but make UTF-8 encoding
# (encryption, asyncpg) raise.
_LONE_SURROGATES = re.compile(r"[\ud800-\udfff]")


def _clean_text(value: str) -> str:
    """Return ``value`` without control characters and safe to encode as UTF-8."""
    return _LONE_SURROGATES.sub("\ufffd", sanitize_freetext(value))


def truncate_synced_message(text: str) -> tuple[str, bool]:
    """Sanitize a synced message and cut it to MAX_MSG_CHARS with a visible marker.

    Returns the cleaned text and whether it was cut. Idempotent: a cut result is
    exactly MAX_MSG_CHARS long, so a second pass returns it unchanged.
    """
    cleaned = _clean_text(text)
    if len(cleaned) <= MAX_MSG_CHARS:
        return cleaned, False
    keep = MAX_MSG_CHARS - len(MSG_TRUNCATION_MARKER)
    return cleaned[:keep] + MSG_TRUNCATION_MARKER, True


_TOOL_CALL_PATTERNS = (
    re.compile(r"<parameter\s+name="),
    re.compile(r"</parameter>"),
    re.compile(r"<parameter\b"),
)


def reject_tool_call_syntax(text: str) -> None:
    """Raise ValueError if text contains unparsed tool-call XML fragments."""
    for pattern in _TOOL_CALL_PATTERNS:
        if pattern.search(text):
            raise ValueError(
                "Input contains unparsed tool-call syntax; "
                "client likely failed to emit a valid tool call."
            )


def clean_capped_text(field: str, value: str, cap: int) -> str:
    """Return ``value`` cleaned for storage; text over ``cap`` is rejected, never cut.

    The cap applies to the raw value, so the error matches the size the caller
    sent. A blank result is returned as is: what blank means is the caller's rule.

    Raises ValueError, with a message fit for the user, when ``value`` is over
    the cap or holds tool-call syntax.
    """
    if len(value) > cap:
        raise ValueError(f"{field} exceeds {cap} characters")
    cleaned = _clean_text(value)
    reject_tool_call_syntax(cleaned)
    return cleaned


# Bounds the per-character work and the cost of normalizing long runs of
# combining marks; far more raw text than any title or label needs.
_MAX_RAW_SHORT_TEXT_CHARS = 2_000

_TEXT_CATEGORIES = frozenset({"Lu", "Ll", "Lt", "Lm", "Lo", "Nd", "Mn", "Mc", "Me"})
# Code points that Unicode files as letters or marks but that render as nothing
# of their own. First those with the Default_Ignorable_Code_Point property:
# fillers, joiners and variation selectors. Then, without that property: the
# Brahmi number joiner, the hieroglyph mirror control and blanks, the Khitan
# filler and the Duployan letter selector.
_INVISIBLE_TEXT = re.compile(
    r"[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180d\u180f\u3164\ufe00-\ufe0f\uffa0"
    r"\U000e0100-\U000e01ef"
    r"\U0001107f\U00013440-\U00013442\U00016fe4\U0001bc9d]"
)


def _is_text_char(char: str) -> bool:
    """Return True for a visible letter, decimal digit or combining mark of any script."""
    return unicodedata.category(char) in _TEXT_CATEGORIES and not _INVISIBLE_TEXT.match(char)


def _is_combining_mark(char: str) -> bool:
    return unicodedata.category(char).startswith("M")


def _is_letter(char: str) -> bool:
    return char != "" and unicodedata.category(char).startswith("L")


# Commas and semicolons that separate list items, per script. The middle dot
# U+00B7 is not one of them: Catalan writes it inside words.
_LIST_SEPARATORS = frozenset(
    ",;"
    "\u055d"  # Armenian
    "\u060c\u061b\u204f\u2e41"  # Arabic, and the reversed forms used in Sindhi
    "\u07f8"  # N'Ko
    "\u1363\u1364"  # Ethiopic
    "\u1802\u1808"  # Mongolian, Manchu
    "\u3001\uff64\u30fb\uff65"  # ideographic comma and katakana middle dot, both widths
    "\uff0c\uff1b"  # full-width
    "\ufe10\ufe11\ufe14\ufe50\ufe51\ufe54"  # vertical and small forms
    "\ua4fe"  # Lisu
    "\ua60d"  # Vai
    "\ua6f5\ua6f6"  # Bamum
    "\U0001144d"  # Newa
    "\U00016e97"  # Medefaidrin
)
_SPACE_CATEGORIES = frozenset({"Zs", "Zl", "Zp"})
# Spaces that Unicode does not file under a space category.
_OTHER_SPACES = frozenset("\t\n\r\u1361")
# Stands for any separator while text is being cleaned.
_SEPARATOR = "\n"
_SPACE_RUN = re.compile(f"[ {_SEPARATOR}]+")

_ZWNJ = "\u200c"
_ZWJ = "\u200d"
_JOINERS = frozenset({_ZWNJ, _ZWJ})
_WITHOUT_JOINERS = str.maketrans("", "", _ZWNJ + _ZWJ)
_VIRAMA_COMBINING_CLASS = 9
# The viramas that can both show and join letters (Indic_Syllabic_Category
# "Virama"), with the script each belongs to. A joiner after one picks between
# the two forms; after any other vowel killer it changes nothing.
_SCRIPT_BY_VIRAMA = {
    "\u094d": "DEVANAGARI",
    "\u09cd": "BENGALI",
    "\u0a4d": "GURMUKHI",
    "\u0acd": "GUJARATI",
    "\u0b4d": "ORIYA",
    "\u0bcd": "TAMIL",
    "\u0c4d": "TELUGU",
    "\u0ccd": "KANNADA",
    "\u0d4d": "MALAYALAM",
    "\u0dca": "SINHALA",
    "\u1b44": "BALINESE",
    "\ua806": "SYLOTI NAGRI",
    "\ua8c4": "SAURASHTRA",
    "\ua9c0": "JAVANESE",
    "\U00011046": "BRAHMI",
    "\U000110b9": "KAITHI",
    "\U000111c0": "SHARADA",
    "\U00011235": "KHOJKI",
    "\U0001134d": "GRANTHA",
    "\U00011442": "NEWA",
    "\U000114c2": "TIRHUTA",
    "\U000115bf": "SIDDHAM",
    "\U0001163f": "MODI",
    "\U000116b6": "TAKRI",
    "\U00011839": "DOGRA",
    "\U000119e0": "NANDINAGARI",
    "\U00011c3f": "BHAIKSUKI",
}
_BENGALI_RA = "\u09b0"
_BENGALI_VIRAMA = "\u09cd"
_MALAYALAM_VIRAMA = "\u0d4d"
# Consonant to the single letter that replaces consonant + virama + ZWJ.
_MALAYALAM_CHILLUS = {
    "\u0d23": "\u0d7a",
    "\u0d28": "\u0d7b",
    "\u0d30": "\u0d7c",
    "\u0d32": "\u0d7d",
    "\u0d33": "\u0d7e",
}
_LEGACY_CHILLU = re.compile(f"([{''.join(_MALAYALAM_CHILLUS)}]){_MALAYALAM_VIRAMA}{_ZWJ}")
# Tibetan writes this dot between the syllables of one word.
_TSHEG = "\u0f0b"
_NON_BREAKING_TSHEG = "\u0f0c"


def _replace_legacy_chillus(text: str) -> str:
    return _LEGACY_CHILLU.sub(lambda match: _MALAYALAM_CHILLUS[match[1]], text)


def _is_separator(char: str) -> bool:
    return char != " " and (
        char in _LIST_SEPARATORS
        or char in _OTHER_SPACES
        or unicodedata.category(char) in _SPACE_CATEGORIES
    )


def _is_letter_of(script: str, char: str) -> bool:
    return char != "" and unicodedata.name(char, "").startswith(f"{script} LETTER")


def _strip_short_text(value: str, *, punctuation: str) -> str:
    """Keep text characters, joiners, tshegs, spaces and ``punctuation``, without edge spaces.

    A separator becomes a space unless a space already stands beside it. A
    combining mark left at the start or after a space has lost its base
    character (the keycap mark of an emoji, for example) and is dropped too.
    """
    kept: list[str] = []
    for raw_char in value:
        char = _TSHEG if raw_char == _NON_BREAKING_TSHEG else raw_char
        if _is_separator(char):
            kept.append(_SEPARATOR)
            continue
        is_attached = char in _JOINERS or char == _TSHEG
        if not (is_attached or char == " " or char in punctuation or _is_text_char(char)):
            continue
        if (is_attached or _is_combining_mark(char)) and (
            not kept or kept[-1] in (" ", _SEPARATOR, _TSHEG)
        ):
            continue
        kept.append(char)
    spaced = _SPACE_RUN.sub(lambda run: " " * max(1, run.group().count(" ")), "".join(kept))
    return spaced.strip(" ")


# Code points that are drawn as part of the character before them, besides the
# combining marks: joiners, Thai and Lao vowel am, Hangul vowels and finals,
# half-width kana voicing, emoji skin tones and emoji tags.
_ATTACHED_TO_PREVIOUS = re.compile(
    r"[\u200c\u200d\u0e33\u0eb3\u1160-\u11ff\ud7b0-\ud7ff\uff9e\uff9f"
    r"\U0001f3fb-\U0001f3ff\U000e0020-\U000e007f]"
)


def _is_flag_letter(char: str) -> bool:
    """Return True for a regional indicator; a flag is a pair of them."""
    return "\U0001f1e6" <= char <= "\U0001f1ff"


def _is_inside_character(text: str, index: int) -> bool:
    """Return True when a cut at ``index`` parts what a reader sees as one character."""
    before, after = text[index - 1 : index], text[index : index + 1]
    if not before or not after:
        return False
    if _is_combining_mark(after) or _ATTACHED_TO_PREVIOUS.match(after) or before == _ZWJ:
        return True
    if unicodedata.combining(before) == _VIRAMA_COMBINING_CLASS and _is_letter(after):
        return True
    if not _is_flag_letter(after):
        return False
    run_start = index
    while run_start > 0 and _is_flag_letter(text[run_start - 1]):
        run_start -= 1
    return (index - run_start) % 2 == 1


def truncate_with_marker(text: str, cap: int) -> str:
    """Return ``text``, cut to at most ``cap`` characters with a visible marker if longer.

    The cut falls between two characters as a reader sees them, so an accent,
    a conjunct or a joined emoji is kept whole or left out.
    """
    if len(text) <= cap:
        return text
    end = cap - len(MSG_TRUNCATION_MARKER)
    while _is_inside_character(text, end):
        end -= 1
    return text[:end] + MSG_TRUNCATION_MARKER


def _nearest_bases(chars: Iterable[str]) -> list[str]:
    """Return, per position, the last character before it that is no mark or joiner."""
    bases: list[str] = []
    base = ""
    for char in chars:
        bases.append(base)
        if char not in _JOINERS and not _is_combining_mark(char):
            base = char
    return bases


def _is_joiner_spelling(joiner: str, before: str, after: str, bases: tuple[str, str]) -> bool:
    """Return True where a joiner changes how a word is written.

    ``before`` is the character before it and ``after`` the two that follow;
    ``bases`` are the nearest characters on each side that are not marks.
    """
    if script := _SCRIPT_BY_VIRAMA.get(before):
        return _is_letter_of(script, bases[0]) and _is_letter_of(script, after[:1])
    if joiner == _ZWNJ:
        return all(_is_letter_of("ARABIC", base) for base in bases)
    # Bengali ra + ya-phalaa: without the joiner the ra is drawn as a reph.
    return (
        before == _BENGALI_RA
        and after[:1] == _BENGALI_VIRAMA
        and _is_letter_of("BENGALI", after[1:2])
    )


def _drop_stranded_characters(text: str) -> str:
    """Remove each joiner that changes no spelling and each tsheg not inside a word."""
    bases_before = _nearest_bases(text)
    bases_after = _nearest_bases(reversed(text))[::-1]
    bare = text.translate(_WITHOUT_JOINERS)
    bare_index = 0
    kept: list[str] = []
    has_joiner_since_base = False
    for index, char in enumerate(text):
        bases = (bases_before[index], bases_after[index])
        if char in _JOINERS:
            before = "".join(kept[-1:])
            after = bare[bare_index : bare_index + 2]
            if has_joiner_since_base or not _is_joiner_spelling(char, before, after, bases):
                continue
            has_joiner_since_base = True
            kept.append(char)
            continue
        bare_index += 1
        if char == _TSHEG and not all(base and _is_text_char(base) for base in bases):
            continue
        if not _is_combining_mark(char):
            has_joiner_since_base = False
        kept.append(char)
    return "".join(kept)


def _clean_short_text(value: str, *, punctuation: str) -> str:
    """Return ``value`` in NFC, reduced to the characters a title or label may hold."""
    # NFC on both sides of the strip: before, so that both spellings of a
    # character are kept or removed together; after, because a removal can
    # leave a pair that composes. Repeated until stable, because composing or
    # reordering marks can strand a joiner. Only the first pass can replace a
    # character without shortening the text, so the loop ends.
    cleaned = unicodedata.normalize("NFC", value[:_MAX_RAW_SHORT_TEXT_CHARS])
    while True:
        stripped = _strip_short_text(cleaned, punctuation=punctuation)
        reduced = _drop_stranded_characters(_replace_legacy_chillus(stripped))
        composed = unicodedata.normalize("NFC", reduced)
        if composed == cleaned:
            return composed
        cleaned = composed


def sanitize_label(value: str, max_len: int = 50) -> str:
    """Sanitize a short label (source, tag, topic title).

    Keeps letters, decimal digits and combining marks of any script plus space,
    dot, underscore and hyphen, plus the joiners and tshegs a spelling needs.
    Turns other spaces and list commas into a space; removes everything else.
    The result is NFC, at most ``max_len`` characters, has no edge spaces, and
    is unchanged by a second pass. Returns an empty string if nothing remains.
    """
    label = _clean_short_text(value, punctuation="._-")
    # Cleaned again because the cut can strand a space or a joiner.
    return label if len(label) <= max_len else _clean_short_text(label[:max_len], punctuation="._-")


_MAX_TAG_CHARS = 50
# No NFC character decomposes to more than four code points, so a full-length
# tag fits in any equivalent spelling.
_MAX_RAW_TAG_CHARS = 4 * _MAX_TAG_CHARS


def tag_labels(tags: Sequence[str]) -> list[str]:
    """Return each tag as a stored tag is spelled, "" where nothing is left of it.

    Raises ValueError, with a message fit for the user, when there are more
    than MAX_TAGS tags. Only the start of a very long tag is read.
    """
    if len(tags) > MAX_TAGS:
        raise ValueError(f"Too many tags: max {MAX_TAGS}, got {len(tags)}")
    return [sanitize_label(tag[:_MAX_RAW_TAG_CHARS], max_len=_MAX_TAG_CHARS) for tag in tags]


def clean_tags(tags: Sequence[str]) -> tuple[list[str], int]:
    """Return the tags as they are stored, and how many were dropped as empty.

    Raises ValueError when there are too many, as ``tag_labels`` does.
    """
    cleaned = [label for label in tag_labels(tags) if label]
    return cleaned, len(tags) - len(cleaned)


# Validation patterns
# Matches 1-2 level paths: "work", "work/acme", "hobbies/my-project"
# Prevents path traversal, requires lowercase alphanumeric with hyphens
TOPIC_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*(?:/[a-z0-9]+(?:-[a-z0-9]+)*)?$")
# Date format: YYYY-MM-DD
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_topic(value: str) -> str:
    """Validate topic path. Prevents path traversal. Auto-lowercases input.

    Valid: 'work/acme', 'hobbies', 'projects/my-app', 'Work/Acme' (lowercased)
    Invalid: '../etc/passwd', '/absolute', 'a/b/c/d'
    """
    value = value.lower()
    if not TOPIC_PATTERN.match(value):
        msg = (
            f"Invalid topic '{value}'. Must be 1-2 levels of "
            "lowercase alphanumeric with hyphens (e.g. 'work/acme')."
        )
        raise ValueError(msg)
    return value


def harden_llm_topic_path(raw: str | None, *, max_len: int = 256) -> str | None:
    """Validate + sanitize a topic_path from an LLM or untrusted source.

    Pipeline:
      1. Empty / None / over max_len  -> None
      2. Strip ALL ASCII whitespace + control chars (NUL through space + DEL)
      3. Empty after step 2          -> None
      4. validate_topic(...)         -> raises ValueError -> None
      5. Otherwise                   -> the validated path

    Use when the topic_path is NOT user-typed (LLM categorization,
    webhook payloads, batch imports). User-typed input goes through
    ``validate_topic`` directly. The max_len guard here is defense-in-depth
    for untrusted ingestion paths; validate_topic remains the canonical
    syntax validator.
    """
    # Step 1: reject empty / None / oversize early
    if not raw or len(raw) > max_len:
        return None

    # Step 2: strip all ASCII whitespace + control chars before validation.
    # LLMs commonly emit trailing newlines, inadvertent spaces, or interior
    # tabs; strip them defensively rather than rejecting an otherwise-valid
    # path. Anything else non-conforming (Unicode punctuation, smart quotes,
    # em-dashes, underscores, non-ASCII letters) flows through to
    # validate_topic which rejects via regex.
    # \x00-\x20 covers control range 0-31 plus space (32); \x7f is DEL.
    cleaned = re.sub(r"[\x00-\x20\x7f]", "", raw)

    # Step 3: reject empty after sanitization
    if not cleaned:
        return None

    # Step 4-5: delegate to canonical validator; convert exception to None
    try:
        return validate_topic(cleaned)
    except ValueError:
        return None


def validate_title(value: str) -> str:
    """Sanitize and validate a conversation or topic title.

    Keeps letters, decimal digits and combining marks of any script plus space,
    hyphen and underscore, plus the joiners and tshegs a spelling needs. Turns
    other spaces and list commas into a space; removes everything else. The
    result is NFC, 1-100 characters, and starts with a letter or digit.
    """
    value = re.sub(r" {2,}", " ", _clean_short_text(value, punctuation="_-"))
    if len(value) > MAX_TITLE_CHARS:
        value = _clean_short_text(value[:MAX_TITLE_CHARS].rstrip(" _-"), punctuation="_-")
    if not value or not _is_text_char(value[0]) or not _is_text_char(value[-1]):
        msg = (
            "Title could not be sanitized to a valid value. "
            "Use letters and digits with spaces, hyphens, or underscores."
        )
        raise ValueError(msg)
    return value


def validate_date(value: str) -> str:
    """Validate date string as YYYY-MM-DD.

    Also checks that the date is a real calendar date
    (rejects 2024-13-01 or 2024-02-30).
    """
    if not DATE_PATTERN.match(value):
        msg = f"Invalid date '{value}'. Must be YYYY-MM-DD format."
        raise ValueError(msg)
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        msg = f"Invalid calendar date '{value}'."
        raise ValueError(msg) from None
    return value


def local_today(timezone: str = "UTC") -> str:
    """Return today's date in the given IANA timezone as YYYY-MM-DD.

    Falls back to UTC if the timezone string is invalid.
    """
    try:
        tz = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, KeyError):
        tz = ZoneInfo("UTC")
    return datetime.now(tz).date().isoformat()


def is_future_date(value: str, timezone: str = "UTC") -> bool:
    """Return True if the YYYY-MM-DD string is after today in the given timezone."""
    try:
        tz = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, KeyError):
        tz = ZoneInfo("UTC")
    today = datetime.now(tz).date()
    return datetime.strptime(value, "%Y-%m-%d").date() > today


def slugify(text: str) -> str:
    """Convert text to a lowercase NFC slug: letters, digits and marks joined by hyphens.

    Joiners are left out, so a title typed with or without them has one slug.
    """
    composed = _replace_legacy_chillus(unicodedata.normalize("NFC", text))
    # Lowercasing or leaving out a joiner can leave a pair that composes, so
    # normalize again after both.
    lowered = unicodedata.normalize("NFC", composed.translate(_WITHOUT_JOINERS).lower())
    separated = "".join(char if _is_text_char(char) else "-" for char in lowered)
    return re.sub(r"-{2,}", "-", separated).strip("-")
