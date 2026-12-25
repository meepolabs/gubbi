"""Input validation and sanitization utilities."""

import re
import unicodedata
from collections.abc import Sequence
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from gubbi.constants import MAX_MSG_CHARS, MSG_TRUNCATION_MARKER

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
    "truncate_synced_message",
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


_MAX_TITLE_CHARS = 100
# Bounds the per-character work and the cost of normalizing long runs of
# combining marks; far more raw text than any title or label needs.
_MAX_RAW_SHORT_TEXT_CHARS = 2_000

_TEXT_CATEGORIES = frozenset({"Lu", "Ll", "Lt", "Lm", "Lo", "Nd", "Mn", "Mc", "Me"})
# Code points that Unicode files as letters or marks but that render as nothing
# (Default_Ignorable_Code_Point): fillers, joiners and variation selectors.
_INVISIBLE_TEXT = re.compile(
    r"[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180d\u180f\u3164\ufe00-\ufe0f\uffa0"
    r"\U000e0100-\U000e01ef]"
)


def _is_text_char(char: str) -> bool:
    """Return True for a visible letter, decimal digit or combining mark of any script."""
    return unicodedata.category(char) in _TEXT_CATEGORIES and not _INVISIBLE_TEXT.match(char)


def _is_combining_mark(char: str) -> bool:
    return unicodedata.category(char).startswith("M")


def _strip_short_text(value: str, *, punctuation: str) -> str:
    """Keep text characters, spaces and ``punctuation``, without edge spaces.

    A combining mark left at the start or after a space has lost its base
    character (the keycap mark of an emoji, for example) and is dropped too.
    """
    kept: list[str] = []
    for char in value:
        if char != " " and char not in punctuation and not _is_text_char(char):
            continue
        if not kept and char == " ":
            continue
        if (not kept or kept[-1] == " ") and _is_combining_mark(char):
            continue
        kept.append(char)
    return "".join(kept).rstrip(" ")


def _clean_short_text(value: str, *, punctuation: str) -> str:
    """Return the NFC form of ``value`` reduced by ``_strip_short_text``."""
    # NFC on both sides of the strip: before, so that both spellings of a
    # character are kept or removed together; after, because a removal can
    # leave a pair that composes.
    composed = unicodedata.normalize("NFC", value[:_MAX_RAW_SHORT_TEXT_CHARS])
    return unicodedata.normalize("NFC", _strip_short_text(composed, punctuation=punctuation))


def sanitize_label(value: str, max_len: int = 50) -> str:
    """Sanitize a short label (source, tag, topic title).

    Keeps letters, decimal digits and combining marks of any script plus space,
    dot, underscore and hyphen; removes everything else. The result is NFC, at
    most ``max_len`` characters, has no edge spaces, and is unchanged by a
    second pass. Returns an empty string if nothing remains.
    """
    return _clean_short_text(value, punctuation="._-")[:max_len].rstrip(" ")


def clean_tags(tags: Sequence[str]) -> tuple[list[str], int]:
    """Return the tags as they are stored, and how many were dropped as empty."""
    cleaned = [label for tag in tags if (label := sanitize_label(tag))]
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
    hyphen and underscore; removes everything else. The result is NFC, 1-100
    characters, and starts with a letter or digit.
    """
    value = re.sub(r" {2,}", " ", _clean_short_text(value, punctuation="_-"))
    if len(value) > _MAX_TITLE_CHARS:
        value = value[:_MAX_TITLE_CHARS].rstrip(" _-")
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
    """Convert text to a lowercase NFC slug: letters, digits and marks joined by hyphens."""
    # Lowercasing can leave a pair that composes, so normalize again after it.
    lowered = unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).lower())
    separated = "".join(char if _is_text_char(char) else "-" for char in lowered)
    return re.sub(r"-{2,}", "-", separated).strip("-")
