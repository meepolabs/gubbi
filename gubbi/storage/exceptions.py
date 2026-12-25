"""Domain exceptions for the storage layer.

These are raised by storage methods to signal "not found" conditions.
Using dedicated exception classes (rather than built-in KeyError/IndexError)
prevents accidental masking of infrastructure errors -- e.g., a sqlite3.Row
dict access failure has the same type as a bare KeyError but a very different
meaning.
"""

__all__: list[str] = [
    "ConversationNotFoundError",
    "DatabaseUnavailable",
    "EntryNotFoundError",
    "EntryTextTooLongError",
    "TopicNotFoundError",
]


class TopicNotFoundError(LookupError):
    """Raised when a topic path does not exist in the database."""


class ConversationNotFoundError(LookupError):
    """Raised when a conversation ID or title/topic pair does not exist."""


class EntryNotFoundError(LookupError):
    """Raised when an entry ID does not exist or has been deleted."""


class EntryTextTooLongError(ValueError):
    """Raised when an update would leave an entry's text over its character cap.

    ``combined`` is True when the text joins what was stored with an addition.
    """

    def __init__(self, field: str, limit: int, *, combined: bool) -> None:
        self.field = field
        self.limit = limit
        self.combined = combined
        message = f"{field} exceeds {limit} characters"
        if combined:
            message += (
                " when combined with the existing text; "
                "shorten the addition or rewrite the field with mode='replace'"
            )
        super().__init__(message)


class DatabaseUnavailable(Exception):
    """Raised when the database is temporarily unreachable.

    Translated from async connectivity errors by the safe_acquire helper.
    The FastAPI app maps this to HTTP 503 with Retry-After: 5.
    """
