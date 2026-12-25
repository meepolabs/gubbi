"""Tool layer constants: limits, defaults, and allowed values for MCP tools."""

from typing import Final

from gubbi.constants import MAX_MSG_CHARS as MAX_MSG_CHARS

# Allowed message roles when saving conversations
KEEP_ROLES: Final = frozenset({"user", "assistant"})

# Per-entry content character cap -- applied pre-sanitization in journal_append_entry
# and journal_update_entry so we report the real input size, not the post-strip size.
# Tight cap because an entry "headline" should be scannable, not a wall of text.
MAX_ENTRY_CONTENT_CHARS: Final = 1_000

# Per-entry reasoning character cap -- larger than content because reasoning
# captures tradeoffs/context and is only loaded on full read.
MAX_ENTRY_REASONING_CHARS: Final = 5_000

# Briefing / context tool display limits
BRIEFING_MAX_TOPICS: Final = 20
BRIEFING_MAX_WEEK_ENTRIES: Final = 25
BRIEFING_KEY_FACTS_QUERY: Final = "user identity preferences habits goals current status"
BRIEFING_KEY_FACTS_COUNT: Final = 7

# Added to a briefing only when the journal is empty (no topics, no entries).
# Tells the calling model to offer to start the journal from what it already knows.
# The web onboarding prompt shares the same steps: change the two together.
BRIEFING_SEED_INSTRUCTIONS: Final = (
    "This journal is empty. Answer the user's message first, then offer in one line to start "
    "their journal from what you already know about them. If they decline or ignore the "
    "offer, drop it for this conversation. If they already asked you to start the journal, "
    "skip the offer and follow their message. Once they accept, work in this order:\n"
    "1. List what you already know about them from your memory, their profile and any past "
    "chats you can search. One fact per line, grouped under the topics you would use. Only "
    "what you really know: no guesses, and no passwords or other secrets. If you know "
    "nothing, say so.\n"
    "2. In the same message, ask them to correct, confirm or add to the list. Then ask at "
    "most 3 one-line questions about what it is missing, such as what they are working on "
    "now, what is coming up this month, who they mention most, or what they keep "
    're-explaining to AIs. Tell them they can say "skip" to pass on the questions and save '
    "the list as it is.\n"
    "3. Stop and wait for their reply. Do not create or save anything from the list before "
    "it.\n"
    "4. After they reply, create several topics named after their own projects, people and "
    "interests with journal_create_topic, and save each fact as its own entry with "
    "journal_append_entry. Set the date when you know the exact day; otherwise put what you "
    "know of the timing in the text. If there is nothing to save, save nothing.\n"
    '5. End with a count of the saves that worked: "N entries across M topics".'
)

# Upper-bound cap for journal_read_topic n parameter -- prevents loading entire journal into memory
MAX_READ_ENTRIES: Final = 20

# Default pagination / result limits for tool parameters
DEFAULT_ENTRIES_LIMIT: Final = 10
DEFAULT_SEARCH_LIMIT: Final = 10
DEFAULT_TOPICS_LIMIT: Final = 20
DEFAULT_CONVERSATIONS_LIMIT: Final = 20
DEFAULT_TIMELINE_LIMIT: Final = 20

# Upper-bound caps for unbounded list/search parameters
MAX_SEARCH_RESULTS: Final = 20
MAX_TOPICS_RESULTS: Final = 20
MAX_CONVERSATIONS_RESULTS: Final = 20
MAX_TIMELINE_ENTRIES: Final = 50
MAX_CONVERSATION_MESSAGES: Final = 100
DEFAULT_CONVERSATION_MESSAGES_LIMIT: Final = 20

# Search query input guard - truncate before FTS5 or embedding call
MAX_QUERY_LEN: Final = 2000

# Per-result content cap for search/context responses
MAX_SEARCH_CONTENT_CHARS: Final = 4096

# Batch size for reindex semantic embedding loop
REINDEX_BATCH_SIZE: Final = 100

# Maximum messages accepted per journal_save_conversation call
MAX_MESSAGES_PER_CONVERSATION: Final = 1000

# Truncation length for conversation summaries in list view
LIST_SUMMARY_PREVIEW_CHARS: Final = 400
