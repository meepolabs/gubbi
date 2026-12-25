"""Add conversations.kind and drop the unused conversations.json_path.

``kind`` marks a conversation row as a page. It is NULL for every other row,
and existing rows are not backfilled: a synced conversation is already
identified by ``platform_id``. The CHECK constraint
``conversations_kind_check`` allows only NULL, or ``'page'`` on a row without a
``platform_id``.

``json_path`` held the location of a JSON copy of a saved conversation. Nothing
reads or writes it any more. Dropping it discards the stored paths for good;
the conversations themselves are not affected, and no file is touched.

Locks: both ALTER TABLE statements take ACCESS EXCLUSIVE on ``conversations``,
which blocks every read and write of the table until the migration commits.
Neither rewrites the table. The added CHECK is validated by one scan of the
table, and that scan is the only step whose time grows with the row count.

Lock timeout: both directions wait at most 5 seconds for a lock, because while
the migration waits for a transaction already using the table, every later
query on the table queues behind it. The setting is ``SET LOCAL`` and is
deliberately not reset, so it also covers Alembic's version-row update, and it
ends with the transaction. Alembic runs all pending revisions in one
transaction here, so it also applies to any revision run after this one in the
same command, and a failure rolls back every revision of that command. There
is no statement timeout: the scan ends by itself, and a rerun after a
cancelled scan would have to repeat all of it.

When the lock timeout fires, the log shows "canceling statement due to lock
timeout", the migration rolls back, and the database stays at the revision it
had before the command. The new container exits before its server starts. A
previous version that is still running keeps serving: its queries on the table
wait until the migration gives up, then proceed. A container restart policy
reruns the migration by itself; without one, rerun the deploy. If it keeps
failing, end the transaction that holds the table first.

Deploy order: this revision must not run before a version that no longer names
``json_path`` is ready to take over. The previous version keeps working against
this schema except for saving a conversation by title, which fails with an
undefined-column error and stores nothing, from the commit of this migration
until the new version takes the traffic. Reads and conversation sync do not
name the column and are not affected.

The downgrade restores ``json_path`` as an empty nullable column: the old
values are gone. It also drops ``kind``, so pages stay as rows but lose their
label, and upgrading again does not bring the label back. To return to the
previous version, run this downgrade with the current version first: the
previous one does not know this revision and its migration step fails.

The column inherits the table's row-level security and grants. No statement
uses IF [NOT] EXISTS, so a schema that drifted from this chain fails the
migration and rolls back instead of being recorded as migrated.
"""

from alembic import op

# revision identifiers, used by Alembic.
revision = "0008_conversation_kind"
down_revision = "0007_continued_threads"
branch_labels = None
depends_on = None

_SET_LOCK_TIMEOUT = "SET LOCAL lock_timeout = '5s'"

_ADD_KIND = (
    "ALTER TABLE public.conversations "
    "ADD COLUMN kind text, "
    "ADD CONSTRAINT conversations_kind_check "
    "CHECK (kind IS NULL OR (kind = 'page' AND platform_id IS NULL))"
)

_DROP_KIND = (
    "ALTER TABLE public.conversations DROP CONSTRAINT conversations_kind_check, DROP COLUMN kind"
)

_DROP_JSON_PATH = "ALTER TABLE public.conversations DROP COLUMN json_path"

_ADD_JSON_PATH = "ALTER TABLE public.conversations ADD COLUMN json_path text"


def upgrade() -> None:
    """Add the constrained kind column and drop the unused path column."""
    op.execute(_SET_LOCK_TIMEOUT)
    op.execute(_ADD_KIND)
    op.execute(_DROP_JSON_PATH)


def downgrade() -> None:
    """Restore an empty path column and drop the kind column with its constraint."""
    op.execute(_SET_LOCK_TIMEOUT)
    op.execute(_ADD_JSON_PATH)
    op.execute(_DROP_KIND)
