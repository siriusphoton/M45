"""Rename memory issues to ambiguities without replacing their rows.

Revision ID: a6e4c92d817b
Revises: de7582adfce3
"""

from collections.abc import Sequence

from alembic import op

revision: str = "a6e4c92d817b"
down_revision: str | Sequence[str] | None = "de7582adfce3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Rename the table and its generated database objects, retaining data."""
    op.rename_table("memory_issues", "memory_ambiguities")
    for old_name, new_name in (
        ("memory_issues_pkey", "memory_ambiguities_pkey"),
        ("ck_memory_issues_description_nonempty", "ck_memory_ambiguities_description_nonempty"),
        ("ck_memory_issues_sources_nonempty", "ck_memory_ambiguities_sources_nonempty"),
    ):
        op.execute(f"ALTER TABLE memory_ambiguities RENAME CONSTRAINT {old_name} TO {new_name}")
    op.execute("ALTER SEQUENCE memory_issues_id_seq RENAME TO memory_ambiguities_id_seq")


def downgrade() -> None:
    """Restore the previous names without replacing rows."""
    op.execute("ALTER SEQUENCE memory_ambiguities_id_seq RENAME TO memory_issues_id_seq")
    for old_name, new_name in (
        ("memory_ambiguities_pkey", "memory_issues_pkey"),
        ("ck_memory_ambiguities_description_nonempty", "ck_memory_issues_description_nonempty"),
        ("ck_memory_ambiguities_sources_nonempty", "ck_memory_issues_sources_nonempty"),
    ):
        op.execute(f"ALTER TABLE memory_ambiguities RENAME CONSTRAINT {old_name} TO {new_name}")
    op.rename_table("memory_ambiguities", "memory_issues")
