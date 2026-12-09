"""Retain answered ambiguities with a resolution timestamp.

Revision ID: b2f6d94a813c
Revises: 77729a844bf9
"""

import sqlalchemy as sa
from alembic import op

revision: str = "b2f6d94a813c"
down_revision: str | None = "77729a844bf9"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.add_column(
        "memory_ambiguities",
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("memory_ambiguities", "resolved_at")
