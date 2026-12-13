"""Store the original source commit time separately from its M45 receipt.

Revision ID: d345763bb2e1
Revises: b2f6d94a813c
"""

import sqlalchemy as sa
from alembic import op

revision: str = "d345763bb2e1"
down_revision: str | None = "b2f6d94a813c"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.add_column(
        "source_messages",
        sa.Column("source_committed_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("source_messages", "source_committed_at")
