"""Store scoped evidence packets for the capture pilot.

Revision ID: e5d7a2b9c314
Revises: d345763bb2e1
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "e5d7a2b9c314"
down_revision: str | None = "d345763bb2e1"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.create_table(
        "capture_recall_turns",
        sa.Column("source", sa.String(128), primary_key=True),
        sa.Column("turn_key", sa.String(64), primary_key=True),
        sa.Column("conversation_ids", JSONB(), nullable=False),
        sa.Column("current_conversation_id", sa.String(128), nullable=False),
        sa.Column("source_cutoff", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "receipt_cutoff",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("active_entry_ids", JSONB(), nullable=False),
        sa.Column("initial", JSONB(), nullable=False),
        sa.Column("focused", JSONB(none_as_null=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("capture_recall_turns")
