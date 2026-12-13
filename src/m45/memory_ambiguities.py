from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Identity,
    Text,
    case,
    cast,
    func,
    literal,
    select,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy.sql import ColumnElement

from m45.database import Base


class MemoryAmbiguity(Base):
    """A retained ambiguity with supporting and related record IDs."""

    __tablename__ = "memory_ambiguities"
    __table_args__ = (
        CheckConstraint(
            "btrim(description) <> ''",
            name="ck_memory_ambiguities_description_nonempty",
        ),
        CheckConstraint(
            "cardinality(source_message_ids) > 0",
            name="ck_memory_ambiguities_sources_nonempty",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    description: Mapped[str] = mapped_column(Text)
    source_message_ids: Mapped[list[int]] = mapped_column(ARRAY(BigInteger))
    related_account_ids: Mapped[list[int]] = mapped_column(ARRAY(BigInteger))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )


def find_memory_ambiguities(
    session: Session,
    *,
    query: str,
    limit: int = 5,
    eligibility: ColumnElement[bool] | None = None,
) -> list[dict[str, object]]:
    """Rank open ambiguities by distinct query terms in their descriptions."""
    query = query.strip()
    if not query:
        raise ValueError("ambiguity search query must not be blank")

    terms = list(
        session.scalars(
            select(
                cast(
                    func.unnest(func.tsvector_to_array(func.to_tsvector("simple", query))),
                    Text,
                )
            )
        )
    )
    if not terms:
        return []

    document = func.to_tsvector("simple", MemoryAmbiguity.description)
    score: ColumnElement[int] = literal(0)
    for term in terms:
        score += case(
            (document.bool_op("@@")(func.plainto_tsquery("simple", term)), 1),
            else_=0,
        )

    statement = (
        select(
            MemoryAmbiguity.id.label("ambiguity_id"),
            func.left(MemoryAmbiguity.description, 300).label("preview"),
            MemoryAmbiguity.related_account_ids,
        )
        .where(MemoryAmbiguity.resolved_at.is_(None), score > 0)
        .order_by(score.desc(), MemoryAmbiguity.id)
        .limit(limit)
    )
    if eligibility is not None:
        statement = statement.where(eligibility)
    rows = session.execute(statement)
    return [
        {
            "ambiguity_id": row.ambiguity_id,
            "preview": row.preview,
            "related_account_ids": row.related_account_ids,
        }
        for row in rows
    ]
