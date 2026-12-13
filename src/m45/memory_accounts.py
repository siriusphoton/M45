from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    case,
    cast,
    func,
    literal,
    select,
)
from sqlalchemy.orm import Mapped, Session, aliased, mapped_column
from sqlalchemy.sql import ColumnElement

from m45.database import Base
from m45.source_history import SourceMessage


class MemoryAccount(Base):
    """Stable identity for one maintained account."""

    __tablename__ = "memory_accounts"
    __table_args__ = (CheckConstraint("btrim(kind) <> ''"),)

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    kind: Mapped[str] = mapped_column(Text)


class MemoryAccountRevision(Base):
    """One saved version of an account."""

    __tablename__ = "memory_account_revisions"
    __table_args__ = (
        UniqueConstraint(
            "account_id",
            "revision_number",
            name="uq_memory_account_revisions_account_revision",
        ),
        CheckConstraint(
            "revision_number > 0",
            name="ck_memory_account_revisions_number_positive",
        ),
        CheckConstraint(
            "title <> ''",
            name="ck_memory_account_revisions_title_nonempty",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    account_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("memory_accounts.id"),
    )
    revision_number: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )


class MemoryEntry(Base):
    """One cited narrative passage within an account revision."""

    __tablename__ = "memory_entries"
    __table_args__ = (
        UniqueConstraint(
            "account_revision_id",
            "position",
            name="uq_memory_entries_revision_position",
        ),
        CheckConstraint(
            "position > 0",
            name="ck_memory_entries_position_positive",
        ),
        CheckConstraint(
            "content <> ''",
            name="ck_memory_entries_content_nonempty",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    account_revision_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("memory_account_revisions.id"),
    )
    position: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)


class MemoryEntrySource(Base):
    """An original message cited by a narrative entry."""

    __tablename__ = "memory_entry_sources"
    __table_args__ = (
        Index(
            "ix_memory_entry_sources_source_message_id",
            "source_message_id",
        ),
    )

    entry_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("memory_entries.id"),
        primary_key=True,
    )
    source_message_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("source_messages.id"),
        primary_key=True,
    )


class MemoryAccountLink(Base):
    """A navigation link recorded in one account revision."""

    __tablename__ = "memory_account_links"
    __table_args__ = (
        CheckConstraint(
            "role IN ('participant', 'part_of', 'about')",
            name="ck_memory_account_links_role",
        ),
        Index(
            "ix_memory_account_links_target_account_id",
            "target_account_id",
        ),
    )

    account_revision_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("memory_account_revisions.id"),
        primary_key=True,
    )
    target_account_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("memory_accounts.id"),
        primary_key=True,
    )
    role: Mapped[str] = mapped_column(Text, primary_key=True)


class MemoryAccountReplacement(Base):
    """Keep an old identity addressable through its replacement accounts."""

    __tablename__ = "memory_account_replacements"
    __table_args__ = (
        CheckConstraint(
            "account_id <> replacement_account_id",
            name="ck_memory_account_replacements_not_self",
        ),
    )

    account_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("memory_accounts.id"), primary_key=True
    )
    replacement_account_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("memory_accounts.id"), primary_key=True
    )


@dataclass(frozen=True)
class CitedEntry:
    content: str
    source_message_ids: frozenset[int]


@dataclass(frozen=True)
class AccountLink:
    target_account_id: int
    role: str


@dataclass(frozen=True)
class MemoryAccountContent:
    revision: MemoryAccountRevision
    entries: tuple[CitedEntry, ...]
    links: tuple[AccountLink, ...]


def load_memory_account_revision(
    session: Session,
    *,
    account_id: int,
    revision_number: int | None = None,
) -> MemoryAccountContent | None:
    """Load the latest or an explicitly numbered account revision."""
    statement = select(MemoryAccountRevision).where(MemoryAccountRevision.account_id == account_id)

    if revision_number is None:
        statement = statement.order_by(MemoryAccountRevision.revision_number.desc()).limit(1)
    else:
        statement = statement.where(MemoryAccountRevision.revision_number == revision_number)

    revision = session.scalar(statement)
    if revision is None:
        return None

    saved_entries = list(
        session.scalars(
            select(MemoryEntry)
            .where(MemoryEntry.account_revision_id == revision.id)
            .order_by(MemoryEntry.position)
        )
    )

    source_ids_by_entry: dict[int, set[int]] = {entry.id: set() for entry in saved_entries}
    source_rows = session.execute(
        select(
            MemoryEntrySource.entry_id,
            MemoryEntrySource.source_message_id,
        )
        .join(MemoryEntry, MemoryEntry.id == MemoryEntrySource.entry_id)
        .where(MemoryEntry.account_revision_id == revision.id)
    )
    for entry_id, source_message_id in source_rows:
        source_ids_by_entry[entry_id].add(source_message_id)

    links = tuple(
        AccountLink(
            target_account_id=link.target_account_id,
            role=link.role,
        )
        for link in session.scalars(
            select(MemoryAccountLink)
            .where(MemoryAccountLink.account_revision_id == revision.id)
            .order_by(
                MemoryAccountLink.target_account_id,
                MemoryAccountLink.role,
            )
        )
    )

    return MemoryAccountContent(
        revision=revision,
        entries=tuple(
            CitedEntry(
                content=entry.content,
                source_message_ids=frozenset(source_ids_by_entry[entry.id]),
            )
            for entry in saved_entries
        ),
        links=links,
    )


def append_memory_account_revision(
    session: Session,
    *,
    account_id: int,
    base_revision_number: int,
    title: str,
    entries: Sequence[CitedEntry],
    links: Sequence[AccountLink] = (),
) -> MemoryAccountRevision:
    """Append complete account content; the caller owns the transaction."""
    if not title.strip() or not entries:
        raise ValueError("memory account requires a title and entries")

    if any(not entry.content.strip() or not entry.source_message_ids for entry in entries):
        raise ValueError("each memory entry requires content and sources")

    account = session.scalar(
        select(MemoryAccount).where(MemoryAccount.id == account_id).with_for_update()
    )
    if account is None:
        raise ValueError("memory account does not exist")

    replaced_id = session.scalar(
        select(MemoryAccountReplacement.account_id)
        .where(MemoryAccountReplacement.account_id == account_id)
        .limit(1)
    )
    if replaced_id is not None:
        raise ValueError("memory account has been replaced; revise its current replacement")

    latest_number = session.scalar(
        select(MemoryAccountRevision.revision_number)
        .where(MemoryAccountRevision.account_id == account_id)
        .order_by(MemoryAccountRevision.revision_number.desc())
        .limit(1)
    )
    current_number = latest_number if latest_number is not None else 0
    if current_number != base_revision_number:
        raise ValueError(
            f"memory account changed: draft based on revision "
            f"{base_revision_number}, latest revision is {current_number}"
        )

    source_ids = {source_id for entry in entries for source_id in entry.source_message_ids}
    existing_source_ids = set(
        session.scalars(select(SourceMessage.id).where(SourceMessage.id.in_(source_ids)))
    )
    if source_ids != existing_source_ids:
        raise ValueError("memory entries reference missing source messages")

    target_ids = {link.target_account_id for link in links}
    if target_ids:
        existing_target_ids = set(
            session.scalars(select(MemoryAccount.id).where(MemoryAccount.id.in_(target_ids)))
        )
        if target_ids != existing_target_ids:
            raise ValueError("memory links reference missing accounts")

    revision = MemoryAccountRevision(
        account_id=account_id,
        revision_number=current_number + 1,
        title=title,
    )
    session.add(revision)
    session.flush()

    saved_entries = [
        MemoryEntry(
            account_revision_id=revision.id,
            position=position,
            content=entry.content,
        )
        for position, entry in enumerate(entries, start=1)
    ]
    session.add_all(saved_entries)
    session.flush()

    session.add_all(
        MemoryEntrySource(
            entry_id=saved_entry.id,
            source_message_id=source_id,
        )
        for saved_entry, entry in zip(saved_entries, entries, strict=True)
        for source_id in sorted(entry.source_message_ids)
    )
    session.add_all(
        MemoryAccountLink(
            account_revision_id=revision.id,
            target_account_id=link.target_account_id,
            role=link.role,
        )
        for link in set(links)
    )
    session.flush()
    return revision


def current_account_revision_eligibility(
    before: datetime | None = None,
) -> ColumnElement[bool]:
    """Select the latest revision of each still-active account at the receipt cutoff."""
    newer = aliased(MemoryAccountRevision)
    latest = select(newer.id).where(
        newer.account_id == MemoryAccountRevision.account_id,
        newer.revision_number > MemoryAccountRevision.revision_number,
    )
    retired = (
        select(MemoryAccountReplacement.account_id)
        .where(MemoryAccountReplacement.account_id == MemoryAccountRevision.account_id)
        .correlate(MemoryAccountRevision)
        .exists()
    )
    if before is not None:
        latest = latest.where(newer.created_at < before)
        return ~retired & ~latest.exists() & (MemoryAccountRevision.created_at < before)
    return ~retired & ~latest.exists()


def replace_memory_account(
    session: Session,
    *,
    account_id: int,
    base_revision_number: int,
    replacement_account_ids: Sequence[int],
) -> None:
    """Record replacement identities after saving their bodies; caller owns the transaction."""
    replacements = set(replacement_account_ids)
    if not replacements or account_id in replacements:
        raise ValueError("provide replacement accounts distinct from the old account")

    all_ids = replacements | {account_id}
    existing = set(
        session.scalars(
            select(MemoryAccount.id)
            .where(MemoryAccount.id.in_(all_ids))
            .order_by(MemoryAccount.id)
            .with_for_update()
        )
    )
    if existing != all_ids:
        raise ValueError("replacement references missing accounts")

    replaced_id = session.scalar(
        select(MemoryAccountReplacement.account_id)
        .where(MemoryAccountReplacement.account_id.in_(all_ids))
        .limit(1)
    )
    if replaced_id is not None:
        raise ValueError("only active accounts may participate in a replacement")

    latest_number = session.scalar(
        select(func.max(MemoryAccountRevision.revision_number)).where(
            MemoryAccountRevision.account_id == account_id
        )
    )
    if latest_number != base_revision_number:
        raise ValueError("memory account changed since the proposed replacement")

    saved_targets = set(
        session.scalars(
            select(MemoryAccountRevision.account_id)
            .where(MemoryAccountRevision.account_id.in_(replacements))
            .distinct()
        )
    )
    if saved_targets != replacements:
        raise ValueError("save replacement account bodies before replacing the old account")

    session.add_all(
        MemoryAccountReplacement(account_id=account_id, replacement_account_id=target_id)
        for target_id in sorted(replacements)
    )
    session.flush()


def load_memory_account(
    session: Session,
    *,
    account_id: int,
    revision_number: int | None = None,
) -> dict[str, object]:
    """Read current understanding through replacements, or one explicit historical revision."""
    requested_id = account_id
    if revision_number is None:
        visited: set[int] = set()
        while True:
            if account_id in visited:
                raise ValueError("cyclic memory account replacements")
            visited.add(account_id)

            replacements = list(
                session.scalars(
                    select(MemoryAccountReplacement.replacement_account_id)
                    .where(MemoryAccountReplacement.account_id == account_id)
                    .order_by(MemoryAccountReplacement.replacement_account_id)
                )
            )
            if len(replacements) > 1:
                return {
                    "account_id": account_id,
                    "requested_account_id": requested_id,
                    "status": "split",
                    "replacement_account_ids": replacements,
                }
            if not replacements:
                break
            account_id = replacements[0]

    account = session.get(MemoryAccount, account_id)
    content = load_memory_account_revision(
        session, account_id=account_id, revision_number=revision_number
    )
    if account is None or content is None:
        return {"error": "Account or requested revision not found."}

    return {
        "account_id": account.id,
        "requested_account_id": requested_id,
        "status": "historical" if revision_number is not None else "current",
        "kind": account.kind,
        "revision_number": content.revision.revision_number,
        "title": content.revision.title,
        "entries": [
            {"content": entry.content, "source_message_ids": sorted(entry.source_message_ids)}
            for entry in content.entries
        ],
        "links": [
            {"target_account_id": link.target_account_id, "role": link.role}
            for link in content.links
        ],
    }


def find_memory_accounts(
    session: Session,
    *,
    query: str,
    limit: int = 5,
    before: datetime | None = None,
    eligibility: ColumnElement[bool] | None = None,
) -> list[dict[str, object]]:
    """Rank current accounts by distinct query terms found in their title and entries."""
    query = query.strip()
    if not query:
        raise ValueError("account search query must not be blank")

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

    current = (
        select(
            MemoryAccount.id.label("account_id"),
            MemoryAccount.kind,
            MemoryAccountRevision.revision_number,
            MemoryAccountRevision.title,
            func.to_tsvector(
                "simple",
                func.concat(
                    MemoryAccountRevision.title,
                    " ",
                    func.string_agg(MemoryEntry.content, " "),
                ),
            ).label("document"),
        )
        .join(
            MemoryAccountRevision,
            MemoryAccountRevision.account_id == MemoryAccount.id,
        )
        .outerjoin(MemoryEntry, MemoryEntry.account_revision_id == MemoryAccountRevision.id)
        .where(current_account_revision_eligibility(before))
        .group_by(MemoryAccount.id, MemoryAccountRevision.id)
    )
    if eligibility is not None:
        current = current.where(eligibility)
    current = current.subquery()

    score: ColumnElement[int] = literal(0)
    for term in terms:
        score += case(
            (current.c.document.bool_op("@@")(func.plainto_tsquery("simple", term)), 1),
            else_=0,
        )

    rows = session.execute(
        select(
            current.c.account_id,
            current.c.kind,
            current.c.revision_number,
            current.c.title,
        )
        .where(score > 0)
        .order_by(score.desc(), current.c.account_id)
        .limit(limit)
    )
    return [
        {
            "account_id": row.account_id,
            "kind": row.kind,
            "revision_number": row.revision_number,
            "title": row.title,
        }
        for row in rows
    ]
