from collections.abc import Set
from datetime import datetime
from typing import Annotated, Literal, TypedDict, cast

from pydantic import Field
from sqlalchemy import ColumnElement, and_, func, select
from sqlalchemy.orm import Session

from m45.capture_recall import (
    BrowseDatesOperation,
    BrowseNeighborsOperation,
    CaptureReadScope,
    ReadDailyOperation,
    ReadSourceOperation,
    RecallEvidence,
    RecallToolRequest,
    RowId,
    SearchArgs,
    SearchOperation,
    scoped_source_eligibility,
)
from m45.memory_accounts import (
    MemoryAccount,
    MemoryAccountLink,
    MemoryAccountRevision,
    MemoryEntry,
    MemoryEntrySource,
    current_account_revision_eligibility,
    find_memory_accounts,
    load_memory_account_revision,
)
from m45.memory_ambiguities import MemoryAmbiguity, find_memory_ambiguities
from m45.source_history import SourceMessage


class ReadAccountArgs(RecallToolRequest):
    account_id: RowId
    revision_number: int | None = Field(default=None, strict=True, ge=1, le=2**31 - 1)


class ReadAmbiguityArgs(RecallToolRequest):
    ambiguity_id: RowId


class SearchAccountOperation(RecallToolRequest):
    name: Literal["search_memory_accounts"]
    args: SearchArgs


class ReadAccountOperation(RecallToolRequest):
    name: Literal["read_memory_account"]
    args: ReadAccountArgs


class SearchAmbiguityOperation(RecallToolRequest):
    name: Literal["search_memory_ambiguities"]
    args: SearchArgs


class ReadAmbiguityOperation(RecallToolRequest):
    name: Literal["read_memory_ambiguity"]
    args: ReadAmbiguityArgs


type ConsolidationAccountOperation = (
    SearchAccountOperation
    | ReadAccountOperation
    | SearchAmbiguityOperation
    | ReadAmbiguityOperation
)
type ConsolidationOperation = Annotated[
    SearchOperation
    | ReadSourceOperation
    | ReadDailyOperation
    | BrowseDatesOperation
    | BrowseNeighborsOperation
    | ConsolidationAccountOperation,
    Field(discriminator="name"),
]


class AccountVersion(TypedDict):
    account_id: int
    revision_number: int
    observed_head: int
    kind: str


class ReadGrant(TypedDict, total=False):
    references: list[str]
    accounts: list[int]
    ambiguities: list[int]
    version: AccountVersion


def _account_sources_eligible(scope: CaptureReadScope) -> ColumnElement[bool]:
    # A revision without original evidence has no authority in a captured corpus.
    entries = (
        select(MemoryEntry.id)
        .where(MemoryEntry.account_revision_id == MemoryAccountRevision.id)
        .correlate(MemoryAccountRevision)
    )
    citations = (
        select(MemoryEntrySource.source_message_id)
        .where(MemoryEntrySource.entry_id == MemoryEntry.id)
        .correlate(MemoryEntry)
    )
    outside = citations.join(SourceMessage, SourceMessage.id == MemoryEntrySource.source_message_id)
    outside = outside.where(~scoped_source_eligibility(scope))
    return and_(entries.exists(), ~entries.where(~citations.exists() | outside.exists()).exists())


def _scoped_account_ids(scope: CaptureReadScope):
    return (
        select(MemoryAccountRevision.account_id)
        .where(
            current_account_revision_eligibility(scope.receipt_cutoff),
            _account_sources_eligible(scope),
        )
        .correlate(None)
    )


def _account_is_readable(scope: CaptureReadScope) -> ColumnElement[bool]:
    blocked_links = (
        select(MemoryAccountLink.target_account_id)
        .where(
            MemoryAccountLink.account_revision_id == MemoryAccountRevision.id,
            MemoryAccountLink.target_account_id.not_in(_scoped_account_ids(scope)),
        )
        .correlate(MemoryAccountRevision)
    )
    return and_(
        MemoryAccountRevision.created_at < scope.receipt_cutoff,
        _account_sources_eligible(scope),
        ~blocked_links.exists(),
    )


def _ambiguity_is_readable(scope: CaptureReadScope) -> ColumnElement[bool]:
    sources = (
        func.unnest(MemoryAmbiguity.source_message_ids).table_valued("source_id").render_derived()
    )
    accounts = (
        func.unnest(MemoryAmbiguity.related_account_ids).table_valued("account_id").render_derived()
    )
    eligible_sources = (
        select(SourceMessage.id)
        .where(SourceMessage.id == sources.c.source_id, scoped_source_eligibility(scope))
        .correlate(sources)
    )
    blocked_sources = select(sources.c.source_id).where(~eligible_sources.exists())
    blocked_accounts = select(accounts.c.account_id).where(
        accounts.c.account_id.not_in(_scoped_account_ids(scope))
    )
    return and_(
        MemoryAmbiguity.created_at < scope.receipt_cutoff,
        MemoryAmbiguity.resolved_at.is_(None),
        func.cardinality(MemoryAmbiguity.source_message_ids) > 0,
        ~blocked_sources.correlate(MemoryAmbiguity).exists(),
        ~blocked_accounts.correlate(MemoryAmbiguity).exists(),
    )


def read_scoped_ambiguities(
    session: Session, scope: CaptureReadScope, ids: Set[int]
) -> list[MemoryAmbiguity]:
    if not ids:
        return []
    return list(
        session.scalars(
            select(MemoryAmbiguity)
            .where(MemoryAmbiguity.id.in_(ids), _ambiguity_is_readable(scope))
            .order_by(MemoryAmbiguity.id)
        )
    )


def authorize_account_grants(
    session: Session,
    scope: CaptureReadScope,
    accounts: Set[int],
    versions: dict[tuple[int, int], str],
) -> bool:
    if accounts and accounts != set(
        session.scalars(
            _scoped_account_ids(scope).where(MemoryAccountRevision.account_id.in_(accounts))
        )
    ):
        return False
    return all(
        session.scalar(
            select(MemoryAccount.kind)
            .join(MemoryAccountRevision, MemoryAccountRevision.account_id == MemoryAccount.id)
            .where(
                MemoryAccount.id == account_id,
                MemoryAccountRevision.revision_number == version,
                _account_is_readable(scope),
            )
        )
        == kind
        for (account_id, version), kind in versions.items()
    )


def current_account_versions(
    session: Session, ids: Set[int], *, before: datetime | None = None
) -> dict[int, int]:
    if not ids:
        return {}
    statement = select(
        MemoryAccountRevision.account_id, func.max(MemoryAccountRevision.revision_number)
    ).where(MemoryAccountRevision.account_id.in_(ids))
    if before is not None:
        statement = statement.where(MemoryAccountRevision.created_at < before)
    rows = session.execute(statement.group_by(MemoryAccountRevision.account_id)).tuples()
    return {account_id: version for account_id, version in rows}


def account_scope_unavailable() -> RecallEvidence:
    return {
        "evidence": {"status": "unavailable"},
        "references": [],
        "limitations": ["The requested memory record could not be read."],
    }


def _records(evidence: dict[str, object], references: list[str]) -> RecallEvidence:
    return {"evidence": evidence, "references": references, "limitations": []}


def run_account_investigation(
    session: Session, scope: CaptureReadScope, operation: ConsolidationAccountOperation
) -> tuple[RecallEvidence, ReadGrant]:
    if isinstance(operation, SearchAccountOperation):
        matches = find_memory_accounts(
            session,
            query=operation.args.query,
            before=scope.receipt_cutoff,
            eligibility=_account_is_readable(scope),
        )
        ids = [cast(int, match["account_id"]) for match in matches]
        for match, account_id in zip(matches, ids, strict=True):
            match["account_id"] = str(account_id)
        return _records({"matches": matches}, [f"memory_account:{id_}" for id_ in ids]), {
            "accounts": ids
        }

    if isinstance(operation, SearchAmbiguityOperation):
        matches = find_memory_ambiguities(
            session,
            query=operation.args.query,
            eligibility=_ambiguity_is_readable(scope),
        )
        for match in matches:
            match["ambiguity_id"] = str(match["ambiguity_id"])
            match["related_account_ids"] = [
                str(id_) for id_ in cast(list[int], match["related_account_ids"])
            ]
        return _records(
            {"matches": matches}, [f"memory_ambiguity:{match['ambiguity_id']}" for match in matches]
        ), {}

    if isinstance(operation, ReadAmbiguityOperation):
        rows = read_scoped_ambiguities(session, scope, {int(operation.args.ambiguity_id)})
        if not rows:
            return account_scope_unavailable(), {}
        row = rows[0]
        sources = [f"source_message:{id_}" for id_ in row.source_message_ids]
        return _records(
            {
                "ambiguity_id": str(row.id),
                "description": row.description,
                "source_message_ids": [str(id_) for id_ in row.source_message_ids],
                "related_account_ids": [str(id_) for id_ in row.related_account_ids],
            },
            [f"memory_ambiguity:{row.id}", *sources],
        ), {"ambiguities": [row.id], "accounts": row.related_account_ids, "references": sources}

    account_id = int(operation.args.account_id)
    eligibility = (
        current_account_revision_eligibility(scope.receipt_cutoff)
        if operation.args.revision_number is None
        else MemoryAccountRevision.revision_number == operation.args.revision_number
    )
    row = session.execute(
        select(MemoryAccount.kind, MemoryAccountRevision.revision_number)
        .join(MemoryAccountRevision, MemoryAccountRevision.account_id == MemoryAccount.id)
        .where(
            MemoryAccount.id == account_id,
            MemoryAccount.id.in_(_scoped_account_ids(scope)),
            _account_is_readable(scope),
            eligibility,
        )
    ).one_or_none()
    if row is None:
        return account_scope_unavailable(), {}
    kind, revision_number = row
    observed_head = revision_number
    if operation.args.revision_number is not None:
        head = current_account_versions(session, {account_id}, before=scope.receipt_cutoff)
        if account_id not in head:
            return account_scope_unavailable(), {}
        observed_head = head[account_id]
    content = load_memory_account_revision(
        session, account_id=account_id, revision_number=revision_number
    )
    if content is None:
        return account_scope_unavailable(), {}
    references = sorted(
        f"source_message:{source_id}"
        for source_id in {
            source_id for entry in content.entries for source_id in entry.source_message_ids
        }
    )
    return _records(
        {
            "account_id": str(account_id),
            "kind": kind,
            "revision_number": revision_number,
            "title": content.revision.title,
            "entries": [
                {
                    "content": entry.content,
                    "source_message_ids": [str(id_) for id_ in sorted(entry.source_message_ids)],
                }
                for entry in content.entries
            ],
            "links": [
                {"target_account_id": str(link.target_account_id), "role": link.role}
                for link in content.links
            ],
        },
        [f"memory_account:{account_id}", *references],
    ), {
        "references": references,
        "accounts": [account_id, *(link.target_account_id for link in content.links)],
        "version": {
            "account_id": account_id,
            "revision_number": revision_number,
            "observed_head": observed_head,
            "kind": kind,
        },
    }
