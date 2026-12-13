import hashlib
import json
from collections.abc import Sequence
from datetime import date, datetime
from typing import NotRequired, TypedDict
from uuid import UUID

from langchain_core.messages import AnyMessage
from sqlalchemy import BigInteger, Date, DateTime, ForeignKey, Text, Uuid, func, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, Session, mapped_column

from m45.consolidation import ConsolidationProposal, validate_proposal_references
from m45.database import Base
from m45.memory_accounts import (
    AccountLink,
    CitedEntry,
    MemoryAccount,
    append_memory_account_revision,
    replace_memory_account,
)
from m45.memory_ambiguities import MemoryAmbiguity
from m45.source_history import SourceMessage


class SavedAccount(TypedDict):
    account_id: int
    revision_number: int
    reason: str


class SavedResolution(TypedDict):
    ambiguity_id: int
    reason: str
    source_message_ids: list[int]


class SavedAccountReplacement(TypedDict):
    account_id: int
    base_revision_number: int
    replacement_account_ids: list[int]
    source_message_ids: list[int]
    reason: str


class ConsolidationResult(TypedDict):
    accounts: dict[str, SavedAccount]
    ambiguity_ids: list[int]
    resolutions: NotRequired[list[SavedResolution]]
    account_replacements: NotRequired[list[SavedAccountReplacement]]


class ConsolidationRun(Base):
    """One completed application of a finalized proposal."""

    __tablename__ = "consolidation_runs"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    processing_day: Mapped[date] = mapped_column(Date)
    proposal_hash: Mapped[str] = mapped_column(Text)
    result: Mapped[ConsolidationResult] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ReviewedSource(Base):
    """A source message reviewed by one completed consolidation."""

    __tablename__ = "reviewed_sources"

    source_message_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("source_messages.id"), primary_key=True
    )
    consolidation_id: Mapped[UUID] = mapped_column(Uuid, ForeignKey("consolidation_runs.id"))


def save_consolidation(
    session: Session,
    *,
    consolidation_id: UUID,
    processing_day: date,
    proposal: ConsolidationProposal,
    reviewed_source_ids: frozenset[int],
    initial_source_ids: frozenset[int],
    investigation_messages: Sequence[AnyMessage],
    initial_ambiguities: Sequence[MemoryAmbiguity] = (),
) -> ConsolidationResult:
    """Apply the complete proposal; the caller must commit or roll back together."""
    payload = {
        "processing_day": processing_day.isoformat(),
        "reviewed_source_ids": sorted(reviewed_source_ids),
        "proposal": proposal.model_dump(mode="json", exclude_defaults=True),
    }
    # Keep empty extensions out so earlier finalized saves remain replayable.
    if initial_ambiguities:
        payload["assigned_ambiguity_ids"] = sorted(
            ambiguity.id for ambiguity in initial_ambiguities
        )
    proposal_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    stored_result = lookup_consolidation(session, consolidation_id, proposal_hash)
    if stored_result is not None:
        return stored_result

    validate_proposal_references(
        proposal,
        initial_source_ids=initial_source_ids,
        investigation_messages=investigation_messages,
        initial_ambiguities=initial_ambiguities,
    )
    return apply_verified_consolidation(
        session,
        consolidation_id=consolidation_id,
        processing_day=processing_day,
        proposal=proposal,
        reviewed_source_ids=reviewed_source_ids,
        initial_source_ids=initial_source_ids,
        proposal_hash=proposal_hash,
    )


def lookup_consolidation(
    session: Session, consolidation_id: UUID, proposal_hash: str
) -> ConsolidationResult | None:
    """Return the completed outcome only for the same run and payload."""
    saved = session.get(ConsolidationRun, consolidation_id)
    if saved is None:
        return None
    if saved.proposal_hash != proposal_hash:
        raise ValueError("consolidation ID was already used for different data")
    return saved.result


def apply_verified_consolidation(
    session: Session,
    *,
    consolidation_id: UUID,
    processing_day: date,
    proposal: ConsolidationProposal,
    reviewed_source_ids: frozenset[int],
    initial_source_ids: frozenset[int],
    proposal_hash: str,
) -> ConsolidationResult:
    """Apply already authorized evidence in the caller's transaction."""
    if proposal.merge_split_notes:
        raise ValueError("merge/split proposals need review before they can be saved")
    if not reviewed_source_ids <= initial_source_ids:
        raise ValueError("reviewed sources must belong to the assigned input")

    # Account entries and links are checked by append_memory_account_revision.
    # Ambiguity arrays have no element-level foreign keys, so check them here.
    source_ids = set(reviewed_source_ids)
    related_ids: set[int] = set()
    for ambiguity in proposal.ambiguities:
        source_ids.update(ambiguity.source_message_ids)
        related_ids.update(ref for ref in ambiguity.related_account_refs if isinstance(ref, int))
    for resolution in proposal.resolutions:
        source_ids.update(resolution.source_message_ids)
    for replacement in proposal.account_replacements:
        source_ids.update(replacement.source_message_ids)
    existing_sources = set(
        session.scalars(select(SourceMessage.id).where(SourceMessage.id.in_(source_ids)))
    )
    if source_ids != existing_sources:
        raise ValueError("consolidation references missing source messages")
    existing_accounts = set(
        session.scalars(select(MemoryAccount.id).where(MemoryAccount.id.in_(related_ids)))
    )
    if related_ids != existing_accounts:
        raise ValueError("ambiguities reference missing accounts")

    # Allocate every new identity before resolving links between proposed accounts.
    created = {
        account.key: MemoryAccount(kind=account.kind)
        for account in proposal.accounts
        if account.account_id is None
    }
    session.add_all(created.values())
    session.flush()

    account_ids = {
        account.key: (
            account.account_id if account.account_id is not None else created[account.key].id
        )
        for account in proposal.accounts
    }

    saved_accounts: dict[str, SavedAccount] = {}
    for account in proposal.accounts:
        revision = append_memory_account_revision(
            session,
            account_id=account_ids[account.key],
            base_revision_number=account.base_revision_number or 0,
            title=account.title,
            entries=[
                CitedEntry(entry.content, frozenset(entry.source_message_ids))
                for entry in account.entries
            ],
            links=[
                AccountLink(
                    account_ids[link.target] if isinstance(link.target, str) else link.target,
                    link.role,
                )
                for link in account.links
            ],
        )
        saved_accounts[account.key] = {
            "account_id": revision.account_id,
            "revision_number": revision.revision_number,
            "reason": account.reason,
        }

    saved_replacements: list[SavedAccountReplacement] = []
    for replacement in proposal.account_replacements:
        replacement_ids = sorted(account_ids[key] for key in replacement.replacement_keys)
        replace_memory_account(
            session,
            account_id=replacement.account_id,
            base_revision_number=replacement.base_revision_number,
            replacement_account_ids=replacement_ids,
        )
        saved_replacements.append(
            {
                "account_id": replacement.account_id,
                "base_revision_number": replacement.base_revision_number,
                "replacement_account_ids": replacement_ids,
                "source_message_ids": sorted(set(replacement.source_message_ids)),
                "reason": replacement.reason,
            }
        )

    ambiguities = [
        MemoryAmbiguity(
            description=ambiguity.description,
            source_message_ids=sorted(set(ambiguity.source_message_ids)),
            related_account_ids=sorted(
                {
                    account_ids[ref] if isinstance(ref, str) else ref
                    for ref in ambiguity.related_account_refs
                }
            ),
        )
        for ambiguity in proposal.ambiguities
    ]
    session.add_all(ambiguities)
    session.flush()

    resolution_ids = {resolution.ambiguity_id for resolution in proposal.resolutions}
    if resolution_ids:
        resolved_ids = set(
            session.scalars(
                update(MemoryAmbiguity)
                .where(
                    MemoryAmbiguity.id.in_(resolution_ids),
                    MemoryAmbiguity.resolved_at.is_(None),
                )
                .values(resolved_at=func.now())
                .returning(MemoryAmbiguity.id)
            )
        )
        if resolved_ids != resolution_ids:
            raise ValueError("an ambiguity is missing or already resolved")

    result: ConsolidationResult = {
        "accounts": saved_accounts,
        "account_replacements": saved_replacements,
        "ambiguity_ids": [ambiguity.id for ambiguity in ambiguities],
        "resolutions": [
            {
                "ambiguity_id": resolution.ambiguity_id,
                "reason": resolution.reason,
                "source_message_ids": sorted(set(resolution.source_message_ids)),
            }
            for resolution in proposal.resolutions
        ],
    }
    session.add(
        ConsolidationRun(
            id=consolidation_id,
            processing_day=processing_day,
            proposal_hash=proposal_hash,
            result=result,
        )
    )
    session.flush()
    session.add_all(
        ReviewedSource(source_message_id=source_id, consolidation_id=consolidation_id)
        for source_id in sorted(reviewed_source_ids)
    )
    session.flush()
    return result
