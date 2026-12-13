import json
from datetime import date
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import ToolMessage
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from m45.consolidation import (
    Ambiguity,
    AmbiguityResolution,
    ConsolidationProposal,
    ProposedAccount,
    ProposedAccountReplacement,
    ProposedEntry,
    ProposedLink,
)
from m45.consolidation_runs import (
    ConsolidationResult,
    ConsolidationRun,
    ReviewedSource,
    save_consolidation,
)
from m45.memory_accounts import (
    AccountLink,
    CitedEntry,
    MemoryAccount,
    MemoryAccountReplacement,
    MemoryAccountRevision,
    append_memory_account_revision,
    load_memory_account,
    load_memory_account_revision,
)
from m45.memory_ambiguities import MemoryAmbiguity
from m45.source_history import capture_source_message


def test_consolidation_saves_together_and_retries_without_duplicates(session: Session) -> None:
    source = capture_source_message(
        session,
        source="discord",
        conversation_id="consolidation-save-test",
        message_id="first",
        role="user",
        content="Mira is my friend. We might go hiking next week.",
    )
    source_id = source.id
    source_ids = frozenset({source_id})
    proposal = ConsolidationProposal(
        accounts=[
            ProposedAccount(
                key="mira",
                account_id=None,
                base_revision_number=None,
                kind="profile",
                title="Mira",
                entries=[
                    ProposedEntry(
                        content="Mira is the user's friend.", source_message_ids=[source_id]
                    )
                ],
                links=[],
                reason="Maintain a named person.",
            ),
            ProposedAccount(
                key="hike",
                account_id=None,
                base_revision_number=None,
                kind="ongoing_matter",
                title="Possible hike with Mira",
                entries=[
                    ProposedEntry(
                        content="They may go hiking next week.", source_message_ids=[source_id]
                    )
                ],
                links=[ProposedLink(target="mira", role="participant")],
                reason="Keep the tentative plan qualified.",
            ),
        ],
        ambiguities=[
            Ambiguity(
                description="Whether the hike will go ahead is unconfirmed.",
                source_message_ids=[source_id],
                related_account_refs=["hike"],
            )
        ],
        merge_split_notes=[],
        limitations=[],
    )
    consolidation_id = uuid4()
    saved = save_consolidation(
        session,
        consolidation_id=consolidation_id,
        processing_day=date(2026, 10, 1),
        proposal=proposal,
        reviewed_source_ids=source_ids,
        initial_source_ids=source_ids,
        investigation_messages=[],
    )
    session.expunge_all()
    assert (
        save_consolidation(
            session,
            consolidation_id=consolidation_id,
            processing_day=date(2026, 10, 1),
            proposal=proposal,
            reviewed_source_ids=source_ids,
            initial_source_ids=source_ids,
            investigation_messages=[],
        )
        == saved
    )

    hike = load_memory_account_revision(session, account_id=saved["accounts"]["hike"]["account_id"])
    ambiguity = session.get(MemoryAmbiguity, saved["ambiguity_ids"][0])
    reviewed = session.get(ReviewedSource, source_id)
    assert hike is not None and ambiguity is not None and reviewed is not None
    assert hike.links == (AccountLink(saved["accounts"]["mira"]["account_id"], "participant"),)
    assert hike.entries[0].source_message_ids == source_ids
    assert ambiguity.related_account_ids == [hike.revision.account_id]
    assert reviewed.consolidation_id == consolidation_id

    session.expunge_all()
    # A different run trying to claim the same source must leave no partial memories.
    rejected_id = uuid4()
    with pytest.raises(IntegrityError), session.begin_nested():
        save_consolidation(
            session,
            consolidation_id=rejected_id,
            processing_day=date(2026, 10, 1),
            proposal=proposal,
            reviewed_source_ids=source_ids,
            initial_source_ids=source_ids,
            investigation_messages=[],
        )
    assert session.get(ConsolidationRun, rejected_id) is None
    assert session.scalar(select(func.count()).select_from(MemoryAccount)) == 2
    assert session.scalar(select(func.count()).select_from(MemoryAmbiguity)) == 1
    assert session.scalar(select(func.count()).select_from(ReviewedSource)) == 1


def test_reconsideration_resolves_with_reviewed_evidence_and_rolls_back_together(
    session: Session,
) -> None:
    plan = capture_source_message(
        session,
        source="discord",
        conversation_id="ambiguity-reconsideration-test",
        message_id="plan",
        role="user",
        content="We might go hiking next week.",
    )
    outcome = capture_source_message(
        session,
        source="discord",
        conversation_id="ambiguity-reconsideration-test",
        message_id="outcome",
        role="user",
        content="We went hiking yesterday.",
    )
    account = MemoryAccount(kind="event")
    session.add(account)
    session.flush()
    append_memory_account_revision(
        session,
        account_id=account.id,
        base_revision_number=0,
        title="Possible hike",
        entries=[CitedEntry(plan.content, frozenset({plan.id}))],
    )
    ambiguity = MemoryAmbiguity(
        description="Did the planned hike happen?",
        source_message_ids=[plan.id],
        related_account_ids=[account.id],
    )
    prior_run_id = uuid4()
    session.add_all(
        [
            ambiguity,
            ConsolidationRun(
                id=prior_run_id,
                processing_day=date(2026, 10, 2),
                proposal_hash="previously-reviewed-evidence",
                result={"accounts": {}, "ambiguity_ids": []},
            ),
        ]
    )
    session.flush()
    session.add(ReviewedSource(source_message_id=outcome.id, consolidation_id=prior_run_id))
    session.flush()
    account_id, ambiguity_id, plan_id, outcome_id = account.id, ambiguity.id, plan.id, outcome.id
    evidence_ids = frozenset({outcome_id})
    reads = [
        ToolMessage(
            name="read_memory_account",
            tool_call_id="read-hike",
            content=json.dumps(
                {
                    "account_id": account_id,
                    "revision_number": 1,
                    "kind": "event",
                    "entries": [{"content": plan.content, "source_message_ids": [plan_id]}],
                    "links": [],
                }
            ),
        )
    ]
    proposal = ConsolidationProposal(
        accounts=[
            ProposedAccount(
                key="hike",
                account_id=account_id,
                base_revision_number=1,
                kind="event",
                title="Completed hike",
                entries=[
                    ProposedEntry(
                        content="The tentative hike later went ahead.",
                        source_message_ids=[plan_id, outcome_id],
                    )
                ],
                links=[],
                reason="The later report establishes the outcome.",
            )
        ],
        ambiguities=[],
        resolutions=[
            AmbiguityResolution(
                ambiguity_id=ambiguity_id,
                reason="The user confirmed the hike happened.",
                source_message_ids=[outcome_id],
            )
        ],
        merge_split_notes=[],
        limitations=[],
    )
    rejected_id = uuid4()
    with pytest.raises(IntegrityError), session.begin_nested():
        save_consolidation(
            session,
            consolidation_id=rejected_id,
            processing_day=date(2026, 10, 2),
            proposal=proposal,
            reviewed_source_ids=evidence_ids,
            initial_source_ids=evidence_ids,
            investigation_messages=reads,
            initial_ambiguities=[ambiguity],
        )
    session.expire_all()
    current = load_memory_account_revision(session, account_id=account_id)
    assert current is not None and current.revision.revision_number == 1
    assert ambiguity.resolved_at is None
    assert session.get(ConsolidationRun, rejected_id) is None

    consolidation_id = uuid4()
    saved = save_consolidation(
        session,
        consolidation_id=consolidation_id,
        processing_day=date(2026, 10, 2),
        proposal=proposal,
        reviewed_source_ids=frozenset(),
        initial_source_ids=evidence_ids,
        investigation_messages=reads,
        initial_ambiguities=[ambiguity],
    )
    session.expunge_all()
    retained = session.get(MemoryAmbiguity, ambiguity_id)
    assert retained is not None and retained.resolved_at is not None
    assert retained.source_message_ids == [plan_id]
    assert saved.get("resolutions") == [proposal.resolutions[0].model_dump()]
    assert (
        save_consolidation(
            session,
            consolidation_id=consolidation_id,
            processing_day=date(2026, 10, 2),
            proposal=proposal,
            reviewed_source_ids=frozenset(),
            initial_source_ids=evidence_ids,
            investigation_messages=reads,
            initial_ambiguities=[retained],
        )
        == saved
    )
    current = load_memory_account_revision(session, account_id=account_id)
    assert current is not None and current.revision.revision_number == 2
    assert current.entries[0].source_message_ids == frozenset({plan_id, outcome_id})
    reviewed = session.get(ReviewedSource, outcome_id)
    assert reviewed is not None and reviewed.consolidation_id == prior_run_id
    assert session.scalar(select(func.count()).select_from(ReviewedSource)) == 1


def test_consolidation_replacements_save_together_preserve_history_and_replay(
    session: Session,
) -> None:
    source = capture_source_message(
        session,
        source="discord",
        conversation_id="consolidation-replacement-test",
        message_id="context",
        role="user",
        content="Mira has a duplicate profile; work and family need separate accounts.",
    )
    source_id = source.id
    source_content = source.content
    source_ids = frozenset({source_id})
    accounts = [MemoryAccount(kind="scoped_understanding") for _ in range(3)]
    session.add_all(accounts)
    session.flush()
    duplicate, person, combined = accounts
    for account, title in zip(accounts, ("Duplicate", "Mira", "Work and family"), strict=True):
        append_memory_account_revision(
            session,
            account_id=account.id,
            base_revision_number=0,
            title=title,
            entries=[CitedEntry(source_content, source_ids)],
        )
    duplicate_id, person_id, combined_id = duplicate.id, person.id, combined.id
    reads = [
        ToolMessage(
            name="read_memory_account",
            tool_call_id=f"read-{account.id}",
            content=json.dumps(load_memory_account(session, account_id=account.id)),
        )
        for account in accounts
    ]
    proposal = ConsolidationProposal(
        accounts=[
            ProposedAccount(
                key=key,
                account_id=account_id,
                base_revision_number=base_revision,
                kind="scoped_understanding",
                title=title,
                entries=[ProposedEntry(content=title, source_message_ids=[source_id])],
                links=[ProposedLink(target="person", role="about")] if key == "work" else [],
                reason="Preserve the supported understanding in its appropriate account.",
            )
            for key, account_id, base_revision, title in (
                ("person", person_id, 1, "Mira, including the duplicate profile"),
                ("work", None, None, "Work context"),
                ("family", None, None, "Family context"),
            )
        ],
        account_replacements=[
            ProposedAccountReplacement(
                account_id=duplicate_id,
                base_revision_number=1,
                replacement_keys=["person"],
                source_message_ids=[source_id],
                reason="Both profiles describe Mira.",
            ),
            ProposedAccountReplacement(
                account_id=combined_id,
                base_revision_number=1,
                replacement_keys=["work", "family"],
                source_message_ids=[source_id],
                reason="Maintain work and family independently.",
            ),
        ],
        ambiguities=[],
        merge_split_notes=[],
        limitations=[],
    )

    def save(consolidation_id: UUID) -> ConsolidationResult:
        return save_consolidation(
            session,
            consolidation_id=consolidation_id,
            processing_day=date(2026, 10, 1),
            proposal=proposal,
            reviewed_source_ids=source_ids,
            initial_source_ids=source_ids,
            investigation_messages=reads,
        )

    # The split source changed after investigation; failure must undo the earlier merge too.
    append_memory_account_revision(
        session,
        account_id=combined_id,
        base_revision_number=1,
        title="Updated work and family",
        entries=[CitedEntry(source_content, source_ids)],
    )
    rejected_id = uuid4()
    with pytest.raises(ValueError, match="changed"), session.begin_nested():
        save(rejected_id)
    session.expire_all()
    assert session.get(ConsolidationRun, rejected_id) is None
    assert session.get(ReviewedSource, source_id) is None
    assert session.scalar(select(func.count()).select_from(MemoryAccount)) == 3
    assert session.scalar(select(func.count()).select_from(MemoryAccountRevision)) == 4
    assert session.scalar(select(func.count()).select_from(MemoryAccountReplacement)) == 0

    proposal.account_replacements[1].base_revision_number = 2
    reads.append(
        ToolMessage(
            name="read_memory_account",
            tool_call_id="read-updated-combined",
            content=json.dumps(load_memory_account(session, account_id=combined_id)),
        )
    )
    consolidation_id = uuid4()
    saved = save(consolidation_id)
    session.expunge_all()
    assert save(consolidation_id) == saved
    work_id = saved["accounts"]["work"]["account_id"]
    family_id = saved["accounts"]["family"]["account_id"]
    assert saved.get("account_replacements") == [
        {
            "account_id": operation.account_id,
            "base_revision_number": operation.base_revision_number,
            "replacement_account_ids": [
                saved["accounts"][key]["account_id"] for key in operation.replacement_keys
            ],
            "source_message_ids": [source_id],
            "reason": operation.reason,
        }
        for operation in proposal.account_replacements
    ]
    merged = load_memory_account(session, account_id=duplicate_id)
    assert merged["account_id"] == person_id and merged["revision_number"] == 2
    assert load_memory_account(session, account_id=combined_id) == {
        "account_id": combined_id,
        "requested_account_id": combined_id,
        "status": "split",
        "replacement_account_ids": sorted([work_id, family_id]),
    }
    historical = load_memory_account(session, account_id=combined_id, revision_number=1)
    assert historical["entries"] == [{"content": source_content, "source_message_ids": [source_id]}]
    work = load_memory_account_revision(session, account_id=work_id)
    assert work is not None and work.links == (AccountLink(person_id, "about"),)
    assert session.scalar(select(func.count()).select_from(MemoryAccountRevision)) == 7
    assert session.scalar(select(func.count()).select_from(MemoryAccountReplacement)) == 3
    reviewed = session.get(ReviewedSource, source_id)
    assert reviewed is not None and reviewed.consolidation_id == consolidation_id
