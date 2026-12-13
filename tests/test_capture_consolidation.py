from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from threading import Barrier
from typing import TypedDict, Unpack
from uuid import UUID, uuid4

import pytest
from pydantic import TypeAdapter
from sqlalchemy import delete, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from m45 import capture_consolidation
from m45.capture_consolidation import (
    ConsolidationConflict,
    ConsolidationLimit,
    ConsolidationOperation,
    ConsolidationSave,
    ConsolidationToolResult,
    prepare_capture_apply,
    prepare_capture_consolidation,
    run_capture_consolidation_tool,
    save_capture_consolidation,
    validate_capture_consolidation,
)
from m45.consolidation import ConsolidationProposal
from m45.consolidation_runs import ConsolidationRun, ReviewedSource, save_consolidation
from m45.memory_accounts import (
    AccountLink,
    CitedEntry,
    MemoryAccount,
    MemoryAccountLink,
    MemoryAccountReplacement,
    MemoryAccountRevision,
    MemoryEntry,
    MemoryEntrySource,
    append_memory_account_revision,
    replace_memory_account,
)
from m45.memory_ambiguities import MemoryAmbiguity
from m45.source_history import SourceMessage, capture_source_message

PROCESSING_DAY = date(2014, 1, 16)
TOOL = TypeAdapter[ConsolidationOperation](ConsolidationOperation)
EMPTY_PROPOSAL: dict[str, object] = {
    "accounts": [],
    "ambiguities": [],
    "resolutions": [],
    "merge_split_notes": [],
    "limitations": [],
}


class Scope(TypedDict):
    processing_day: date
    source: str
    conversation_ids: tuple[str, ...]
    signing_key: bytes


@pytest.fixture
def scope(engine: Engine) -> Iterator[Scope]:
    source = f"kiln:{uuid4()}"
    yield {
        "processing_day": PROCESSING_DAY,
        "source": source,
        "conversation_ids": ("biking", "health"),
        "signing_key": uuid4().bytes,
    }
    with Session(engine) as session, session.begin():
        sources = select(SourceMessage.id).where(SourceMessage.source == source)
        revisions = (
            select(MemoryEntry.account_revision_id)
            .join(MemoryEntrySource, MemoryEntrySource.entry_id == MemoryEntry.id)
            .where(MemoryEntrySource.source_message_id.in_(sources))
        )
        account_ids = list(
            session.scalars(
                select(MemoryAccountRevision.account_id)
                .where(MemoryAccountRevision.id.in_(revisions))
                .distinct()
            )
        )
        revision_ids = select(MemoryAccountRevision.id).where(
            MemoryAccountRevision.account_id.in_(account_ids)
        )
        entry_ids = select(MemoryEntry.id).where(MemoryEntry.account_revision_id.in_(revision_ids))
        run_ids = list(
            session.scalars(
                select(ReviewedSource.consolidation_id).where(
                    ReviewedSource.source_message_id.in_(sources)
                )
            )
        )
        source_ids = list(session.scalars(sources))
        session.execute(
            delete(MemoryAmbiguity).where(MemoryAmbiguity.source_message_ids.overlap(source_ids))
        )
        session.execute(
            delete(MemoryAccountLink).where(MemoryAccountLink.account_revision_id.in_(revision_ids))
        )
        session.execute(
            delete(MemoryAccountReplacement).where(
                MemoryAccountReplacement.account_id.in_(account_ids)
            )
        )
        session.execute(delete(MemoryEntrySource).where(MemoryEntrySource.entry_id.in_(entry_ids)))
        session.execute(delete(MemoryEntry).where(MemoryEntry.id.in_(entry_ids)))
        session.execute(
            delete(MemoryAccountRevision).where(MemoryAccountRevision.id.in_(revision_ids))
        )
        session.execute(delete(MemoryAccount).where(MemoryAccount.id.in_(account_ids)))
        session.execute(
            delete(ReviewedSource).where(ReviewedSource.source_message_id.in_(source_ids))
        )
        session.execute(delete(ConsolidationRun).where(ConsolidationRun.id.in_(run_ids)))
        session.execute(delete(SourceMessage).where(SourceMessage.id.in_(source_ids)))


def _capture(
    engine: Engine, scope: Scope, text: str, day: int, conversation: str = "biking"
) -> str:
    with Session(engine) as session, session.begin():
        row = capture_source_message(
            session,
            source=scope["source"],
            conversation_id=conversation,
            message_id=str(uuid4()),
            role="user",
            content=text,
            source_committed_at=datetime(2014, 1, day, 2, tzinfo=UTC),
        )
        return str(row.id)


def _save_review(engine: Engine, day: date, sources: tuple[str, ...]) -> None:
    ids = frozenset(map(int, sources))
    with Session(engine) as session, session.begin():
        save_consolidation(
            session,
            consolidation_id=uuid4(),
            processing_day=day,
            proposal=ConsolidationProposal.model_validate(EMPTY_PROPOSAL),
            reviewed_source_ids=ids,
            initial_source_ids=ids,
            investigation_messages=[],
        )


def _account(
    engine: Engine,
    *,
    title: str,
    source_ids: tuple[str, ...],
    account_id: str | None = None,
    links: tuple[AccountLink, ...] = (),
) -> str:
    with Session(engine) as session, session.begin():
        account = (
            MemoryAccount(kind="ongoing_matter")
            if account_id is None
            else session.get_one(MemoryAccount, int(account_id))
        )
        if account_id is None:
            session.add(account)
            session.flush()
        append_memory_account_revision(
            session,
            account_id=account.id,
            base_revision_number=0 if account_id is None else 1,
            title=title,
            entries=(CitedEntry(title, frozenset(map(int, source_ids))),),
            links=links,
        )
        return str(account.id)


def _investigate(
    engine: Engine, anchor: str, name: str, args: dict[str, object], **scope: Unpack[Scope]
) -> ConsolidationToolResult:
    return run_capture_consolidation_tool(
        engine,
        anchor=anchor,
        operation=TOOL.validate_python({"name": name, "args": args}),
        **scope,
    )


def _state(engine: Engine) -> tuple[int, ...]:
    tables = (
        MemoryAccount,
        MemoryAccountRevision,
        MemoryEntry,
        MemoryEntrySource,
        MemoryAccountLink,
        MemoryAccountReplacement,
        MemoryAmbiguity,
        ConsolidationRun,
        ReviewedSource,
    )
    with Session(engine) as session:
        return tuple(
            session.scalar(select(func.count()).select_from(table)) or 0 for table in tables
        )


def test_preview_preserves_complete_day_exact_pending_and_cited_replacement(
    engine: Engine, scope: Scope
) -> None:
    original = _capture(engine, scope, "I expect to take the blue bicycle tomorrow.", 15)
    account_id = _account(engine, title="Bicycle plan", source_ids=(original,))
    _save_review(engine, date(2014, 1, 15), (original,))
    reviewed = _capture(engine, scope, "I met Mira at the bicycle shed.", 16)
    _save_review(engine, PROCESSING_DAY, (reviewed,))
    correction = _capture(
        engine, scope, "I took the red bicycle. Mira may need a helmet next week.", 16, "health"
    )
    _capture(engine, scope, "FOREIGN CONVERSATION SENTINEL", 16, "foreign")
    before = _state(engine)

    draft = prepare_capture_consolidation(engine, **scope)
    assert draft is not None
    assert draft["source_message_ids"] == [reviewed, correction]
    assert draft["pending_source_message_ids"] == [correction]
    assert "I met Mira" in draft["evidence"]
    assert "FOREIGN CONVERSATION SENTINEL" not in draft["evidence"]
    assert draft["evidence"].endswith("null")
    search = _investigate(
        engine, draft["anchor"], "search_memory_accounts", {"query": "bicycle"}, **scope
    )
    assert search["evidence"]["matches"] == [
        {
            "account_id": account_id,
            "kind": "ongoing_matter",
            "revision_number": 1,
            "title": "Bicycle plan",
        }
    ]
    read = _investigate(
        engine, draft["anchor"], "read_memory_account", {"account_id": account_id}, **scope
    )
    assert read["evidence"]["entries"] == [
        {"content": "Bicycle plan", "source_message_ids": [original]}
    ]
    assert read["receipt"] is not None and search["receipt"] is not None
    proposal: dict[str, object] = {
        **EMPTY_PROPOSAL,
        "accounts": [
            {
                "key": "bicycle",
                "account_id": account_id,
                "base_revision_number": 1,
                "kind": "ongoing_matter",
                "title": "Bicycle choice",
                "entries": [
                    {
                        "content": "Expected blue; took red.",
                        "source_message_ids": [original, correction],
                    }
                ],
                "links": [],
                "reason": "Record confirmed outcome and preserve the initial intention.",
            },
            {
                "key": "mira",
                "account_id": None,
                "base_revision_number": None,
                "kind": "profile",
                "title": "Mira",
                "entries": [
                    {
                        "content": "Mira may need a helmet next week.",
                        "source_message_ids": [correction],
                    }
                ],
                "links": [{"target": f"memory_account:{account_id}", "role": "about"}],
                "reason": "Retain the possible upcoming need.",
            },
        ],
        "ambiguities": [
            {
                "description": "Whether Mira needs a helmet remains unclear.",
                "source_message_ids": [correction],
                "related_account_refs": ["mira"],
            }
        ],
    }
    with pytest.raises(ConsolidationConflict, match="unobserved"):
        validate_capture_consolidation(
            engine,
            anchor=draft["anchor"],
            proposal=proposal,
            tool_reads=(search["receipt"],),
            **scope,
        )
    later = _capture(engine, scope, "An original day message that arrived after preparation.", 16)
    preview = validate_capture_consolidation(
        engine, anchor=draft["anchor"], proposal=proposal, tool_reads=(read["receipt"],), **scope
    )
    assert preview["proposal"] == proposal
    assert preview["pending_source_message_ids"] == [correction]
    assert _state(engine) == before
    next_draft = prepare_capture_consolidation(engine, **scope)
    assert next_draft is not None
    assert next_draft["pending_source_message_ids"] == [correction, later]
    with pytest.raises(ConsolidationConflict, match="different preview"):
        validate_capture_consolidation(
            engine,
            anchor=next_draft["anchor"],
            proposal=proposal,
            tool_reads=(read["receipt"],),
            **scope,
        )
    with pytest.raises(ConsolidationConflict, match="outside this scope"):
        _investigate(
            engine,
            draft["anchor"],
            "read_memory_account",
            {"account_id": account_id},
            **{**scope, "conversation_ids": ("biking",)},
        )
    with pytest.raises(ConsolidationConflict, match="unavailable"):
        validate_capture_consolidation(
            engine,
            anchor=draft["anchor"],
            proposal=proposal,
            tool_reads=(read["receipt"] + "1",),
            **scope,
        )
    _save_review(engine, PROCESSING_DAY, (correction,))
    third_draft = prepare_capture_consolidation(engine, **scope)
    assert third_draft is not None
    assert third_draft["source_message_ids"] == [reviewed, correction, later]
    assert third_draft["pending_source_message_ids"] == [later]


def test_scope_seals_account_citations_links_and_question_reads(
    engine: Engine, scope: Scope
) -> None:
    source_id = _capture(engine, scope, "I may tune the guitar tomorrow.", 16)
    foreign_id = _capture(engine, scope, "private evidence", 16, "foreign")
    foreign_account = _account(engine, title="Guitar private", source_ids=(foreign_id,))
    blocked = _account(
        engine,
        title="Guitar linked",
        source_ids=(source_id,),
        links=(AccountLink(int(foreign_account), "about"),),
    )
    visible = _account(engine, title="Guitar tunings", source_ids=(source_id,))
    with Session(engine) as session, session.begin():
        question = MemoryAmbiguity(
            description="Which guitar tuning?",
            source_message_ids=[int(source_id)],
            related_account_ids=[int(visible)],
        )
        foreign = MemoryAmbiguity(
            description="Unapproved guitar question",
            source_message_ids=[int(source_id)],
            related_account_ids=[int(foreign_account)],
        )
        session.add_all([question, foreign])
        session.flush()
        question_id, foreign_question = str(question.id), str(foreign.id)

    draft = prepare_capture_consolidation(engine, **scope)
    assert draft is not None
    search = _investigate(
        engine, draft["anchor"], "search_memory_accounts", {"query": "guitar"}, **scope
    )
    assert search["references"] == [f"memory_account:{visible}"]
    for blocked_id in (blocked, foreign_account):
        read = _investigate(
            engine, draft["anchor"], "read_memory_account", {"account_id": blocked_id}, **scope
        )
        assert read["evidence"] == {"status": "unavailable"}
        assert read["receipt"] is None
    questions = _investigate(
        engine, draft["anchor"], "search_memory_ambiguities", {"query": "guitar"}, **scope
    )
    assert questions["references"] == [f"memory_ambiguity:{question_id}"]
    assert questions["receipt"] is None
    with pytest.raises(ConsolidationConflict, match="unavailable"):
        prepare_capture_consolidation(engine, ambiguity_ids=(foreign_question,), **scope)
    resolution: dict[str, object] = {
        **EMPTY_PROPOSAL,
        "resolutions": [
            {"ambiguity_id": question_id, "reason": "Fixture", "source_message_ids": [source_id]}
        ],
    }
    with pytest.raises(ConsolidationConflict, match="unobserved"):
        validate_capture_consolidation(
            engine, anchor=draft["anchor"], proposal=resolution, tool_reads=(), **scope
        )
    read = _investigate(
        engine, draft["anchor"], "read_memory_ambiguity", {"ambiguity_id": question_id}, **scope
    )
    assert read["receipt"] is not None
    assert (
        validate_capture_consolidation(
            engine,
            anchor=draft["anchor"],
            proposal=resolution,
            tool_reads=(read["receipt"],),
            **scope,
        )["proposal"]
        == resolution
    )
    _save_review(engine, PROCESSING_DAY, (source_id,))
    assigned = prepare_capture_consolidation(engine, ambiguity_ids=(question_id,), **scope)
    assert assigned is not None
    assert assigned["pending_source_message_ids"] == []
    assert (
        validate_capture_consolidation(
            engine, anchor=assigned["anchor"], proposal=resolution, tool_reads=(), **scope
        )["proposal"]
        == resolution
    )


def test_approved_preview_applies_once_through_concurrent_and_late_retries(
    engine: Engine, scope: Scope, monkeypatch: pytest.MonkeyPatch
) -> None:
    covered = _capture(engine, scope, "I bought a guitar case.", 16)
    previously_reviewed = _capture(engine, scope, "I have a guitar.", 16)
    _save_review(engine, PROCESSING_DAY, (previously_reviewed,))
    draft = prepare_capture_consolidation(engine, **scope)
    assert draft is not None
    candidate: dict[str, object] = {
        **EMPTY_PROPOSAL,
        "accounts": [
            {
                "key": "case",
                "account_id": None,
                "base_revision_number": None,
                "kind": "event",
                "title": "Guitar case purchase",
                "entries": [{"content": "Bought a case.", "source_message_ids": [covered]}],
                "links": [],
                "reason": "Record the purchase.",
            },
        ],
    }
    persistent_key = uuid4().bytes
    validated = validate_capture_consolidation(
        engine,
        anchor=draft["anchor"],
        proposal=candidate,
        tool_reads=(),
        approval_signing_key=persistent_key,
        **scope,
    )
    assert "preview_id" in validated and "approval" in validated
    preview_id = UUID(validated["preview_id"])
    approval = validated["approval"]

    def save(proposal: dict[str, object]) -> ConsolidationSave:
        return save_capture_consolidation(
            engine,
            source=scope["source"],
            conversation_ids=scope["conversation_ids"],
            processing_day=PROCESSING_DAY,
            preview_id=preview_id,
            approval=approval,
            proposal=proposal,
            approval_signing_key=persistent_key,
        )

    before = _state(engine)
    with pytest.raises(ConsolidationConflict, match="differs from the reviewed preview"):
        save({**candidate, "limitations": ["Changed after review."]})
    assert _state(engine) == before

    with monkeypatch.context() as transport_limit:
        transport_limit.setattr(capture_consolidation, "MAX_CONSOLIDATION_RESPONSE_BYTES", 64)
        with pytest.raises(ConsolidationLimit):
            save(validated["proposal"])
    assert _state(engine) == before

    synchronize = Barrier(2)

    def concurrent_save() -> ConsolidationSave:
        synchronize.wait(timeout=10)
        return save(validated["proposal"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [pool.submit(concurrent_save) for _ in range(2)]
        outcome = first.result(timeout=10)
        assert second.result(timeout=10) == outcome
    assert outcome["preview_id"] == str(preview_id)
    assert outcome["result"]["accounts"]["case"]["revision_number"] == 1
    assert outcome["result"]["accounts"]["case"]["reason"] == "Record the purchase."
    account_id = outcome["result"]["accounts"]["case"]["account_id"]
    with Session(engine) as session:
        reviewed = session.get_one(ReviewedSource, int(covered))
        old = session.get_one(ReviewedSource, int(previously_reviewed))
        assert reviewed.consolidation_id == preview_id
        assert old.consolidation_id != preview_id
        saved_account = session.get_one(MemoryAccount, int(account_id))
        assert saved_account.kind == "event"

    newly_arrived = _capture(engine, scope, "I returned the case.", 16)
    assert save(validated["proposal"]) == outcome
    with pytest.raises(ConsolidationConflict):
        save({**candidate, "limitations": ["Changed after commit."]})
    next_draft = prepare_capture_consolidation(engine, **scope)
    assert next_draft is not None
    assert next_draft["pending_source_message_ids"] == [newly_arrived]


@pytest.mark.parametrize("changed", ["pending", "investigated_account"])
def test_approval_requires_fresh_pending_and_complete_account_evidence(
    engine: Engine, scope: Scope, changed: str
) -> None:
    current_source = _capture(engine, scope, "I booked a guitar lesson.", 16)
    old_source = _capture(engine, scope, "I'm choosing a guitar teacher.", 15)
    account_id = _account(engine, title="Choosing a guitar teacher", source_ids=(old_source,))
    draft = prepare_capture_consolidation(engine, **scope)
    assert draft is not None
    account_read = _investigate(
        engine, draft["anchor"], "read_memory_account", {"account_id": account_id}, **scope
    )
    assert account_read["receipt"] is not None
    persistent_key = uuid4().bytes
    validated = validate_capture_consolidation(
        engine,
        anchor=draft["anchor"],
        proposal=EMPTY_PROPOSAL,
        tool_reads=(account_read["receipt"],),
        approval_signing_key=persistent_key,
        **scope,
    )
    assert "preview_id" in validated and "approval" in validated
    preview_id = UUID(validated["preview_id"])
    match changed:
        case "pending":
            _capture(engine, scope, "The lesson may move to Thursday.", 16)
            expected = "snapshot changed"
        case _:
            _account(
                engine,
                title="Guitar teacher confirmed",
                source_ids=(old_source,),
                account_id=account_id,
            )
            expected = "account changed"
    before = _state(engine)
    with pytest.raises(ConsolidationConflict, match=expected):
        save_capture_consolidation(
            engine,
            source=scope["source"],
            conversation_ids=scope["conversation_ids"],
            processing_day=PROCESSING_DAY,
            preview_id=preview_id,
            approval=validated["approval"],
            proposal=validated["proposal"],
            approval_signing_key=persistent_key,
        )
    assert _state(engine) == before
    with Session(engine) as session:
        assert session.get(ConsolidationRun, preview_id) is None
        assert session.get(ReviewedSource, int(current_source)) is None


def test_approval_keeps_requested_historical_revision_with_unchanged_head(
    engine: Engine, scope: Scope
) -> None:
    current_source = _capture(engine, scope, "I booked a weekend guitar lesson.", 16)
    prior_source = _capture(engine, scope, "I'm interested in guitar lessons.", 15)
    account_id = _account(engine, title="Lesson interest", source_ids=(prior_source,))
    _account(engine, title="Lesson planning", source_ids=(prior_source,), account_id=account_id)
    draft = prepare_capture_consolidation(engine, **scope)
    assert draft is not None
    read = _investigate(
        engine,
        draft["anchor"],
        "read_memory_account",
        {"account_id": account_id, "revision_number": 1},
        **scope,
    )
    assert read["evidence"]["revision_number"] == 1
    assert read["receipt"] is not None
    persistent_key = uuid4().bytes
    preview = validate_capture_consolidation(
        engine,
        anchor=draft["anchor"],
        proposal=EMPTY_PROPOSAL,
        tool_reads=(read["receipt"],),
        approval_signing_key=persistent_key,
        **scope,
    )
    assert "preview_id" in preview and "approval" in preview
    preview_id = UUID(preview["preview_id"])
    save_capture_consolidation(
        engine,
        source=scope["source"],
        conversation_ids=scope["conversation_ids"],
        processing_day=PROCESSING_DAY,
        preview_id=preview_id,
        approval=preview["approval"],
        proposal=preview["proposal"],
        approval_signing_key=persistent_key,
    )
    with Session(engine) as session:
        assert session.get_one(ReviewedSource, int(current_source)).consolidation_id == preview_id


def test_direct_apply_replays_the_logical_command_across_worker_restart(
    engine: Engine, scope: Scope
) -> None:
    pending = _capture(engine, scope, "I signed up for the guitar workshop.", 16)
    preview_id = uuid4()
    preparation = prepare_capture_apply(engine, preview_id=preview_id, ambiguity_ids=(), **scope)
    assert preparation is not None and "anchor" in preparation
    original_read = _investigate(
        engine,
        preparation["anchor"],
        "read_source_message",
        {"source_message_id": pending},
        **scope,
    )
    assert original_read["receipt"] is not None
    retry = prepare_capture_apply(engine, preview_id=preview_id, ambiguity_ids=(), **scope)
    assert retry is not None and "anchor" in retry
    assert retry["anchor"] != preparation["anchor"]
    with pytest.raises(ConsolidationConflict, match="different preview"):
        validate_capture_consolidation(
            engine,
            anchor=retry["anchor"],
            proposal=EMPTY_PROPOSAL,
            tool_reads=(original_read["receipt"],),
            **scope,
        )
    validated = validate_capture_consolidation(
        engine,
        anchor=retry["anchor"],
        proposal=EMPTY_PROPOSAL,
        tool_reads=(),
        **scope,
    )
    assert "preview_id" in validated and "approval" in validated
    assert validated["preview_id"] == str(preview_id)
    assert "account_replacements" not in validated["proposal"]

    approval = validated["approval"]

    def save(proposal: dict[str, object], *, direct: bool) -> ConsolidationSave:
        return save_capture_consolidation(
            engine,
            source=scope["source"],
            conversation_ids=scope["conversation_ids"],
            processing_day=scope["processing_day"],
            preview_id=preview_id,
            approval=approval,
            proposal=proposal,
            approval_signing_key=scope["signing_key"],
            apply_ambiguity_ids=() if direct else None,
        )

    with pytest.raises(ConsolidationConflict, match="differs from the reviewed preview"):
        save(validated["proposal"], direct=False)
    with pytest.raises(ConsolidationConflict, match="differs from the reviewed preview"):
        save({**EMPTY_PROPOSAL, "limitations": ["changed"]}, direct=True)

    result = save(validated["proposal"], direct=True)
    late = _capture(engine, scope, "I registered for the Saturday session.", 16)
    restarted: Scope = {**scope, "signing_key": uuid4().bytes}
    assert (
        prepare_capture_apply(
            engine,
            preview_id=preview_id,
            ambiguity_ids=(),
            **restarted,
        )
        == result
    )
    with pytest.raises(ConsolidationConflict, match="conflicts with a saved run"):
        prepare_capture_apply(
            engine,
            preview_id=preview_id,
            ambiguity_ids=("1",),
            **restarted,
        )
    fresh = prepare_capture_apply(engine, preview_id=uuid4(), ambiguity_ids=(), **restarted)
    assert fresh is not None and "anchor" in fresh
    assert fresh["pending_source_message_ids"] == [late]
    with Session(engine) as session:
        assert session.get_one(ReviewedSource, int(pending)).consolidation_id == preview_id
        assert session.get(ReviewedSource, int(late)) is None


def test_scoped_consolidation_keeps_retired_identities_and_operations_outside_the_pilot(
    engine: Engine, scope: Scope
) -> None:
    original = _capture(engine, scope, "I prefer the guitar in the studio.", 15)
    foreign = _capture(engine, scope, "A private guitar account.", 15, "foreign")
    _capture(engine, scope, "I scheduled a studio practice.", 16)
    predecessor = _account(engine, title="Guitar preference", source_ids=(original,))
    successor = _account(engine, title="Guitar private", source_ids=(foreign,))
    draft = prepare_capture_consolidation(engine, **scope)
    assert draft is not None
    assert "account_replacements" not in str(draft["proposal_schema"])
    read = _investigate(
        engine, draft["anchor"], "read_memory_account", {"account_id": predecessor}, **scope
    )
    assert read["receipt"] is not None
    replacement_proposal: dict[str, object] = {
        **EMPTY_PROPOSAL,
        "account_replacements": [
            {
                "account_id": predecessor,
                "base_revision_number": 1,
                "replacement_keys": ["guitar"],
                "source_message_ids": [original],
                "reason": "Identity change needs review.",
            },
        ],
    }
    with pytest.raises(ConsolidationConflict, match="identity changes require review"):
        validate_capture_consolidation(
            engine,
            anchor=draft["anchor"],
            proposal=replacement_proposal,
            tool_reads=(read["receipt"],),
            **scope,
        )
    key = uuid4().bytes
    validated = validate_capture_consolidation(
        engine,
        anchor=draft["anchor"],
        proposal=EMPTY_PROPOSAL,
        tool_reads=(read["receipt"],),
        approval_signing_key=key,
        **scope,
    )
    assert "preview_id" in validated and "approval" in validated

    with Session(engine) as session, session.begin():
        replace_memory_account(
            session,
            account_id=int(predecessor),
            replacement_account_ids=[int(successor)],
            base_revision_number=1,
        )

    with pytest.raises(ConsolidationConflict, match="account changed"):
        save_capture_consolidation(
            engine,
            source=scope["source"],
            conversation_ids=scope["conversation_ids"],
            processing_day=scope["processing_day"],
            preview_id=UUID(validated["preview_id"]),
            approval=validated["approval"],
            proposal=validated["proposal"],
            approval_signing_key=key,
        )
    current = prepare_capture_consolidation(engine, **scope)
    assert current is not None
    search = _investigate(
        engine, current["anchor"], "search_memory_accounts", {"query": "guitar"}, **scope
    )
    historical = _investigate(
        engine,
        current["anchor"],
        "read_memory_account",
        {"account_id": predecessor, "revision_number": 1},
        **scope,
    )
    assert search["evidence"] == {"matches": []}
    assert historical["evidence"] == {"status": "unavailable"}
    assert historical["receipt"] is None
