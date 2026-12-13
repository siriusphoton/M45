from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from threading import Barrier
from typing import TypedDict, Unpack
from uuid import uuid4

import pytest
from sqlalchemy import delete, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from m45 import capture_daily
from m45.capture_daily import (
    CaptureDayConflict,
    CaptureDayDraft,
    CaptureDayReceipt,
    commit_capture_day,
    prepare_capture_day,
    read_capture_day_revision,
)
from m45.daily_log import DAILY_LOG_PROMPT, DailyLogRevision, DailyLogRevisionSource
from m45.search_index import SearchPassage, search_lexical_passages
from m45.source_history import SourceMessage, capture_source_message


class DayScope(TypedDict):
    processing_day: date
    source: str
    conversation_ids: tuple[str, ...]


@pytest.fixture
def day_scope(engine: Engine) -> Iterator[DayScope]:
    source = f"kiln:{uuid4()}"
    yield {
        "processing_day": date(2004, 9, 13),
        "source": source,
        "conversation_ids": ("active", "also-active"),
    }

    with Session(engine) as session, session.begin():
        source_ids = select(SourceMessage.id).where(
            SourceMessage.source.in_((source, f"{source}:foreign"))
        )
        revision_ids = list(
            session.scalars(
                select(DailyLogRevisionSource.daily_log_revision_id)
                .where(DailyLogRevisionSource.source_message_id.in_(source_ids))
                .distinct()
            )
        )
        session.execute(
            delete(SearchPassage).where(SearchPassage.daily_log_revision_id.in_(revision_ids))
        )
        session.execute(
            delete(DailyLogRevisionSource).where(
                DailyLogRevisionSource.daily_log_revision_id.in_(revision_ids)
            )
        )
        session.execute(delete(DailyLogRevision).where(DailyLogRevision.id.in_(revision_ids)))
        session.execute(delete(SourceMessage).where(SourceMessage.id.in_(source_ids)))


def _store_message(
    engine: Engine,
    *,
    source: str,
    content: str,
    conversation_id: str = "active",
    captured_at: datetime = datetime(2004, 9, 14, 1, tzinfo=UTC),
    source_committed_at: str | None = "2004-09-14T04:59:59+05:30",
) -> str:
    with Session(engine) as session, session.begin():
        message = capture_source_message(
            session,
            source=source,
            conversation_id=conversation_id,
            message_id=str(uuid4()),
            role="user",
            content=content,
            source_committed_at=(
                datetime.fromisoformat(source_committed_at) if source_committed_at else None
            ),
        )
        message.captured_at = captured_at
        return str(message.id)


def _commit_draft(
    engine: Engine, draft: CaptureDayDraft, content: str, **scope: Unpack[DayScope]
) -> CaptureDayReceipt:
    return commit_capture_day(
        engine,
        as_of=datetime.fromisoformat(draft["as_of"]),
        base_revision_number=draft["base_revision_number"],
        source_message_ids=tuple(draft["source_message_ids"]),
        content=content,
        **scope,
    )


def test_capture_day_respects_corpus_commit_day_and_exclusive_receipt_cutoff(
    engine: Engine, day_scope: DayScope
) -> None:
    source = day_scope["source"]
    _store_message(
        engine,
        source=source,
        captured_at=datetime(2004, 9, 13, 10, tzinfo=UTC),
        source_committed_at=None,
        content="Legacy evidence without commit provenance",
    )
    assert prepare_capture_day(engine, **day_scope) is None
    first_id = _store_message(engine, source=source, content="First authorized message")
    _store_message(engine, source=f"{source}:foreign", content="Foreign source")
    _store_message(
        engine, source=source, conversation_id="excluded", content="Foreign conversation"
    )
    _store_message(
        engine,
        source=source,
        source_committed_at="2004-09-14T05:00:00+05:30",
        content="Next processing day",
    )

    first = prepare_capture_day(engine, **day_scope)
    assert first is not None
    assert first["base_revision_number"] == 0
    assert first["source_message_ids"] == [first_id]
    assert first["instructions"] == DAILY_LOG_PROMPT
    assert len(first["quoted_sources"]) == 1
    assert "First authorized message" in first["quoted_sources"][0]
    assert (
        "Previous daily log (JSON string; null means no previous log):\nnull"
        in first["runtime_context"]
    )

    late_id = _store_message(
        engine,
        source=source,
        conversation_id="also-active",
        source_committed_at="2004-09-13T08:00:00+05:30",
        captured_at=datetime.fromisoformat(first["as_of"]),
        content="Late authorized message",
    )
    original = "# Daily log\n\n## Tasks\n\nOriginalcapture narrative"
    first_receipt = _commit_draft(engine, first, original, **day_scope)
    assert first_receipt["revision_number"] == 1
    assert first_receipt["passage_count"] > 0

    second = prepare_capture_day(engine, **day_scope)
    assert second is not None
    assert second["base_revision_number"] == 1
    assert second["source_message_ids"] == [late_id, first_id]
    assert "Late authorized message" in second["quoted_sources"][0]
    assert "Originalcapture narrative" in second["runtime_context"]

    with pytest.raises(CaptureDayConflict, match="membership changed"):
        omitted: CaptureDayDraft = {**second, "source_message_ids": [first_id]}
        _commit_draft(engine, omitted, "Omitted evidence", **day_scope)
    updated = "# Daily log\n\n## Tasks\n\nUpdatedcapture narrative"
    receipt = _commit_draft(engine, second, updated, **day_scope)
    assert receipt["revision_number"] == 2
    with pytest.raises(CaptureDayConflict, match="revision changed"):
        _commit_draft(engine, first, "A stale daily log", **day_scope)

    with Session(engine) as session:
        first_revision = read_capture_day_revision(
            session,
            revision_id=int(first_receipt["revision_id"]),
            source=source,
            conversation_ids=day_scope["conversation_ids"],
        )
        assert first_revision.content == original
        assert first_revision.as_of == datetime.fromisoformat(first["as_of"])
        assert not search_lexical_passages(session, query="originalcapture", scope="daily_log")
        assert [
            passage.daily_log_revision_id
            for passage in search_lexical_passages(
                session, query="updatedcapture", scope="daily_log"
            )
        ] == [int(receipt["revision_id"])]
        assert set(
            session.scalars(
                select(DailyLogRevisionSource.source_message_id).where(
                    DailyLogRevisionSource.daily_log_revision_id == int(receipt["revision_id"])
                )
            )
        ) == {int(first_id), int(late_id)}


def test_capture_day_rejects_a_previous_revision_outside_the_requested_corpus(
    engine: Engine, day_scope: DayScope
) -> None:
    source = day_scope["source"]
    _store_message(engine, source=source, content="Evidence from the original corpus")
    draft = prepare_capture_day(engine, **day_scope)
    assert draft is not None
    receipt = _commit_draft(engine, draft, "Private original log", **day_scope)

    foreign_scopes: tuple[DayScope, ...] = (
        {**day_scope, "source": f"{source}:foreign"},
        {**day_scope, "conversation_ids": ("also-active",)},
    )
    for scope in foreign_scopes:
        with pytest.raises(CaptureDayConflict, match="different corpus"):
            prepare_capture_day(engine, **scope)
        with pytest.raises(CaptureDayConflict, match="different corpus"):
            _commit_draft(engine, draft, "Unauthorized refresh", **scope)
        with (
            Session(engine) as session,
            pytest.raises(CaptureDayConflict, match="different corpus"),
        ):
            read_capture_day_revision(
                session,
                revision_id=int(receipt["revision_id"]),
                source=scope["source"],
                conversation_ids=scope["conversation_ids"],
            )


def test_capture_day_rolls_back_the_revision_and_lexical_replacement_together(
    engine: Engine, day_scope: DayScope, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store_message(engine, source=day_scope["source"], content="Retained source message")
    draft = prepare_capture_day(engine, **day_scope)
    assert draft is not None
    first = _commit_draft(engine, draft, "# Daily log\n\nRetainedcapture", **day_scope)
    assert first["passage_count"] == 1
    refresh = prepare_capture_day(engine, **day_scope)
    assert refresh is not None
    replace_passages = capture_daily.replace_daily_log_passages

    def fail_after_replacement(session: Session, *, processing_day: date) -> int:
        replace_passages(session, processing_day=processing_day)
        raise RuntimeError("forced publication failure")

    monkeypatch.setattr(capture_daily, "replace_daily_log_passages", fail_after_replacement)
    with pytest.raises(RuntimeError, match="forced publication failure"):
        _commit_draft(engine, refresh, "# Daily log\n\nFailedcapture", **day_scope)

    retry = prepare_capture_day(engine, **day_scope)
    assert retry is not None
    assert retry["base_revision_number"] == 1
    with Session(engine) as session:
        assert not search_lexical_passages(session, query="failedcapture", scope="daily_log")
        assert [
            passage.daily_log_revision_id
            for passage in search_lexical_passages(
                session, query="retainedcapture", scope="daily_log"
            )
        ] == [int(first["revision_id"])]


def test_capture_day_commits_only_one_writer_per_base_revision(
    engine: Engine, day_scope: DayScope
) -> None:
    _store_message(engine, source=day_scope["source"], content="Concurrent source message")
    draft = prepare_capture_day(engine, **day_scope)
    assert draft is not None
    ready = Barrier(2, timeout=5)

    def commit(content: str) -> CaptureDayReceipt | None:
        ready.wait()
        try:
            return _commit_draft(engine, draft, content, **day_scope)
        except CaptureDayConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(commit, ("# Daily log\n\nFirst", "# Daily log\n\nSecond")))

    assert results.count(None) == 1
    receipt = next(result for result in results if result is not None)
    assert receipt["revision_number"] == 1
    assert receipt["passage_count"] == 1
