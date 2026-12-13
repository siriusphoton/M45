from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from pydantic import TypeAdapter, ValidationError
from sqlalchemy import delete
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from m45.capture_embeddings import EmbeddingIdentity, EmbeddingVector
from m45.capture_recall import (
    RecallOperation,
    RecallScope,
    authorize_recall_references,
    load_recall_orientation,
    run_recall_tool,
)
from m45.daily_log import DailyLogRevision, DailyLogRevisionSource, processing_day_at
from m45.search_index import SearchPassage
from m45.source_history import SourceMessage, capture_source_message

SOURCE = "kiln:00000000-0000-4000-8000-000000000069"
FOREIGN = "kiln:00000000-0000-4000-8000-000000000070"
COMMIT_CUTOFF = datetime(2019, 7, 6, 1, tzinfo=UTC)
RECEIPT_CUTOFF = datetime(2026, 6, 7, 1, tzinfo=UTC)
SCOPE = RecallScope(SOURCE, ("1", "2"), "2", COMMIT_CUTOFF, RECEIPT_CUTOFF)
OPERATIONS = TypeAdapter[RecallOperation](RecallOperation)
QUERY_VECTORS = TypeAdapter[EmbeddingVector](EmbeddingVector)
EMBEDDING_IDENTITY = EmbeddingIdentity(
    api="openai-compatible",
    provider="fixture",
    model="fixture-embedding",
    endpoint_digest="8" * 64,
    dimensions=1024,
)


@pytest.fixture
def originals(engine: Engine) -> Iterator[dict[str, int]]:
    with Session(engine) as session, session.begin():
        originals: dict[str, int] = {}
        for label, source, conversation, message, committed in [
            ("outside", SOURCE, "3", "17", COMMIT_CUTOFF - timedelta(minutes=30)),
            ("foreign", FOREIGN, "1", "17", COMMIT_CUTOFF - timedelta(minutes=20)),
            ("legacy", SOURCE, "1", "18", None),
            ("future", SOURCE, "1", "19", COMMIT_CUTOFF),
            ("late", SOURCE, "1", "20", COMMIT_CUTOFF - timedelta(minutes=10)),
            ("original", SOURCE, "1", "17", COMMIT_CUTOFF - timedelta(minutes=5)),
            ("active", SOURCE, "2", "17", COMMIT_CUTOFF - timedelta(minutes=2)),
        ]:
            row = capture_source_message(
                session,
                source=source,
                conversation_id=conversation,
                message_id=message,
                role="user",
                content=f"Test fixture {label}",
                source_committed_at=committed,
            )
            row.captured_at = (
                RECEIPT_CUTOFF if label == "late" else RECEIPT_CUTOFF - timedelta(minutes=1)
            )
            originals[label] = row.id
    try:
        yield originals
    finally:
        with Session(engine) as session, session.begin():
            session.execute(delete(SourceMessage).where(SourceMessage.id.in_(originals.values())))


def test_orientation_uses_both_clocks_and_full_active_identity(
    engine: Engine, originals: dict[str, int]
) -> None:
    with Session(engine) as session:
        evidence = load_recall_orientation(session, SCOPE, frozenset({"17"}))
        assert evidence["references"] == [f"source_message:{originals['original']}"]
        assert "Test fixture original" in str(evidence["evidence"])
        for excluded in ("outside", "foreign", "legacy", "future", "late", "active"):
            assert f"Test fixture {excluded}" not in str(evidence["evidence"])
        assert authorize_recall_references(session, SCOPE, evidence["references"])
        for excluded in ("outside", "foreign", "legacy", "future", "late"):
            assert not authorize_recall_references(
                session, SCOPE, [f"source_message:{originals[excluded]}"]
            )
        assert not authorize_recall_references(
            session, SCOPE, ["source_message:9999999999999999999"]
        )


def test_recall_embedding_wire_rejects_nonfinite_nonnumeric_and_mismatched_dimensions() -> None:
    vector = [1] + [0.0] * 1023
    assert QUERY_VECTORS.validate_python(vector) == vector
    with pytest.raises(ValidationError):
        QUERY_VECTORS.validate_python(vector[1:])
    for invalid in (True, "0.2", float("nan"), float("inf"), 1e70):
        with pytest.raises(ValidationError):
            QUERY_VECTORS.validate_python([invalid, *vector[1:]])
    for zero in (0.0, -0.0, 2.0**-150):
        with pytest.raises(ValidationError):
            QUERY_VECTORS.validate_python([zero] * 1024)
    identity = EMBEDDING_IDENTITY.model_dump(mode="json")
    for extra in ({"api_key": "irrelevant"}, {"dimensions": 768}, {"endpoint_digest": "invalid"}):
        with pytest.raises(ValidationError):
            EmbeddingIdentity.model_validate({**identity, **extra})


def test_search_scopes_each_passage_before_ranking(
    engine: Engine, originals: dict[str, int]
) -> None:
    scoped = [originals["original"]]
    rows = [("valid", SOURCE, "1", scoped, "saffron")]
    rows.extend(
        (f"foreign-{position}", FOREIGN, "1", [originals["foreign"]], "saffron " * 30)
        for position in range(25)
    )
    for label in ("late", "legacy", "future"):
        rows.append((label, SOURCE, "1", [*scoped, originals[label]], "saffron " * 30))
    rows.append(("missing", SOURCE, "1", [*scoped, 2**63 - 1], "saffron " * 30))
    rows.append(("semantic", SOURCE, "2", [originals["active"]], "crocus"))
    rows.append(("other-model", SOURCE, "2", [originals["active"]], "flowers"))
    identity = EMBEDDING_IDENTITY.model_dump(mode="json")
    embedding = [1.0] + [0.0] * 1023
    with Session(engine) as session, session.begin():
        session.add_all(
            SearchPassage(
                id=f"recall-scope-{name}",
                source=source,
                conversation_id=conversation,
                content=text,
                details={"kind": "source_messages", "source_message_ids": ids},
                embedding=embedding,
                embedding_config=(
                    {**identity, "endpoint_digest": "9" * 64} if name == "other-model" else identity
                ),
            )
            for name, source, conversation, ids, text in rows
        )
    try:
        search = OPERATIONS.validate_python({"name": "search_memory", "args": {"query": "saffron"}})
        result = run_recall_tool(
            engine, SCOPE, search, query_embedding=embedding, embedding_config=EMBEDDING_IDENTITY
        )
        assert result["references"] == [
            f"source_message:{originals['original']}",
            f"source_message:{originals['active']}",
        ]
        assert result["evidence"]["search_mode"] == "hybrid"
        assert result["limitations"] == []
        matches = cast(list[dict[str, object]], result["evidence"]["matches"])
        assert [match["passage_id"] for match in matches] == [
            "recall-scope-valid",
            "recall-scope-semantic",
        ]
        lexical = run_recall_tool(engine, SCOPE, search)
        assert lexical["evidence"]["search_mode"] == "lexical"
        assert lexical["references"] == [f"source_message:{originals['original']}"]
        assert lexical["limitations"]
        matches = cast(list[dict[str, object]], lexical["evidence"]["matches"])
        assert [match["passage_id"] for match in matches] == ["recall-scope-valid"]
        incompatible = run_recall_tool(
            engine,
            SCOPE,
            search,
            query_embedding=embedding,
            embedding_config=EMBEDDING_IDENTITY.model_copy(update={"endpoint_digest": "a" * 64}),
        )
        assert incompatible["evidence"]["search_mode"] == "lexical"
        assert incompatible["evidence"]["matches"] == lexical["evidence"]["matches"]
        assert "compatible" in " ".join(incompatible["limitations"])
    finally:
        with Session(engine) as session, session.begin():
            session.execute(
                delete(SearchPassage).where(
                    SearchPassage.id.in_(f"recall-scope-{row[0]}" for row in rows)
                )
            )


def test_daily_orientation_and_canonical_reads_enforce_full_revision_membership(
    engine: Engine, originals: dict[str, int]
) -> None:
    day = processing_day_at(COMMIT_CUTOFF)
    revisions: list[int] = []
    with Session(engine) as session, session.begin():
        for number, (label, extra) in enumerate(
            [("first", None), ("current", None), ("foreign", originals["foreign"])], start=1
        ):
            revision = DailyLogRevision(
                processing_day=day,
                revision_number=number,
                content=f"Canonical fixture {label}",
                as_of=RECEIPT_CUTOFF - timedelta(seconds=1),
                created_at=RECEIPT_CUTOFF - timedelta(microseconds=1),
            )
            session.add(revision)
            session.flush()
            revisions.append(revision.id)
            members = [originals["original"]]
            if extra is not None:
                members.append(extra)
            session.add_all(
                DailyLogRevisionSource(
                    daily_log_revision_id=revision.id, source_message_id=source_message_id
                )
                for source_message_id in members
            )

    try:
        original, current, foreign = revisions
        with Session(engine) as session:
            evidence = load_recall_orientation(session, SCOPE, frozenset({"17"}))
            assert evidence["references"] == [f"daily_log_revision:{current}"]
            assert "Canonical fixture current" in str(evidence["evidence"])
            assert authorize_recall_references(session, SCOPE, [f"daily_log_revision:{original}"])
            assert not authorize_recall_references(
                session, SCOPE, [f"daily_log_revision:{foreign}"]
            )

        read = OPERATIONS.validate_python(
            {"name": "read_daily_log", "args": {"daily_log_revision_id": str(original)}}
        )
        history = run_recall_tool(engine, SCOPE, read)
        assert history["references"] == [f"daily_log_revision:{original}"]
        assert "Canonical fixture first" in str(history["evidence"]["text"])
        forbidden = OPERATIONS.validate_python(
            {"name": "read_daily_log", "args": {"daily_log_revision_id": str(foreign)}}
        )
        assert run_recall_tool(engine, SCOPE, forbidden)["references"] == []
        neighbor = OPERATIONS.validate_python(
            {
                "name": "browse_source_conversation",
                "args": {"source_message_id": str(originals["original"]), "direction": "before"},
            }
        )
        assert run_recall_tool(engine, SCOPE, neighbor)["references"] == []
    finally:
        with Session(engine) as session, session.begin():
            session.execute(
                delete(DailyLogRevisionSource).where(
                    DailyLogRevisionSource.daily_log_revision_id.in_(revisions)
                )
            )
            session.execute(delete(DailyLogRevision).where(DailyLogRevision.id.in_(revisions)))
