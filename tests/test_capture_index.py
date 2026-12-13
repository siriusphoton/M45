from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from json import dumps
from threading import Thread
from typing import TypedDict

import pytest
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from ollama import ResponseError
from pydantic import AnyHttpUrl
from sqlalchemy import delete, or_, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from m45 import capture_index, embeddings
from m45.capture_embeddings import EmbeddingIdentity
from m45.capture_index import CaptureIndexConflict, index_capture_day
from m45.capture_provider_index import (
    MAX_PROVIDER_EMBEDDINGS,
    ProviderEmbedding,
    ProviderPassage,
    commit_provider_index,
    prepare_provider_index,
)
from m45.config import Settings, load_settings
from m45.daily_log import DailyLogRevision, DailyLogRevisionSource, append_daily_log_revision
from m45.embeddings import prepare_embeddings
from m45.search_index import (
    SearchPassage,
    read_source_message_page,
    replace_daily_log_passages,
    replace_source_passages,
    search_lexical_passages,
)
from m45.source_history import SourceMessage, capture_source_message

SOURCE = "kiln:00000000-0000-4000-8000-000000000018"
CONVERSATION = "capture-index-fixture"
OUTSIDE = "outside-capture-index-fixture"
LEGACY_CONVERSATION = "capture-index-discord-legacy-fixture"
DAY = date(2026, 9, 13)
PROVIDER_IDENTITY = EmbeddingIdentity(
    api="openai-compatible",
    provider="fixture",
    model="embedding",
    endpoint_digest="a" * 64,
    dimensions=1024,
)


class ProviderIndexScope(TypedDict):
    source: str
    conversation_ids: tuple[str, ...]
    revision_id: int


def provider_vector(passage: ProviderPassage) -> ProviderEmbedding:
    return ProviderEmbedding(
        id=passage["id"], content_digest=passage["content_digest"], vector=[1.0] + [0.0] * 1023
    )


@pytest.fixture
def saved_revisions(engine: Engine) -> Iterator[tuple[int, int, int]]:
    with Session(engine) as session, session.begin():
        message = capture_source_message(
            session,
            source=SOURCE,
            conversation_id=CONVERSATION,
            message_id="input",
            role="user",
            content="The garden has a rosemary plant.",
            source_committed_at=datetime(2026, 9, 13, 5, tzinfo=UTC),
        )
        capture_source_message(
            session,
            source=SOURCE,
            conversation_id=OUTSIDE,
            message_id="other-input",
            role="user",
            content="The other garden has echinacea.",
            source_committed_at=datetime(2026, 9, 13, 5, tzinfo=UTC),
        )
        previous = append_daily_log_revision(
            session,
            processing_day=DAY,
            base_revision_number=0,
            content="## Garden\nThe garden has a hazelnut plant.",
            as_of=datetime.now(UTC),
            source_message_ids={message.id},
        )
        current = append_daily_log_revision(
            session,
            processing_day=DAY,
            base_revision_number=1,
            content="## Garden\nThe garden has a rosemary plant.",
            as_of=datetime.now(UTC),
            source_message_ids={message.id},
        )
        replace_daily_log_passages(session, processing_day=DAY)
        legacy_message = capture_source_message(
            session,
            source="discord",
            conversation_id=LEGACY_CONVERSATION,
            message_id="legacy-input",
            role="user",
            content="The standalone garden has an artichoke plant.",
        )
        replace_source_passages(session, source="discord", conversation_id=LEGACY_CONVERSATION)
        legacy_id = legacy_message.id
        ids = previous.id, current.id

    try:
        yield *ids, legacy_id
    finally:
        with Session(engine) as session, session.begin():
            session.execute(
                delete(SearchPassage).where(
                    or_(
                        SearchPassage.source == SOURCE,
                        SearchPassage.daily_log_revision_id.in_(ids),
                        (SearchPassage.source == "discord")
                        & (SearchPassage.conversation_id == LEGACY_CONVERSATION),
                    )
                )
            )
            session.execute(
                delete(DailyLogRevisionSource).where(
                    DailyLogRevisionSource.daily_log_revision_id.in_(ids)
                )
            )
            session.execute(delete(DailyLogRevision).where(DailyLogRevision.id.in_(ids)))
            session.execute(
                delete(SourceMessage).where(
                    or_(SourceMessage.source == SOURCE, SourceMessage.id == legacy_id)
                )
            )


def test_lexical_snapshot_survives_partial_embedding_and_retries_only_missing_work(
    engine: Engine,
    saved_revisions: tuple[int, int, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    earlier, current, legacy_id = saved_revisions
    calls: list[str] = []
    source_available = False
    model = OllamaEmbeddings(model="test")

    def fake_prepare(
        _settings: Settings, *, timeout: float, trust_env: bool, follow_redirects: bool
    ) -> tuple[OllamaEmbeddings, dict[str, object]]:
        assert timeout == 3 and trust_env is False and follow_redirects is False
        return model, {"model": "test", "dimensions": 1024}

    def embed_documents(_model: OllamaEmbeddings, texts: list[str]) -> list[list[float]]:
        # Source passages use the serialized original. The daily log retains its heading.
        target = "source" if texts[0].startswith("Source conversation") else "daily"
        calls.append(target)
        if target == "source" and not source_available:
            raise ResponseError("temporarily unavailable", status_code=503)
        return [[1.0] + [0.0] * 1023 for _ in texts]

    def skip_retry_delay(_seconds: float) -> None:
        return

    monkeypatch.setattr(embeddings, "prepare_embeddings", fake_prepare)
    monkeypatch.setattr(capture_index, "sleep", skip_retry_delay)
    monkeypatch.setattr(OllamaEmbeddings, "embed_documents", embed_documents)
    settings = load_settings().model_copy(
        update={"embedding_base_url": AnyHttpUrl("http://127.0.0.1:11434")}
    )

    def index() -> capture_index.CaptureIndexResult:
        return index_capture_day(engine, settings, SOURCE, (CONVERSATION,), current)

    def legacy_snapshot() -> tuple[str, str, datetime, Document]:
        with Session(engine) as session:
            (passage,) = search_lexical_passages(
                session, query="artichoke", scope="source_messages"
            )
            assert passage.source == "discord" and passage.conversation_id == LEGACY_CONVERSATION
            assert passage.details["source_message_ids"] == [legacy_id]
            assert session.get_one(SourceMessage, legacy_id).source_committed_at is None
            original = read_source_message_page(session, source_message_id=legacy_id)
            assert original.page_content.endswith("The standalone garden has an artichoke plant.")
            return passage.id, passage.content, passage.indexed_at, original

    legacy_before = legacy_snapshot()
    report = index()
    assert report == {"passage_count": 1, "embedded_count": 1, "embedding_status": "unavailable"}
    assert calls == ["daily", "source", "source", "source"]
    assert legacy_snapshot() == legacy_before
    with Session(engine) as session:
        hits = search_lexical_passages(session, query="rosemary")
        assert len(hits) == 2
        assert {hit.daily_log_revision_id for hit in hits} == {None, current}
        assert session.get_one(DailyLogRevision, earlier).revision_number == 1
        assert not search_lexical_passages(session, query="hazelnut")
        assert not search_lexical_passages(session, query="echinacea")

    source_available = True
    assert index() == {"passage_count": 1, "embedded_count": 1, "embedding_status": "complete"}
    assert index() == {"passage_count": 1, "embedded_count": 0, "embedding_status": "complete"}
    assert calls == ["daily", "source", "source", "source", "source"]
    assert legacy_snapshot() == legacy_before


def test_rejects_old_and_out_of_scope_revisions_before_indexing(
    engine: Engine, saved_revisions: tuple[int, int, int]
) -> None:
    earlier, current, _legacy_id = saved_revisions
    settings = load_settings().model_copy(
        update={"embedding_base_url": AnyHttpUrl("http://192.0.2.25:11434")}
    )
    with pytest.raises(CaptureIndexConflict, match="no longer current"):
        index_capture_day(engine, settings, SOURCE, (CONVERSATION,), earlier)
    with pytest.raises(CaptureIndexConflict, match="outside the capture scope"):
        index_capture_day(engine, settings, SOURCE, (OUTSIDE,), current)
    with Session(engine) as session:
        assert (
            session.scalar(select(SearchPassage.id).where(SearchPassage.source == SOURCE)) is None
        )

    # A remote endpoint is rejected for embeddings while the accepted lexical work remains.
    assert index_capture_day(engine, settings, SOURCE, (CONVERSATION,), current) == {
        "passage_count": 1,
        "embedded_count": 0,
        "embedding_status": "unavailable",
    }


def test_provider_index_refreshes_lexical_before_bounded_retry_and_reindexes_identity_changes(
    engine: Engine, saved_revisions: tuple[int, int, int]
) -> None:
    _, current, _ = saved_revisions
    scope: ProviderIndexScope = {
        "source": SOURCE,
        "conversation_ids": (CONVERSATION,),
        "revision_id": current,
    }
    assert prepare_provider_index(engine, **scope, embedding_config=None, refresh=True) == {
        "passage_count": 1,
        "items": [],
    }
    with Session(engine) as session:
        hits = search_lexical_passages(session, query="rosemary")
        assert {hit.daily_log_revision_id for hit in hits} == {current, None}
        assert all(hit.embedding_config is None for hit in hits)
    with Session(engine) as session, session.begin():
        capture_source_message(
            session,
            source=SOURCE,
            conversation_id=CONVERSATION,
            message_id="long-provider-input",
            role="user",
            content="scalable over many passages " * 1_900,
            source_committed_at=datetime(2026, 9, 13, 6, tzinfo=UTC),
        )

    first = prepare_provider_index(
        engine, **scope, embedding_config=PROVIDER_IDENTITY, refresh=True
    )
    assert len(first["items"]) == MAX_PROVIDER_EMBEDDINGS
    assert all(
        item["content_digest"] == sha256(item["content"].encode()).hexdigest()
        for item in first["items"]
    )
    first_vectors = [provider_vector(item) for item in first["items"]]

    def commit() -> int:
        return commit_provider_index(
            engine, **scope, embedding_config=PROVIDER_IDENTITY, embeddings=first_vectors
        )["embedded_count"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        attempted = [executor.submit(commit) for _ in range(2)]
        assert sorted(future.result(timeout=10) for future in attempted) == [
            0,
            MAX_PROVIDER_EMBEDDINGS,
        ]
    second = prepare_provider_index(
        engine, **scope, embedding_config=PROVIDER_IDENTITY, refresh=False
    )
    assert second["items"]
    assert {item["id"] for item in second["items"]}.isdisjoint(
        vector.id for vector in first_vectors
    )
    replacement_identity = PROVIDER_IDENTITY.model_copy(update={"endpoint_digest": "b" * 64})
    replacement = prepare_provider_index(
        engine, **scope, embedding_config=replacement_identity, refresh=False
    )
    assert replacement["items"] == first["items"]


def test_provider_index_rejects_foreign_or_changed_passages_without_partial_publication(
    engine: Engine, saved_revisions: tuple[int, int, int]
) -> None:
    earlier, current, legacy_id = saved_revisions
    scope: ProviderIndexScope = {
        "source": SOURCE,
        "conversation_ids": (CONVERSATION,),
        "revision_id": current,
    }
    legacy_text = "Scoped conversation has uncommitted legacy evidence."
    with Session(engine) as session, session.begin():
        legacy = capture_source_message(
            session,
            source=SOURCE,
            conversation_id=CONVERSATION,
            message_id="scoped-legacy",
            role="user",
            content=legacy_text,
        )
        scoped_legacy_id = legacy.id
        replace_source_passages(session, source=SOURCE, conversation_id=CONVERSATION)
    report = prepare_provider_index(
        engine, **scope, embedding_config=PROVIDER_IDENTITY, refresh=True
    )
    assert len(report["items"]) == 2
    assert all("rosemary" in item["content"] for item in report["items"])
    assert all(legacy_text not in item["content"] for item in report["items"])
    with Session(engine) as session:
        assert session.get_one(SourceMessage, scoped_legacy_id).content == legacy_text
    foreign_text = "Provider scope must exclude foreign canonical text."
    foreign_id = "provider-index:foreign-canonical-member"
    with Session(engine) as session, session.begin():
        session.add(
            SearchPassage(
                id=foreign_id,
                source=SOURCE,
                conversation_id=CONVERSATION,
                content=foreign_text,
                details={"source_message_ids": [legacy_id]},
            )
        )
    assert (
        prepare_provider_index(engine, **scope, embedding_config=PROVIDER_IDENTITY, refresh=False)[
            "items"
        ]
        == report["items"]
    )
    with pytest.raises(CaptureIndexConflict, match="outside the capture scope"):
        commit_provider_index(
            engine,
            **scope,
            embedding_config=PROVIDER_IDENTITY,
            embeddings=[
                provider_vector(report["items"][0]),
                provider_vector(
                    {
                        "id": foreign_id,
                        "content": foreign_text,
                        "content_digest": sha256(foreign_text.encode()).hexdigest(),
                    }
                ),
            ],
        )
    with pytest.raises(CaptureIndexConflict, match="no longer current"):
        prepare_provider_index(
            engine,
            source=SOURCE,
            conversation_ids=(CONVERSATION,),
            revision_id=earlier,
            embedding_config=PROVIDER_IDENTITY,
            refresh=False,
        )
    with Session(engine) as session, session.begin():
        changed = session.get_one(SearchPassage, report["items"][-1]["id"])
        changed.content += " A concurrent lexical update changed the passage."
    with pytest.raises(CaptureIndexConflict, match="passage changed"):
        commit_provider_index(
            engine,
            **scope,
            embedding_config=PROVIDER_IDENTITY,
            embeddings=[provider_vector(item) for item in report["items"]],
        )
    with Session(engine) as session:
        for item in report["items"]:
            assert session.get_one(SearchPassage, item["id"]).embedding_config is None


def test_pilot_loopback_embedding_omits_ambient_ollama_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authorization: list[str | None] = []
    configured_model = load_settings().embedding_model

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def send_fixture(self, body: dict[str, object]) -> None:
            authorization.append(self.headers.get("Authorization"))
            payload = dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            self.send_fixture({"models": [{"model": configured_model, "digest": "fixture"}]})

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_fixture({"embeddings": [[1.0] + [0.0] * 1023]})

    monkeypatch.setenv("OLLAMA_API_KEY", "synthetic-ambient-token")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            settings = load_settings().model_copy(
                update={"embedding_base_url": AnyHttpUrl(f"http://127.0.0.1:{server.server_port}")}
            )
            model, config = prepare_embeddings(
                settings, timeout=3, trust_env=False, follow_redirects=False
            )
            assert config["digest"] == "fixture"
            assert model.embed_documents(["sensitive synthetic text"]) == [[1.0] + [0.0] * 1023]
            assert authorization == [None, None]
        finally:
            server.shutdown()
            thread.join()
