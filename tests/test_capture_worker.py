from collections.abc import Generator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from http.client import HTTPConnection
from json import dumps, loads
from threading import Event, Thread
from typing import cast
from uuid import UUID

import pytest
from sqlalchemy import delete, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from m45 import capture_recall_state, capture_worker
from m45.capture_daily import CaptureDayConflict
from m45.capture_embeddings import EmbeddingIdentity, EmbeddingVector
from m45.capture_index import CaptureIndexConflict, CaptureIndexResult
from m45.capture_provider_index import (
    MAX_PROVIDER_EMBEDDINGS,
    CaptureProviderIndexLimit,
    ProviderEmbedding,
)
from m45.capture_recall import RecallEvidence, RecallOperation, RecallScope
from m45.capture_recall_state import MAX_RECALL_REQUEST_BYTES, CaptureRecallTurn
from m45.capture_worker import (
    MAX_CAPTURE_BYTES,
    MAX_CONSOLIDATION_REQUEST_BYTES,
    MAX_PROVIDER_INDEX_REQUEST_BYTES,
    create_capture_server,
)
from m45.config import Settings, load_settings
from m45.consolidation_runs import ConsolidationRun, ReviewedSource
from m45.source_history import SourceMessage

SOURCE = "kiln:00000000-0000-0000-0000-000000000001"
TOKEN = "capture-worker-test-token-with-enough-characters"
CAPTURE = {
    "source": SOURCE,
    "conversation_id": "123",
    "message_id": "456",
    "role": "user",
    "content": "  Evidence is stored exactly.\n",
    "source_committed_at": "2026-12-11T04:59:59+05:30",
}
EMBEDDING_CONFIG = {
    "api": "openai-compatible",
    "provider": "openai",
    "model": "fixture",
    "endpoint_digest": "a" * 64,
    "dimensions": 1024,
}
VECTOR = [0.25] * 1024


@contextmanager
def listening_worker(
    engine: Engine,
    *,
    settings: Settings | None = None,
    approval_signing_key: bytes | None = None,
) -> Generator[int]:
    with create_capture_server(
        engine, SOURCE, TOKEN, 0, settings=settings, approval_signing_key=approval_signing_key
    ) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def send_worker(
    port: int,
    path: str,
    body: Mapping[str, object] | bytes,
    *,
    token: str = TOKEN,
    declared_length: int | None = None,
) -> tuple[int, object]:
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    if declared_length is not None:
        headers["Content-Length"] = str(declared_length)
    try:
        connection.request(
            "POST", path, body if isinstance(body, bytes) else dumps(dict(body)), headers
        )
        response = connection.getresponse()
        raw = response.read()
        return response.status, cast(object, loads(raw)) if raw else None
    finally:
        connection.close()


def send_capture(
    port: int,
    body: Mapping[str, object] | bytes,
    *,
    token: str = TOKEN,
    declared_length: int | None = None,
) -> tuple[int, dict[str, str]]:
    status, result = send_worker(
        port, "/capture", body, token=token, declared_length=declared_length
    )
    return status, cast(dict[str, str], result)


def recall_anchor(turn_key: str, committed: datetime) -> dict[str, object]:
    return {
        "turn_key": turn_key,
        "conversation_ids": ["123", "124"],
        "current_conversation_id": "124",
        "committed_at": committed.isoformat(),
        "active_entry_ids": ["457"],
        "focus": 0,
    }


def test_recall_worker_freezes_cutoff_reuses_packet_and_allows_one_focus(engine: Engine) -> None:
    key = "a" * 64
    committed = datetime.now(UTC)
    anchor = recall_anchor(key, committed)
    before = {
        **CAPTURE,
        "message_id": "recall-earlier-source",
        "content": "Exact original before the recall cutoff.",
        "source_committed_at": (committed - timedelta(minutes=1)).isoformat(),
    }
    settings = load_settings()
    try:
        with listening_worker(engine, settings=settings) as port:
            status, earlier = send_capture(port, before)
            assert status == 200
            ref = f"source_message:{earlier['id']}"

            prepare = {**anchor, "action": "prepare"}
            status, orientation = send_worker(port, "/recall", prepare)
            assert status == 200
            assert isinstance(orientation, dict)
            assert orientation["status"] == "prepare"
            assert orientation["references"] == [ref]
            original_orientation: RecallEvidence = {
                "evidence": cast(dict[str, object], orientation["evidence"]),
                "references": [ref],
                "limitations": [],
            }

            status, late = send_capture(
                port, {**before, "message_id": "recall-late-receipt", "content": "Excluded late."}
            )
            assert status == 200
            assert send_worker(port, "/recall", prepare) == (200, orientation)
            assert send_worker(
                port,
                "/recall",
                {
                    **anchor,
                    "action": "tool",
                    "name": "read_source_message",
                    "args": {"source_message_id": late["id"]},
                },
            ) == (409, {"error": "recall_conflict"})
            assert send_worker(
                port,
                "/recall",
                {
                    **anchor,
                    "action": "save",
                    "packet": {
                        "notes": [
                            {"text": "Unexposed.", "references": [f"source_message:{late['id']}"]}
                        ],
                        "limitations": [],
                    },
                },
            ) == (409, {"error": "recall_conflict"})
            status, original = send_worker(
                port,
                "/recall",
                {
                    **anchor,
                    "action": "tool",
                    "name": "read_source_message",
                    "args": {"source_message_id": earlier["id"]},
                },
            )
            assert status == 200
            assert isinstance(original, dict)
            assert original["references"] == [ref]
            assert before["content"] in dumps(original)

            packet = {"notes": [{"text": "Initial note.", "references": [ref]}], "limitations": []}
            saved = {
                "status": "ready",
                "packet": packet,
                "focus_available": True,
                "orientation": original_orientation,
            }
            assert send_worker(port, "/recall", {**anchor, "action": "save", "packet": packet}) == (
                200,
                saved,
            )
            with Session(engine) as session:
                state = session.get_one(CaptureRecallTurn, (SOURCE, key))
                assert state.initial.get("orientation_digest")
                assert before["content"] not in dumps(state.initial)

        with listening_worker(engine, settings=settings) as port:
            assert send_worker(
                port,
                "/recall",
                {**prepare, "conversation_ids": ["124", "123"], "active_entry_ids": ["457", "458"]},
            ) == (200, saved)
            assert send_worker(port, "/recall", {**prepare, "conversation_ids": ["124"]}) == (
                409,
                {"error": "recall_conflict"},
            )

            focus = {**prepare, "focus": 1}
            status, focused = send_worker(port, "/recall", focus)
            assert status == 200
            assert isinstance(focused, dict) and focused["previous_packet"] == packet
            assert send_worker(port, "/recall", focus) == (409, {"error": "recall_conflict"})
            assert send_worker(port, "/recall", prepare) == (
                200,
                {**saved, "focus_available": False},
            )

            replacement: capture_recall_state.RecallPacket = {"notes": [], "limitations": []}
            complete = {**saved, "packet": replacement, "focus_available": False}
            assert send_worker(
                port, "/recall", {**focus, "action": "save", "packet": replacement}
            ) == (200, complete)
            assert send_worker(port, "/recall", focus) == (200, complete)
            assert send_worker(port, "/recall", prepare) == (200, complete)
            assert send_worker(port, "/recall", {**focus, "action": "save", "packet": packet}) == (
                200,
                complete,
            )

            another_anchor = {**prepare, "turn_key": "c" * 64}
            assert send_worker(port, "/recall", another_anchor)[0] == 200
            with Session(engine) as session, session.begin():
                session.execute(delete(SourceMessage).where(SourceMessage.id == int(earlier["id"])))
            assert send_worker(port, "/recall", prepare) == (409, {"error": "recall_conflict"})
            assert send_worker(
                port, "/recall", {**another_anchor, "action": "save", "packet": replacement}
            ) == (409, {"error": "recall_conflict"})
    finally:
        with Session(engine) as session, session.begin():
            session.execute(delete(CaptureRecallTurn).where(CaptureRecallTurn.source == SOURCE))
            session.execute(delete(SourceMessage).where(SourceMessage.source == SOURCE))


def test_recall_worker_validates_and_bounds_tools_while_capture_remains_ready(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    anchor = recall_anchor("b" * 64, datetime.now(UTC))
    prepare = {**anchor, "action": "prepare"}
    search = {
        **anchor,
        "action": "tool",
        "name": "search_memory",
        "args": {"query": "local synthetic fixture"},
    }
    search_with_vector = {
        **search,
        "query_embedding": VECTOR,
        "embedding_config": EMBEDDING_CONFIG,
    }
    entered = [Event(), Event()]
    release = Event()
    calls: list[int] = []

    def search_fixture(
        _engine: Engine,
        _scope: RecallScope,
        _op: RecallOperation,
        *,
        query_embedding: EmbeddingVector | None = None,
        embedding_config: EmbeddingIdentity | None = None,
    ) -> RecallEvidence:
        index = len(calls)
        calls.append(index)
        if index == 0:
            assert query_embedding == VECTOR
            assert embedding_config is not None
            assert embedding_config.model_dump(mode="json") == EMBEDDING_CONFIG
        else:
            assert query_embedding is None and embedding_config is None
        if index < len(entered):
            entered[index].set()
            assert release.wait(5)
        return {"evidence": {"matches": []}, "references": [], "limitations": ["No vectors."]}

    monkeypatch.setattr(capture_recall_state, "run_recall_tool", search_fixture)
    try:
        with listening_worker(engine) as port:
            assert send_worker(port, "/recall", prepare, token="wrong") == (
                401,
                {"error": "unauthorized"},
            )
            assert send_worker(
                port, "/recall", b"", declared_length=MAX_RECALL_REQUEST_BYTES + 1
            ) == (413, {"error": "request_too_large"})
            for changes in (
                {"current_conversation_id": "unapproved"},
                {"committed_at": "2026-12-12T00:00:00"},
                {"turn_key": "invalid"},
                {"active_entry_ids": ["457", "457"]},
                {"conversation_ids": ["124", "124"]},
            ):
                assert send_worker(port, "/recall", {**prepare, **changes}) == (
                    400,
                    {"error": "invalid_request"},
                )
            status, prepared = send_worker(port, "/recall", prepare)
            assert status == 200 and isinstance(prepared, dict)
            original_orientation: RecallEvidence = {
                "evidence": cast(dict[str, object], prepared["evidence"]),
                "references": [],
                "limitations": [],
            }
            for invalid_tool in (
                {**search, "name": "unapproved_tool"},
                {**search, "query_embedding": VECTOR},
                {**search, "embedding_config": EMBEDDING_CONFIG},
                {**search_with_vector, "query_embedding": VECTOR[:-1]},
                {**search_with_vector, "query_embedding": [float("nan"), *VECTOR[1:]]},
                {
                    **search_with_vector,
                    "name": "read_source_message",
                    "args": {"source_message_id": "1"},
                },
            ):
                assert send_worker(port, "/recall", invalid_tool) == (
                    400,
                    {"error": "invalid_request"},
                )

            with ThreadPoolExecutor(max_workers=2) as executor:
                active: list[Future[tuple[int, object]]] = []
                try:
                    for event, request in zip(entered, (search_with_vector, search), strict=True):
                        active.append(executor.submit(send_worker, port, "/recall", request))
                        assert event.wait(5)
                    assert send_worker(port, "/recall", search) == (
                        503,
                        {"error": "memory_unavailable"},
                    )
                    assert send_capture(port, CAPTURE)[0] == 200
                finally:
                    release.set()
                assert [result.result(5)[0] for result in active] == [200, 200]
            for _ in range(capture_recall_state.MAX_RECALL_TOOL_CALLS - len(entered)):
                assert send_worker(port, "/recall", search)[0] == 200
            assert send_worker(port, "/recall", search) == (413, {"error": "recall_limit"})
            assert len(calls) == capture_recall_state.MAX_RECALL_TOOL_CALLS
            assert send_worker(
                port,
                "/recall",
                {**anchor, "action": "save", "packet": {"notes": [], "limitations": []}},
            ) == (
                200,
                {
                    "status": "ready",
                    "packet": {"notes": [], "limitations": ["No vectors."]},
                    "focus_available": True,
                    "orientation": original_orientation,
                },
            )
    finally:
        with Session(engine) as session, session.begin():
            session.execute(delete(CaptureRecallTurn).where(CaptureRecallTurn.source == SOURCE))
            session.execute(delete(SourceMessage).where(SourceMessage.source == SOURCE))


def test_provider_index_wire_validates_identity_vectors_and_scope(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_item = {
        "id": "source:123:0",
        "content": "Synthetic evidence.",
        "content_digest": "b" * 64,
    }
    scope = {"conversation_ids": ["123", "124"], "revision_id": "7"}
    prepare = {**scope, "refresh": True}
    embeddings = [
        {
            "id": manifest_item["id"],
            "content_digest": manifest_item["content_digest"],
            "vector": VECTOR,
        }
    ]
    commit = {
        **scope,
        "embedding_config": EMBEDDING_CONFIG,
        "embeddings": embeddings,
    }

    def prepare_fixture(actual_engine: Engine, **params: object) -> dict[str, object]:
        assert actual_engine is engine
        assert params["source"] == SOURCE and params["conversation_ids"] == ("123", "124")
        if params["revision_id"] == 8:
            raise CaptureIndexConflict("Private revision details")
        assert params["revision_id"] == 7 and params["refresh"] is True
        identity = params["embedding_config"]
        if identity is None:
            return {"passage_count": 1, "items": []}
        assert isinstance(identity, EmbeddingIdentity)
        assert identity.model_dump(mode="json") == EMBEDDING_CONFIG
        return {"passage_count": 1, "items": [manifest_item]}

    def commit_fixture(actual_engine: Engine, **params: object) -> dict[str, int]:
        assert actual_engine is engine
        assert params["source"] == SOURCE and params["conversation_ids"] == ("123", "124")
        if params["revision_id"] == 9:
            raise CaptureProviderIndexLimit("Private indexing details")
        assert params["revision_id"] == 7
        identity = params["embedding_config"]
        assert isinstance(identity, EmbeddingIdentity)
        assert identity.model_dump(mode="json") == EMBEDDING_CONFIG
        vectors = cast(list[ProviderEmbedding], params["embeddings"])
        assert [item.model_dump(mode="json") for item in vectors] == embeddings
        return {"embedded_count": 1}

    monkeypatch.setattr(capture_worker, "prepare_provider_index", prepare_fixture)
    monkeypatch.setattr(capture_worker, "commit_provider_index", commit_fixture)
    with listening_worker(engine) as port:
        assert send_worker(port, "/index/prepare", prepare, token="wrong") == (
            401,
            {"error": "unauthorized"},
        )
        assert send_worker(
            port, "/index/commit", b"", declared_length=MAX_PROVIDER_INDEX_REQUEST_BYTES + 1
        ) == (413, {"error": "request_too_large"})
        assert send_worker(port, "/index/prepare", {**prepare, "revision_id": "8"}) == (
            409,
            {"error": "index_conflict"},
        )
        assert send_worker(port, "/index/prepare", prepare) == (
            200,
            {"passage_count": 1, "items": []},
        )
        assert send_worker(
            port, "/index/prepare", {**prepare, "embedding_config": EMBEDDING_CONFIG}
        ) == (200, {"passage_count": 1, "items": [manifest_item]})
        assert send_worker(port, "/index/commit", commit) == (200, {"embedded_count": 1})
        for invalid_commit in (
            {**commit, "embedding_config": {**EMBEDDING_CONFIG, "dimensions": 1536}},
            {**commit, "embedding_config": {**EMBEDDING_CONFIG, "api_key": "unexpected"}},
            {**commit, "embeddings": embeddings * (MAX_PROVIDER_EMBEDDINGS + 1)},
            {**commit, "embeddings": [{**manifest_item, "vector": VECTOR}]},
            {
                **commit,
                "embeddings": [
                    {
                        "id": manifest_item["id"],
                        "content_digest": manifest_item["content_digest"],
                        "vector": [float("inf"), *VECTOR[1:]],
                    }
                ],
            },
        ):
            assert send_worker(port, "/index/commit", invalid_commit) == (
                400,
                {"error": "invalid_request"},
            )
        assert send_worker(port, "/index/commit", {**commit, "revision_id": "9"}) == (
            413,
            {"error": "index_limit"},
        )


def test_auth_and_size_reject_requests_before_writing_capture(engine: Engine) -> None:
    with listening_worker(engine) as port:
        assert send_capture(port, CAPTURE, token="wrong") == (401, {"error": "unauthorized"})
        assert send_capture(port, b"", declared_length=MAX_CAPTURE_BYTES + 1) == (
            413,
            {"error": "capture_too_large"},
        )
        for value in (
            b"invalid JSON",
            {**CAPTURE, "source": "kiln:00000000-0000-0000-0000-000000000002"},
            {**CAPTURE, "role": "tool"},
            {**CAPTURE, "source_committed_at": "2026-12-11T04:59:59"},
            {**CAPTURE, "source_committed_at": 1796945399},
            {**CAPTURE, "content": "\x00"},
        ):
            assert send_capture(port, value) == (400, {"error": "invalid_capture"})

    with Session(engine) as session:
        assert (
            session.scalar(select(SourceMessage.id).where(SourceMessage.source == SOURCE)) is None
        )


def test_worker_restart_replays_identity_and_first_receipt(engine: Engine) -> None:
    try:
        with listening_worker(engine) as port:
            status, receipt = send_capture(port, CAPTURE)
            assert status == 200
        with listening_worker(engine) as restarted_port:
            assert send_capture(restarted_port, CAPTURE) == (200, receipt)
            assert send_capture(
                restarted_port, {**CAPTURE, "source_committed_at": "2026-12-10T23:29:59Z"}
            ) == (200, receipt)
            for edit in (
                {"role": "assistant"},
                {"content": "changed"},
                {"source_committed_at": "2026-12-11T05:00:00+05:30"},
            ):
                assert send_capture(restarted_port, {**CAPTURE, **edit}) == (
                    409,
                    {"error": "capture_conflict"},
                )

        with Session(engine) as session:
            record = session.scalars(
                select(SourceMessage).where(SourceMessage.source == SOURCE)
            ).one()
            assert str(record.id) == receipt["id"]
            assert record.captured_at == datetime.fromisoformat(receipt["captured_at"])
            assert record.source_committed_at == datetime.fromisoformat(
                CAPTURE["source_committed_at"]
            )
            assert record.content == CAPTURE["content"]
    finally:
        with Session(engine) as session, session.begin():
            session.execute(delete(SourceMessage).where(SourceMessage.source == SOURCE))


def test_consolidation_worker_authenticates_bounds_and_keeps_preview_read_only(
    engine: Engine,
) -> None:
    path = "/consolidation"
    day = {"conversation_ids": ["123"], "processing_day": "2026-12-10"}
    prepare = {**day, "action": "prepare"}
    proposal: dict[str, object] = {
        "accounts": [],
        "ambiguities": [],
        "resolutions": [],
        "merge_split_notes": [],
        "limitations": [],
    }
    capture = {**CAPTURE, "message_id": "consolidation-preview"}
    try:
        with listening_worker(engine) as port:
            assert send_worker(port, path, prepare, token="wrong") == (
                401,
                {"error": "unauthorized"},
            )
            assert send_worker(
                port, path, b"", declared_length=MAX_CONSOLIDATION_REQUEST_BYTES + 1
            ) == (413, {"error": "request_too_large"})
            malformed_requests: tuple[dict[str, object], ...] = (
                {**day, "action": "save", "proposal": proposal},
                {**prepare, "ambiguity_ids": ["1", "1"]},
                {**prepare, "ambiguity_ids": ["0"]},
                {**prepare, "conversation_ids": ["123", "123"]},
            )
            for malformed in malformed_requests:
                assert send_worker(port, path, malformed) == (400, {"error": "invalid_request"})
            assert send_worker(port, path, prepare) == (204, None)
            status, receipt = send_capture(port, capture)
            assert status == 200
            status, prepared = send_worker(port, path, prepare)
            assert status == 200
            assert isinstance(prepared, dict)
            payload = cast(dict[str, object], prepared)
            assert payload["pending_source_message_ids"] == [receipt["id"]]
            validate: dict[str, object] = {
                **day,
                "action": "validate",
                "anchor": payload["anchor"],
                "proposal": proposal,
                "tool_reads": [],
            }
            status, result = send_worker(port, path, validate)
            assert status == 200
            assert isinstance(result, dict)
            assert result["proposal"] == proposal
            assert result["pending_source_message_ids"] == [receipt["id"]]
            assert send_worker(port, path, {**validate, "anchor": "tampered.proof"}) == (
                409,
                {"error": "consolidation_conflict"},
            )
            assert send_worker(port, path, {**validate, "conversation_ids": ["124"]}) == (
                409,
                {"error": "consolidation_conflict"},
            )
        with listening_worker(engine) as port:
            assert send_worker(port, path, validate) == (409, {"error": "consolidation_conflict"})
            status, prepared = send_worker(port, path, prepare)
            assert status == 200
            assert isinstance(prepared, dict)
            assert prepared["pending_source_message_ids"] == [receipt["id"]]
    finally:
        with Session(engine) as session, session.begin():
            session.execute(delete(SourceMessage).where(SourceMessage.source == SOURCE))


def test_consolidation_worker_saves_the_exact_preview_after_restart(engine: Engine) -> None:
    path = "/consolidation"
    day = {"conversation_ids": ["123"], "processing_day": "2026-12-10"}
    proposal: dict[str, object] = {
        "accounts": [],
        "ambiguities": [],
        "resolutions": [],
        "merge_split_notes": [],
        "limitations": ["Synthetic reviewed preview."],
    }
    source_id: int | None = None
    run_id: UUID | None = None
    key = b"s" * 32
    try:
        with listening_worker(engine, approval_signing_key=key) as port:
            status, receipt = send_capture(port, {**CAPTURE, "message_id": "restart-save"})
            assert status == 200
            source_id = int(receipt["id"])
            status, prepared = send_worker(port, path, {**day, "action": "prepare"})
            assert status == 200 and isinstance(prepared, dict)
            prepared_payload = cast(dict[str, object], prepared)
            status, preview = send_worker(
                port,
                path,
                {
                    **day,
                    "action": "validate",
                    "anchor": prepared_payload["anchor"],
                    "tool_reads": [],
                    "proposal": proposal,
                },
            )
            assert status == 200 and isinstance(preview, dict)
            reviewed = cast(dict[str, object], preview)
            assert reviewed["proposal"] == proposal
            preview_id = reviewed["preview_id"]
            assert isinstance(preview_id, str)
            run_id = UUID(preview_id)
            save: dict[str, object] = {
                **day,
                "action": "save",
                "preview_id": preview_id,
                "approval": reviewed["approval"],
                "proposal": reviewed["proposal"],
            }
        with Session(engine) as session:
            assert session.get(ConsolidationRun, run_id) is None
            assert session.get(ReviewedSource, source_id) is None

        with listening_worker(engine) as port:
            assert send_worker(port, path, save) == (503, {"error": "consolidation_save_disabled"})
        with listening_worker(engine, approval_signing_key=key) as port:
            tampered = {**save, "proposal": {**proposal, "limitations": ["Replacement text."]}}
            assert send_worker(port, path, tampered) == (409, {"error": "consolidation_conflict"})
            assert send_worker(port, path, save, token="wrong") == (401, {"error": "unauthorized"})
            status, saved = send_worker(port, path, save)
            assert status == 200 and isinstance(saved, dict)
            assert saved["preview_id"] == preview_id
        with listening_worker(engine, approval_signing_key=key) as port:
            assert send_worker(port, path, save) == (200, saved)
            assert send_worker(port, path, tampered) == (409, {"error": "consolidation_conflict"})
        with Session(engine) as session:
            assert session.get_one(ReviewedSource, source_id).consolidation_id == run_id
    finally:
        with Session(engine) as session, session.begin():
            if source_id is not None:
                session.execute(
                    delete(ReviewedSource).where(ReviewedSource.source_message_id == source_id)
                )
            if run_id is not None:
                session.execute(delete(ConsolidationRun).where(ConsolidationRun.id == run_id))
            if source_id is not None:
                session.execute(delete(SourceMessage).where(SourceMessage.id == source_id))


def test_daily_worker_validates_and_forwards_scoped_snapshot_and_commit(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    day = {"processing_day": "2024-06-20", "conversation_ids": ["123", "124"]}
    snapshot = {
        "as_of": "2024-06-20T20:00:00.123456+00:00",
        "base_revision_number": 0,
        "source_message_ids": ["241", "242"],
        "instructions": "Fixture instructions",
        "quoted_sources": ["Fixture evidence"],
        "runtime_context": "Fixture cutoff",
    }
    receipt = {"revision_id": "243", "revision_number": 1, "passage_count": 2}

    def prepare(actual_engine: Engine, **params: object) -> object:
        assert actual_engine is engine
        assert params == {
            "source": SOURCE,
            "conversation_ids": ("123", "124"),
            "processing_day": date(2024, 6, 20),
        }
        return snapshot

    def commit(actual_engine: Engine, **params: object) -> dict[str, str | int]:
        assert actual_engine is engine
        assert params["source"] == SOURCE
        assert params["conversation_ids"] == ("123", "124")
        assert params["processing_day"] == date(2024, 6, 20)
        assert params["as_of"] == datetime.fromisoformat("2024-06-20T20:00:00.123456+00:00")
        assert params["base_revision_number"] == 0
        assert params["source_message_ids"] == ("241", "242")
        if params["content"] == "stale fixture":
            raise CaptureDayConflict("Private snapshot details must stay local")
        assert params["content"] == "Full daily revision"
        return receipt

    def empty_day(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(capture_worker, "prepare_capture_day", prepare)
    monkeypatch.setattr(capture_worker, "commit_capture_day", commit)
    with listening_worker(engine) as port:
        assert send_worker(port, "/daily/prepare", day, token="wrong") == (
            401,
            {"error": "unauthorized"},
        )
        assert send_worker(port, "/daily/prepare", b"", declared_length=MAX_CAPTURE_BYTES + 1) == (
            413,
            {"error": "request_too_large"},
        )
        for invalid_day in (
            {**day, "processing_day": "2024-06-31"},
            {**day, "conversation_ids": ["123", "123"]},
            {**day, "source": SOURCE},
        ):
            assert send_worker(port, "/daily/prepare", invalid_day) == (
                400,
                {"error": "invalid_request"},
            )
        assert send_worker(port, "/daily/prepare", day) == (200, snapshot)
        commit_body = {
            **day,
            "as_of": snapshot["as_of"],
            "base_revision_number": 0,
            "source_message_ids": ["241", "242"],
            "content": "Full daily revision",
        }
        assert send_worker(port, "/daily/commit", commit_body) == (200, receipt)
        assert send_worker(port, "/daily/commit", {**commit_body, "content": "stale fixture"}) == (
            409,
            {"error": "daily_conflict"},
        )
        for edit in (
            {"as_of": "2024-06-20T20:00:00"},
            {"source_message_ids": ["241", "241"]},
            {"source_message_ids": ["abc"]},
            {"source_message_ids": ["9223372036854775808"]},
        ):
            assert send_worker(port, "/daily/commit", {**commit_body, **edit}) == (
                400,
                {"error": "invalid_request"},
            )
        monkeypatch.setattr(capture_worker, "prepare_capture_day", empty_day)
        assert send_worker(port, "/daily/prepare", day) == (204, None)


def test_slow_index_does_not_block_capture_and_maintenance_stays_exclusive(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = Event()
    release = Event()
    index_result: CaptureIndexResult = {
        "passage_count": 3,
        "embedded_count": 0,
        "embedding_status": "unavailable",
    }

    def index(
        actual_engine: Engine,
        _settings: Settings,
        source: str,
        conversation_ids: tuple[str, ...],
        revision_id: int,
    ) -> CaptureIndexResult:
        assert actual_engine is engine
        assert source == SOURCE
        assert conversation_ids == ("123",)
        if revision_id == 8:
            raise ModuleNotFoundError(name="ollama")
        if revision_id == 9:
            raise CaptureIndexConflict("Private revision details must stay local")
        assert revision_id == 7
        started.set()
        assert release.wait(4)
        return index_result

    monkeypatch.setattr(capture_worker, "index_capture_day", index)
    scope = {"conversation_ids": ["123"]}
    try:
        with listening_worker(engine, settings=load_settings()) as port:
            assert send_worker(port, "/index/refresh", {**scope, "revision_id": "no"}) == (
                400,
                {"error": "invalid_request"},
            )
            assert send_worker(port, "/index/refresh", {**scope, "revision_id": "8"}) == (
                503,
                {"error": "memory_unavailable"},
            )
            assert send_worker(port, "/index/refresh", {**scope, "revision_id": "9"}) == (
                409,
                {"error": "index_conflict"},
            )
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(
                    send_worker, port, "/index/refresh", {**scope, "revision_id": "7"}
                )
                try:
                    assert started.wait(4)
                    assert send_capture(port, CAPTURE)[0] == 200
                    assert send_worker(
                        port, "/daily/prepare", {**scope, "processing_day": "2024-06-20"}
                    ) == (503, {"error": "memory_unavailable"})
                finally:
                    release.set()
                assert pending.result() == (200, index_result)
    finally:
        with Session(engine) as session, session.begin():
            session.execute(delete(SourceMessage).where(SourceMessage.source == SOURCE))
