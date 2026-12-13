from collections.abc import Callable
from datetime import date, datetime
from hashlib import sha256
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from json import dumps
from os import environ
from re import fullmatch
from secrets import token_bytes
from socket import socket
from threading import BoundedSemaphore
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from m45.capture_consolidation import (
    MAX_CONSOLIDATION_APPROVAL,
    ConsolidationConflict,
    ConsolidationLimit,
    ConsolidationOperation,
    prepare_capture_apply,
    prepare_capture_consolidation,
    run_capture_consolidation_tool,
    save_capture_consolidation,
    validate_capture_consolidation,
)
from m45.capture_daily import CaptureDayConflict, commit_capture_day, prepare_capture_day
from m45.capture_embeddings import EmbeddingIdentity, EmbeddingVector
from m45.capture_index import CaptureIndexConflict, index_capture_day
from m45.capture_provider_index import (
    MAX_PROVIDER_EMBEDDINGS,
    CaptureProviderIndexLimit,
    ProviderEmbedding,
    commit_provider_index,
    prepare_provider_index,
)
from m45.capture_recall import RecallOperation, RowId
from m45.capture_recall_state import (
    MAX_ACTIVE_ENTRIES,
    MAX_RECALL_LIMITATION_CHARS,
    MAX_RECALL_LIMITATIONS,
    MAX_RECALL_NOTE_CHARS,
    MAX_RECALL_NOTE_REFERENCES,
    MAX_RECALL_NOTES,
    MAX_RECALL_REQUEST_BYTES,
    RecallConflict,
    RecallLimit,
    RecallPacket,
    RecallTurnAnchor,
    prepare_capture_recall,
    run_capture_recall_tool,
    save_capture_recall,
)
from m45.config import Settings, load_settings
from m45.database import create_database_engine
from m45.source_history import SourceMessageIdentityConflict, capture_source_message

MAX_CAPTURE_BYTES = 1_048_576
MAX_CONSOLIDATION_REQUEST_BYTES = 512 * 1024
MAX_PROVIDER_INDEX_REQUEST_BYTES = 256 * 1024
MAX_HANDLERS = 8
CAPTURE_PORT = 8766
SOURCE_PATTERN = r"kiln:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
TOKEN_PATTERN = r"[A-Za-z0-9._~-]{32,256}"
RECALL_HANDLERS = 2
type CaptureId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")]
type SourceIds = Annotated[tuple[CaptureId, ...], Field(min_length=1, max_length=32)]
type SocketServerRequest = socket | tuple[bytes, socket]


def parse_source_time(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("source time must be an ISO timestamp")
    return datetime.fromisoformat(value)


def parse_day(value: object) -> date:
    if not isinstance(value, str) or not fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("processing day must be an ISO date")
    return date.fromisoformat(value)


def validate_row_id(value: str) -> str:
    if not fullmatch(r"[1-9][0-9]{0,18}", value) or int(value) > 2**63 - 1:
        raise ValueError("invalid canonical row ID")
    return value


class WorkerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CaptureRequest(WorkerRequest):
    source: str
    conversation_id: CaptureId
    message_id: CaptureId
    role: Literal["user", "assistant"]
    content: str
    source_committed_at: Annotated[AwareDatetime, BeforeValidator(parse_source_time)]

    @field_validator("content")
    @classmethod
    def usable_text(cls, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError("content must contain text")
        return value


class ScopedRequest(WorkerRequest):
    conversation_ids: SourceIds

    @field_validator("conversation_ids")
    @classmethod
    def unique_conversations(cls, ids: tuple[str, ...]) -> tuple[str, ...]:
        if len(ids) != len(set(ids)):
            raise ValueError("conversation IDs must be unique")
        return ids


class PrepareRequest(ScopedRequest):
    processing_day: Annotated[date, BeforeValidator(parse_day)]


class CommitRequest(PrepareRequest):
    as_of: Annotated[AwareDatetime, BeforeValidator(parse_source_time)]
    base_revision_number: Annotated[int, Field(ge=0)]
    source_message_ids: Annotated[tuple[str, ...], Field(min_length=1)]
    content: str

    @field_validator("source_message_ids")
    @classmethod
    def unique_source_ids(cls, ids: tuple[str, ...]) -> tuple[str, ...]:
        if len(ids) != len(set(ids)):
            raise ValueError("source IDs must be unique")
        return tuple(validate_row_id(value) for value in ids)

    @field_validator("content")
    @classmethod
    def usable_text(cls, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError("content must contain text")
        return value


class IndexRequest(ScopedRequest):
    revision_id: str

    @field_validator("revision_id")
    @classmethod
    def valid_revision_id(cls, value: str) -> str:
        return validate_row_id(value)


class IndexPrepareRequest(IndexRequest):
    embedding_config: EmbeddingIdentity | None = None
    refresh: bool


class IndexCommitRequest(IndexRequest):
    embedding_config: EmbeddingIdentity
    embeddings: Annotated[
        list[ProviderEmbedding], Field(min_length=1, max_length=MAX_PROVIDER_EMBEDDINGS)
    ]


class RecallRequest(ScopedRequest):
    turn_key: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    current_conversation_id: CaptureId
    committed_at: Annotated[AwareDatetime, BeforeValidator(parse_source_time)]
    active_entry_ids: Annotated[tuple[CaptureId, ...], Field(max_length=MAX_ACTIVE_ENTRIES)]
    focus: Literal[0, 1]

    @model_validator(mode="after")
    def validate_anchor(self) -> "RecallRequest":
        if self.current_conversation_id not in self.conversation_ids:
            raise ValueError("recall conversation must belong to scope")
        if len(set(self.active_entry_ids)) != len(self.active_entry_ids):
            raise ValueError("recall entry IDs must be unique")
        return self

    def for_source(self, source: str) -> RecallTurnAnchor:
        return RecallTurnAnchor(
            source=source,
            turn_key=self.turn_key,
            conversation_ids=self.conversation_ids,
            current_conversation_id=self.current_conversation_id,
            committed_at=self.committed_at,
            active_entry_ids=self.active_entry_ids,
        )


class RecallPrepareRequest(RecallRequest):
    action: Literal["prepare"]


class EvidenceToolRequest(WorkerRequest):
    name: str
    args: dict[str, JsonValue]
    query_embedding: EmbeddingVector | None = None
    embedding_config: EmbeddingIdentity | None = None

    @model_validator(mode="after")
    def validate_embedding(self) -> "EvidenceToolRequest":
        if (self.query_embedding is None) != (self.embedding_config is None):
            raise ValueError("the query vector and embedding identity must be supplied together")
        if self.query_embedding is not None and self.name != "search_memory":
            raise ValueError("query vectors are only accepted for memory search")
        return self


class RecallToolRequest(RecallRequest, EvidenceToolRequest):
    action: Literal["tool"]


type RecallReference = Annotated[
    str, StringConstraints(pattern=r"^(source_message|daily_log_revision):[1-9][0-9]{0,18}$")
]


class RecallNoteRequest(WorkerRequest):
    text: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_RECALL_NOTE_CHARS),
    ]
    references: Annotated[
        list[RecallReference], Field(min_length=1, max_length=MAX_RECALL_NOTE_REFERENCES)
    ]

    @field_validator("references")
    @classmethod
    def validate_refs(cls, values: list[str]) -> list[str]:
        for value in values:
            validate_row_id(value.split(":", maxsplit=1)[1])
        return values


class RecallPacketRequest(WorkerRequest):
    notes: Annotated[list[RecallNoteRequest], Field(max_length=MAX_RECALL_NOTES)]
    limitations: Annotated[
        list[
            Annotated[
                str,
                StringConstraints(
                    strip_whitespace=True, min_length=1, max_length=MAX_RECALL_LIMITATION_CHARS
                ),
            ]
        ],
        Field(max_length=MAX_RECALL_LIMITATIONS),
    ]

    def packet(self) -> RecallPacket:
        return {
            "notes": [{"text": note.text, "references": note.references} for note in self.notes],
            "limitations": self.limitations,
        }


class RecallSaveRequest(RecallRequest):
    action: Literal["save"]
    packet: RecallPacketRequest


type RecallBody = Annotated[
    RecallPrepareRequest | RecallToolRequest | RecallSaveRequest, Field(discriminator="action")
]
RECALL_BODY = TypeAdapter[RecallBody](RecallBody)
RECALL_OPERATION = TypeAdapter[RecallOperation](RecallOperation)

type ConsolidationProof = Annotated[
    str, StringConstraints(max_length=32_768, pattern=r"^[A-Za-z0-9_-]+[.][A-Za-z0-9_-]+$")
]


class ConsolidationAssignmentRequest(PrepareRequest):
    ambiguity_ids: Annotated[tuple[RowId, ...], Field(max_length=32)] = ()

    @field_validator("ambiguity_ids")
    @classmethod
    def unique_ambiguities(cls, ids: tuple[str, ...]) -> tuple[str, ...]:
        if len(ids) != len(set(ids)):
            raise ValueError("ambiguity IDs must be unique")
        return ids


class ConsolidationPrepareRequest(ConsolidationAssignmentRequest):
    action: Literal["prepare"]


class ConsolidationBeginApplyRequest(ConsolidationAssignmentRequest):
    action: Literal["begin_apply"]
    preview_id: UUID


class ConsolidationToolRequest(PrepareRequest, EvidenceToolRequest):
    action: Literal["tool"]
    anchor: ConsolidationProof


class ConsolidationValidateRequest(PrepareRequest):
    action: Literal["validate"]
    anchor: ConsolidationProof
    proposal: dict[str, JsonValue]
    tool_reads: Annotated[tuple[ConsolidationProof, ...], Field(max_length=20)]


class ConsolidationProposalRequest(PrepareRequest):
    preview_id: UUID
    approval: Annotated[
        str,
        StringConstraints(
            max_length=MAX_CONSOLIDATION_APPROVAL, pattern=r"^[A-Za-z0-9_-]+[.][A-Za-z0-9_-]+$"
        ),
    ]
    proposal: dict[str, JsonValue]


class ConsolidationSaveRequest(ConsolidationProposalRequest):
    action: Literal["save"]


class ConsolidationApplyRequest(ConsolidationProposalRequest, ConsolidationAssignmentRequest):
    action: Literal["apply"]


type ConsolidationBody = Annotated[
    ConsolidationPrepareRequest
    | ConsolidationBeginApplyRequest
    | ConsolidationToolRequest
    | ConsolidationValidateRequest
    | ConsolidationSaveRequest
    | ConsolidationApplyRequest,
    Field(discriminator="action"),
]
CONSOLIDATION_BODY = TypeAdapter[ConsolidationBody](ConsolidationBody)
CONSOLIDATION_OPERATION = TypeAdapter[ConsolidationOperation](ConsolidationOperation)


class CaptureServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler]) -> None:
        self.slots = BoundedSemaphore(MAX_HANDLERS)
        super().__init__(address, handler)

    def process_request(
        self, request: SocketServerRequest, client_address: tuple[str, int]
    ) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(
        self, request: SocketServerRequest, client_address: tuple[str, int]
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request: SocketServerRequest, client_address: tuple[str, int]) -> None:
        # The handler sends safe errors. A last-resort server error may contain evidence.
        return


def create_capture_server(
    engine: Engine,
    source: str,
    token: str,
    port: int,
    *,
    settings: Settings | None = None,
    approval_signing_key: bytes | None = None,
) -> HTTPServer:
    if not fullmatch(SOURCE_PATTERN, source):
        raise ValueError("M45_CAPTURE_SOURCE must be a kiln: UUID")
    if not fullmatch(TOKEN_PATTERN, token):
        raise ValueError("M45_CAPTURE_TOKEN must contain 32 to 256 URL-safe characters")
    if not 0 <= port <= 65535:
        raise ValueError("M45_CAPTURE_PORT must be a valid TCP port")
    if approval_signing_key is not None and len(approval_signing_key) != 32:
        raise ValueError("consolidation signing key must be 32 bytes")

    auth_digest = sha256(f"Bearer {token}".encode()).digest()
    consolidation_key = token_bytes(32)
    maintenance_slot = BoundedSemaphore(1)
    recall_slots = BoundedSemaphore(RECALL_HANDLERS)

    class CaptureHandler(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, format: str, *args: object) -> None:
            return

        def reply(self, status: int, body: object | None = None) -> None:
            encoded = (
                dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
                if body is not None
                else b""
            )
            try:
                self.send_response(status)
                if body is not None:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(encoded)
            except (ConnectionError, TimeoutError):
                pass

        def do_POST(self) -> None:
            if self.path not in {
                "/capture",
                "/consolidation",
                "/daily/prepare",
                "/daily/commit",
                "/index/refresh",
                "/index/prepare",
                "/index/commit",
                "/recall",
            }:
                self.reply(404, {"error": "not_found"})
                return
            presented = self.headers.get_all("Authorization", [])
            if len(presented) != 1 or not compare_digest(
                sha256(presented[0].encode()).digest(), auth_digest
            ):
                self.reply(401, {"error": "unauthorized"})
                return

            capture_route = self.path == "/capture"
            recall_route = self.path == "/recall"
            length_limit = {
                "/consolidation": MAX_CONSOLIDATION_REQUEST_BYTES,
                "/recall": MAX_RECALL_REQUEST_BYTES,
                "/index/prepare": MAX_PROVIDER_INDEX_REQUEST_BYTES,
                "/index/commit": MAX_PROVIDER_INDEX_REQUEST_BYTES,
            }.get(self.path, MAX_CAPTURE_BYTES)
            invalid_error = "invalid_capture" if capture_route else "invalid_request"
            lengths = self.headers.get_all("Content-Length", [])
            if (
                len(lengths) != 1
                or not fullmatch(r"[0-9]{1,10}", lengths[0])
                or "Transfer-Encoding" in self.headers
                or self.headers.get_content_type() != "application/json"
            ):
                self.reply(400, {"error": invalid_error})
                return
            length = int(lengths[0])
            if length > length_limit:
                error = "capture_too_large" if capture_route else "request_too_large"
                self.reply(413, {"error": error})
                return
            try:
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("incomplete capture body")
            except (ValueError, TimeoutError, ConnectionError):
                self.reply(400, {"error": invalid_error})
                return

            if capture_route:
                self.capture(body)
            elif recall_route:
                self.handle_memory(recall_slots, self.recall, body)
            elif self.path == "/consolidation":
                self.handle_memory(maintenance_slot, self.consolidate, body)
            else:
                self.handle_memory(maintenance_slot, self.maintain, body)

        def handle_memory(
            self,
            slots: BoundedSemaphore,
            run: Callable[[bytes], tuple[int, object]],
            body: bytes,
        ) -> None:
            if not slots.acquire(blocking=False):
                self.reply(503, {"error": "memory_unavailable"})
                return
            try:
                status, payload = run(body)
            finally:
                slots.release()
            self.reply(status, payload)

        def capture(self, body: bytes) -> None:
            try:
                capture = CaptureRequest.model_validate_json(body)
            except ValidationError:
                self.reply(400, {"error": "invalid_capture"})
                return
            if capture.source != source:
                self.reply(400, {"error": "invalid_capture"})
                return

            try:
                with Session(engine) as session, session.begin():
                    message = capture_source_message(
                        session,
                        source=capture.source,
                        conversation_id=capture.conversation_id,
                        message_id=capture.message_id,
                        role=capture.role,
                        content=capture.content,
                        source_committed_at=capture.source_committed_at,
                    )
                    receipt = {
                        "id": str(message.id),
                        "captured_at": message.captured_at.isoformat(),
                    }
            except SourceMessageIdentityConflict:
                self.reply(409, {"error": "capture_conflict"})
                return
            except SQLAlchemyError:
                self.reply(503, {"error": "capture_unavailable"})
                return
            self.reply(200, receipt)

        def recall(self, body: bytes) -> tuple[int, object]:
            try:
                recall = RECALL_BODY.validate_json(body)
                anchor = recall.for_source(source)
                if isinstance(recall, RecallPrepareRequest):
                    return 200, prepare_capture_recall(engine, anchor, recall.focus)
                if isinstance(recall, RecallSaveRequest):
                    return 200, save_capture_recall(
                        engine, anchor, recall.focus, recall.packet.packet()
                    )
                operation = RECALL_OPERATION.validate_python(
                    {"name": recall.name, "args": recall.args}
                )
                return 200, run_capture_recall_tool(
                    engine,
                    anchor,
                    recall.focus,
                    operation,
                    query_embedding=recall.query_embedding,
                    embedding_config=recall.embedding_config,
                )
            except RecallConflict:
                return 409, {"error": "recall_conflict"}
            except RecallLimit:
                return 413, {"error": "recall_limit"}
            except ValueError:
                return 400, {"error": "invalid_request"}
            except SQLAlchemyError:
                return 503, {"error": "memory_unavailable"}

        def consolidate(self, body: bytes) -> tuple[int, object]:
            try:
                request = CONSOLIDATION_BODY.validate_json(body)
                if isinstance(request, ConsolidationBeginApplyRequest):
                    started = prepare_capture_apply(
                        engine,
                        source=source,
                        conversation_ids=request.conversation_ids,
                        processing_day=request.processing_day,
                        preview_id=request.preview_id,
                        ambiguity_ids=request.ambiguity_ids,
                        signing_key=consolidation_key,
                    )
                    return (204, None) if started is None else (200, started)
                if isinstance(request, ConsolidationPrepareRequest):
                    prepared = prepare_capture_consolidation(
                        engine,
                        source=source,
                        conversation_ids=request.conversation_ids,
                        processing_day=request.processing_day,
                        ambiguity_ids=request.ambiguity_ids,
                        signing_key=consolidation_key,
                    )
                    return (204, None) if prepared is None else (200, prepared)
                if isinstance(request, ConsolidationToolRequest):
                    operation = CONSOLIDATION_OPERATION.validate_python(
                        {"name": request.name, "args": request.args}
                    )
                    return 200, run_capture_consolidation_tool(
                        engine,
                        source=source,
                        conversation_ids=request.conversation_ids,
                        processing_day=request.processing_day,
                        anchor=request.anchor,
                        operation=operation,
                        signing_key=consolidation_key,
                        query_embedding=request.query_embedding,
                        embedding_config=request.embedding_config,
                    )
                if isinstance(request, ConsolidationSaveRequest | ConsolidationApplyRequest):
                    direct = isinstance(request, ConsolidationApplyRequest)
                    key = approval_signing_key or (consolidation_key if direct else None)
                    if key is None:
                        return 503, {"error": "consolidation_save_disabled"}
                    return 200, save_capture_consolidation(
                        engine,
                        source=source,
                        conversation_ids=request.conversation_ids,
                        processing_day=request.processing_day,
                        preview_id=request.preview_id,
                        approval=request.approval,
                        proposal=dict[str, object](request.proposal),
                        approval_signing_key=key,
                        apply_ambiguity_ids=request.ambiguity_ids if direct else None,
                    )
                return 200, validate_capture_consolidation(
                    engine,
                    source=source,
                    conversation_ids=request.conversation_ids,
                    processing_day=request.processing_day,
                    anchor=request.anchor,
                    proposal=dict[str, object](request.proposal),
                    tool_reads=request.tool_reads,
                    signing_key=consolidation_key,
                    approval_signing_key=approval_signing_key,
                )
            except ConsolidationConflict:
                return 409, {"error": "consolidation_conflict"}
            except ConsolidationLimit:
                return 413, {"error": "consolidation_limit"}
            except ValueError:
                return 400, {"error": "invalid_request"}
            except SQLAlchemyError:
                return 503, {"error": "memory_unavailable"}

        def maintain(self, body: bytes) -> tuple[int, object]:
            try:
                if self.path == "/daily/prepare":
                    prepare = PrepareRequest.model_validate_json(body)
                    snapshot = prepare_capture_day(
                        engine,
                        source=source,
                        conversation_ids=prepare.conversation_ids,
                        processing_day=prepare.processing_day,
                    )
                    return (204, None) if snapshot is None else (200, snapshot)
                if self.path == "/daily/commit":
                    commit = CommitRequest.model_validate_json(body)
                    return 200, commit_capture_day(
                        engine,
                        source=source,
                        conversation_ids=commit.conversation_ids,
                        processing_day=commit.processing_day,
                        as_of=commit.as_of,
                        base_revision_number=commit.base_revision_number,
                        source_message_ids=commit.source_message_ids,
                        content=commit.content,
                    )
                if self.path == "/index/prepare":
                    prepare_index = IndexPrepareRequest.model_validate_json(body)
                    return 200, prepare_provider_index(
                        engine,
                        source=source,
                        conversation_ids=prepare_index.conversation_ids,
                        revision_id=int(prepare_index.revision_id),
                        embedding_config=prepare_index.embedding_config,
                        refresh=prepare_index.refresh,
                    )
                if self.path == "/index/commit":
                    commit_index = IndexCommitRequest.model_validate_json(body)
                    return 200, commit_provider_index(
                        engine,
                        source=source,
                        conversation_ids=commit_index.conversation_ids,
                        revision_id=int(commit_index.revision_id),
                        embedding_config=commit_index.embedding_config,
                        embeddings=commit_index.embeddings,
                    )
                index = IndexRequest.model_validate_json(body)
                if settings is None:
                    return 503, {"error": "memory_unavailable"}
                try:
                    return 200, index_capture_day(
                        engine, settings, source, index.conversation_ids, int(index.revision_id)
                    )
                except ModuleNotFoundError as error:
                    if error.name not in {"ollama", "langchain_ollama"}:
                        raise
                    return 503, {"error": "memory_unavailable"}
            except CaptureDayConflict:
                return 409, {"error": "daily_conflict"}
            except CaptureIndexConflict:
                return 409, {"error": "index_conflict"}
            except CaptureProviderIndexLimit:
                return 413, {"error": "index_limit"}
            except ValueError:
                return 400, {"error": "invalid_request"}
            except SQLAlchemyError:
                return 503, {"error": "memory_unavailable"}

    return CaptureServer(("127.0.0.1", port), CaptureHandler)


def main() -> None:
    if not environ.get("DATABASE_URL"):
        raise SystemExit("Set DATABASE_URL to the migrated pilot database.")
    try:
        settings = load_settings()
    except ValidationError:
        raise SystemExit("Check the capture worker settings.") from None
    configured_key = environ.get("M45_CONSOLIDATION_SIGNING_KEY")
    if configured_key is not None and not fullmatch(r"[0-9a-fA-F]{64}", configured_key):
        raise SystemExit("M45_CONSOLIDATION_SIGNING_KEY must contain 64 hexadecimal characters.")
    approval_signing_key = bytes.fromhex(configured_key) if configured_key is not None else None
    engine = create_database_engine(
        settings,
        connect_args={"connect_timeout": 4, "options": "-c statement_timeout=4000"},
    )
    try:
        try:
            server = create_capture_server(
                engine,
                source=environ.get("M45_CAPTURE_SOURCE", ""),
                token=environ.get("M45_CAPTURE_TOKEN", ""),
                port=int(environ.get("M45_CAPTURE_PORT", str(CAPTURE_PORT))),
                settings=settings,
                approval_signing_key=approval_signing_key,
            )
        except (ValueError, OSError):
            raise SystemExit(
                "Check M45_CAPTURE_SOURCE, M45_CAPTURE_TOKEN and M45_CAPTURE_PORT."
            ) from None
        with server:
            print(f"M45 capture listening on 127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
