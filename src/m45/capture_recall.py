from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from re import fullmatch
from typing import Annotated, Literal, Protocol, TypedDict, cast
from zoneinfo import ZoneInfo

from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from sqlalchemy import ColumnElement, and_, or_, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import NoResultFound
from sqlalchemy.orm import Session

from m45.capture_embeddings import EmbeddingIdentity, EmbeddingVector
from m45.daily_log import (
    DailyLogRevision,
    DailyLogRevisionSource,
    load_daily_source_messages,
    load_latest_daily_log_revision,
    processing_day_at,
)
from m45.search_index import (
    BrowseDirection,
    SearchPassage,
    SearchScope,
    format_daily_log_page,
    format_source_message_page,
    list_daily_logs,
    list_source_neighbors,
    rank_hybrid_passages,
    search_lexical_passages,
    source_passage_membership,
)
from m45.source_history import SourceMessage

ORIENTATION_MESSAGES_PER_DAY = 8
ORIENTATION_MESSAGE_CHARS = 900
ORIENTATION_LOG_CHARS = 3_500
RECALL_SEARCH_RESULT_LIMIT = 5
INDIA_TIME = ZoneInfo("Asia/Kolkata")
ROW_ID_PATTERN = r"^[1-9][0-9]{0,18}$"
MAX_ROW_ID = 2**63 - 1


class CaptureReadScope(Protocol):
    @property
    def source(self) -> str: ...
    @property
    def conversation_ids(self) -> tuple[str, ...]: ...
    @property
    def source_cutoff(self) -> datetime: ...
    @property
    def receipt_cutoff(self) -> datetime: ...


@dataclass(frozen=True)
class RecallScope:
    source: str
    conversation_ids: tuple[str, ...]
    current_conversation_id: str
    source_cutoff: datetime
    receipt_cutoff: datetime


class RecallEvidence(TypedDict):
    evidence: dict[str, object]
    references: list[str]
    limitations: list[str]


def _validate_row_id(value: str) -> str:
    if int(value) > MAX_ROW_ID:
        raise ValueError("canonical reference ID exceeds the supported range")
    return value


type RowId = Annotated[str, Field(pattern=ROW_ID_PATTERN), AfterValidator(_validate_row_id)]
type PageOffset = Annotated[int, Field(strict=True, ge=0, le=2**31 - 1)]


class RecallToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchArgs(RecallToolRequest):
    query: str = Field(min_length=1, max_length=500, pattern=r"\S")
    scope: SearchScope = "all"


class ReadSourceArgs(RecallToolRequest):
    source_message_id: RowId
    offset: PageOffset = 0


class ReadDailyArgs(RecallToolRequest):
    daily_log_revision_id: RowId
    offset: PageOffset = 0


class BrowseDatesArgs(RecallToolRequest):
    start_day: date
    end_day: date


class BrowseNeighborsArgs(RecallToolRequest):
    source_message_id: RowId
    direction: BrowseDirection


class SearchOperation(RecallToolRequest):
    name: Literal["search_memory"]
    args: SearchArgs


class ReadSourceOperation(RecallToolRequest):
    name: Literal["read_source_message"]
    args: ReadSourceArgs


class ReadDailyOperation(RecallToolRequest):
    name: Literal["read_daily_log"]
    args: ReadDailyArgs


class BrowseDatesOperation(RecallToolRequest):
    name: Literal["browse_daily_logs"]
    args: BrowseDatesArgs


class BrowseNeighborsOperation(RecallToolRequest):
    name: Literal["browse_source_conversation"]
    args: BrowseNeighborsArgs


type RecallOperation = Annotated[
    SearchOperation
    | ReadSourceOperation
    | ReadDailyOperation
    | BrowseDatesOperation
    | BrowseNeighborsOperation,
    Field(discriminator="name"),
]


def operation_reference(operation: RecallOperation) -> str | None:
    if isinstance(operation, ReadSourceOperation | BrowseNeighborsOperation):
        return f"source_message:{operation.args.source_message_id}"
    if isinstance(operation, ReadDailyOperation):
        return f"daily_log_revision:{operation.args.daily_log_revision_id}"
    return None


def scoped_source_eligibility(scope: CaptureReadScope) -> ColumnElement[bool]:
    return and_(
        SourceMessage.source == scope.source,
        SourceMessage.conversation_id.in_(scope.conversation_ids),
        SourceMessage.source_committed_at.is_not(None),
        SourceMessage.source_committed_at < scope.source_cutoff,
        SourceMessage.captured_at < scope.receipt_cutoff,
    )


def scoped_daily_revision_eligibility(scope: CaptureReadScope) -> ColumnElement[bool]:
    membership = (
        select(DailyLogRevisionSource.source_message_id)
        .where(DailyLogRevisionSource.daily_log_revision_id == DailyLogRevision.id)
        .correlate(DailyLogRevision)
    )
    invalid_membership = membership.join(
        SourceMessage, SourceMessage.id == DailyLogRevisionSource.source_message_id
    ).where(~scoped_source_eligibility(scope))
    return and_(
        DailyLogRevision.created_at < scope.receipt_cutoff,
        DailyLogRevision.as_of <= scope.receipt_cutoff,
        membership.exists(),
        ~invalid_membership.exists(),
    )


def authorize_recall_references(
    session: Session, scope: CaptureReadScope, references: Sequence[str]
) -> bool:
    source_ids: set[int] = set()
    revision_ids: set[int] = set()
    for reference in references:
        kind, _, row_string = reference.partition(":")
        if not fullmatch(ROW_ID_PATTERN, row_string) or int(row_string) > MAX_ROW_ID:
            return False
        match kind:
            case "source_message":
                source_ids.add(int(row_string))
            case "daily_log_revision":
                revision_ids.add(int(row_string))
            case _:
                return False
    if source_ids and source_ids != set(
        session.scalars(
            select(SourceMessage.id).where(
                SourceMessage.id.in_(source_ids), scoped_source_eligibility(scope)
            )
        )
    ):
        return False
    return not revision_ids or revision_ids == set(
        session.scalars(
            select(DailyLogRevision.id).where(
                DailyLogRevision.id.in_(revision_ids), scoped_daily_revision_eligibility(scope)
            )
        )
    )


def _passage_scope(scope: CaptureReadScope) -> ColumnElement[bool]:
    return or_(
        and_(
            SearchPassage.source == scope.source,
            SearchPassage.conversation_id.in_(scope.conversation_ids),
            source_passage_membership(scoped_source_eligibility(scope)),
        ),
        SearchPassage.daily_log_revision_id.in_(
            select(DailyLogRevision.id).where(scoped_daily_revision_eligibility(scope))
        ),
    )


def _identified_evidence(rows: Sequence[dict[str, object]], *, key: str, kind: str) -> list[str]:
    references: list[str] = []
    for row in rows:
        row_id = str(row[key])
        row[key] = row_id
        references.append(f"{kind}:{row_id}")
    return references


def load_recall_orientation(
    session: Session, scope: RecallScope, active_entry_ids: frozenset[str]
) -> RecallEvidence:
    current_day = processing_day_at(scope.source_cutoff)
    days: list[dict[str, object]] = []
    references: list[str] = []
    limited = False
    source_scope = scoped_source_eligibility(scope)
    revision_scope = scoped_daily_revision_eligibility(scope)
    for day in (current_day - timedelta(days=1), current_day):
        log = load_latest_daily_log_revision(
            session, processing_day=day, eligibility=revision_scope
        )
        uncovered = source_scope
        if active_entry_ids:
            uncovered = and_(
                uncovered,
                ~and_(
                    SourceMessage.conversation_id == scope.current_conversation_id,
                    SourceMessage.message_id.in_(active_entry_ids),
                ),
            )
        log_data: dict[str, object] | None = None
        if log is not None:
            covered = select(DailyLogRevisionSource.source_message_id).where(
                DailyLogRevisionSource.daily_log_revision_id == log.id
            )
            uncovered = and_(uncovered, SourceMessage.id.not_in(covered))
            truncated = len(log.content) > ORIENTATION_LOG_CHARS
            log_data = {
                "daily_log_revision_id": str(log.id),
                "revision_number": log.revision_number,
                "as_of_ist": log.as_of.astimezone(INDIA_TIME).isoformat(),
                "content": log.content[:ORIENTATION_LOG_CHARS],
                "truncated": truncated,
            }
            references.append(f"daily_log_revision:{log.id}")
            limited |= truncated
        recent = load_daily_source_messages(
            session,
            processing_day=day,
            eligible_sources=(scope.source,),
            eligibility=uncovered,
            latest_limit=ORIENTATION_MESSAGES_PER_DAY + 1,
        )
        limited |= len(recent) > ORIENTATION_MESSAGES_PER_DAY
        additional: list[dict[str, object]] = []
        for row in recent[-ORIENTATION_MESSAGES_PER_DAY:]:
            committed_at = row.source_committed_at
            if committed_at is None:
                raise ValueError("recall source eligibility requires an original commit time")
            truncated = len(row.content) > ORIENTATION_MESSAGE_CHARS
            additional.append(
                {
                    "source_message_id": str(row.id),
                    "source": row.source,
                    "conversation_id": row.conversation_id,
                    "role": row.role,
                    "captured_at_ist": row.captured_at.astimezone(INDIA_TIME).isoformat(),
                    "source_committed_at_ist": committed_at.astimezone(INDIA_TIME).isoformat(),
                    "content": row.content[:ORIENTATION_MESSAGE_CHARS],
                    "truncated": truncated,
                }
            )
            references.append(f"source_message:{row.id}")
            limited |= truncated
        days.append(
            {
                "processing_day": day.isoformat(),
                "daily_log": log_data,
                "additional_source_messages": additional,
            }
        )
    return {
        "evidence": {
            "prepared_at_ist": scope.receipt_cutoff.astimezone(INDIA_TIME).isoformat(),
            "source_cutoff_ist": scope.source_cutoff.astimezone(INDIA_TIME).isoformat(),
            "current_processing_day": current_day.isoformat(),
            "days": days,
        },
        "references": references,
        "limitations": (
            ["Daily orientation contains bounded previews for part of the available evidence."]
            if limited
            else []
        ),
    }


def _search_recall(
    engine: Engine,
    scope: CaptureReadScope,
    args: SearchArgs,
    *,
    query_embedding: EmbeddingVector | None,
    embedding_config: EmbeddingIdentity | None,
) -> RecallEvidence:
    eligibility = _passage_scope(scope)
    with Session(engine) as session:
        if query_embedding is not None and embedding_config is not None:
            passages, semantic_coverage = rank_hybrid_passages(
                session,
                query=args.query,
                query_embedding=query_embedding,
                embedding_config=embedding_config.model_dump(mode="json"),
                scope=args.scope,
                limit=RECALL_SEARCH_RESULT_LIMIT,
                eligibility=eligibility,
            )
            limitations = (
                []
                if semantic_coverage
                else ["No compatible memory vectors were indexed. Results use keyword matching."]
            )
        else:
            passages = search_lexical_passages(
                session,
                query=args.query,
                scope=args.scope,
                limit=RECALL_SEARCH_RESULT_LIMIT,
                eligibility=eligibility,
            )
            semantic_coverage = False
            limitations = ["Semantic memory search was unavailable. Results use keyword matching."]
    matches: list[dict[str, object]] = []
    references: set[str] = set()
    for passage in passages:
        metadata = passage.details.copy()
        if passage.daily_log_revision_id is not None:
            row_id = str(passage.daily_log_revision_id)
            metadata["daily_log_revision_id"] = row_id
            references.add(f"daily_log_revision:{row_id}")
        else:
            ids = [str(value) for value in cast(list[int], metadata["source_message_ids"])]
            metadata["source_message_ids"] = ids
            references.update(f"source_message:{row_id}" for row_id in ids)
        matches.append({"passage_id": passage.id, "text": passage.content, "metadata": metadata})
    return {
        "evidence": {
            "scope": args.scope,
            "search_mode": "hybrid" if semantic_coverage else "lexical",
            "matches": matches,
        },
        "references": sorted(references),
        "limitations": limitations,
    }


def _run_scoped_read(
    session: Session,
    scope: CaptureReadScope,
    operation: ReadSourceOperation
    | ReadDailyOperation
    | BrowseDatesOperation
    | BrowseNeighborsOperation,
) -> RecallEvidence:
    evidence: dict[str, object]
    if isinstance(operation, BrowseDatesOperation):
        dates = operation.args
        evidence = list_daily_logs(
            session,
            start_day=dates.start_day,
            end_day=dates.end_day,
            eligibility=scoped_daily_revision_eligibility(scope),
        )
        references = _identified_evidence(
            cast(list[dict[str, object]], evidence["logs"]),
            key="daily_log_revision_id",
            kind="daily_log_revision",
        )
    elif isinstance(operation, BrowseNeighborsOperation):
        neighbors = operation.args
        evidence = list_source_neighbors(
            session,
            source_message_id=int(neighbors.source_message_id),
            direction=neighbors.direction,
            eligibility=scoped_source_eligibility(scope),
        )
        evidence["anchor_source_message_id"] = neighbors.source_message_id
        if evidence["next_anchor_id"] is not None:
            evidence["next_anchor_id"] = str(evidence["next_anchor_id"])
        references = _identified_evidence(
            cast(list[dict[str, object]], evidence["messages"]),
            key="source_message_id",
            kind="source_message",
        )
    else:
        if isinstance(operation, ReadSourceOperation):
            source = operation.args
            row = session.scalars(
                select(SourceMessage).where(
                    SourceMessage.id == int(source.source_message_id),
                    scoped_source_eligibility(scope),
                )
            ).one()
            page = format_source_message_page(row, offset=source.offset)
            key, kind = "source_message_id", "source_message"
        else:
            daily = operation.args
            revision = session.scalars(
                select(DailyLogRevision).where(
                    DailyLogRevision.id == int(daily.daily_log_revision_id),
                    scoped_daily_revision_eligibility(scope),
                )
            ).one()
            page = format_daily_log_page(revision, offset=daily.offset)
            key, kind = "daily_log_revision_id", "daily_log_revision"
        metadata = cast(dict[str, object], page.metadata)
        references = _identified_evidence([metadata], key=key, kind=kind)
        evidence = {"page_id": page.id, "text": page.page_content, "metadata": metadata}
    return {"evidence": evidence, "references": references, "limitations": []}


def run_recall_tool(
    engine: Engine,
    scope: CaptureReadScope,
    operation: RecallOperation,
    *,
    query_embedding: EmbeddingVector | None = None,
    embedding_config: EmbeddingIdentity | None = None,
) -> RecallEvidence:
    if isinstance(operation, SearchOperation):
        return _search_recall(
            engine,
            scope,
            operation.args,
            query_embedding=query_embedding,
            embedding_config=embedding_config,
        )
    try:
        with Session(engine) as session:
            return _run_scoped_read(session, scope, operation)
    except (NoResultFound, ValueError):
        return {
            "evidence": {"status": "unavailable"},
            "references": [],
            "limitations": ["The requested memory record or page could not be read."],
        }
