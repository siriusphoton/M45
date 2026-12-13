from collections.abc import Sequence
from hashlib import sha256
from json import dumps
from typing import Annotated, TypedDict

from pydantic import BaseModel, ConfigDict, StringConstraints
from sqlalchemy import ColumnElement, and_, func, or_, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from m45.capture_embeddings import EmbeddingIdentity, EmbeddingVector
from m45.capture_index import (
    CaptureIndexConflict,
    refresh_capture_sources,
    require_current_capture_revision,
)
from m45.search_index import SearchPassage, source_passage_membership
from m45.source_history import SourceMessage

MAX_PROVIDER_EMBEDDINGS = 8
MAX_PROVIDER_INDEX_RESPONSE_BYTES = 120 * 1024


class CaptureProviderIndexLimit(ValueError):
    """The provider index request or its next passage exceeds the batch limit."""


class ProviderEmbedding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    content_digest: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    vector: EmbeddingVector


class ProviderPassage(TypedDict):
    id: str
    content: str
    content_digest: str


class PreparedProviderIndex(TypedDict):
    passage_count: int
    items: list[ProviderPassage]


class CommittedProviderIndex(TypedDict):
    embedded_count: int


def _digest(content: str) -> str:
    return sha256(content.encode()).hexdigest()


def _scoped_sources(source: str, conversation_ids: tuple[str, ...]) -> ColumnElement[bool]:
    return and_(SearchPassage.source == source, SearchPassage.conversation_id.in_(conversation_ids))


def _eligible_passages(
    source: str, conversation_ids: tuple[str, ...], revision_id: int
) -> ColumnElement[bool]:
    return or_(
        SearchPassage.daily_log_revision_id == revision_id,
        and_(
            _scoped_sources(source, conversation_ids),
            source_passage_membership(SourceMessage.source_committed_at.is_not(None)),
        ),
    )


def prepare_provider_index(
    engine: Engine,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    revision_id: int,
    embedding_config: EmbeddingIdentity | None,
    refresh: bool,
) -> PreparedProviderIndex:
    """Publish lexical sources and read a bounded snapshot of pending vector work."""

    def require_revision(session: Session) -> None:
        require_current_capture_revision(
            session,
            source=source,
            conversation_ids=conversation_ids,
            daily_log_revision_id=revision_id,
        )

    if refresh:
        with Session(engine) as session, session.begin():
            require_revision(session)
            refresh_capture_sources(
                session, source=source, conversation_ids=tuple(dict.fromkeys(conversation_ids))
            )

    with Session(engine) as session, session.begin():
        session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
        require_revision(session)
        passage_count = (
            session.scalar(
                select(func.count(SearchPassage.id)).where(
                    _scoped_sources(source, conversation_ids)
                )
            )
            or 0
        )
        result: PreparedProviderIndex = {"passage_count": passage_count, "items": []}
        if embedding_config is None:
            return result
        identity = embedding_config.model_dump(mode="json")
        pending = (
            select(SearchPassage.id, SearchPassage.content)
            .where(
                _eligible_passages(source, conversation_ids, revision_id),
                SearchPassage.embedding_config.is_distinct_from(identity),
            )
            .order_by(SearchPassage.id)
            .limit(MAX_PROVIDER_EMBEDDINGS)
        )
        for passage_id, content in session.execute(pending):
            result["items"].append(
                {"id": passage_id, "content": content, "content_digest": _digest(content)}
            )
            if len(dumps(result, ensure_ascii=False).encode()) > MAX_PROVIDER_INDEX_RESPONSE_BYTES:
                if len(result["items"]) == 1:
                    raise CaptureProviderIndexLimit("a passage exceeds the provider batch limit")
                result["items"].pop()
                break
        return result


def commit_provider_index(
    engine: Engine,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    revision_id: int,
    embedding_config: EmbeddingIdentity,
    embeddings: Sequence[ProviderEmbedding],
) -> CommittedProviderIndex:
    """Apply one bounded vector batch while its canonical scope and text remain current."""
    if not 1 <= len(embeddings) <= MAX_PROVIDER_EMBEDDINGS:
        raise CaptureProviderIndexLimit("the provider batch has an invalid size")
    by_id = {item.id: item for item in embeddings}
    if len(by_id) != len(embeddings):
        raise CaptureIndexConflict("the provider batch contains duplicate passages")

    with Session(engine) as session, session.begin():
        rows = list(
            session.scalars(
                select(SearchPassage)
                .where(
                    SearchPassage.id.in_(by_id),
                    _eligible_passages(source, conversation_ids, revision_id),
                )
                .order_by(SearchPassage.id)
                .with_for_update()
            )
        )
        require_current_capture_revision(
            session,
            source=source,
            conversation_ids=conversation_ids,
            daily_log_revision_id=revision_id,
        )
        if len(rows) != len(by_id) or any(
            _digest(row.content) != by_id[row.id].content_digest for row in rows
        ):
            raise CaptureIndexConflict("a provider passage changed or is outside the capture scope")

        identity = embedding_config.model_dump(mode="json")
        count = 0
        for row in rows:
            if row.embedding_config == identity:
                continue
            row.embedding = by_id[row.id].vector
            row.embedding_config = identity
            count += 1
        return {"embedded_count": count}
