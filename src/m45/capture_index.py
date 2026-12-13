from collections.abc import Callable, Sequence
from functools import partial
from time import monotonic, sleep
from typing import Literal, TypedDict

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from m45.capture_daily import CaptureDayConflict, ensure_capture_revision_scope
from m45.config import Settings
from m45.daily_log import DailyLogRevision, load_latest_daily_log_revision
from m45.search_index import (
    embed_daily_log_passages,
    embed_source_passages,
    replace_source_passages,
)
from m45.source_history import SourceMessage

EMBEDDING_DEADLINE_SECONDS = 25.0
EMBEDDING_TIMEOUT_SECONDS = 3.0
EMBEDDING_ATTEMPTS = 3


class CaptureIndexConflict(ValueError):
    """The selected revision cannot be indexed for this corpus."""


class CaptureIndexResult(TypedDict):
    passage_count: int
    embedded_count: int
    embedding_status: Literal["complete", "unavailable"]


def require_current_capture_revision(
    session: Session,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    daily_log_revision_id: int,
) -> None:
    revision = session.get(DailyLogRevision, daily_log_revision_id)
    if revision is None:
        raise CaptureIndexConflict("daily log revision is unavailable")
    latest = load_latest_daily_log_revision(session, processing_day=revision.processing_day)
    if latest is None or latest.id != revision.id:
        raise CaptureIndexConflict("daily log revision is no longer current")
    try:
        ensure_capture_revision_scope(
            session,
            revision_id=revision.id,
            source=source,
            conversation_ids=conversation_ids,
        )
    except CaptureDayConflict as error:
        raise CaptureIndexConflict("daily log revision is outside the capture scope") from error


def refresh_capture_sources(
    session: Session, *, source: str, conversation_ids: tuple[str, ...]
) -> dict[str, int]:
    return {
        conversation_id: replace_source_passages(
            session,
            source=source,
            conversation_id=conversation_id,
            eligibility=SourceMessage.source_committed_at.is_not(None),
        )
        for conversation_id in conversation_ids
    }


def _attempt_embedding[T](operation: Callable[[], T], deadline: float) -> T | None:
    from httpx import HTTPError
    from ollama import ResponseError

    from m45.embeddings import is_transient_embedding_error

    for attempt in range(EMBEDDING_ATTEMPTS):
        if deadline <= monotonic():
            return None
        try:
            return operation()
        except CaptureIndexConflict:
            raise
        except (ValueError, HTTPError, ResponseError, ConnectionError) as error:
            if attempt == EMBEDDING_ATTEMPTS - 1 or not is_transient_embedding_error(error):
                return None
            remaining = deadline - monotonic()
            if remaining > 0:
                sleep(min(0.25 * 2**attempt, remaining))
    return None


def index_capture_day(
    engine: Engine,
    settings: Settings,
    source: str,
    conversation_ids: Sequence[str],
    daily_log_revision_id: int,
) -> CaptureIndexResult:
    """Refresh selected originals and fill missing vectors for the saved revision."""
    from m45.embeddings import is_capture_embedding_endpoint, prepare_embeddings

    conversations = tuple(dict.fromkeys(conversation_ids))
    if daily_log_revision_id < 1 or not conversations:
        raise CaptureIndexConflict("capture indexing requires a revision and conversation scope")

    def check_scope(session: Session) -> None:
        require_current_capture_revision(
            session,
            source=source,
            conversation_ids=conversations,
            daily_log_revision_id=daily_log_revision_id,
        )

    with Session(engine) as session, session.begin():
        check_scope(session)
        scoped_passages = refresh_capture_sources(
            session, source=source, conversation_ids=conversations
        )

    result: CaptureIndexResult = {
        "passage_count": sum(scoped_passages.values()),
        "embedded_count": 0,
        "embedding_status": "unavailable",
    }
    if not is_capture_embedding_endpoint(settings):
        return result

    deadline = monotonic() + EMBEDDING_DEADLINE_SECONDS
    embeddings = _attempt_embedding(
        lambda: prepare_embeddings(
            settings,
            timeout=EMBEDDING_TIMEOUT_SECONDS,
            trust_env=False,
            follow_redirects=False,
        ),
        deadline,
    )
    if embeddings is None:
        return result
    model, embedding_config = embeddings

    def embed(conversation_id: str | None) -> int:
        with Session(engine) as session, session.begin():
            check_scope(session)
            if conversation_id is None:
                return embed_daily_log_passages(
                    session,
                    daily_log_revision_id=daily_log_revision_id,
                    model=model,
                    embedding_config=embedding_config,
                )
            return embed_source_passages(
                session,
                source=source,
                conversation_id=conversation_id,
                model=model,
                embedding_config=embedding_config,
            )

    jobs = (None, *(conversation_id for conversation_id, count in scoped_passages.items() if count))
    complete = True
    for conversation_id in jobs:
        count = _attempt_embedding(partial(embed, conversation_id), deadline)
        if count is None:
            complete = False
        else:
            result["embedded_count"] += count
    if complete:
        result["embedding_status"] = "complete"
    return result
