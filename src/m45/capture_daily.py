from datetime import date, datetime
from typing import TypedDict

from psycopg.errors import UniqueViolation
from sqlalchemy import DateTime, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from m45.daily_log import (
    DailyLogPrompt,
    DailyLogRevision,
    DailyLogRevisionSource,
    append_daily_log_revision,
    daily_log_prompt,
    load_daily_source_messages,
    load_latest_daily_log_revision,
)
from m45.search_index import replace_daily_log_passages
from m45.source_history import SourceMessage


class CaptureDayConflict(ValueError):
    """The day's contents or authority differ from the requested snapshot."""


class CaptureDayDraft(DailyLogPrompt):
    as_of: str
    base_revision_number: int
    source_message_ids: list[str]


class CaptureDayReceipt(TypedDict):
    revision_id: str
    revision_number: int
    passage_count: int


def ensure_capture_revision_scope(
    session: Session,
    *,
    revision_id: int,
    source: str,
    conversation_ids: tuple[str, ...],
) -> None:
    """A retained revision belongs to this corpus only if all of its evidence does."""
    scope = (
        select(
            SourceMessage.source,
            SourceMessage.conversation_id,
            SourceMessage.source_committed_at.is_not(None),
        )
        .join(
            DailyLogRevisionSource,
            DailyLogRevisionSource.source_message_id == SourceMessage.id,
        )
        .where(DailyLogRevisionSource.daily_log_revision_id == revision_id)
        .distinct()
    )
    members = set(session.execute(scope).tuples())
    if not members or any(
        member_source != source
        or conversation_id not in conversation_ids
        or not committed
        for member_source, conversation_id, committed in members
    ):
        raise CaptureDayConflict("daily log belongs to a different corpus")


def read_capture_day_revision(
    session: Session,
    *,
    revision_id: int,
    source: str,
    conversation_ids: tuple[str, ...],
) -> DailyLogRevision:
    """Read a retained canonical revision from an explicitly authorized corpus."""
    ensure_capture_revision_scope(
        session, revision_id=revision_id, source=source, conversation_ids=conversation_ids
    )
    return session.get_one(DailyLogRevision, revision_id)


def _prepare_day(
    session: Session,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    processing_day: date,
    as_of: datetime,
) -> tuple[DailyLogRevision | None, list[SourceMessage]]:
    latest = load_latest_daily_log_revision(session, processing_day=processing_day)
    if latest is not None:
        ensure_capture_revision_scope(
            session, revision_id=latest.id, source=source, conversation_ids=conversation_ids
        )
    messages = load_daily_source_messages(
        session,
        processing_day=processing_day,
        eligible_sources=(source,),
        conversation_ids=conversation_ids,
        before=as_of,
        eligibility=SourceMessage.source_committed_at.is_not(None),
    )
    return latest, messages


def _transaction_time(session: Session) -> datetime:
    as_of = session.scalar(select(func.now(type_=DateTime(timezone=True))))
    if not isinstance(as_of, datetime) or as_of.utcoffset() is None:
        raise RuntimeError("expected an aware database transaction time")
    return as_of


def prepare_capture_day(
    engine: Engine,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    processing_day: date,
) -> CaptureDayDraft | None:
    """Read an evidence snapshot for drafting outside a database transaction."""
    with Session(engine) as session:
        as_of = _transaction_time(session)
        latest, messages = _prepare_day(
            session,
            source=source,
            conversation_ids=conversation_ids,
            processing_day=processing_day,
            as_of=as_of,
        )
        if not messages:
            return None
        prompt = daily_log_prompt(
            processing_day=processing_day,
            as_of=as_of,
            messages=messages,
            previous_log=latest.content if latest is not None else None,
        )
        return {
            "as_of": as_of.isoformat(),
            "base_revision_number": latest.revision_number if latest is not None else 0,
            "source_message_ids": [str(message.id) for message in messages],
            **prompt,
        }


def commit_capture_day(
    engine: Engine,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    processing_day: date,
    as_of: datetime,
    base_revision_number: int,
    source_message_ids: tuple[str, ...],
    content: str,
) -> CaptureDayReceipt:
    """Atomically publish a scoped daily revision and its lexical passages."""
    if as_of.utcoffset() is None or base_revision_number < 0 or not content.strip():
        raise ValueError("invalid daily log snapshot")
    if not source_message_ids or len(set(source_message_ids)) != len(source_message_ids):
        raise ValueError("daily log requires distinct source message IDs")

    try:
        with Session(engine) as session, session.begin():
            if as_of > _transaction_time(session):
                raise ValueError("the review cutoff is in the future")
            latest, messages = _prepare_day(
                session,
                source=source,
                conversation_ids=conversation_ids,
                processing_day=processing_day,
                as_of=as_of,
            )
            if (latest.revision_number if latest is not None else 0) != base_revision_number:
                raise CaptureDayConflict("daily log revision changed")
            if set(source_message_ids) != {str(message.id) for message in messages}:
                raise CaptureDayConflict("daily source membership changed")
            try:
                saved = append_daily_log_revision(
                    session,
                    processing_day=processing_day,
                    base_revision_number=base_revision_number,
                    content=content,
                    as_of=as_of,
                    source_message_ids={message.id for message in messages},
                )
            except ValueError:
                raise CaptureDayConflict("daily log snapshot changed") from None
            passage_count = replace_daily_log_passages(session, processing_day=processing_day)
            return {
                "revision_id": str(saved.id),
                "revision_number": saved.revision_number,
                "passage_count": passage_count,
            }
    except IntegrityError as error:
        if (
            isinstance(error.orig, UniqueViolation)
            and error.orig.diag.constraint_name == "uq_daily_log_revisions_day_revision"
        ):
            raise CaptureDayConflict("daily log revision changed") from None
        raise
