from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from json import dumps
from typing import Literal, NotRequired, TypedDict

from sqlalchemy import DateTime, String, func, select
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, Session, mapped_column

from m45.capture_embeddings import EmbeddingIdentity, EmbeddingVector
from m45.capture_recall import (
    RecallEvidence,
    RecallOperation,
    RecallScope,
    authorize_recall_references,
    load_recall_orientation,
    operation_reference,
    run_recall_tool,
)
from m45.database import Base
from m45.retrieval_contract import FINALIZATION_PROMPT, RETRIEVAL_PROMPT

MAX_RECALL_REQUEST_BYTES = 64 * 1024
MAX_RECALL_RESPONSE_BYTES = 128 * 1024
MAX_RECALL_REFERENCES = 64
MAX_RECALL_TOOL_CALLS = 10
MAX_RECALL_LIMITATIONS = 16
MAX_RECALL_LIMITATION_CHARS = 300
MAX_RECALL_NOTES = 16
MAX_RECALL_NOTE_CHARS = 750
MAX_RECALL_NOTE_REFERENCES = 8
MAX_ACTIVE_ENTRIES = 64


class RecallConflict(ValueError):
    """The turn's scope, pass or cited evidence cannot be used."""


class RecallLimit(ValueError):
    """The recall request exceeds the pilot's bounded payload or tool capacity."""


class RecallNote(TypedDict):
    text: str
    references: list[str]


class RecallPacket(TypedDict):
    notes: list[RecallNote]
    limitations: list[str]


class RecallPass(TypedDict):
    references: list[str]
    limitations: list[str]
    tool_calls: int
    packet: RecallPacket | None
    orientation_digest: NotRequired[str]


class CaptureRecallTurn(Base):
    __tablename__ = "capture_recall_turns"

    source: Mapped[str] = mapped_column(String(128), primary_key=True)
    turn_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_ids: Mapped[list[str]] = mapped_column(JSONB)
    current_conversation_id: Mapped[str] = mapped_column(String(128))
    source_cutoff: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    receipt_cutoff: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    active_entry_ids: Mapped[list[str]] = mapped_column(JSONB)
    initial: Mapped[RecallPass] = mapped_column(JSONB)
    focused: Mapped[RecallPass | None] = mapped_column(JSONB(none_as_null=True))


@dataclass(frozen=True)
class RecallTurnAnchor:
    source: str
    turn_key: str
    conversation_ids: tuple[str, ...]
    current_conversation_id: str
    committed_at: datetime
    active_entry_ids: tuple[str, ...]


class ReadyRecall(TypedDict):
    status: Literal["ready"]
    packet: RecallPacket
    focus_available: bool
    orientation: RecallEvidence


class PrepareRecall(RecallEvidence, total=False):
    status: Literal["prepare"]
    prompt: str
    finalization_prompt: str
    previous_packet: RecallPacket


def _new_pass(references: Sequence[str] = ()) -> RecallPass:
    return {"references": list(references), "limitations": [], "tool_calls": 0, "packet": None}


def _read_turn(session: Session, anchor: RecallTurnAnchor) -> CaptureRecallTurn | None:
    return session.scalar(
        select(CaptureRecallTurn)
        .where(
            CaptureRecallTurn.source == anchor.source,
            CaptureRecallTurn.turn_key == anchor.turn_key,
        )
        .with_for_update()
    )


def _check_scope(turn: CaptureRecallTurn | None, anchor: RecallTurnAnchor) -> CaptureRecallTurn:
    if (
        turn is None
        or turn.current_conversation_id != anchor.current_conversation_id
        or turn.source_cutoff != anchor.committed_at
        or set(turn.conversation_ids) != set(anchor.conversation_ids)
    ):
        raise RecallConflict("recall turn is outside this scope")
    return turn


def _scope(turn: CaptureRecallTurn) -> RecallScope:
    return RecallScope(
        source=turn.source,
        conversation_ids=tuple(turn.conversation_ids),
        current_conversation_id=turn.current_conversation_id,
        source_cutoff=turn.source_cutoff,
        receipt_cutoff=turn.receipt_cutoff,
    )


def _packet_refs(packet: RecallPacket) -> set[str]:
    return {reference for note in packet["notes"] for reference in note["references"]}


def _authorize(session: Session, scope: RecallScope, refs: Sequence[str]) -> None:
    if refs and not authorize_recall_references(session, scope, refs):
        raise RecallConflict("recall evidence is no longer available")


def _orientation(
    session: Session, turn: CaptureRecallTurn, *, initialize: bool = False
) -> RecallEvidence:
    orientation = load_recall_orientation(session, _scope(turn), frozenset(turn.active_entry_ids))
    digest = sha256(dumps(orientation, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if initialize:
        turn.initial = {**turn.initial, "orientation_digest": digest}
    elif turn.initial.get("orientation_digest") != digest:
        raise RecallConflict("recall orientation is no longer available")
    return orientation


def _ready(session: Session, turn: CaptureRecallTurn, packet: RecallPacket) -> ReadyRecall:
    orientation = _orientation(session, turn)
    refs = _packet_refs(packet).union(orientation["references"])
    _authorize(session, _scope(turn), sorted(refs))
    response: ReadyRecall = {
        "status": "ready",
        "packet": packet,
        "focus_available": turn.focused is None,
        "orientation": orientation,
    }
    _check_response(response)
    return response


def _check_response(response: object) -> None:
    if len(dumps(response, ensure_ascii=False).encode()) > MAX_RECALL_RESPONSE_BYTES:
        raise RecallLimit("recall response exceeds the pilot limit")


def _remember(state: RecallPass, evidence: RecallEvidence) -> RecallPass:
    refs = sorted(set(state["references"]).union(evidence["references"]))
    if len(refs) > MAX_RECALL_REFERENCES:
        raise RecallLimit("recall evidence exceeds the pilot limit")
    limits = _limitations(state["limitations"], evidence["limitations"])
    return {**state, "references": refs, "limitations": limits}


def _limitations(required: Sequence[str], extra: Sequence[str]) -> list[str]:
    return list(
        dict.fromkeys(limit[:MAX_RECALL_LIMITATION_CHARS] for limit in [*required, *extra])
    )[:MAX_RECALL_LIMITATIONS]


def _current_pass(turn: CaptureRecallTurn, focus: Literal[0, 1]) -> RecallPass:
    state = turn.focused if focus else turn.initial
    if state is None:
        raise RecallConflict("recall pass has not been prepared")
    return state


def _set_pass(turn: CaptureRecallTurn, focus: Literal[0, 1], state: RecallPass) -> None:
    if focus:
        turn.focused = state
    else:
        turn.initial = state


def prepare_capture_recall(
    engine: Engine, anchor: RecallTurnAnchor, focus: Literal[0, 1]
) -> PrepareRecall | ReadyRecall:
    with Session(engine) as session, session.begin():
        turn = _read_turn(session, anchor)
        inserted = False
        if turn is None and not focus:
            inserted = (
                session.scalar(
                    insert(CaptureRecallTurn)
                    .values(
                        source=anchor.source,
                        turn_key=anchor.turn_key,
                        conversation_ids=list(anchor.conversation_ids),
                        current_conversation_id=anchor.current_conversation_id,
                        source_cutoff=anchor.committed_at,
                        active_entry_ids=list(anchor.active_entry_ids),
                        initial=_new_pass(),
                    )
                    .on_conflict_do_nothing()
                    .returning(CaptureRecallTurn.turn_key)
                )
                is not None
            )
            turn = _read_turn(session, anchor)
        turn = _check_scope(turn, anchor)
        focused_packet = turn.focused["packet"] if turn.focused is not None else None
        if focused_packet is not None:
            return _ready(session, turn, focused_packet)

        initial_packet = turn.initial["packet"]
        if not focus and initial_packet is not None:
            return _ready(session, turn, initial_packet)
        if focus and (initial_packet is None or turn.focused is not None):
            raise RecallConflict("focused recall is unavailable for this turn")

        scope = _scope(turn)
        previous_refs = sorted(_packet_refs(initial_packet)) if initial_packet is not None else []
        _authorize(session, scope, previous_refs)
        orientation = _orientation(session, turn, initialize=inserted)
        state = _new_pass(previous_refs) if focus else turn.initial
        _set_pass(turn, focus, _remember(state, orientation))
        prepared: PrepareRecall = {
            "status": "prepare",
            "prompt": RETRIEVAL_PROMPT,
            "finalization_prompt": FINALIZATION_PROMPT,
            **orientation,
        }
        if initial_packet is not None:
            prepared["previous_packet"] = initial_packet
        _check_response(prepared)
        return prepared


def run_capture_recall_tool(
    engine: Engine,
    anchor: RecallTurnAnchor,
    focus: Literal[0, 1],
    operation: RecallOperation,
    *,
    query_embedding: EmbeddingVector | None = None,
    embedding_config: EmbeddingIdentity | None = None,
) -> RecallEvidence:
    with Session(engine) as session, session.begin():
        turn = _check_scope(_read_turn(session, anchor), anchor)
        state = _current_pass(turn, focus)
        if state["packet"] is not None:
            raise RecallConflict("recall pass is complete")
        if state["tool_calls"] >= MAX_RECALL_TOOL_CALLS:
            raise RecallLimit("recall tool allowance exhausted")
        reference = operation_reference(operation)
        if reference is not None and reference not in state["references"]:
            raise RecallConflict("recall tool reference has not been exposed")
        scope = _scope(turn)
        _set_pass(turn, focus, {**state, "tool_calls": state["tool_calls"] + 1})

    evidence = run_recall_tool(
        engine, scope, operation, query_embedding=query_embedding, embedding_config=embedding_config
    )
    _check_response(evidence)

    with Session(engine) as session, session.begin():
        turn = _check_scope(_read_turn(session, anchor), anchor)
        state = _current_pass(turn, focus)
        if state["packet"] is not None:
            raise RecallConflict("recall pass is complete")
        _set_pass(turn, focus, _remember(state, evidence))
    return evidence


def save_capture_recall(
    engine: Engine, anchor: RecallTurnAnchor, focus: Literal[0, 1], packet: RecallPacket
) -> ReadyRecall:
    with Session(engine) as session, session.begin():
        turn = _check_scope(_read_turn(session, anchor), anchor)
        state = _current_pass(turn, focus)
        if state["packet"] is not None:
            return _ready(session, turn, state["packet"])
        if not _packet_refs(packet).issubset(state["references"]):
            raise RecallConflict("recall packet includes unexposed evidence")
        packet = {
            **packet,
            "limitations": _limitations(state["limitations"], packet["limitations"]),
        }
        ready = _ready(session, turn, packet)
        _set_pass(turn, focus, {**state, "packet": packet, "references": [], "limitations": []})
        return ready
