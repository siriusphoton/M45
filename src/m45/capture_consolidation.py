from base64 import b64decode, urlsafe_b64encode
from binascii import Error as EncodingError
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from hmac import compare_digest, digest
from json import dumps
from typing import Any, Literal, NotRequired, TypedDict, cast
from uuid import UUID, uuid4

from psycopg.errors import UniqueViolation
from pydantic import AwareDatetime, BaseModel, TypeAdapter, ValidationError
from sqlalchemy import DateTime, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from m45.capture_consolidation_reads import (
    AccountVersion,
    ReadAccountOperation,
    ReadAmbiguityOperation,
    ReadGrant,
    SearchAccountOperation,
    SearchAmbiguityOperation,
    authorize_account_grants,
    current_account_versions,
    read_scoped_ambiguities,
    run_account_investigation,
)
from m45.capture_consolidation_reads import (
    ConsolidationOperation as ConsolidationOperation,
)
from m45.capture_embeddings import EmbeddingIdentity, EmbeddingVector
from m45.capture_recall import (
    ROW_ID_PATTERN,
    RecallEvidence,
    RowId,
    authorize_recall_references,
    run_recall_tool,
    scoped_daily_revision_eligibility,
    scoped_source_eligibility,
)
from m45.consolidation import (
    CONSOLIDATION_PROMPT,
    ConsolidationProposal,
    consolidation_evidence,
    validate_consolidation_evidence,
)
from m45.consolidation_runs import (
    ConsolidationResult,
    ReviewedSource,
    apply_verified_consolidation,
    lookup_consolidation,
)
from m45.daily_log import load_daily_source_messages, load_latest_daily_log_revision
from m45.memory_accounts import MemoryAccount

MAX_CONSOLIDATION_TOOL_CALLS = 20
MAX_CONSOLIDATION_ROWS = 2000
MAX_CONSOLIDATION_ANCHOR = 4096
MAX_CONSOLIDATION_APPROVAL = 128 * 1024
MAX_CONSOLIDATION_TOOL_BYTES = 24 * 1024
MAX_CONSOLIDATION_RESPONSE_BYTES = 128 * 1024
ACCOUNT_REFERENCE = "memory_account:"
ROW_ID = TypeAdapter[str](RowId)
CAPTURE_CONSOLIDATION_PROMPT = (
    CONSOLIDATION_PROMPT
    + "\n\nIn the final proposal, express source message IDs, account IDs and ambiguity IDs as "
    "decimal strings. For links and related accounts, use memory_account:<decimal ID> for a saved "
    "account and a plain local key for a proposed account. Keep revision numbers as integers. "
    "Do not start local keys with memory_account:. Use decimal strings as IDs when calling tools."
)


class ConsolidationConflict(ValueError):
    """The requested scope, snapshot or evidence cannot be used."""


class ConsolidationLimit(ValueError):
    """The preview exceeds its bounded evidence or result capacity."""


class ConsolidationMembership(TypedDict):
    source_message_ids: list[str]
    pending_source_message_ids: list[str]
    ambiguity_ids: list[str]


class ConsolidationPreparation(ConsolidationMembership):
    anchor: str
    instructions: str
    evidence: str
    proposal_schema: dict[str, object]


class ConsolidationToolResult(RecallEvidence):
    receipt: str | None


class ConsolidationPreview(ConsolidationMembership):
    proposal: dict[str, object]
    preview_id: NotRequired[str]
    approval: NotRequired[str]


class AppliedAccount(TypedDict):
    account_id: str
    revision_number: int
    reason: str


class AppliedResolution(TypedDict):
    ambiguity_id: str
    reason: str
    source_message_ids: list[str]


class AppliedConsolidation(TypedDict):
    accounts: dict[str, AppliedAccount]
    ambiguity_ids: list[str]
    resolutions: list[AppliedResolution]


class ConsolidationSave(TypedDict):
    preview_id: str
    result: AppliedConsolidation


@dataclass(frozen=True)
class ConsolidationScope:
    source: str
    conversation_ids: tuple[str, ...]
    source_cutoff: datetime

    @property
    def receipt_cutoff(self) -> datetime:
        return self.source_cutoff


class AnchorPayload(BaseModel):
    run_id: UUID
    scope: str
    before: AwareDatetime
    ambiguity_ids: tuple[int, ...]
    snapshot: str
    apply_digest: str | None = None


class ReceiptPayload(BaseModel):
    run_id: UUID
    anchor_digest: str
    grant: ReadGrant


class InvestigationEvidence(BaseModel):
    references: tuple[str, ...]
    accounts: tuple[int, ...]
    ambiguities: tuple[int, ...]
    versions: tuple[AccountVersion, ...]


class ReviewApproval(BaseModel):
    anchor: AnchorPayload
    proposal_digest: str
    investigation: InvestigationEvidence


@dataclass(frozen=True)
class ConsolidationSnapshot:
    membership: ConsolidationMembership
    evidence: str
    ambiguity_sources: frozenset[int]
    ambiguity_accounts: frozenset[int]
    daily_revision_id: int | None

    def fingerprint(self) -> str:
        return _fingerprint([self.membership, self.evidence, self.daily_revision_id])


def _encode(value: object) -> bytes:
    return dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _fingerprint(value: object) -> str:
    return sha256(_encode(value)).hexdigest()


def _check_size(value: object, limit: int) -> None:
    if len(_encode(value)) > limit:
        raise ConsolidationLimit("consolidation preview exceeds the evidence limit")


def _scope_fingerprint(source: str, conversation_ids: tuple[str, ...], day: date) -> str:
    return _fingerprint([source, sorted(set(conversation_ids)), day.isoformat()])


def _signed(value: BaseModel, key: bytes, domain: Literal["anchor", "receipt", "approval"]) -> str:
    encoded = urlsafe_b64encode(value.model_dump_json().encode()).rstrip(b"=")
    signature = digest(key, f"consolidation-{domain}:".encode() + encoded, "sha256")
    return f"{encoded.decode()}.{signature.hex()}"


def _verified[M: BaseModel](
    token: str,
    key: bytes,
    domain: Literal["anchor", "receipt", "approval"],
    limit: int,
    model: type[M],
) -> M:
    if len(token) > limit:
        raise ConsolidationLimit("consolidation token exceeds the evidence limit")
    encoded, _, supplied = token.partition(".")
    try:
        payload = encoded.encode("ascii")
        expected = digest(key, f"consolidation-{domain}:".encode() + payload, "sha256").hex()
        if compare_digest(expected, supplied):
            return model.model_validate_json(
                b64decode(payload + b"=" * (-len(payload) % 4), altchars=b"-_", validate=True)
            )
    except (EncodingError, UnicodeError, ValidationError, TypeError):
        pass
    raise ConsolidationConflict("consolidation snapshot or read receipt is unavailable")


def _anchor(
    token: str, key: bytes, source: str, conversation_ids: tuple[str, ...], day: date
) -> AnchorPayload:
    anchor = _verified(token, key, "anchor", MAX_CONSOLIDATION_ANCHOR, AnchorPayload)
    if anchor.scope != _scope_fingerprint(source, conversation_ids, day):
        raise ConsolidationConflict("consolidation snapshot is outside this scope")
    return anchor


def _snapshot(
    session: Session,
    scope: ConsolidationScope,
    processing_day: date,
    ambiguity_ids: frozenset[int],
) -> ConsolidationSnapshot:
    messages = load_daily_source_messages(
        session,
        processing_day=processing_day,
        eligible_sources=(scope.source,),
        conversation_ids=scope.conversation_ids,
        eligibility=scoped_source_eligibility(scope),
        latest_limit=MAX_CONSOLIDATION_ROWS + 1,
    )
    if len(messages) > MAX_CONSOLIDATION_ROWS:
        raise ConsolidationLimit("the full processing day exceeds the preview limit")
    initial_source_ids = frozenset(message.id for message in messages)
    reviewed: set[int] = (
        set(
            session.scalars(
                select(ReviewedSource.source_message_id).where(
                    ReviewedSource.source_message_id.in_(initial_source_ids)
                )
            )
        )
        if initial_source_ids
        else set()
    )
    pending = initial_source_ids - reviewed
    ambiguities = read_scoped_ambiguities(session, scope, ambiguity_ids)
    if frozenset(row.id for row in ambiguities) != ambiguity_ids:
        raise ConsolidationConflict("an assigned open ambiguity is unavailable")
    log = load_latest_daily_log_revision(
        session,
        processing_day=processing_day,
        eligibility=scoped_daily_revision_eligibility(scope),
    )
    return ConsolidationSnapshot(
        membership={
            "source_message_ids": [str(message.id) for message in messages],
            "pending_source_message_ids": [str(id_) for id_ in sorted(pending)],
            "ambiguity_ids": [str(row.id) for row in ambiguities],
        },
        evidence=consolidation_evidence(
            processing_day=processing_day,
            messages=messages,
            pending_source_ids=pending,
            initial_ambiguities=ambiguities,
            daily_log=log.content if log is not None else None,
        ),
        ambiguity_sources=frozenset(id_ for row in ambiguities for id_ in row.source_message_ids),
        ambiguity_accounts=frozenset(id_ for row in ambiguities for id_ in row.related_account_ids),
        daily_revision_id=log.id if log is not None else None,
    )


def _model_proposal_schema() -> dict[str, object]:
    """Advertise the canonical proposal shape with lossless string IDs."""
    schema = ConsolidationProposal.model_json_schema()
    schema["properties"].pop("account_replacements")
    schema["$defs"].pop("ProposedAccountReplacement")

    def convert(node: dict[str, Any], field: str = "") -> None:
        if node.get("type") == "integer" and field != "base_revision_number":
            node["type"] = "string"
            node.pop("exclusiveMinimum", None)
            node.pop("minimum", None)
            node["pattern"] = (
                f"^{ACCOUNT_REFERENCE}{ROW_ID_PATTERN[1:]}"
                if field in ("target", "related_account_refs")
                else ROW_ID_PATTERN
            )
        if "properties" in node:
            properties = node["properties"]
            node["additionalProperties"] = False
            for name, prop in properties.items():
                convert(prop, name)
        for definition in node.get("$defs", {}).values():
            convert(definition)
        for child in node.get("anyOf", []):
            convert(child, field)
        if "items" in node:
            convert(node["items"], field)

    convert(schema)
    return schema


def _proposal_id(value: object, *, encode: bool) -> str | int:
    if encode:
        return str(value)
    return int(ROW_ID.validate_python(value))


def _account_reference(value: object, *, encode: bool) -> object:
    if encode:
        return f"{ACCOUNT_REFERENCE}{value}" if type(value) is int else value
    if isinstance(value, str) and value.startswith(ACCOUNT_REFERENCE):
        return _proposal_id(value.removeprefix(ACCOUNT_REFERENCE), encode=False)
    if not isinstance(value, str):
        raise ValueError("saved account references require a lossless ID")
    return value


def _proposal_ids(value: object, *, encode: bool, field: str = "") -> object:
    """Convert only proposal ID fields and keep local keys and revisions intact."""
    if field in ("account_id", "ambiguity_id", "source_message_ids") and value is not None:
        if isinstance(value, list):
            return [_proposal_id(id_, encode=encode) for id_ in cast(list[object], value)]
        return _proposal_id(value, encode=encode)
    if field == "target":
        return _account_reference(value, encode=encode)
    if field == "related_account_refs" and isinstance(value, list):
        return [_account_reference(ref, encode=encode) for ref in cast(list[object], value)]
    if isinstance(value, dict):
        return {
            name: _proposal_ids(item, encode=encode, field=name)
            for name, item in cast(dict[str, object], value).items()
        }
    if isinstance(value, list):
        return [_proposal_ids(item, encode=encode) for item in cast(list[object], value)]
    return value


def _assigned_ids(ambiguity_ids: tuple[str, ...]) -> frozenset[int]:
    return frozenset(int(ROW_ID.validate_python(id_)) for id_ in ambiguity_ids)


def _apply_request_digest(preview_id: UUID, scope_digest: str, assigned_ids: frozenset[int]) -> str:
    return _fingerprint(
        ["direct-consolidation", str(preview_id), scope_digest, sorted(assigned_ids)]
    )


def _lock_consolidation(session: Session, preview_id: UUID) -> None:
    lock_id = int.from_bytes(
        sha256(b"capture-consolidation:" + preview_id.bytes).digest()[:8],
        byteorder="big",
        signed=True,
    )
    session.connection(execution_options={"isolation_level": "READ COMMITTED"})
    session.execute(select(func.pg_advisory_xact_lock(lock_id)))


def _receipt_cutoff(session: Session) -> datetime:
    cutoff = session.scalar(select(func.statement_timestamp(type_=DateTime(timezone=True))))
    if not isinstance(cutoff, datetime) or cutoff.utcoffset() is None:
        raise RuntimeError("expected an aware database receipt cutoff")
    return cutoff


def _prepare_review(
    session: Session,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    processing_day: date,
    assigned_ids: frozenset[int],
    signing_key: bytes,
    preview_id: UUID,
    apply_digest: str | None = None,
) -> ConsolidationPreparation | None:
    cutoff = _receipt_cutoff(session)
    scope = ConsolidationScope(source, conversation_ids, cutoff)
    snapshot = _snapshot(session, scope, processing_day, assigned_ids)
    if not snapshot.membership["pending_source_message_ids"] and not assigned_ids:
        return None
    payload = AnchorPayload(
        run_id=preview_id,
        scope=_scope_fingerprint(source, conversation_ids, processing_day),
        before=cutoff,
        ambiguity_ids=tuple(sorted(assigned_ids)),
        snapshot=snapshot.fingerprint(),
        apply_digest=apply_digest,
    )
    anchor = _signed(payload, signing_key, "anchor")
    if len(anchor) > MAX_CONSOLIDATION_ANCHOR:
        raise ConsolidationLimit("too many ambiguities to assign in one preview")
    response: ConsolidationPreparation = {
        **snapshot.membership,
        "anchor": anchor,
        "instructions": CAPTURE_CONSOLIDATION_PROMPT,
        "evidence": snapshot.evidence,
        "proposal_schema": _model_proposal_schema(),
    }
    _check_size(response, MAX_CONSOLIDATION_RESPONSE_BYTES)
    return response


def prepare_capture_consolidation(
    engine: Engine,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    processing_day: date,
    ambiguity_ids: tuple[str, ...] = (),
    signing_key: bytes,
) -> ConsolidationPreparation | None:
    """Read the day's review batch without saving any preview or coverage."""
    with Session(engine) as session:
        return _prepare_review(
            session,
            source=source,
            conversation_ids=conversation_ids,
            processing_day=processing_day,
            assigned_ids=_assigned_ids(ambiguity_ids),
            signing_key=signing_key,
            preview_id=uuid4(),
        )


def prepare_capture_apply(
    engine: Engine,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    processing_day: date,
    preview_id: UUID,
    ambiguity_ids: tuple[str, ...],
    signing_key: bytes,
) -> ConsolidationPreparation | ConsolidationSave | None:
    """Return a finished apply command or prepare its investigation."""
    assigned_ids = _assigned_ids(ambiguity_ids)
    scope_digest = _scope_fingerprint(source, conversation_ids, processing_day)
    request_digest = _apply_request_digest(preview_id, scope_digest, assigned_ids)
    with Session(engine) as session, session.begin():
        _lock_consolidation(session, preview_id)
        try:
            saved = lookup_consolidation(session, preview_id, request_digest)
        except ValueError as exc:
            raise ConsolidationConflict("consolidation command conflicts with a saved run") from exc
        if saved is not None:
            response = _saved_response(preview_id, saved)
            _check_size(response, MAX_CONSOLIDATION_RESPONSE_BYTES)
            return response
        return _prepare_review(
            session,
            source=source,
            conversation_ids=conversation_ids,
            processing_day=processing_day,
            assigned_ids=assigned_ids,
            signing_key=signing_key,
            preview_id=preview_id,
            apply_digest=request_digest,
        )


def run_capture_consolidation_tool(
    engine: Engine,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    processing_day: date,
    anchor: str,
    operation: ConsolidationOperation,
    signing_key: bytes,
    embedding_config: EmbeddingIdentity | None = None,
    query_embedding: EmbeddingVector | None = None,
) -> ConsolidationToolResult:
    """Investigate scoped records and attest to the evidence actually returned."""
    payload = _anchor(anchor, signing_key, source, conversation_ids, processing_day)
    scope = ConsolidationScope(source, conversation_ids, payload.before)
    grant: ReadGrant
    if isinstance(
        operation,
        SearchAccountOperation
        | ReadAccountOperation
        | SearchAmbiguityOperation
        | ReadAmbiguityOperation,
    ):
        with Session(engine) as session:
            evidence, grant = run_account_investigation(session, scope, operation)
    else:
        evidence = run_recall_tool(
            engine,
            scope,
            operation,
            query_embedding=query_embedding,
            embedding_config=embedding_config,
        )
        grant = {"references": evidence["references"]} if evidence["references"] else {}
    receipt = (
        _signed(
            ReceiptPayload(run_id=payload.run_id, anchor_digest=_fingerprint(anchor), grant=grant),
            signing_key,
            "receipt",
        )
        if any(grant.values())
        else None
    )
    response: ConsolidationToolResult = {**evidence, "receipt": receipt}
    _check_size(response, MAX_CONSOLIDATION_TOOL_BYTES)
    return response


def _validated_proposal(proposal: dict[str, object]) -> ConsolidationProposal:
    try:
        candidate = ConsolidationProposal.model_validate(
            _proposal_ids(proposal, encode=False), extra="forbid", strict=True
        )
        if any(account.key.startswith(ACCOUNT_REFERENCE) for account in candidate.accounts):
            raise ValueError("invalid proposal key")
    except ValueError as exc:
        raise ConsolidationConflict("invalid consolidation proposal") from exc
    if candidate.account_replacements:
        raise ConsolidationConflict("memory account identity changes require review")
    return candidate


def _proposal_payload(candidate: ConsolidationProposal) -> dict[str, object]:
    return candidate.model_dump(exclude={"account_replacements"})


def _read_investigation(
    run_id: UUID, anchor: str, tool_reads: tuple[str, ...], signing_key: bytes
) -> InvestigationEvidence:
    if len(tool_reads) > MAX_CONSOLIDATION_TOOL_CALLS:
        raise ConsolidationLimit("consolidation exceeded its tool read limit")
    references: set[str] = set()
    accounts: set[int] = set()
    questions: set[int] = set()
    versions: dict[tuple[int, int], AccountVersion] = {}
    observed_heads: dict[int, int] = {}
    anchor_digest = _fingerprint(anchor)
    for token in set(tool_reads):
        receipt = _verified(
            token, signing_key, "receipt", MAX_CONSOLIDATION_TOOL_BYTES, ReceiptPayload
        )
        if receipt.run_id != run_id or receipt.anchor_digest != anchor_digest:
            raise ConsolidationConflict("the investigation belongs to a different preview")
        grant = receipt.grant
        references.update(grant.get("references", []))
        accounts.update(grant.get("accounts", []))
        questions.update(grant.get("ambiguities", []))
        if version := grant.get("version"):
            account_id = version["account_id"]
            if (
                observed_heads.setdefault(account_id, version["observed_head"])
                != version["observed_head"]
            ):
                raise ConsolidationConflict("consolidation account changed during investigation")
            versions[account_id, version["revision_number"]] = version
    return InvestigationEvidence(
        references=tuple(sorted(references)),
        accounts=tuple(sorted(accounts)),
        ambiguities=tuple(sorted(questions)),
        versions=tuple(versions[key] for key in sorted(versions)),
    )


def _validate_review(
    session: Session,
    *,
    scope: ConsolidationScope,
    processing_day: date,
    anchor: AnchorPayload,
    investigation: InvestigationEvidence,
    candidate: ConsolidationProposal,
) -> ConsolidationSnapshot:
    snapshot = _snapshot(session, scope, processing_day, frozenset(anchor.ambiguity_ids))
    if snapshot.fingerprint() != anchor.snapshot:
        raise ConsolidationConflict("consolidation snapshot changed during investigation")
    accounts = set(investigation.accounts).union(snapshot.ambiguity_accounts)
    questions = set(investigation.ambiguities).union(anchor.ambiguity_ids)
    versions = {
        (version["account_id"], version["revision_number"]): version["kind"]
        for version in investigation.versions
    }
    if (
        not authorize_recall_references(session, scope, investigation.references)
        or not authorize_account_grants(session, scope, accounts, versions)
        or {row.id for row in read_scoped_ambiguities(session, scope, questions)} != questions
    ):
        raise ConsolidationConflict("consolidation evidence is no longer available")

    sources = {
        int(ref.removeprefix("source_message:"))
        for ref in investigation.references
        if ref.startswith("source_message:")
    }
    sources.update(map(int, snapshot.membership["source_message_ids"]))
    sources.update(snapshot.ambiguity_sources)
    try:
        validate_consolidation_evidence(
            candidate,
            available_sources=sources,
            available_accounts=accounts,
            available_ambiguities=questions,
            read_versions=versions,
        )
    except ValueError as exc:
        raise ConsolidationConflict(
            "consolidation proposal references unobserved evidence"
        ) from exc
    replacements = {
        account.account_id: account.base_revision_number
        for account in candidate.accounts
        if account.account_id is not None
    }
    if replacements != current_account_versions(session, replacements.keys()):
        raise ConsolidationConflict("consolidation account changed during investigation")
    return snapshot


def validate_capture_consolidation(
    engine: Engine,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    processing_day: date,
    anchor: str,
    proposal: dict[str, object],
    tool_reads: tuple[str, ...],
    signing_key: bytes,
    approval_signing_key: bytes | None = None,
) -> ConsolidationPreview:
    """Check a proposal and attest the normalized result for explicit review."""
    payload = _anchor(anchor, signing_key, source, conversation_ids, processing_day)
    scope = ConsolidationScope(source, conversation_ids, payload.before)
    candidate = _validated_proposal(proposal)
    investigation = _read_investigation(payload.run_id, anchor, tool_reads, signing_key)
    with Session(engine) as session:
        snapshot = _validate_review(
            session,
            scope=scope,
            processing_day=processing_day,
            anchor=payload,
            investigation=investigation,
            candidate=candidate,
        )
    response: ConsolidationPreview = {
        **snapshot.membership,
        "proposal": cast(
            dict[str, object], _proposal_ids(_proposal_payload(candidate), encode=True)
        ),
    }
    approval_key = approval_signing_key
    if payload.apply_digest is not None and approval_key is None:
        approval_key = signing_key
    if approval_key is not None:
        approval = ReviewApproval(
            anchor=payload,
            proposal_digest=_fingerprint(_proposal_payload(candidate)),
            investigation=investigation,
        )
        proof = _signed(approval, approval_key, "approval")
        if len(proof) > MAX_CONSOLIDATION_APPROVAL:
            raise ConsolidationLimit("consolidation approval exceeds the evidence limit")
        response.update(preview_id=str(payload.run_id), approval=proof)
    _check_size(response, MAX_CONSOLIDATION_RESPONSE_BYTES)
    return response


def _saved_response(preview_id: UUID, result: ConsolidationResult) -> ConsolidationSave:
    return {
        "preview_id": str(preview_id),
        "result": {
            "accounts": {
                key: {**account, "account_id": str(account["account_id"])}
                for key, account in result["accounts"].items()
            },
            "ambiguity_ids": [str(id_) for id_ in result["ambiguity_ids"]],
            "resolutions": [
                {
                    "ambiguity_id": str(resolution["ambiguity_id"]),
                    "reason": resolution["reason"],
                    "source_message_ids": [str(id_) for id_ in resolution["source_message_ids"]],
                }
                for resolution in result.get("resolutions", [])
            ],
        },
    }


def _verify_current_accounts(session: Session, approval: ReviewApproval) -> None:
    observed = {
        version["account_id"]: version["observed_head"]
        for version in approval.investigation.versions
    }
    if not observed:
        return
    ids = set(observed)
    permitted = set(
        session.scalars(
            select(MemoryAccount.id)
            .where(MemoryAccount.id.in_(ids))
            .order_by(MemoryAccount.id)
            .with_for_update()
        )
    )
    if permitted != ids or current_account_versions(session, ids) != observed:
        raise ConsolidationConflict("consolidation account changed since review")


def save_capture_consolidation(
    engine: Engine,
    *,
    source: str,
    conversation_ids: tuple[str, ...],
    processing_day: date,
    preview_id: UUID,
    approval: str,
    proposal: dict[str, object],
    approval_signing_key: bytes,
    apply_ambiguity_ids: tuple[str, ...] | None = None,
) -> ConsolidationSave:
    """Apply the reviewed proposal and its exact coverage in a single transaction."""
    if len(approval) > MAX_CONSOLIDATION_APPROVAL:
        raise ConsolidationLimit("consolidation approval exceeds the evidence limit")
    candidate = _validated_proposal(proposal)
    candidate_digest = _fingerprint(_proposal_payload(candidate))
    scope_digest = _scope_fingerprint(source, conversation_ids, processing_day)
    direct_digest = (
        _apply_request_digest(preview_id, scope_digest, _assigned_ids(apply_ambiguity_ids))
        if apply_ambiguity_ids is not None
        else None
    )
    request_digest = direct_digest or _fingerprint(
        [str(preview_id), scope_digest, approval, candidate_digest]
    )
    try:
        with Session(engine) as session, session.begin():
            _lock_consolidation(session, preview_id)
            saved = lookup_consolidation(session, preview_id, request_digest)
            if saved is None:
                verified = _verified(
                    approval,
                    approval_signing_key,
                    "approval",
                    MAX_CONSOLIDATION_APPROVAL,
                    ReviewApproval,
                )
                if (
                    verified.anchor.run_id != preview_id
                    or verified.anchor.scope != scope_digest
                    or verified.proposal_digest != candidate_digest
                    or verified.anchor.apply_digest != direct_digest
                ):
                    raise ConsolidationConflict(
                        "consolidation proposal differs from the reviewed preview"
                    )
                _verify_current_accounts(session, verified)
                cutoff = _receipt_cutoff(session)
                if cutoff < verified.anchor.before:
                    raise ConsolidationConflict("consolidation receipt cutoff changed")
                snapshot = _validate_review(
                    session,
                    scope=ConsolidationScope(source, conversation_ids, cutoff),
                    processing_day=processing_day,
                    anchor=verified.anchor,
                    investigation=verified.investigation,
                    candidate=candidate,
                )
                saved = apply_verified_consolidation(
                    session,
                    consolidation_id=preview_id,
                    processing_day=processing_day,
                    proposal=candidate,
                    reviewed_source_ids=frozenset(
                        map(int, snapshot.membership["pending_source_message_ids"])
                    ),
                    initial_source_ids=frozenset(
                        map(int, snapshot.membership["source_message_ids"])
                    ),
                    proposal_hash=request_digest,
                )
            response = _saved_response(preview_id, saved)
            _check_size(response, MAX_CONSOLIDATION_RESPONSE_BYTES)
    except IntegrityError as exc:
        if isinstance(exc.orig, UniqueViolation):
            raise ConsolidationConflict("consolidation changed during application") from exc
        raise
    except ValueError as exc:
        if isinstance(exc, ConsolidationConflict | ConsolidationLimit):
            raise
        raise ConsolidationConflict("consolidation preview could not be applied") from exc
    return response
