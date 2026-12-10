import json
from collections.abc import Sequence
from typing import Literal

from langchain_core.messages import AnyMessage, ToolMessage
from pydantic import BaseModel, Field, PositiveInt

from m45.memory_ambiguities import MemoryAmbiguity


class ProposedEntry(BaseModel):
    """One narrative entry with its original supporting messages."""

    content: str
    source_message_ids: list[PositiveInt] = Field(min_length=1)


class ProposedLink(BaseModel):
    """A link to a saved account or another account in this proposal."""

    target: PositiveInt | str = Field(
        description="A saved account's integer ID, or another proposed account's local key."
    )
    role: Literal["participant", "part_of", "about"]


class ProposedAccount(BaseModel):
    """A complete proposed creation or replacement revision."""

    key: str = Field(description="A unique local key within this proposal, not a database ID.")
    account_id: PositiveInt | None = Field(
        description="Existing target ID, or null for a creation."
    )
    base_revision_number: PositiveInt | None = Field(
        description="Revision read before proposing this replacement; null for a creation."
    )
    kind: str
    title: str
    entries: list[ProposedEntry] = Field(min_length=1)
    links: list[ProposedLink]
    reason: str


class Ambiguity(BaseModel):
    """A material ambiguity retained for clarification on the following day."""

    description: str = Field(description="What remains uncertain and why it matters.")
    source_message_ids: list[PositiveInt] = Field(min_length=1)
    related_account_refs: list[PositiveInt | str] = Field(
        description="Saved account IDs or local keys for rediscovery, not identity assertions."
    )


class AmbiguityResolution(BaseModel):
    """A supported answer to one assigned saved ambiguity."""

    ambiguity_id: PositiveInt
    reason: str = Field(min_length=1)
    source_message_ids: list[PositiveInt] = Field(min_length=1)


class ProposedAccountReplacement(BaseModel):
    """An old account ID replaced by bodies in this proposal."""

    account_id: PositiveInt
    base_revision_number: PositiveInt
    replacement_keys: list[str] = Field(
        min_length=1,
        description=(
            "Keys of complete proposed bodies: one survivor for a merge, several for a split."
        ),
    )
    source_message_ids: list[PositiveInt] = Field(min_length=1)
    reason: str = Field(min_length=1)


class ConsolidationProposal(BaseModel):
    """A read-only consolidation draft; structural validity does not prove its claims."""

    accounts: list[ProposedAccount]
    ambiguities: list[Ambiguity]
    resolutions: list[AmbiguityResolution] = Field(default_factory=list[AmbiguityResolution])
    account_replacements: list[ProposedAccountReplacement] = Field(
        default_factory=list[ProposedAccountReplacement]
    )
    merge_split_notes: list[str]
    limitations: list[str]


def validate_proposal_references(
    proposal: ConsolidationProposal,
    *,
    initial_source_ids: frozenset[int],
    investigation_messages: Sequence[AnyMessage],
    initial_ambiguities: Sequence[MemoryAmbiguity] = (),
) -> None:
    """Check references against supplied evidence, not current database state."""
    available_sources = set(initial_source_ids)
    available_accounts: set[int] = set()
    available_ambiguities = {ambiguity.id for ambiguity in initial_ambiguities}
    for ambiguity in initial_ambiguities:
        available_sources.update(ambiguity.source_message_ids)
        available_accounts.update(ambiguity.related_account_ids)
    read_versions: dict[tuple[int, int], str] = {}
    evidence_tools = {
        "search_memory",
        "read_source_message",
        "browse_source_conversation",
        "search_memory_accounts",
        "read_memory_account",
        "read_memory_ambiguity",
    }

    for message in investigation_messages:
        if not isinstance(message, ToolMessage) or message.status != "success":
            continue
        if message.name not in evidence_tools:
            continue

        payload = json.loads(message.text)
        if "error" in payload:
            continue

        if message.name == "search_memory":
            for match in payload["matches"]:
                metadata = match["metadata"]
                if metadata.get("kind") == "source_messages":
                    available_sources.update(metadata["source_message_ids"])
        elif message.name == "read_source_message":
            available_sources.add(payload["metadata"]["source_message_id"])
        elif message.name == "browse_source_conversation":
            available_sources.update(row["source_message_id"] for row in payload["messages"])
        elif message.name == "search_memory_accounts":
            available_accounts.update(row["account_id"] for row in payload["matches"])
        elif message.name == "read_memory_ambiguity":
            available_ambiguities.add(payload["ambiguity_id"])
            available_sources.update(payload["source_message_ids"])
            available_accounts.update(payload["related_account_ids"])
        elif message.name == "read_memory_account":
            account_id = payload["account_id"]
            available_accounts.add(account_id)
            available_accounts.add(payload.get("requested_account_id", account_id))
            if payload.get("status") == "split":
                available_accounts.update(payload["replacement_account_ids"])
                continue
            read_versions[(account_id, payload["revision_number"])] = payload["kind"]
            for entry in payload["entries"]:
                available_sources.update(entry["source_message_ids"])
            available_accounts.update(link["target_account_id"] for link in payload["links"])

    keys = [account.key for account in proposal.accounts]
    if any(not key.strip() for key in keys) or len(set(keys)) != len(keys):
        raise ValueError("proposal account keys must be nonblank and unique")

    targets: set[int] = set()
    cited_sources: set[int] = set()
    referenced_accounts: set[int] = set()
    for account in proposal.accounts:
        if account.account_id is None:
            if account.base_revision_number is not None:
                raise ValueError(f"{account.key}: a creation cannot have a base revision")
        else:
            if account.base_revision_number is None:
                raise ValueError(f"{account.key}: a replacement requires a base revision")
            if account.account_id in targets:
                raise ValueError(f"account {account.account_id} has multiple replacements")
            targets.add(account.account_id)
            version = (account.account_id, account.base_revision_number)
            if version not in read_versions:
                raise ValueError(f"account revision {version} was not read")
            if account.kind != read_versions[version]:
                raise ValueError(f"{account.key}: a replacement cannot change the account kind")
            referenced_accounts.add(account.account_id)

        for entry in account.entries:
            cited_sources.update(entry.source_message_ids)
        for link in account.links:
            if isinstance(link.target, str):
                if link.target not in keys:
                    raise ValueError(f"unknown proposed account key: {link.target}")
            else:
                referenced_accounts.add(link.target)
    replaced_ids: set[int] = set()
    for replacement in proposal.account_replacements:
        if replacement.account_id in replaced_ids:
            raise ValueError("an account has multiple proposed identity replacements")
        replaced_ids.add(replacement.account_id)

        if replacement.account_id in targets:
            raise ValueError("an account cannot be revised and replaced in the same proposal")

        version = (replacement.account_id, replacement.base_revision_number)
        if version not in read_versions:
            raise ValueError(f"account revision {version} was not read")

        if len(set(replacement.replacement_keys)) != len(replacement.replacement_keys):
            raise ValueError("replacement keys must be unique")
        if not set(replacement.replacement_keys) <= set(keys):
            raise ValueError("replacement keys must identify complete proposed account bodies")

        cited_sources.update(replacement.source_message_ids)
        referenced_accounts.add(replacement.account_id)

    for ambiguity in proposal.ambiguities:
        cited_sources.update(ambiguity.source_message_ids)
        for ref in ambiguity.related_account_refs:
            if isinstance(ref, str):
                if ref not in keys:
                    raise ValueError(f"unknown proposed account key: {ref}")
            else:
                referenced_accounts.add(ref)

    resolution_ids = [resolution.ambiguity_id for resolution in proposal.resolutions]
    if len(set(resolution_ids)) != len(resolution_ids):
        raise ValueError("an ambiguity has multiple proposed resolutions")
    if not set(resolution_ids) <= available_ambiguities:
        raise ValueError("resolutions require assigned ambiguities or complete question reads")
    for resolution in proposal.resolutions:
        cited_sources.update(resolution.source_message_ids)

    unknown_sources = cited_sources - available_sources
    if unknown_sources:
        raise ValueError(f"source IDs were not supplied: {sorted(unknown_sources)}")
    unknown_accounts = referenced_accounts - available_accounts
    if unknown_accounts:
        raise ValueError(f"account IDs were not supplied: {sorted(unknown_accounts)}")
