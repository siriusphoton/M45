import json

import pytest
from langchain_core.messages import ToolMessage

from m45.consolidation import (
    Ambiguity,
    AmbiguityResolution,
    ConsolidationProposal,
    ProposedAccount,
    ProposedEntry,
    validate_proposal_references,
)


def test_proposal_references_require_available_evidence() -> None:
    proposal = ConsolidationProposal(
        accounts=[
            ProposedAccount(
                key="device-preference",
                account_id=10,
                base_revision_number=2,
                kind="scoped_understanding",
                title="Keeping devices",
                entries=[
                    ProposedEntry(
                        content="Keeps old devices for memories and maintains them.",
                        source_message_ids=[11, 12],
                    )
                ],
                links=[],
                reason="Retain the preference with the new supporting report.",
            ),
            ProposedAccount(
                key="phone-plan",
                account_id=None,
                base_revision_number=None,
                kind="ongoing_matter",
                title="Replacement phone",
                entries=[
                    ProposedEntry(
                        content="Considering a replacement phone.",
                        source_message_ids=[11],
                    )
                ],
                links=[],
                reason="Retain the purchase intention.",
            ),
        ],
        ambiguities=[
            Ambiguity(
                description="Whether a replacement phone was bought remains unknown.",
                source_message_ids=[11],
                related_account_refs=[10, "phone-plan"],
            )
        ],
        merge_split_notes=[],
        limitations=[],
    )
    account_read = ToolMessage(
        name="read_memory_account",
        tool_call_id="read-account",
        content=json.dumps(
            {
                "account_id": 10,
                "revision_number": 2,
                "kind": "scoped_understanding",
                "title": "Keeping devices",
                "entries": [
                    {
                        "content": "Keeps old devices for memories.",
                        "source_message_ids": [12],
                    }
                ],
                "links": [],
            }
        ),
    )

    validate_proposal_references(
        proposal,
        initial_source_ids=frozenset({11}),
        investigation_messages=[account_read],
    )

    unseen = proposal.model_copy(deep=True)
    unseen.accounts[0].entries[0].source_message_ids = [99]
    with pytest.raises(ValueError, match="source IDs were not supplied"):
        validate_proposal_references(
            unseen,
            initial_source_ids=frozenset({11}),
            investigation_messages=[account_read],
        )

    search_hit = ToolMessage(
        name="search_memory_accounts",
        tool_call_id="search-accounts",
        content=json.dumps(
            {
                "matches": [
                    {
                        "account_id": 10,
                        "revision_number": 2,
                        "kind": "scoped_understanding",
                        "title": "Keeping devices",
                    }
                ]
            }
        ),
    )
    with pytest.raises(ValueError, match="was not read"):
        validate_proposal_references(
            proposal,
            initial_source_ids=frozenset({11, 12}),
            investigation_messages=[search_hit],
        )
    split_notice = ToolMessage(
        name="read_memory_account",
        tool_call_id="read-split-account",
        content=json.dumps(
            {
                "account_id": 10,
                "requested_account_id": 10,
                "status": "split",
                "replacement_account_ids": [20, 21],
            }
        ),
    )
    with pytest.raises(ValueError, match="was not read"):
        validate_proposal_references(
            proposal,
            initial_source_ids=frozenset({11, 12}),
            investigation_messages=[split_notice],
        )
    unassigned = proposal.model_copy(deep=True)
    unassigned.resolutions = [
        AmbiguityResolution(
            ambiguity_id=99, reason="The question was answered.", source_message_ids=[11]
        )
    ]
    with pytest.raises(ValueError, match="assigned ambiguities"):
        validate_proposal_references(
            unassigned,
            initial_source_ids=frozenset({11}),
            investigation_messages=[account_read],
        )
