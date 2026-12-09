import json
from datetime import UTC, datetime

import pytest
from langchain_core.messages import ToolMessage
from sqlalchemy.orm import Session

from m45.consolidation import (
    AmbiguityResolution,
    ConsolidationProposal,
    validate_proposal_references,
)
from m45.memory_ambiguities import MemoryAmbiguity, find_memory_ambiguities
from m45.source_history import capture_source_message


def test_discovered_ambiguity_requires_a_full_read_before_resolution(session: Session) -> None:
    source = capture_source_message(
        session,
        source="discord",
        conversation_id="ambiguity-discovery-test",
        message_id="office",
        role="user",
        content="I went to the office and had lunch there.",
    )
    question = MemoryAmbiguity(
        description="Did the office visit and lunch happen?",
        source_message_ids=[source.id],
        related_account_ids=[],
    )
    answered = MemoryAmbiguity(
        description="Did the office visit and lunch happen?",
        source_message_ids=[source.id],
        related_account_ids=[],
        resolved_at=datetime.now(UTC),
    )
    session.add_all([question, answered])
    session.flush()
    matches = find_memory_ambiguities(session, query="OFFICE, lunch unknown")
    assert matches == [
        {
            "ambiguity_id": question.id,
            "preview": question.description,
            "related_account_ids": [],
        }
    ]
    proposal = ConsolidationProposal(
        accounts=[],
        ambiguities=[],
        resolutions=[
            AmbiguityResolution(
                ambiguity_id=question.id,
                reason="The user's report confirms the visit and meal.",
                source_message_ids=[source.id],
            )
        ],
        merge_split_notes=[],
        limitations=[],
    )
    search = ToolMessage(
        name="search_memory_ambiguities",
        tool_call_id="search-questions",
        content=json.dumps({"matches": matches}),
    )
    with pytest.raises(ValueError, match="complete question reads"):
        validate_proposal_references(
            proposal,
            initial_source_ids=frozenset(),
            investigation_messages=[search],
        )
    read = ToolMessage(
        name="read_memory_ambiguity",
        tool_call_id="read-question",
        content=json.dumps(
            {
                "ambiguity_id": question.id,
                "description": question.description,
                "source_message_ids": question.source_message_ids,
                "related_account_ids": question.related_account_ids,
            }
        ),
    )
    validate_proposal_references(
        proposal,
        initial_source_ids=frozenset(),
        investigation_messages=[search, read],
    )
