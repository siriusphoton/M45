import pytest
from sqlalchemy.orm import Session

from m45.memory_accounts import (
    AccountLink,
    CitedEntry,
    MemoryAccount,
    append_memory_account_revision,
    find_memory_accounts,
    load_memory_account_revision,
)
from m45.source_history import capture_source_message


def test_account_revisions_preserve_content_sources_and_links(
    session: Session,
) -> None:
    original = capture_source_message(
        session,
        source="discord",
        conversation_id="memory-account-test",
        message_id="original",
        role="user",
        content="Mira is my college friend. We work together.",
    )
    correction = capture_source_message(
        session,
        source="discord",
        conversation_id="memory-account-test",
        message_id="correction",
        role="user",
        content="I meant we volunteer together. She never worked at my company.",
    )

    person = MemoryAccount(kind="profile")
    relationship = MemoryAccount(kind="relationship")
    session.add_all([person, relationship])
    session.flush()

    friendship = CitedEntry(
        content="Mira is the user's college friend.",
        source_message_ids=frozenset({original.id}),
    )
    append_memory_account_revision(
        session,
        account_id=person.id,
        base_revision_number=0,
        title="Mira",
        entries=(friendship,),
    )

    links = (AccountLink(target_account_id=person.id, role="participant"),)
    first_entries = (
        friendship,
        CitedEntry(
            content="They work together.",
            source_message_ids=frozenset({original.id}),
        ),
    )
    first = append_memory_account_revision(
        session,
        account_id=relationship.id,
        base_revision_number=0,
        title="Friendship with Mira",
        entries=first_entries,
        links=links,
    )

    second_entries = (
        friendship,
        CitedEntry(
            content="They volunteer together and have never been coworkers.",
            source_message_ids=frozenset({correction.id}),
        ),
    )
    second = append_memory_account_revision(
        session,
        account_id=relationship.id,
        base_revision_number=1,
        title="Friendship with Mira",
        entries=second_entries,
        links=links,
    )

    session.expire_all()
    current = load_memory_account_revision(session, account_id=relationship.id)
    historical = load_memory_account_revision(
        session, account_id=relationship.id, revision_number=1
    )

    assert current is not None and historical is not None
    assert (historical.revision.id, current.revision.id) == (first.id, second.id)
    assert current.revision.revision_number == 2
    assert historical.entries == first_entries
    assert current.entries == second_entries
    assert historical.links == current.links == links

    assert find_memory_accounts(session, query="MIRA, college volunteer unknown") == [
        {
            "account_id": relationship.id,
            "kind": "relationship",
            "revision_number": 2,
            "title": "Friendship with Mira",
        },
        {
            "account_id": person.id,
            "kind": "profile",
            "revision_number": 1,
            "title": "Mira",
        },
    ]
    assert find_memory_accounts(session, query="work") == []
    with pytest.raises(ValueError, match="memory account changed"):
        append_memory_account_revision(
            session,
            account_id=relationship.id,
            base_revision_number=1,
            title="Stale replacement",
            entries=first_entries,
        )

    with pytest.raises(ValueError, match="missing source messages"):
        append_memory_account_revision(
            session,
            account_id=relationship.id,
            base_revision_number=2,
            title="Invalid replacement",
            entries=(
                CitedEntry(
                    content="An unsupported replacement.",
                    source_message_ids=frozenset({-1}),
                ),
            ),
        )

    unchanged = load_memory_account_revision(session, account_id=relationship.id)
    assert unchanged is not None
    assert unchanged.revision.id == second.id
    assert unchanged.entries == second_entries
