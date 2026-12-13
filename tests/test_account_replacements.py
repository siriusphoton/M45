import pytest
from sqlalchemy.orm import Session

from m45.memory_accounts import (
    CitedEntry,
    MemoryAccount,
    append_memory_account_revision,
    find_memory_accounts,
    load_memory_account,
    replace_memory_account,
)
from m45.source_history import capture_source_message


def test_account_replacements_preserve_history_and_stop_at_splits(session: Session) -> None:
    source = capture_source_message(
        session,
        source="discord",
        conversation_id="account-replacement-test",
        message_id="context",
        role="user",
        content="My work and family circumstances are separate parts of my life.",
    )
    accounts = [MemoryAccount(kind="scoped_understanding") for _ in range(4)]
    session.add_all(accounts)
    session.flush()
    duplicate, canonical, work, family = accounts
    for account, title in zip(
        accounts,
        ("Old duplicate profile", "Canonical profile", "Work context", "Family context"),
        strict=True,
    ):
        append_memory_account_revision(
            session,
            account_id=account.id,
            base_revision_number=0,
            title=title,
            entries=[CitedEntry(title, frozenset({source.id}))],
        )

    append_memory_account_revision(
        session,
        account_id=canonical.id,
        base_revision_number=1,
        title="Combined profile",
        entries=[CitedEntry(source.content, frozenset({source.id}))],
    )
    replace_memory_account(
        session,
        account_id=duplicate.id,
        base_revision_number=1,
        replacement_account_ids=[canonical.id],
    )
    current = load_memory_account(session, account_id=duplicate.id)
    assert current["account_id"] == canonical.id
    assert current["requested_account_id"] == duplicate.id
    assert current["status"] == "current" and current["revision_number"] == 2
    historical = load_memory_account(session, account_id=duplicate.id, revision_number=1)
    assert historical["account_id"] == duplicate.id
    assert historical["status"] == "historical"
    assert historical["entries"] == [
        {"content": "Old duplicate profile", "source_message_ids": [source.id]}
    ]

    with pytest.raises(ValueError, match="changed"):
        replace_memory_account(
            session,
            account_id=canonical.id,
            base_revision_number=1,
            replacement_account_ids=[work.id, family.id],
        )
    replace_memory_account(
        session,
        account_id=canonical.id,
        base_revision_number=2,
        replacement_account_ids=[work.id, family.id],
    )
    for requested_id in (duplicate.id, canonical.id):
        assert load_memory_account(session, account_id=requested_id) == {
            "account_id": canonical.id,
            "requested_account_id": requested_id,
            "status": "split",
            "replacement_account_ids": sorted([work.id, family.id]),
        }
    assert find_memory_accounts(session, query="profile") == []
    assert {match["account_id"] for match in find_memory_accounts(session, query="context")} == {
        work.id,
        family.id,
    }
    old_canonical = load_memory_account(session, account_id=canonical.id, revision_number=2)
    assert old_canonical["status"] == "historical"
    assert old_canonical["entries"] == [
        {"content": source.content, "source_message_ids": [source.id]}
    ]

    # A retired target would create work -> canonical -> work; it must be rejected.
    with pytest.raises(ValueError):
        replace_memory_account(
            session,
            account_id=work.id,
            base_revision_number=1,
            replacement_account_ids=[canonical.id],
        )
    with pytest.raises(ValueError):
        append_memory_account_revision(
            session,
            account_id=canonical.id,
            base_revision_number=2,
            title="Must not revive the retired identity",
            entries=[CitedEntry(source.content, frozenset({source.id}))],
        )
