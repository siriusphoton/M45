import asyncio

import pytest
from langchain.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from ollama import Client

from m45.agent import (
    create_configured_chat_model,
    create_deterministic_test_agent,
)
from m45.config import Settings


def test_deterministic_agent_runs_asynchronously_without_credentials() -> None:
    agent = create_deterministic_test_agent()

    result = asyncio.run(
        agent.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content="Hello",
                        id="human-message-1",
                    )
                ]
            }
        )
    )

    messages = result["messages"]

    assert len(messages) == 2
    assert isinstance(messages[0], HumanMessage)
    assert messages[0].id == "human-message-1"

    assistant_message = messages[1]

    assert isinstance(assistant_message, AIMessage)
    assert assistant_message.content == "m45 deterministic test response"
    assert assistant_message.id is not None

    second_result = asyncio.run(
        agent.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content="Hello again",
                        id="human-message-2",
                    )
                ]
            }
        )
    )

    second_messages = second_result["messages"]

    assert len(second_messages) == 2
    assert isinstance(second_messages[1], AIMessage)
    assert second_messages[1].content == "m45 deterministic test response"
    assert second_messages[1].id is not None
    assert second_messages[1].id != assistant_message.id


TEST_DATABASE_URL = "postgresql+psycopg://m45:m45@127.0.0.1:5433/m45_test"


def test_openai_requires_its_api_key() -> None:
    settings = Settings.model_validate(
        {
            "database_url": TEST_DATABASE_URL,
            "model_provider": "openai",
            "openai_api_key": None,
        }
    )

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        create_configured_chat_model(settings)


def test_local_ollama_does_not_require_an_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def skip_server_validation(_client: Client, _model: str) -> None:
        pass

    monkeypatch.setattr("langchain_ollama.chat_models.validate_model", skip_server_validation)
    settings = Settings.model_validate(
        {
            "database_url": TEST_DATABASE_URL,
            "model_provider": "ollama",
            "openai_api_key": None,
        }
    )

    assert isinstance(create_configured_chat_model(settings), ChatOllama)
