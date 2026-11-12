import sys
from types import ModuleType

import pytest
from langchain_core.callbacks import BaseCallbackHandler

from m45.config import Settings
from m45.tracing import create_trace_handler


def test_tracing_is_opt_in_and_avoids_redirecting_the_exporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoints: list[str] = []
    handler = BaseCallbackHandler()

    def configure_client(
        *, public_key: str, secret_key: str, base_url: str, environment: str
    ) -> None:
        # The SDK appends this path without stripping the base URL's trailing slash.
        endpoints.append(base_url + "/api/public/otel/v1/traces")

    def create_callback(*, public_key: str) -> BaseCallbackHandler:
        return handler

    sdk = ModuleType("langfuse")
    monkeypatch.setattr(sdk, "Langfuse", configure_client, raising=False)
    integration = ModuleType("langfuse.langchain")
    monkeypatch.setattr(integration, "CallbackHandler", create_callback, raising=False)
    monkeypatch.setitem(sys.modules, "langfuse", sdk)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", integration)

    settings = Settings.model_validate(
        {
            "database_url": "postgresql+psycopg://unused:unused@127.0.0.1/unused",
            "langfuse_enabled": False,
            "langfuse_base_url": "http://127.0.0.1:3000/",
            "langfuse_public_key": "pk-lf-test-only",
            "langfuse_secret_key": "sk-lf-test-only",
        }
    )
    assert create_trace_handler(settings) is None
    assert endpoints == []

    assert create_trace_handler(settings.model_copy(update={"langfuse_enabled": True})) is handler
    assert endpoints == ["http://127.0.0.1:3000/api/public/otel/v1/traces"]
