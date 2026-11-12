from langchain_core.callbacks import BaseCallbackHandler

from m45.config import Settings


def create_trace_handler(settings: Settings) -> BaseCallbackHandler | None:
    """Create the opt-in Langfuse callback, leaving the optional SDK unloaded otherwise."""
    if not settings.langfuse_enabled:
        return None
    if not settings.langfuse_public_key or settings.langfuse_secret_key is None:
        raise ValueError("Langfuse tracing requires LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")
    secret_key = settings.langfuse_secret_key.get_secret_value()
    if not secret_key:
        raise ValueError("LANGFUSE_SECRET_KEY must not be empty when tracing is enabled")

    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler
    except ModuleNotFoundError as error:
        if error.name != "langfuse":
            raise
        raise RuntimeError(
            "Install tracing with: uv sync --locked --extra observability"
        ) from error

    # The SDK owns a client per public key; callbacks select that configured client.
    Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=secret_key,
        # The SDK appends /api itself; AnyHttpUrl otherwise adds a trailing slash.
        base_url=str(settings.langfuse_base_url).rstrip("/"),
        environment="development",
    )
    return CallbackHandler(public_key=settings.langfuse_public_key)


def flush_traces(settings: Settings) -> None:
    """Flush a configured client's queued observations before a short-lived runner exits."""
    if not settings.langfuse_enabled:
        return
    from langfuse import get_client

    get_client(public_key=settings.langfuse_public_key).flush()
