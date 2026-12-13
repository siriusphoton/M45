from httpx import Request, TransportError
from langchain_ollama import OllamaEmbeddings
from ollama import Client, ResponseError

from m45.config import Settings

EMBEDDING_DIMENSIONS = 1024
EMBEDDING_CONTEXT_LENGTH = 32768


def is_capture_embedding_endpoint(settings: Settings) -> bool:
    endpoint = settings.embedding_base_url
    return (
        endpoint.scheme == "http"
        and endpoint.host == "127.0.0.1"
        and endpoint.username is None
        and endpoint.password is None
        and endpoint.path in (None, "/")
        and endpoint.query is None
        and endpoint.fragment is None
    )


def _remove_ambient_authorization(request: Request) -> None:
    request.headers.pop("authorization", None)


async def _remove_ambient_authorization_async(request: Request) -> None:
    _remove_ambient_authorization(request)


def prepare_embeddings(
    settings: Settings,
    *,
    timeout: float | None = None,
    trust_env: bool = True,
    follow_redirects: bool = True,
) -> tuple[OllamaEmbeddings, dict[str, object]]:
    base_url = str(settings.embedding_base_url)
    # Ollama attaches OLLAMA_API_KEY independently of httpx's trust_env setting.
    sync_options: dict[str, object] = (
        {} if trust_env else {"event_hooks": {"request": [_remove_ambient_authorization]}}
    )
    async_options: dict[str, object] = (
        {} if trust_env else {"event_hooks": {"request": [_remove_ambient_authorization_async]}}
    )
    models = (
        Client(
            host=base_url,
            timeout=30.0 if timeout is None else timeout,
            trust_env=trust_env,
            follow_redirects=follow_redirects,
            **sync_options,
        )
        .list()
        .models
    )
    installed = next((model for model in models if model.model == settings.embedding_model), None)
    if installed is None or not installed.digest:
        raise ValueError("embedding model must match an installed model with a digest")

    model = OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=base_url,
        dimensions=EMBEDDING_DIMENSIONS,
        num_ctx=EMBEDDING_CONTEXT_LENGTH,
        client_kwargs={
            "timeout": 120.0 if timeout is None else timeout,
            "trust_env": trust_env,
            "follow_redirects": follow_redirects,
        },
        sync_client_kwargs=sync_options,
        async_client_kwargs=async_options,
    )
    embedding_config: dict[str, object] = {
        "provider": "ollama",
        "model": settings.embedding_model,
        "digest": installed.digest,
        "dimensions": EMBEDDING_DIMENSIONS,
        "num_ctx": EMBEDDING_CONTEXT_LENGTH,
        "document_format": "passage-content-v1",
    }
    return model, embedding_config


SEARCH_INSTRUCTION = (
    "Given a question about the user's life, retrieve relevant "
    "conversation excerpts and daily log passages."
)


def embed_search_query(model: OllamaEmbeddings, query: str) -> list[float]:
    """Embed a search query using the current Qwen model's instruction format."""
    return model.embed_query(f"Instruct: {SEARCH_INSTRUCTION}\nQuery:{query}")


def is_transient_embedding_error(error: Exception) -> bool:
    if isinstance(error, ResponseError):
        return error.status_code == 429 or 500 <= error.status_code < 600
    return isinstance(error, (ConnectionError, TransportError))
