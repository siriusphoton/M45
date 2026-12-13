FROM ghcr.io/astral-sh/uv:0.11.2 AS uv
FROM python:3.12-slim-trixie AS base

FROM base AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/m45 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy
WORKDIR /build
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-default-groups --no-editable \
    --no-install-package langchain \
    --no-install-package langchain-ollama \
    --no-install-package langgraph \
    --no-install-package langgraph-checkpoint \
    --no-install-package langgraph-prebuilt \
    --no-install-package langgraph-sdk \
    --no-install-package ollama

FROM base
ENV PATH="/opt/m45/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=build /opt/m45 /opt/m45
COPY alembic.ini ./
COPY migrations ./migrations
USER 65532:65532
ENTRYPOINT ["m45-capture"]
