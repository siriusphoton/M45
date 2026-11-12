#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

export LANGGRAPH_CLI_NO_ANALYTICS=1
export LANGSMITH_TRACING=false

# Preserve explicitly installed optional extras; setup/sync is a separate command.
exec uv run --locked --no-sync langgraph dev --no-browser "$@"
