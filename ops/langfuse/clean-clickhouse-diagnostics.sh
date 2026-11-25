#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
compose=(docker compose --env-file .env -f compose.yaml)

# ClickHouse must be running. Clear only its diagnostic history, not Langfuse events.
# Free file-log space first so SQL cleanup can also run on a full Docker disk.
"${compose[@]}" exec -T clickhouse sh -eu -c '
    cd /var/log/clickhouse-server
    : > clickhouse-server.log
    : > clickhouse-server.err.log
    rm -f clickhouse-server.log.[0-9]*.gz clickhouse-server.err.log.[0-9]*.gz

    clickhouse-client --user "$CLICKHOUSE_USER" --password "$CLICKHOUSE_PASSWORD" \
        --multiquery --query "
            TRUNCATE TABLE IF EXISTS system.trace_log;
            TRUNCATE TABLE IF EXISTS system.text_log;
        "
'

# Recreate only ClickHouse to load the mounted config and stop diagnostic growth.
"${compose[@]}" up --detach --wait --wait-timeout 120 --no-deps --force-recreate clickhouse
echo 'ClickHouse diagnostics cleared; bounded logging is active. Langfuse events retained.'
