#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ -e .env ]]; then
    echo 'Existing ops/langfuse/.env left unchanged.'
    exit 0
fi

umask 077
set -o noclobber
{
    for secret_name in POSTGRES_PASSWORD CLICKHOUSE_PASSWORD REDIS_AUTH \
        MINIO_ROOT_PASSWORD SALT ENCRYPTION_KEY NEXTAUTH_SECRET \
        LANGFUSE_INIT_USER_PASSWORD; do
        printf '%s=%s\n' "$secret_name" "$(openssl rand -hex 32)"
    done
    printf 'LANGFUSE_INIT_USER_EMAIL=developer@m45.local\n'
    printf 'LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-%s\n' "$(openssl rand -hex 16)"
    printf 'LANGFUSE_INIT_PROJECT_SECRET_KEY=sk-lf-%s\n' "$(openssl rand -hex 24)"
} > .env

echo 'Created private credentials in ops/langfuse/.env. Keep this file out of Git.'
