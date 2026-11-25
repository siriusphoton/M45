# Optional local Langfuse

This bundle observes Pleiades, its retriever and the daily writer. It is developer
tooling: the core application and canonical checks do not need these services.
Tracing is disabled unless `LANGFUSE_ENABLED=true` is explicitly configured.

The separate Compose project, `m45-langfuse`, runs web, worker, PostgreSQL,
ClickHouse, Redis and MinIO. Its databases, network and five data/log volumes are
independent of m45's PostgreSQL and LangGraph checkpoints. Only the UI/API
(`127.0.0.1:3000`) and media endpoint (`127.0.0.1:9090`) are published.

## First setup

Run these commands from the m45 repository root.

1. Start Docker/Colima with sufficient resources. The local setup uses 4 CPUs,
   6 GiB RAM and a 25-GiB Docker data disk on a 16-GiB Mac. These are starting
   allocations for low-volume development, not production sizing:

   ```sh
   colima start --cpus 4 --memory 6 --disk 25
   ```

   The disk is shared by all Docker projects. To resize an existing running VM,
   stop it with `colima stop` first; retain its volumes and restore the previously
   running containers afterward. An existing disk can grow, not shrink. No resource
   change is part of the app launcher.

2. Install the optional client integration:

   ```sh
   uv sync --locked --extra observability
   ```

   This installs the Langfuse SDK; it does not start containers or enable tracing.

3. Generate private service credentials:

   ```sh
   ops/langfuse/init.sh
   ```

   This creates ignored `ops/langfuse/.env` with mode 0600. It generates passwords,
   authentication/encryption secrets and project API keys. Repeating it leaves an
   existing file unchanged. Keep this file with the local data: changing its
   passwords is not a database-password rotation procedure.

4. Validate and start the independent stack:

   ```sh
   docker compose --env-file ops/langfuse/.env \
     -f ops/langfuse/compose.yaml config --quiet
   docker compose --env-file ops/langfuse/.env \
     -f ops/langfuse/compose.yaml up --detach --wait --wait-timeout 240
   ```

   First startup downloads images and applies Langfuse's own migrations. Its native
   headless initialization creates the `m45-local` organization/project and local
   owner; there is no email delivery or cloud account setup. Internal services
   are not published, so Langfuse's PostgreSQL does not compete for m45's port 5432.

5. Add the following to m45's **root** `.env`, copying only the two project keys
   from `ops/langfuse/.env`:

   ```dotenv
   LANGFUSE_ENABLED=true
   LANGFUSE_BASE_URL=http://127.0.0.1:3000
   LANGFUSE_PUBLIC_KEY=<LANGFUSE_INIT_PROJECT_PUBLIC_KEY value>
   LANGFUSE_SECRET_KEY=<LANGFUSE_INIT_PROJECT_SECRET_KEY value>
   ```

   Do not source the whole service environment into the application: the two
   PostgreSQL configurations serve different databases. Real credentials belong
   in ignored `.env` files, never in this README or committed examples.

6. Start/restart the Agent Server:

   ```sh
   ./scripts/dev.sh
   ```

   The launcher keeps LangSmith export disabled and preserves explicitly installed
   extras using `--no-sync`. The same server records both UI and Discord activity.
   Start the Discord adapter separately with `uv run --no-sync m45-discord`.

7. Open <http://127.0.0.1:3000> and sign in using
   `LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD` from the service
   `.env`. Open the m45 project and inspect its observations/traces. The password
   is deliberately not printed by setup or stored in documentation.

## What to inspect

- Main-model generations: complete instructions, conversation, transient time/day
  context and selected evidence, followed by the generated reply.
- Retriever generations and tools: initial investigation, source/log reads and
  searches, selected notes and limitations.
- `request_context`: the assistant's focus, subsequent investigation and updated
  input to the assistant. Several model calls can belong to one turn.
- `daily_log_writer`: source exchanges, prior narrative and cutoff sent to the
  model, and its replacement narrative. The manual writer flushes observations
  before exiting:

  ```sh
  LANGSMITH_TRACING=false uv run --no-sync python scripts/write_daily_log.py
  ```

Agent Server thread IDs remain available as trace metadata. A model trace proves
what was sent/returned, not that a daily revision was committed; use the writer's
saved-revision output and PostgreSQL for persistence inspection. Export/ingestion
is asynchronous, so observations may take a short time to appear. Export failures
use the SDK's background error reporting and do not deliberately fail chat.

Prompt bodies remain in application code and PostgreSQL standing guidance. This
bundle does not introduce Langfuse prompt management, evaluators or AI analysis.
It does not change checkpointing, source capture, retrieval isolation or memory.

## Normal operation and stopping

```sh
docker compose --env-file ops/langfuse/.env \
  -f ops/langfuse/compose.yaml ps
docker compose --env-file ops/langfuse/.env \
  -f ops/langfuse/compose.yaml stop
```

Use the first-setup `up` command to restart it. `down` also preserves volumes;
`down --volumes` deletes the trace storage and local account. Do not use it for
ordinary shutdown. No automatic trace-deletion policy is configured.

Set `LANGFUSE_ENABLED=false` and restart the Agent Server to disable recording.
`uv sync --locked` gives the core-only installation and removes the optional SDK;
turn tracing off before doing so. While tracing is enabled, use `uv run --no-sync`
after explicit synchronization, or pass `--extra observability` to `uv run`.
Canonical checks install the extra for type/integration coverage but force both
Langfuse and LangSmith export off and never start the Langfuse stack.

### ClickHouse diagnostic storage

The mounted `clickhouse-config.xml` disables six internal diagnostic tables that
Langfuse does not read, including ClickHouse's sampling-profiler `system.trace_log`.
These are separate from Pleiades' LLM traces in Langfuse's event tables. Query,
part and error tables remain enabled. Server-file logging keeps warnings and above,
with a 10-MB rotation threshold and three rotations per log stream. Docker's
container output also uses its bounded `local` logging driver.

New installations receive these settings through the normal Compose startup.
For an existing installation, applying the config stops future diagnostic growth
but does not delete accumulated history. With ClickHouse running, deliberately
clear the old profiler/text history and server log files using:

```sh
ops/langfuse/clean-clickhouse-diagnostics.sh
```

This removes rows from only `system.trace_log` and `system.text_log`, empties the
current server log files in place, and removes their compressed rotations. It then
briefly recreates only the ClickHouse container to load the config. It preserves
Langfuse event tables, account data and volumes.
It does not start or modify m45's PostgreSQL. The script works from any working
directory and reuses the private service credentials without printing them.

If PostgreSQL fails with `No space left on device`, inspect Docker's shared disk
before changing database files or removing volumes:

```sh
docker system df -v
colima ssh -- df -h /var/lib/docker
```

Large internal diagnostic tables can fill the shared disk even when Langfuse
contains few application traces. Keep trace retention separate from this cleanup;
the logging configuration does not expire application traces.
See [Langfuse's system-log guidance](https://langfuse.com/self-hosting/configuration/scaling#clickhouse-system-log-tables).

## Privacy and versions

Trace content goes to the configured local endpoint. Langfuse deployment telemetry,
Halo and experimental features are disabled. Update checks are separate; this is
not an air-gapped deployment. HTTP is limited to loopback/internal Docker traffic;
this setup does not encrypt every stored trace. Protect the host and data volumes.

Web and worker are pinned to server **4.71.0**; the lockfile selects Python SDK
**5.0.4**, which requires server 4.59.0 or newer. MinIO is pinned by image digest.
Review SDK/server compatibility before upgrades; do not replace this configuration
with legacy v2/v3 snippets or delete volumes to upgrade.

The compose file sets the internal process bind address explicitly so its loopback
health probes work. The application normalizes the SDK base URL before export:
an extra slash can produce an HTTP redirect that appears successful to the exporter
but stores no observations. The initial setup verified API readback, not just health.

Sources: [LangChain integration](https://langfuse.com/integrations/frameworks/langchain),
[official Compose](https://github.com/langfuse/langfuse/blob/v4.71.0/docker-compose.yml),
[initialization](https://langfuse.com/self-hosting/administration/headless-initialization),
[telemetry](https://langfuse.com/self-hosting/security/telemetry), and
[SDK compatibility](https://langfuse.com/docs/observability/sdk/upgrade-path/python-v4-to-v5).
