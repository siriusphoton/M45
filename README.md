# m45

Early implementation of a personal assistant with continuity (planned product
name: Pleiades). The project is currently version **0.6.0**.

The current increment provides PostgreSQL-backed durable source-message history,
daily-log revisions, evidence search and a LangGraph agent served through the local
Agent Server. An earlier Ollama Cloud version was verified through Agent Chat UI, including
recall across two separate threads and
the corresponding durable source rows. A single-user Discord DM adapter now calls
the same private Agent Server and has been verified with complete live turns.
Recall has also been verified in both directions between Discord and a separate
Agent Chat UI thread. The newly integrated retrieval path prepares daily orientation
and selected evidence before Pleiades responds. These are separate checkpointed
fields, injected into model requests without adding them to conversation messages.
Live UI/Discord persistence and UI approval/resume are verified. The model-call boundary supplies
the current date and time in India and capture times for active messages without persisting them in agent
state. The agent uses Tavily web search for current external information while
retaining tool exchanges in checkpoint state rather than durable source history.
It removes an echoed leading IST timestamp from final assistant replies before
they are saved; the raw prefix may briefly appear while Agent Chat UI streams.

A manual daily writer generates and saves versioned narratives from live source
history; a separate historical entry point uses the isolated trial database.
Revisions retain their exact input references and can be inspected independently
of live conversations. The runner commits the revision and lexical passages
together, then attempts local embedding with bounded
retries. An embedding failure leaves the saved narrative and lexical search intact.

## Local setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Docker
with Compose. Python 3.12 is selected by `.python-version`.

```sh
uv sync --locked
cp -n .env.example .env
docker compose up -d --wait postgres
docker compose exec -T postgres psql -X -U m45 -d m45 \
  -v ON_ERROR_STOP=1 \
  -c 'CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;'
uv run alembic upgrade head
```

The development database listens on `127.0.0.1:5432` by default. If that port is
occupied, change `POSTGRES_PORT` and the port in `DATABASE_URL` together in
`.env`.

To inspect or stop the development database:

```sh
docker compose exec postgres psql -U m45 -d m45
docker compose down
```

The `postgres_data` volume survives `docker compose down`. Adding `--volumes`
deletes it. PostgreSQL initialization variables only affect a fresh volume.

The retrieval database setup uses `pgvector/pgvector:0.8.7-pg17-trixie` for both
PostgreSQL services. The image supplies pgvector's files; the administrator command
above enables its SQL types and operators in the development database. Repeat that
provisioning for each new database before applying retrieval migrations. Application
tables remain Alembic-managed; installing the extension is an administrative setup
step rather than an application-startup action. `scripts/check.sh` performs the same
setup for its disposable test database. Before switching an existing container to
this image, back up its databases and retain the existing `postgres_data` volume.

Retrieval preparation has separate `EMBEDDING_MODEL` and `EMBEDDING_BASE_URL`
settings for a local Ollama embedding service. These do not select the assistant's
chat model. The manual daily writer now calls the embedding workflow; its database
and retry behavior is verified with synthetic vectors. The developer's real trial
also stored all six passages of the 1 October log's second revision as
1024-dimensional `qwen3-embedding:0.6b` vectors. Standalone semantic search is now
implemented, and the first trial query found the relevant phone-purchase passage.
Hybrid search combines lexical and semantic rankings by passage ID. The isolated
trial also retrieves original conversation passages alongside daily-log passages.
The conversational retriever now has these tools. Its hybrid search tool requires
the local embedding service; canonical reads and browsing work without embeddings.
Search-tool failures are reported in retrieval limitations.

### Development source-history maintenance

During local dogfooding, inspect or deliberately correct durable source rows with
the PostgreSQL client already available in the container:

```sh
docker compose exec postgres psql -U m45 -d m45
```

Inside `psql`, list the newest messages with their database IDs:

```sql
\x auto
SELECT id, source, conversation_id, message_id, role, captured_at, content
FROM source_messages
ORDER BY id DESC
LIMIT 50;
```

Make local edits inside an explicit transaction so they can be inspected before
they are committed:

```sql
BEGIN;

UPDATE source_messages
SET content = $message$replacement text$message$
WHERE id = 42
RETURNING id, source, conversation_id, message_id, role, content;

COMMIT;
```

Delete selected rows using the same pattern:

```sql
BEGIN;

DELETE FROM source_messages
WHERE id IN (42, 43)
RETURNING id, source, conversation_id, message_id, role, content;

COMMIT;
```

Use `ROLLBACK;` instead of `COMMIT;` if the returned rows are not the intended
ones. This developer-only maintenance changes source history but does not rewrite
LangGraph checkpoints. A later re-execution may recreate a deleted row or reject
an edited row whose original source identity is submitted again.

After applying the daily-log migration, saved revisions reference source rows.
Referenced rows cannot be deleted without handling those dependencies, and
`TRUNCATE source_messages` alone is no longer valid because another table references
it. A full reset requires an explicit plan for dependent records; do not add
`CASCADE` to bypass this. Direct content edits also do not revise existing logs.

### Isolated historical memory trials

Historical writer experiments use `m45_trial`, a separate database in the existing
`postgres` service. It persists in the same local volume and is independent of the
ephemeral `m45_test` database recreated by `scripts/check.sh`. Its dedicated login
owns the trial database and receives no live-table privileges. The password below
is a local-development value, like the credentials in `.env.example`.

With the development PostgreSQL service running, create the role/database once:

```sh
docker compose exec -T postgres psql -X -U m45 -d postgres \
  -v ON_ERROR_STOP=1 <<'SQL'
CREATE ROLE m45_trial LOGIN PASSWORD 'm45_trial'
    NOSUPERUSER NOCREATEDB NOCREATEROLE;
CREATE DATABASE m45_trial OWNER m45_trial;
SQL

docker compose exec -T postgres psql -X -U m45 -d m45_trial \
  -v ON_ERROR_STOP=1 \
  -c 'CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;'
```

The extension command uses the administrator login `m45`; the trial login remains
restricted and does not need permission to install extensions.

Apply the same application schema using the trial login. These command-scoped
overrides leave the live `DATABASE_URL` in `.env` unchanged:

```sh
DATABASE_URL=postgresql+psycopg://m45_trial:m45_trial@127.0.0.1:5432/m45_trial \
  uv run --no-sync alembic upgrade head

DATABASE_URL=postgresql+psycopg://m45_trial:m45_trial@127.0.0.1:5432/m45_trial \
  uv run --no-sync alembic check
```

Verify that the trial role has no write privileges on live application tables.
Every `can_write` result must be `f` before historical trials:

```sh
docker compose exec -T postgres psql -X -U m45 -d m45 \
  -v ON_ERROR_STOP=1 <<'SQL'
SELECT c.relname AS live_table,
       has_table_privilege(
           'm45_trial', c.oid, 'INSERT, UPDATE, DELETE, TRUNCATE'
       ) AS can_write
FROM pg_class AS c
JOIN pg_namespace AS n ON n.oid = c.relnamespace
WHERE n.nspname = 'public' AND c.relkind = 'r'
ORDER BY c.relname;
SQL
```

The fresh trial database is empty after migration. Copy explicitly selected source
rows into it before running a historical trial, preserving their IDs, identities,
content and capture timestamps. Source copying is currently a manual preparation
step; the runner does not read from the live database. Keep private transcripts out
of committed fixtures. Trial outputs do not enter live context or advance live coverage.

For example, copy the 28 October processing day once, preserving original IDs and
timestamps. Export completes before import starts, and the temporary CSV is removed
on exit. Duplicate IDs are rejected rather than overwriting existing trial rows.

```sh
(
  set -e
  trial_sources_csv=$(mktemp /tmp/m45-trial-sources.XXXXXX)
  trap 'rm -f "$trial_sources_csv"' EXIT

  docker compose exec -T postgres psql -X -q -U m45 -d m45 -v ON_ERROR_STOP=1 \
    -c "COPY (
      SELECT id, source, conversation_id, message_id, role, content, captured_at
      FROM public.source_messages
      WHERE source IN ('agent_chat_ui', 'discord')
        AND captured_at >= TIMESTAMPTZ '2026-10-28 05:00:00+05:30'
        AND captured_at < TIMESTAMPTZ '2026-10-29 05:00:00+05:30'
      ORDER BY captured_at, id
    ) TO STDOUT WITH (FORMAT csv)" > "$trial_sources_csv"

  docker compose exec -T postgres psql -X -U m45_trial -d m45_trial -v ON_ERROR_STOP=1 \
    -c 'COPY public.source_messages (id, source, conversation_id, message_id, role, content, captured_at) FROM STDIN WITH (FORMAT csv);' \
    < "$trial_sources_csv"
)
```

This selected day has 12 messages. Only the trial source table receives inserts;
the live database is read-only in this operation. Index the copied sources using
`scripts/index_trial_sources.py` below before a consolidation preview. A daily log
is optional orientation; full source evidence is supplied even when no log exists.

With the selected day's source rows present, generate and persist a trial revision:

```sh
DATABASE_URL=postgresql+psycopg://m45_trial:m45_trial@127.0.0.1:5432/m45_trial \
LANGSMITH_TRACING=false \
uv run --no-sync python scripts/trial_daily_log.py \
  2026-10-01 --as-of 2026-10-02T05:00:00+05:30
```

`processing_day` selects the 05:00 IST processing window. `--as-of` is an exclusive,
timezone-aware review cutoff; it limits source evidence supplied to the writer.
The runner requires the `m45_trial` database/login, uses the configured model,
and loads the previous daily log before generating its replacement. It commits
the narrative, exact input references and replacement lexical passages together,
then runs the embedding graph for that saved revision ID. Local Ollama must be
running with the configured embedding model installed. Transient embedding
failures receive up to three total attempts; exhausted attempts report the saved
revision ID while retaining its narrative and lexical passages.

Each invocation that reaches the save commit creates another revision, even with
unchanged evidence or a subsequent embedding failure. Recover embedding through
`embed_saved_daily_log` with the reported `daily_log_revision_id`; rerunning the
writer generates another narrative. Recovery does not call passage replacement,
and completed vectors are skipped. There is no transparent save-retry protocol.
Begin an evolving-day trial without a later saved log for that day, so future
information cannot enter through the previous narrative.

`processing_day` identifies the daily account; `revision_number` counts its saved
versions. Each version also has a database `id`, referenced elsewhere as
`daily_log_revision_id`. Earlier narratives remain stored; search passages and
their vectors are replaced when a newer revision is indexed. Apply migrations
before using the renamed fields below.

Inspect saved revisions and their source counts:

```sh
docker compose exec -T postgres psql -X -U m45_trial -d m45_trial \
  -v ON_ERROR_STOP=1 <<'SQL'
SELECT r.processing_day, r.revision_number, count(s.source_message_id) AS sources
FROM daily_log_revisions AS r
LEFT JOIN daily_log_revision_sources AS s ON s.daily_log_revision_id = r.id
GROUP BY r.id
ORDER BY r.processing_day, r.revision_number;
SQL
```

Inspect persisted indexing for the latest revision of the selected trial day:

```sh
docker compose exec -T postgres psql -X -U m45_trial -d m45_trial \
  -v ON_ERROR_STOP=1 <<'SQL'
SELECT r.id AS daily_log_revision_id,
       r.processing_day,
       r.revision_number,
       count(p.id) AS passages,
       count(p.embedding) AS embedded,
       min(vector_dims(p.embedding)) AS dimensions,
       min(p.embedding_config ->> 'model') AS embedding_model
FROM daily_log_revisions AS r
LEFT JOIN search_passages AS p ON p.daily_log_revision_id = r.id
WHERE r.processing_day = DATE '2026-10-01'
GROUP BY r.id
ORDER BY r.revision_number DESC
LIMIT 1;
SQL
```

Successful embedding has `passages = embedded > 0`, dimensions `1024` and the
configured embedding model. This verifies storage, not semantic search quality.
Semantic and hybrid query helpers are implemented. `create_memory_search_tool`
exposes hybrid search with `all`, `daily_log` or `source_messages` scope and returns
up to five passages with references. The dedicated conversational retriever uses
this tool alongside canonical reads and browsing.

Index the eligible source conversations already copied into the trial database:

```sh
DATABASE_URL=postgresql+psycopg://m45_trial:m45_trial@127.0.0.1:5432/m45_trial \
LANGSMITH_TRACING=false \
uv run --no-sync python scripts/index_trial_sources.py
```

This runner requires the trial database/login and local Ollama. It refreshes each
conversation's derived passages, retaining unchanged vectors, then embeds only
missing vectors with up to three attempts for transient failures. A failed embedding
step leaves lexical passages available; rerunning recovers missing vectors without
re-embedding unchanged passages. Zero missing vectors filled is expected on an
unchanged rerun. The runner neither copies source messages nor enables live indexing.

Search hits retain references for explicit reading. The canonical readers return
one original message or current daily log in bounded pages, with continuation
offsets; they do not automatically expand every hit into its entire conversation.
The `read_source_message` and `read_daily_log` tools expose these readers to the
dedicated retriever and require no embedding service.
The `browse_daily_logs` tool discovers latest logs by processing-day range;
`browse_source_conversation` returns neighboring messages around a source-message
ID within its conversation. Both return up to ten 300-character previews with
continuation information. Full text uses the read tools. These capabilities are
connected to the conversational retriever.

Preview consolidation against copied trial messages:

```sh
DATABASE_URL=postgresql+psycopg://m45_trial:m45_trial@127.0.0.1:5432/m45_trial \
LANGSMITH_TRACING=false \
LANGFUSE_ENABLED=false \
uv run --no-sync python scripts/trial_consolidation.py 2026-10-01
```

Add `--save` to generate and commit a proposal. Apply migrations first. The runner
requires the trial database/login and configured OpenAI model; hybrid evidence
search also needs the configured local embedding service. It supplies the full
processing day's messages as context while assigning only unreviewed IDs. Supported
merges and splits use `account_replacements` alongside complete proposed account
bodies. Replacements, new account IDs, revisions, ambiguities and exact
reviewed-message membership commit together. Unsupported `merge_split_notes`
reject the save.

By default, reading an old account ID follows the continuing account after a merge,
or returns a notice and successor IDs after a split. An explicit revision read
returns the original body.

A fully reviewed day skips model work unless an open ambiguity is explicitly
selected for reconsideration:

```sh
DATABASE_URL=postgresql+psycopg://m45_trial:m45_trial@127.0.0.1:5432/m45_trial \
LANGSMITH_TRACING=false \
LANGFUSE_ENABLED=false \
uv run --no-sync python scripts/trial_consolidation.py 2026-10-01 --ambiguity 1
```

Repeat `--ambiguity` to select more IDs. Already-reviewed day messages remain
available as evidence without being marked reviewed again. Add `--save` to commit
account changes and supported ambiguity resolutions together. Answered ambiguity
rows retain their original text and references with `resolved_at` set; selected
answered rows are skipped. Partial answers remain open. Normal new-evidence runs
can also search open ambiguities and read candidates completely before proposing
their resolution. Search previews alone do not authorize it. Explicit `--ambiguity`
remains available for catch-up; automatic triggering and next-day question delivery
are not implemented yet.
Separate preview and save invocations generate separate proposals. Tracing is
disabled in this example; trial results do not enter live memory.

Run the standalone retriever against the same isolated trial corpus:

```sh
DATABASE_URL=postgresql+psycopg://m45_trial:m45_trial@127.0.0.1:5432/m45_trial \
LANGSMITH_TRACING=false \
uv run --no-sync python scripts/trial_retrieval.py \
  "What phone was I considering buying?"
```

The runner requires the trial database/login and the configured chat provider.
Search also needs local Ollama embeddings. It supplies current daily orientation
and starts a fresh conversation containing only the question; it does not load
Discord or Agent Chat UI checkpoints. It prints selected context notes with
canonical references and material limitations, without saving messages, logs or
checkpoints. The first real trial recovered the expected phone-purchase context;
this does not establish general retrieval accuracy.

Retrieval has up to six investigation model calls and ten evidence-tool calls.
OpenAI combines those tools with native structured output and returns the typed
memory packet directly. If an effort limit stops investigation before a packet
exists, one completion with no tools finalizes the collected evidence; code adds
the limit warning. Local Ollama retains a separate ToolStrategy finalizer with no
memory/search tools and at most two generations (one corrective retry). Code
resolves its reference strings into the same typed handoff. Both paths reject
references outside the supplied evidence; invalid final output fails visibly.
Valid structure and existing references do not establish factual support.

Retrieval checks a 100,000-token estimated envelope with 4,000 reserved for output,
including its native output schema or local finalizer schema. The reserve is
budget accounting, not a provider-enforced output cap. Oversized input fails
explicitly, and failed tools remain visible in limitations. The
conversational factory also wires this workflow into chat; this isolated command
does not use live checkpoints.

Each new conversational input prepares the current and previous processing days'
latest logs plus uncovered source messages, excluding messages already in the active
conversation. A missing log is explicit, not evidence of an empty day. The retriever
receives the whole active conversation and this orientation, then supplies selected
notes, references and limitations. Pleiades may request one further focused pass.
Orientation and selected context survive review pauses and are replaced on new input.

The main model has its own estimated 32,000-token envelope with 4,000 reserved for
output, checked after transient instructions, time, evidence and tools are assembled.
Unexpected retrieval failures or oversized input fail the turn visibly. No compaction
or silent trimming is active. Each retrieval pass runs without the parent graph's
stream/checkpoint configuration. Explicitly bound tracing callbacks still observe
investigation and finalization; Pleiades checkpoints the completed handoff. An
interrupted investigation starts again. Live UI/Discord persistence and a UI
approval/resume have been exercised, including retained context across review.

### Read-only terminal conversation

Run the same Pleiades application, including memory retrieval, without Agent Server:

```sh
LANGSMITH_TRACING=false uv run --no-sync python scripts/probe_agent.py
```

The runner reads the live evidence database through read-only transactions and
keeps its temporary conversation in `InMemorySaver`. It omits source capture and
the instruction-update tool. Each launch starts a fresh thread; `/quit` exits.
Model calls and web search still use the configured providers, and optional
Langfuse tracing still records inputs/outputs when enabled.

OpenAI requests keep stable instructions first, conversation history next and
changing time/memory context last. Local Ollama keeps instructions last. The writer
quotes each source row separately before its changing review context. These layouts
preserve source content and do not rewrite checkpointed conversation messages;
cache reuse depends on matching prefixes and request size, and does not guarantee
net cost savings.

### Manual live evidence preparation

Use the live `m45` database/login in `.env` for these commands. Refresh searchable
source passages and fill missing embeddings across retained Agent Chat UI/Discord
conversations:

```sh
LANGSMITH_TRACING=false uv run --no-sync python scripts/index_sources.py
```

Unchanged vectors are reused on rerun. Source capture does not automatically run
this indexer; refresh it manually after later exchanges until scheduling is added.

Write fresh live logs for the previous and current processing days:

```sh
LANGSMITH_TRACING=false uv run --no-sync python scripts/write_daily_log.py
```

One current IST cutoff is used for both days, with the existing 05:00 boundary.
Days without eligible source messages are skipped without model calls or blank
records. Each day that reaches the save commit creates a revision, even if rerun
with unchanged evidence. Embedding failure leaves the narrative and lexical index
saved; recover vectors for the reported revision instead of regenerating the log.
The trial command above delegates to the same writer while requiring its isolated
database/login and explicit historical date/cutoff. No trial artifacts are copied
into live storage. These commands prepare evidence for the integrated conversational
retriever. Daily writing remains manually triggered; the live chat path has been
exercised.

## Optional local observability

The opt-in [Langfuse bundle](ops/langfuse/README.md) records main-model, retrieval
and daily-writer inputs/outputs and tool activity. It runs in a separate Compose
project with independent storage and localhost-only endpoints; ordinary application
startup does not launch it. Install its client with
`uv sync --locked --extra observability`, then follow the setup guide to create
local credentials and enable `LANGFUSE_ENABLED`. Tracing is off by default and the
core package works without that extra. LangSmith tracing remains disabled.
The bundle limits ClickHouse's internal diagnostic logging independently of
application trace retention. Its setup guide also covers targeted recovery of
diagnostic space on existing installations.

`scripts/check.sh` installs the optional SDK for type/integration verification,
forces trace export off and does not require a running Langfuse service. While
tracing is enabled, use `uv run --no-sync` after explicit synchronization so uv
does not remove the optional extra. The dev launcher already does this.

## Local Agent Server

Set `MODEL_PROVIDER=openai` or `MODEL_PROVIDER=ollama` in `.env`. OpenAI uses
`MODEL_NAME_OPENAI` (default `gpt-6-luna`) and `OPENAI_API_KEY`; local Ollama uses
`MODEL_NAME_OLLAMA` (default `qwen3.5:9b-mlx`) and `OLLAMA_BASE_URL`
(default `http://127.0.0.1:11434`). Both use `TAVILY_API_KEY` for web search.
Start the agent:

```sh
./scripts/dev.sh
```

The launcher serves the `m45` graph from `langgraph.json` at
`http://127.0.0.1:2024`. It disables LangGraph CLI analytics and LangSmith
tracing. The development server supplies thread checkpointing and saves its
disposable local state under `.langgraph_api/`; application graph code does not
create a checkpointer.

One provider is selected for the assistant, retriever and writer; the setting does
not mix providers by role. OpenAI uses Responses with medium reasoning, provider
response storage disabled and encrypted reasoning metadata carried through
LangGraph messages. Local Ollama uses temperature `0.0` and validates model
availability during construction, so its server must already be running.
Google/cloud Ollama configuration has been retired. Provider construction and
the shared graph are tested offline; the OpenAI path has also completed a read-only
memory/web-search trial. Local Ollama inference is not established by that trial.

Web search uses Tavily independently of the chat provider. Basic search returns
at most three results, without generated answers or raw pages. Search queries
should minimize personal information. Retrieved content is treated as
untrusted evidence, and the agent is instructed to cite the source URLs it uses.
Each run may call search at most three times, and a failed call is retried once
before the model receives a sanitized failure message.

Automated tests use a deterministic fake chat model directly; it is not selectable
as an application provider.

## Local Discord adapter

Create a Discord bot application, add it to a private server owned by the same
Discord account, and keep all privileged Gateway intents and guild permissions
disabled. Set the bot token and the allowed human user's Discord ID in `.env`:

```dotenv
DISCORD_BOT_TOKEN=replace-with-the-bot-token
DISCORD_ALLOWED_USER_ID=123456789012345678
```

With Agent Server running in one terminal, start the outbound Discord Gateway
client in another:

```sh
uv run m45-discord
```

The adapter accepts text from that user's one-to-one DMs only. It ignores guild,
group, bot, and unauthorized-user messages; attachments and stickers receive a
text-only notice. Discord channel and message IDs provide durable source identity,
while the channel ID deterministically maps to the LangGraph thread UUID. Agent
Server remains on loopback and does not need a public inbound endpoint.

## Checks

Run the canonical check command:

```sh
./scripts/check.sh
```

It:

1. synchronizes the locked Python environment;
2. validates the Compose configuration;
3. runs Ruff formatting and lint checks;
4. runs Pyright;
5. creates a fresh ephemeral PostgreSQL test database;
6. applies all Alembic migrations;
7. checks that migrations match SQLAlchemy metadata;
8. runs pytest;
9. removes the test database container.

The check does not use the development database or require `.env`. GitHub Actions
runs the same command.

Dependency changes belong in `pyproject.toml` and `uv.lock` together. Checks use
`uv sync --locked`, so dependency resolution cannot change silently.

## Current implementation

`source_messages` stores durable text messages using the source, conversation ID,
and source message ID as its unique identity.

Capturing an exact duplicate returns the existing row. Reusing an identity with a
different role or content raises an explicit conflict. Distinct message IDs remain
distinct even when their text is identical.

Transaction ownership belongs to the caller. Source capture executes within the
provided SQLAlchemy session but does not commit it.

`daily_log.py` reads a processing day's eligible source messages across conversations
using a 05:00 IST boundary, presents their provenance, and generates a replacement
narrative using a direct model call. The writer logs reported circumstances;
interpretation and cross-day reconciliation belong to later consolidation.
Its current presentation uses Sleep and rest, Meals, and Tasks and plans sections,
followed by relevant descriptive topics and optional material Unresolved details.
Trials showed successful task/meal status updates and retained earlier context,
alongside attribution errors, omitted corrections and repeated details. The logs
remain derived accounts whose original source evidence is retained for inspection.
Daily-log revisions retain their exact input source IDs in a separate linking
table. The load/save functions preserve earlier versions, reject stale saves and
flush narrative plus references in the caller's transaction. Latest saved logs enter
conversational orientation; generation remains manually triggered.

`load_recent_personal_context` selects whole user and assistant messages from
explicitly eligible sources, excludes the current source conversation, and
applies configurable message and character limits. It returns the selected
window in chronological order. This reader and `PersonalContextMiddleware` remain
as legacy code but are no longer used by the conversational factory; their message
and character settings no longer control live context.

`SourceHistoryMiddleware` commits the submitted user message before model
invocation and the completed assistant message before the graph returns. It uses
the runtime interaction identity when supplied (Discord source/channel), otherwise
the Agent Chat UI source and LangGraph thread ID. It requires stable message IDs.
Exact re-execution remains safe through the source-history
idempotency contract. For each model call, it also labels source-backed thread
messages with their IST capture times in the model request only; neither the
checkpointed messages nor the durable source content changes.

`MemoryContextMiddleware` prepares daily orientation and retrieval once per new
input, checkpoints the selected context separately, and injects it into transient
model requests. The retriever receives capture-time-labelled copies of active
messages using the same formatter as Pleiades; stored text remains unchanged.
Capture times do not establish when the described events happened. The middleware
also exposes the bounded `request_context` tool and checks the fully assembled main
model input. It must remain last in the model middleware list for that accounting.

`CurrentTimeMiddleware` computes the current date and time in `Asia/Kolkata` for
each model call and adds it transiently before memory context. OpenAI receives
runtime system messages after conversation history; Ollama receives combined
context before its final instructions. The clock value is neither added to agent
state nor saved in checkpoints.

`InteractionInstructionsMiddleware` adds the latest standing interaction
guidance from application PostgreSQL to each model call. Revision 0 is the
code default; approved revisions are shared across threads without changing
checkpointed messages. In Agent Chat UI, `update_instructions` proposes a full
replacement when the user requests a lasting behavior change. LangChain pauses
for approval, editing, or rejection before the tool writes a revision with
source-message provenance. Discord receives the active guidance but cannot
propose an update until its adapter supports review and resume.

`StripResponseTimestampMiddleware` removes a model-echoed leading IST timestamp
from a final assistant message before it reaches checkpoint state and source
capture. The streaming UI can show the prefix until that final state update.

`web_search` calls Tavily and returns up to three title, URL, and
content blocks. LangChain's native tool-call limit and retry middleware bound its
use. Tool-call requests and results remain in LangGraph checkpoint history so a
run can be reconstructed, while `source_messages` stores only the submitted user
message and completed assistant response.

`create_application_agent` builds the real LangGraph agent with the configured
OpenAI or local Ollama chat model. `runtime.py` loads typed settings and exports
the compiled graph that Agent Server imports once. `create_deterministic_test_agent`
provides the credential-free model used by automated tests. Tests cover repeated
invocations, distinct generated assistant-message IDs, and clear failures for a
missing OpenAI credential and local Ollama construction without one. Local server
validation is stubbed in automated tests. The middleware integration test separately
observes the actual model input, saved checkpoint messages, and durable source
rows for one complete turn.

There is no importer or consolidated long-term-memory workflow yet. Agent Chat UI and the
single-user Discord DM adapter are the currently verified interaction surfaces.

## Repository map

| Path | Responsibility | Effect of removing it |
| --- | --- | --- |
| `src/m45/` | Application package, typed configuration, database setup, source-history persistence, daily-log drafting/revision persistence, recent-context selection, provider-backed agent construction, and the Agent Server runtime export. | Application imports, persistence, context selection, model construction, and graph loading fail. |
| `migrations/` | Alembic environment and versioned PostgreSQL schema changes. | Fresh and existing databases cannot be brought to the expected schema. |
| `tests/` | Tests for source identity, daily-log boundaries/revisions, recent-context selection and formatting, middleware boundaries, deterministic agent behavior, and provider credential validation. | Persistence, context-selection, model-input, checkpoint, source-capture, and graph-runtime contracts lose automated verification. |
| `ops/langfuse/` | Optional local trace backend, private-credential initialization, bounded logging and diagnostic recovery. | The bundled local tracing setup is lost; the core application still runs with tracing disabled. |
| `scripts/check.sh` | Canonical local and CI verification workflow. | Local and CI checks no longer share one entry point. |
| `scripts/dev.sh` | Canonical local Agent Server launcher with LangSmith tracing and CLI analytics disabled; preserves optional Langfuse installation. | Developers must reconstruct the configured server command. |
| `scripts/probe_agent.py` | Full Pleiades terminal conversation with read-only evidence access and RAM checkpoints. | Inspecting the same assistant without durable chat/source writes requires a separate runner. |
| `scripts/write_daily_log.py` | Shared manual write/save/index workflow and live entry point for the previous/current processing days. | Manual live writing and the trial writer's shared implementation are lost. |
| `scripts/trial_daily_log.py` | Historical date/cutoff entry point that pins the shared writer to the isolated trial database. | The existing historical-trial command is lost. |
| `scripts/index_sources.py` | Refreshes retained live source passages and fills missing vectors. | Live evidence cannot be refreshed through its manual entry point. |
| `scripts/index_trial_sources.py` | Refreshes copied source-conversation passages and fills missing vectors in the trial database. | The reusable source-indexing trial and recovery command is lost. |
| `scripts/trial_retrieval.py` | Runs read-only, bounded adaptive retrieval against copied trial evidence. | The reusable terminal path for inspecting selected evidence and limitations is lost. |
| `.github/workflows/check.yml` | Runs the canonical checks on pushes and pull requests. | Automated repository checks stop. |
| `langgraph.json` | Declares the Python runtime and exposes the compiled `m45` graph to Agent Server. | The CLI cannot discover or serve the graph. |
| `pyproject.toml` | Project metadata, dependencies, and Python tool configuration. | uv and the configured development tools lose their project definition. |
| `uv.lock` | Exact dependency resolution. | Reproducible locked installation fails until regenerated. |
| `alembic.ini` | Alembic script and logging configuration. | Alembic commands lose their repository configuration. |
| `compose.yaml` | Durable development PostgreSQL and ephemeral test PostgreSQL services. | Local database setup and database-backed checks fail. |
| `.env.example` | Local configuration template, context-window defaults, and canonical test-service values. | Documented setup and Compose checks lose required values. |
| `.gitignore` | Excludes secrets, runtime state, caches, and private data. | Sensitive or generated files can appear as commit candidates. |
| `.python-version` | Selects Python 3.12 for local uv commands. | Interpreter selection falls back to the environment and project constraint. |
| `README.md` | Documents setup, checks, current behavior, and repository ownership. | Onboarding is lost and package builds lose their declared readme. |

`AGENTS.md`, `PROJECT.md`, `ARCHITECTURE.md`, and `docs/` are local project context
excluded by the repository’s existing Git policy.
