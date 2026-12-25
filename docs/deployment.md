# Deployment Guide (self-host)

> **Hosted deploys:** if you are operating the multi-tenant hosted variant
> (Mode 3), operator docs live with the deploy stack -- this document
> covers the two self-host shapes only.

Gubbi supports three mutually-exclusive deploy shapes, selected by
which of `JOURNAL_HYDRA_ADMIN_URL` and `JOURNAL_PASSWORD_HASH` are set.
Setting both is a configuration error and fails startup.

| Shape | `JOURNAL_HYDRA_ADMIN_URL` | `JOURNAL_PASSWORD_HASH` | API key | Hydra | Self-host OAuth |
|-------|---------------------------|-------------------------|---------|-------|-----------------|
| Mode 1: API-key-only self-host | empty | empty | yes | -- | -- |
| Mode 2: Full self-host         | empty | set   | yes | -- | yes |
| Mode 3: Multi-tenant hosted    | set   | empty | no  | yes | -- |

This document covers **Mode 1** and **Mode 2** only.

### Mode 1: API-key-only self-host

Simplest surface. `JOURNAL_API_KEY` is the only accepted credential.
Useful when every client supports static Bearer tokens (Claude Code,
Claude Desktop, Cursor, Aider).

### Mode 2: Full self-host (this document, primary path)

One operator, one user identity. Uses the MCP SDK's built-in OAuth 2.1 +
PKCE + RFC 7591 Dynamic Client Registration routes for OAuth clients
(claude.ai, ChatGPT) AND accepts the static API key for Bearer-token
clients. One container, one PostgreSQL.

Set `JOURNAL_PASSWORD_HASH` (bcrypt hash of the operator's password) to
activate self-host OAuth.

The rest of this document covers the **full self-host** path. The Mode 1
variant is identical except `JOURNAL_PASSWORD_HASH` stays unset and the
OAuth section below is irrelevant.

---

## Prerequisites

- A server with Docker and Docker Compose (any small VPS will do; see memory requirements below)
- A domain with DNS configured
- A secrets manager of your choice, or a local `.env` file

## Repository layout

One repo on the server:

```
~/gubbi/           # This repo -- server code, docker-compose.yml, Dockerfile, data/
    +-- data/           # Bind-mounted persistent data (see below)
        +-- postgres/   #   PostgreSQL WAL + tablespaces  -> /var/lib/postgresql/data
        +-- journal/    #   oauth.db  -> /app/journal
        +-- onnx/       #   Cached ONNX embedding model  -> /home/appuser/.cache/gubbi
```

All persistent state lives under `./data/` in the repo root. Nothing lives in named Docker volumes -- `docker compose down -v` is safe.

## Environment variables

All configuration is via `JOURNAL_*` environment variables. In production, use a secrets manager; for local dev, a `.env` file works.

| Variable | Required | Description | Example |
|----------|----------|-------------|---------|
| `JOURNAL_API_KEY` | yes (Mode 1 + Mode 2) | Static Bearer token for API key auth. Must be >=32 chars. | `sk-journal-...` |
| `JOURNAL_DB_SUPERUSER_PASSWORD` | yes | PostgreSQL superuser bootstrap password (initdb + healthcheck). The app never connects as this role. | (random) |
| `JOURNAL_DB_APP_PASSWORD` | yes | Password for the runtime database role (`journal_app`, RLS-enforced) created by migration 0002. Set via `ALTER ROLE ... WITH PASSWORD '<value>'`. | (random, distinct) |
| `JOURNAL_DB_ADMIN_PASSWORD` | yes | Password for the privileged database role (`journal_admin`, BYPASSRLS) created by migration 0002. | (random, distinct) |
| `JOURNAL_ENCRYPTION_MASTER_KEY_V1` | yes | Base64-encoded 32-byte master key for AES-256-GCM at-rest encryption of `entries.content`, `entries.reasoning`, `messages.content`, `conversations.title`, `conversations.summary`. Generate via `python -c "import secrets, base64; print(base64.b64encode(secrets.token_bytes(32)).decode())"`. Additional versions (`_V2`, `_V3`, ...) can coexist for key rotation. | (32 random bytes, base64) |
| `JOURNAL_TIMEZONE` | yes | Timezone for "today" defaulting and briefing week math | `America/Los_Angeles` |
| `JOURNAL_OPERATOR_EMAIL` | yes (Mode 1 + Mode 2) | Email of the single operator user. A `users` row is auto-scaffolded at startup, and the operator's UUID is bound to every API-key / self-host OAuth request. | `you@example.com` |
| `JOURNAL_SERVER_URL` | for self-host OAuth | Public HTTPS URL advertised in the OAuth + RFC 7591 DCR metadata endpoints | `https://journal.yourdomain.com` |
| `JOURNAL_PASSWORD_HASH` | for self-host OAuth (Mode 2 only) | Bcrypt hash of the single operator's password. Setting this activates the self-host OAuth server (authorize/token/register/revoke + login form). Empty keeps the server API-key-only (Mode 1). | `$2b$12$...` |
| `JOURNAL_EXTRA_ALLOWED_ORIGINS` | no | Comma-separated extra origins accepted on `/mcp` (DNS-rebinding guard), added to the built-in hosted MCP client origins (`https://claude.ai`, `https://chatgpt.com`). Loopback is always allowed. Each entry must be a bare `http(s)://host[:port]` -- a path, wildcard, or malformed entry fails startup. | `https://journal.example.com,https://mcp.example.com` |

`JOURNAL_DB_APP_URL`, `JOURNAL_DB_ADMIN_URL`, and `JOURNAL_DB_MIGRATION_URL` are composed inside `docker-compose.yml` from the three password values above -- configure those in your secrets manager, not the full DSNs. The runtime pool uses `journal_app` (RLS-enforced, no DDL); alembic resolves its DSN from `JOURNAL_DB_MIGRATION_URL` (preferred) or `JOURNAL_DB_ADMIN_URL`, both pointing at the privileged `journal_admin` role. The OAuth SQLite file lives at `<JOURNAL_DATA_DIR>/oauth.db` and needs no separate config.

Generate a bcrypt password hash via the built-in CLI:

```bash
docker compose exec gubbi python -m gubbi.oauth.crypto 'your-password'
```

### Extraction worker (optional)

The Arq extraction worker (`arq gubbi.extraction.worker.WorkerSettings`) turns saved conversations into entries. It calls any OpenAI-compatible chat-completions endpoint (the default provider) or the Anthropic Messages API (`JOURNAL_LLM_PROVIDER=anthropic`). With the default provider it refuses to start when `JOURNAL_LLM_BASE_URL` or `JOURNAL_LLM_MODEL` is unset; with `anthropic`, when `JOURNAL_LLM_API_KEY` or `JOURNAL_LLM_MODEL` is unset. The HTTP server does not use these variables, but it shares the settings model, so a `JOURNAL_LLM_BASE_URL` that fails the scheme rule below refuses startup of every process that loads it.

LLM requests are configured by the `JOURNAL_LLM_*` variables only. The worker refuses to start when the selected provider's SDK header variable (`OPENAI_CUSTOM_HEADERS`, or `ANTHROPIC_CUSTOM_HEADERS` with `anthropic`) is set, and its LLM calls ignore `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` and `SSL_CERT_FILE` / `SSL_CERT_DIR`: they connect directly and trust the system CA store (add a private CA for a self-hosted endpoint to the image's system store).

| Variable | Required | Description | Example |
|----------|----------|-------------|---------|
| `JOURNAL_LLM_PROVIDER` | no | `openai_compatible` (default), `anthropic` (Anthropic Messages API, with native structured output, cache-aware usage and refusal reporting), or `fake` (in-process stub for tests; never calls a model). | `openai_compatible` |
| `JOURNAL_LLM_BASE_URL` | yes (worker, `openai_compatible`) | Base URL of the OpenAI-compatible endpoint, including the version path. Optional with `anthropic`: unset uses `https://api.anthropic.com`; when set, give the host without the `/v1` path. Must be `https`; plain `http` is accepted only for `localhost`, loopback (`127.0.0.0/8`, `::1`), private (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`) or unique-local IPv6 (`fc00::/7`) addresses. Any other value refuses startup. Not checked when `JOURNAL_LLM_PROVIDER=fake`. | `https://llm.example.com/v1` |
| `JOURNAL_LLM_MODEL` | yes (worker) | Model name sent with every request. | `your-model-name` |
| `JOURNAL_LLM_API_KEY` | depends on endpoint; yes with `anthropic` | Key sent to the endpoint (bearer for `openai_compatible`, `x-api-key` for `anthropic`). With `openai_compatible`, leave unset for endpoints that need no key; the worker then sends the placeholder bearer `unused`. | (random) |
| `JOURNAL_LLM_EFFORT` | no | `anthropic` only: `low`, `medium`, `high`, `xhigh` or `max`, sent as the request's effort level; a model that does not accept effort, or the chosen level, rejects every request. Unset leaves the model's default. Thinking is left at the model's default and bills as output tokens. Ignored by the other providers. | `low` |
| `JOURNAL_LLM_INPUT_PRICE_PER_MTOK` / `JOURNAL_LLM_OUTPUT_PRICE_PER_MTOK` | no | USD per million input / output tokens, used for the cost estimate recorded on each extraction job. Budgets do not use them. Defaults `1.00` / `5.00`. | `0.40` |
| `JOURNAL_EXTRACTION_MODE` | no | `single` (default: one structured call per transcript chunk returns topic, summary and entries) or `two_call` (one call picks the topic, then one entries call per chunk). `two_call` is experimental and may be removed; leave the default unless comparing the two. | `single` |
| `JOURNAL_EXTRACTION_TRIAGE` | no | When `true`, each transcript chunk is first screened by one small "anything worth recording?" call and skipped if the answer is no. Adds one call per chunk; useful with a cheap local model. Default `false`. | `false` |
| `JOURNAL_LLM_BUDGET_ENABLED` | no | Enables extraction budgets: the scheduler holds work back by each user's wallet and the global ceiling. Every finished extraction attempt is charged to its user's wallet either way. Default `false` (self-host runs unlimited). | `false` |
| `JOURNAL_LLM_BUDGET_UNLIMITED_OVERRIDE` | no | Mode 3 (multi-tenant hosted) refuses to start unless `JOURNAL_LLM_BUDGET_ENABLED=true` or this is `true`; with this set and budgets off, startup logs a warning. Default `false`. | `false` |
| `JOURNAL_EXTRACTION_GLOBAL_MONTHLY_TOKEN_CEILING` | when budgets are on | Deployment-wide monthly ceiling across all users, in weighted tokens (see the weights below); must be positive. No default. | `500000000` |
| `JOURNAL_EXTRACTION_BACKFILL_STOP_RATIO` | no | Fraction (0 to 1) of the global ceiling past which background (first-sync backfill) work stops. Default `0.8`. | `0.8` |
| `JOURNAL_LLM_WALLET_MONTHLY_AMOUNT` | no | Weighted tokens each user may spend per UTC calendar month before credit is used; the unused part expires at month end. Default `5000000`. | `5000000` |
| `JOURNAL_LLM_WALLET_BACKGROUND_RESERVE` | no | Background work for a user stops while less than this many weighted tokens are available to them, keeping room for live and paste work. Default `1000000`. | `1000000` |
| `JOURNAL_EXTRACTION_RUNNING_JOB_CAP` | no | Most extraction jobs one user may have handed to the worker and unfinished at once. Default `3`. | `3` |
| `JOURNAL_LLM_WEIGHT_INPUT` / `JOURNAL_LLM_WEIGHT_CACHED_INPUT` / `JOURNAL_LLM_WEIGHT_OUTPUT` | no | Weighted tokens charged per uncached input, cached input and output token the provider reports. Defaults `1` / `0.1` / `4`. | `1` |
| `JOURNAL_EXTRACTION_NIGHTLY_HOUR` | no | UTC hour (0 to 23) at which ongoing-sync conversations are extracted. Default `3`. | `3` |
| `JOURNAL_EXTRACTION_ONBOARDING_WINDOW_DAYS` | no | Days after a user's first upload during which every synced conversation counts as first-sync backfill. Default `7`. | `7` |
| `JOURNAL_EXTRACTION_SCHEDULER_PAUSED` | no | When `true`, the HTTP server's queue scheduler admits and dispatches no extraction jobs; saved conversations stay queued. Default `false`. | `false` |
| `JOURNAL_EXTRACTION_SCHEDULER_INTERVAL_SECS` | no | Seconds between scheduler passes over the extraction queue. Default `30`. | `30` |
| `JOURNAL_EXTRACTION_WORKER_HEARTBEAT_SECS` | no | Seconds between increments of the extraction worker's `extraction.worker.heartbeat` counter. Alert when the counter stops increasing for several intervals: the worker is down or stalled, whether or not jobs are queued. Default `30`. | `30` |
| `JOURNAL_EXTRACTION_DISPATCH_BOUND` | no | Most extraction jobs handed to the worker and not yet finished at once; the rest wait in the queue, where later higher-priority work can overtake them. Default `20` (twice the worker's concurrency). | `20` |
| `JOURNAL_EXTRACTION_DEFER_RECHECK_SECS` | no | Seconds before the scheduler looks again at a job it held back for a budget limit, so credit granted to a user takes effect within this interval; a job held back late in the month is looked at again when the next month starts, if that comes first. Default `3600`. | `3600` |

The queue scheduler runs inside the HTTP server on the `JOURNAL_DB_ADMIN_URL` pool and holds a session-level PostgreSQL advisory lock for each pass, so only one server replica schedules at a time. `JOURNAL_DB_ADMIN_URL` must therefore reach PostgreSQL directly or through a proxy in session-pooling mode. Behind a transaction-pooling proxy (for example PgBouncer with `pool_mode = transaction`) a session lock can be taken on one server connection and released on another, so two replicas may schedule at once.

#### Releasing held extraction jobs

Some pending or failed extraction jobs are held: the scheduler never runs them until an operator releases them. Upgrading to the schema that added the job queue holds every pending or failed job present at upgrade, so an old backlog is not re-queued unnoticed. A failure with no retries left is held the same way.

```bash
# Count held jobs by status and error class (read-only)
docker compose exec gubbi python -m gubbi.scripts.release_held_extraction_jobs --dry-run

# Make every held job runnable now
docker compose exec gubbi python -m gubbi.scripts.release_held_extraction_jobs --release
```

`--release` never releases failures whose error is terminal (for example a model refusal); those stay held and are counted as `held_terminal`. A failed job that has a newer job for the same conversation is terminal too: the scheduler marks it `superseded` and never retries it, because the newer job reads the conversation's current content. Running and completed jobs are never touched. `--release` is safe to re-run: a second release changes nothing. The command needs `JOURNAL_DB_ADMIN_URL` and prints JSON log lines with counts only.

### Operator provisioning

Operator row is auto-scaffolded by the app on Mode 1 / Mode 2 startup. No manual
provisioning step is needed -- after `alembic upgrade head`, just start the
server. The operator email from `JOURNAL_OPERATOR_EMAIL` is resolved to a
concrete UUID at startup in the app lifespan.

## Docker Compose

The stack is two services: `postgres` (pgvector/pgvector:pg17) and `gubbi`. Both use bind mounts under `./data/`.

```yaml
services:
  postgres:
    image: pgvector/pgvector:pg17
    container_name: gubbi-postgres
    restart: unless-stopped
    environment:
      POSTGRES_DB: journal
      POSTGRES_USER: journal
      POSTGRES_PASSWORD: ${JOURNAL_DB_SUPERUSER_PASSWORD}
    volumes:
      - ./data/postgres:/var/lib/postgresql/data
      - ./deployment/scripts/init.sql:/docker-entrypoint-initdb.d/01-extensions.sql:ro
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U journal -d journal"]
      interval: 10s

  gubbi:
    build:
      context: .
      dockerfile: deployment/Dockerfile
    container_name: gubbi
    restart: unless-stopped
    depends_on:
      postgres:
        condition: service_healthy
    ports:
      - "127.0.0.1:8100:8100"   # loopback only -- nginx fronts it
    environment:
      - JOURNAL_API_KEY
      - JOURNAL_DB_APP_URL=postgresql://journal_app:${JOURNAL_DB_APP_PASSWORD}@postgres:5432/journal
      - JOURNAL_DB_ADMIN_URL=postgresql://journal_admin:${JOURNAL_DB_ADMIN_PASSWORD}@postgres:5432/journal
      - JOURNAL_DB_MIGRATION_URL=postgresql://journal_admin:${JOURNAL_DB_ADMIN_PASSWORD}@postgres:5432/journal
      - JOURNAL_ENCRYPTION_MASTER_KEY_V1
      - JOURNAL_DATA_DIR=/app/journal
      - JOURNAL_TRANSPORT=streamable-http
      - JOURNAL_TIMEZONE=${JOURNAL_TIMEZONE:-America/Los_Angeles}
      - JOURNAL_OPERATOR_EMAIL
      - JOURNAL_SERVER_URL
      - JOURNAL_PASSWORD_HASH
    volumes:
      - ./data/journal:/app/journal
      - ./logs:/app/logs
      - ./data/onnx:/home/appuser/.cache/gubbi
    deploy:
      resources:
        limits: { memory: 1024M }
        reservations: { memory: 512M }
```

Bring it up:

```bash
docker compose --env-file .env up -d
# or pipe env through your secrets manager of choice
```

PostgreSQL will come up first, then gubbi waits for the healthcheck before starting. Before the very first `docker compose up`, run `alembic upgrade head` against the database to create the schema; alembic owns all schema changes. Subsequent restarts do not require re-running migrations unless a new revision has been added.

### Docker permissions (the gosu pattern)

The gubbi container starts as root, reads the UID/GID of the bind mount owner (`/app/journal`), then drops to a matching non-root user via `gosu`. Same pattern used by the official PostgreSQL and Redis images.

```
entrypoint.sh:
  1. Start as root
  2. Detect mount owner: stat -c '%u:%g' /app/journal
  3. usermod/groupmod appuser to match
  4. chown the ONNX cache, logs, and src
  5. Pre-download the ONNX model as appuser (serialized, prevents worker race)
  6. exec gosu appuser gunicorn ...
```

The ONNX pre-download is critical: without it, multiple gunicorn workers race on first boot and one can get a corrupted partial download. The entrypoint exits non-zero on model-load failure so Docker restarts instead of booting degraded.

### Why no `--preload` in gunicorn?

`asyncpg` pools cannot survive `os.fork()`. Each gunicorn worker creates its own pool during its lifespan startup.

## nginx configuration

nginx sits in front of the container and handles SSL termination, routing, rate limiting, and SSE passthrough.

Rate limits below are placeholders -- tune them for your traffic and threat model, and keep the values out of version control if you can.

```nginx
# Tune these for your environment.
limit_req_zone $binary_remote_addr zone=login_limit:10m rate=<CHOOSE_A_LOW_VALUE>;
limit_req_zone $binary_remote_addr zone=oauth_limit:10m rate=<CHOOSE_A_HIGHER_VALUE>;

upstream gubbi {
    server 127.0.0.1:8100;
}

server {
    server_name journal.yourdomain.com;

    # Security headers
    add_header X-Content-Type-Options nosniff always;
    add_header X-Frame-Options DENY always;
    add_header Referrer-Policy "strict-origin-when-cross-origin" always;
    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains" always;

    # OAuth endpoints -- auth handled by the app
    location ~ ^/(\.well-known/(oauth-authorization-server|oauth-protected-resource)|authorize|token|register|revoke) {
        limit_req zone=oauth_limit burst=<N> nodelay;
        proxy_pass http://gubbi;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    # Login endpoint -- stricter rate limit than OAuth
    location = /login {
        limit_req zone=login_limit burst=<N> nodelay;
        proxy_pass http://gubbi/login;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    # MCP endpoint -- Bearer/OAuth auth handled by the app
    # Prefix match catches both /mcp and /mcp/ -- path normalization
    # handled by MCPPathNormalizer middleware in the application
    location /mcp {
        proxy_pass http://gubbi;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Required for SSE streaming (MCP transport)
        proxy_buffering off;
        proxy_cache off;
        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
        chunked_transfer_encoding on;
    }

    # Health check (unprotected)
    location /health {
        proxy_pass http://gubbi/health;
    }

    # UI placeholder -- a custom viewer will land in a later phase
    location / {
        return 404;
    }

    # SSL managed by certbot
}

server {
    server_name _;
    listen 80;
    return 301 https://$host$request_uri;
}
```

**Critical:** `proxy_buffering off` is required for the `/mcp` location. Without it, nginx buffers SSE responses and MCP streaming breaks.

## Connecting MCP clients

Any MCP-compatible client can connect using either method:

### API key (Bearer token)

For CLI tools and desktop apps, add the journal MCP server to your client's config:

```json
{
  "mcpServers": {
    "journal": {
      "type": "http",
      "url": "https://journal.yourdomain.com/mcp/",
      "headers": { "Authorization": "Bearer YOUR_API_KEY" }
    }
  }
}
```

If your client doesn't support `type: "http"` natively, use `mcp-remote` as a local proxy:

```json
{
  "mcpServers": {
    "journal": {
      "command": "npx",
      "args": [
        "mcp-remote",
        "https://journal.yourdomain.com/mcp/",
        "--header",
        "Authorization: Bearer YOUR_API_KEY"
      ]
    }
  }
}
```

### OAuth 2.1 + PKCE + RFC 7591 Dynamic Client Registration (browser/mobile clients, Mode 2 only)

For clients that require OAuth rather than a static Bearer token
(claude.ai, ChatGPT, custom web apps), the server implements OAuth 2.1
with PKCE, RFC 7591 Dynamic Client Registration, bcrypt password
verification, CSRF-protected login, and token refresh -- all via the
MCP SDK's built-in auth routes. Enable it by setting
`JOURNAL_PASSWORD_HASH` (bcrypt hash of the single operator's
password).

Clients that support MCP OAuth self-register via `POST /register`, then
walk the standard `/authorize` + `/token` flow against the login page
served by this container.

OAuth state (registered clients, auth codes, access + refresh tokens)
lives in `oauth.db` (SQLite), deliberately separate from the
PostgreSQL journal database.

**Hardening checklist** before exposing OAuth endpoints to the public internet:

- Put strict rate limits on `/login`, `/token`, and `/register` at the reverse proxy.
- Ensure your reverse proxy only accepts requests on the public hostname you actually own.
- Review the OAuth hardening backlog for items that matter at scale.

## Backup strategy

All journal content, conversation transcripts included, lives in PostgreSQL. Run `pg_dump -Fc` to an external host or object store on a cron:

```bash
docker compose exec -T postgres pg_dump -U journal -Fc journal \
    > backups/journal_$(date +%Y%m%d).dump
```

Keep a separate copy of every `JOURNAL_ENCRYPTION_MASTER_KEY_V*` value: encrypted content in a dump cannot be read without the key that wrote it.

The ONNX model cache (`data/onnx/`) is not worth backing up -- it's re-downloaded automatically on boot if missing.

### Leftover conversation files from earlier versions

Conversations are stored encrypted in the database. Earlier versions also wrote a JSON copy of each saved conversation to `data/journal/conversations_json/` (outside Docker: `conversations_json/` under `JOURNAL_DATA_DIR`). The server does not use these copies and no longer creates them. After upgrading, look at what is there and delete the directory from the repo root:

```bash
ls data/journal/conversations_json
rm -r data/journal/conversations_json
```

If your backup job synced that directory elsewhere, remove it from the job and delete those copies too.

## Observability (OpenTelemetry)

gubbi emits distributed traces, metrics, and structured logs via
OpenTelemetry. Instrumentation is gated by the `OTEL_ENABLED` flag:
when disabled, the SDK is configured with NoOp tracer and meter
providers so instrumentation calls stay safe no-ops, and the app
boots cleanly even without a Collector running.

### Env vars

| Variable | Default | Description |
|----------|---------|-------------|
| `OTEL_ENABLED` | `true` | Master switch. Set to `false` to disable OTel exports (NoOp providers stay wired). |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4317` | gRPC endpoint of the OTel Collector relay. |
| `OTEL_EXPORTER_OTLP_HEADERS` | (empty) | Headers for OTLP export. Leave empty when gubbi exports to a Collector on the same internal network. |
| `OTEL_SERVICE_NAME` | `gubbi` | Service name reported in traces and metrics. |
| `OTEL_RESOURCE_ATTRIBUTES` | (empty) | Comma-separated `key=value` pairs, e.g. `env=prod,version=abc1234`. |

### Disable in dev

```bash
export OTEL_ENABLED=false
```

When disabled, auto-instrumentation modules still load but produce
no output -- safe to run without a Collector.

### Collector deployment

Run an OTel Collector somewhere reachable from gubbi (same host,
sibling container, or a dedicated relay). Point
`OTEL_EXPORTER_OTLP_ENDPOINT` at its OTLP/gRPC ingress (default port
`4317`) and route the Collector's exports to your observability
backend of choice.

## Memory requirements

On a small VM (2GB RAM), PostgreSQL + gubbi + nginx run comfortably for a single user (hundreds of topics, thousands of entries). Sizing guidance:

- PostgreSQL idle: ~200MB. Add ~50MB per concurrent pool connection.
- gubbi idle: ~300MB, of which ~100MB is the loaded ONNX model.
- nginx: negligible.

## Restore procedure

Use this procedure when restoring from a PostgreSQL dump (disaster recovery,
data corruption repair, point-in-time recovery from a known-good backup). Two
tools handle the restore:

| Tool | Purpose |
|------|---------|
| `restore-db.sh` | Runs `pg_restore`, then verifies invariants, optionally replays grants. |
| `verify-db-invariants.sh` | Checks that tenant tables have correct privileges, RLS enabled, policies attached, and default privileges set. |

### Taking a compatible backup

Use `pg_dump` with the compress format (`-Fc`) from the `journal_admin` role:

```bash
docker compose exec -T postgres pg_dump -U journal_admin -Fc journal > backups/journal_$(date +%Y%m%d).dump
```

The `-Fc` format supports parallel restore and `--clean --if-exists` (idempotent re-runs).

**Important:** Do NOT pass `--no-acl` to `pg_dump`. The flag strips all access-control-list entries from the dump, which removes the GRANT statements set up by [migration 0002](../gubbi/alembic/versions/20260419_0002_create_db_roles.py) and migration 0009 (the `GRANT journal_app TO journal_admin` admin option). After a restore, all privileges are gone -- tables and RLS policies survive because they are part of the DDL, but the GRANTs are stripped. Gubbi will accept traffic on the first read but return `permission denied for table users`, causing 500 errors until grants are manually replayed.

`--no-owner` is safe and often necessary. On cross-restore scenarios (e.g., restoring a production dump into a dev environment), role names may differ; `--no-owner` avoids ownership conflicts on restored tables and roles.

### Running the restore

```bash
# Required: set the superuser DSN for pg_restore + grant replay
export JOURNAL_DB_SUPERUSER_URL=postgresql://journal_admin:password@localhost:5432/journal

# Standard restore with verification
./deployment/scripts/restore-db.sh backups/journal_20260419.dump
```

Flags:

| Flag | Effect |
|------|--------|
| `--repair-grants` | After restore, replays the canonical GRANT block (migration 0002 + 0009 grants for `journal_app` and `journal_admin`) inside a single transaction. Use this if your dump was taken with `--no-acl` or if you suspect grants were stripped. |
| `--no-verify` | Skip the post-restore invariant check. Discouraged -- use only when you have verified separately with external tooling. |

The restore script uses these flags against `pg_restore`: `--clean --if-exists --no-owner`. A re-run on an existing database drops all objects first (non-destructive of data in the sense that the incoming dump replaces everything cleanly) then loads the dump.

If verification fails **without** `--repair-grants`, the script exits with code 1 and prints which table, role, and privilege are missing:

```
FAIL: users: role=journal_app missing=SELECT
Remedy: run restore-db.sh --repair-grants <dump-file> to replay migration 0002 + 0009 grants.
```

With `--repair-grants`, the script attempts a full fix automatically by replaying grants and re-verifying. This is idempotent -- granting already-granted privileges on an already-healthy database is a no-op.

### When to use `--repair-grants` specifically

Use it when:
1. The source dump was created with `--no-acl`.
2. A manual `GRANT` was run outside migrations and you want the canonical form back.
3. After restoring from a very old backup, to modernize default privileges.

### Reference: who owns what

[Migration 0002](../gubbi/alembic/versions/20260419_0002_create_db_roles.py) sets up two database roles:

- **`journal_app`**: runtime role, RLS-enforced. Granted `SELECT, INSERT, UPDATE, DELETE` on all current and future tenant tables in the public schema (migration 0002 + ALTER DEFAULT PRIVILEGES).
- **`journal_admin`**: privileged admin role, BYPASSRLS. Granted `ALL PRIVILEGES` on database/schema/tables/sequences (migration 0002). Also granted membership on `journal_app` with ADMIN OPTION (migration 0009).

Restoring a dump strips these GRANTs if `--no-acl` was used during backup. The `--repair-grants` flag replays them exactly as migration 0002 + 0009 define them, ensuring idempotent correctness.
