# RGW — Reactive Graph Walker

RGW traverses a PostgreSQL memory graph with parallel Rust walkers, maintains a persistent self-model, and can use an LLM to express the result. One process owns one self-model. The host application owns memory documents, embeddings and database migrations.

## Running

Requires Rust 1.88+, PostgreSQL 16+ with pgvector, and a compatible host schema. The embedding model may download on first startup.

```sh
export DATABASE_URL='postgresql://test-user:test-password@127.0.0.1:5432/test-db'
export RGW_API_KEY='test-admin-key' # placeholder; use a strong secret outside source control
cargo build --locked
cargo run --locked --bin rgw
```

The default bind address is `127.0.0.1:11435`. Send credentials in `X-RGW-Key`. Only `/health` and `/ready` are public. CORS is closed.

Startup restores the self-model from `rgw_self_model:<persona_id>` (with legacy `rgw_self_model` fallback for `default` or when `RGW_MIGRATE_LEGACY_SELF_MODEL=1`) before starting writers. A database or snapshot decoding error stops startup and leaves the saved rows intact. An absent row starts a fresh model. `GET /self` reports the boot outcome as `restore_status` (`restored` or `fresh_empty`). Startup resets process uptime, drops predictions older than 24 hours, keeps the newest five working-memory slots, and applies `RGW_COGNITIVE_MODE` (default `compliant`). The 60-second saver, graceful shutdown, and `POST /self/save` share a signal-count regression guard and reject non-finite floats before serialization. Each overwrite copies the prior snapshot into `rgw_self_model:<persona_id>:prev` in the same transaction.

Production defaults are **compliant cognition**, **dream loop disabled**, **critic application disabled**, **motor shadow**, and **tension observe**. These prevent autonomous background graph writes. Explicit requests such as walks, edge creation and pruning can still mutate graph dynamics; compliant mode is not a database read-only role. Walk edge deltas are flushed at the end of that walk.

## HTTP API and scopes

The existing `RGW_API_KEY` remains a full-access **admin** key. It also approves motor proposals unless `RGW_APPROVE_KEY` is set. Optional read, ingest and approve keys grant only their named scope. Missing or unknown credentials return 401; a recognized key with the wrong scope returns 403. Empty optional keys are disabled. Admin credentials remain mandatory at startup even when scoped keys are configured.

**Approval policy:** when `RGW_APPROVE_KEY` is set, approval/rejection accepts **only** that key; the admin key gets 403, so approval is separated from everything else. When it is unset, the admin key approves as before (single-key deployments keep working). Read and ingest keys can never approve.

**Audit log:** approvals, rejections and every admin route except `/walk` and `/v1/chat/completions` log one INFO line with the method, the path and the role of the key that authorised the request (`admin`, `approve`). The key itself is never logged. The line is written when the request is authorised, before the handler runs.

| Method | Path | Scope | Purpose |
|---|---|---|---|
| GET | `/health` | public | Liveness, always 200; truthful `db_connected` |
| GET | `/ready` | public | 200 when DB/schema are ready, otherwise 503; includes `schema_version` |
| GET | `/self` | read | Full self-model, including audience state |
| GET | `/stats` | read | Graph statistics |
| GET | `/metrics` | read | Runtime and LLM metrics |
| GET | `/recall` | read | Episodes by date/place |
| GET | `/diverger` | read | Reactor and tension statistics |
| GET | `/learning` | read | Seeding statistics |
| GET | `/selection/stats` | read | Selection/trial state |
| GET | `/metacog/config` | read | Metacognitive configuration |
| GET | `/tools` | read | Tool catalogue |
| GET | `/music`, `/music/midi`, `/music/prompt` | read | Mood-derived music parameters, MIDI or prompt |
| GET | `/v1/models` | read | OpenAI-compatible model listing |
| GET | `/motor/proposals` | read | Pending/decided proposals, shadow records and recent outcomes |
| POST | `/ingest/signal` | ingest | External cognitive signal |
| POST | `/diverger/notify` | ingest | Edge-change notification |
| POST | `/tom/record` | ingest | Audience interaction |
| POST | `/diverger/outcome`, `/outcomes` | ingest | Motor outcome callback; 202 when accepted, 404 for unknown/unsent correlation IDs, 503 on storage/persistence failure |
| POST | `/motor/proposals/{id}/approve` | approve | Send held proposal; requires `{"confirm":"yes"}` |
| POST | `/motor/proposals/{id}/reject` | approve | Reject held proposal; optional note |
| POST | `/walk` | admin | Walk and optional critic |
| POST | `/v1/chat/completions` | admin | Walk plus LLM expression; non-streaming. 503 `{"error":"Service Unavailable"}` without `Retry-After` when no model produced text |
| POST | `/benchmark` | admin | Runs multiple walks; GET with an admin key returns 405 |
| POST | `/edge`, `/prune` | admin | Create edges or decay/delete edges |
| POST | `/self/mode`, `/self/save` | admin | Change mode or save self-model |
| POST | `/metacog/config` | admin | Update critic configuration |
| POST | `/selection/stage`, `/selection/rollback` | admin | Selection controls |
| POST | `/tools/execute` | admin | Execute a tool; node creation is disabled |
| POST | `/dream` | admin | Explicit dream cycle; compliant mode suppresses activity |
| POST | `/music/generate` | admin | Requires separately installed Python/MusicGen |
| POST | `/speak` | admin | Currently returns 503 |

Only the existing OpenAI routes have a `/v1` prefix; general `/v1` aliases are not implemented.

## Motor channel and outcomes

Every command receives a UUID `correlation_id`, exposed on its proposal and inside the command sent to `/api/admin/rgw/execute`.

| Motor mode | Behavior |
|---|---|
| `off` | Drop actions |
| `shadow` (default) | Retain/log intent without sending |
| `propose` | Queue up to 100 proposals, expiring after 24 hours; explicit approval sends |
| `live` | Send immediately |

Outbound authentication is optional and separate from inbound API keys:

- `RGW_MOTOR_BEARER` sends `Authorization: Bearer …`.
- `RGW_MOTOR_KEY` sends `X-RGW-Key: …`.
- Both may be configured; neither is sent by default. The motor backend must support the chosen header.
- In `live` or `propose` mode with neither set, startup logs one warning. It does not refuse to start.

A command counts as sent on a 2xx response, except when the JSON body carries an explicit `"status"` of `"error"` or `"unknown"` (the backend had no handler, or the handler raised). Those are recorded as a failed send; tools report failure and an approved proposal becomes `approved_send_failed`. Any other body, including `"status": "skipped"`, keeps the 2xx meaning.

The motor callback and the shorter `/outcomes` route accept:

```json
{
  "correlation_id": "f0f5b293-7f08-4d2b-8461-5fd76c8ae371",
  "outcome": "completed",
  "success": true,
  "lesson": "Use the result on the next attempt."
}
```

`success` and `lesson` are optional. The UUID must be non-nil; outcome must contain 1–500 characters and lesson at most 500. Accepted callbacks return 202. Both routes write on the request to the existing `rgw_episodes` table, using `kind = source_type = 'motor_outcome'` and a persona-scoped `source_ref` (the default persona retains the UUID as its source reference). The existing unique provenance constraint makes repeats update one episode. `headline` contains the outcome; `detail` is JSON containing `correlation_id`, `outcome`, nullable `success` and `lesson`, `origin`, `received_at` (Unix seconds), and `reflected` (learning receipt). `occurred_at` tracks the latest callback in UTC; `created_at` retains the original insert time. No new table or Alembic migration is required.

`origin` records the server's action, domain and target only after a command is actually sent: a `live` send succeeds or a `propose` proposal becomes `approved_sent`. Previously persisted outcome metadata remains available on later callbacks even after restart or eviction from the inspection ring. Unknown or unsent correlation IDs, including shadowed, pending, rejected, expired, or send-failed commands, return 404 and are never inserted into `rgw_episodes`. Sent origins and proposals remain process-local: a first callback after restart may therefore be unknown unless an outcome was already persisted. Callback bodies cannot supply trusted origin metadata.

The latest 100 outcome rows are reloaded at startup into the bounded `/motor/proposals` inspection ring, oldest first; malformed motor details are logged and skipped. There is no GET `/outcomes` route. `motor_outcome` rows are excluded from `/recall`. Other episode sources are untouched.

Matched outcomes with explicit `success` feed the existing metacognitive `reflect` hook, including the action and domain. This requires **autonomous cognition and the existing critic-application gate**; compliant mode always records observations only. Missing success is unknown, never inferred from outcome text. Supplied lessons are retained in the outcome record, not installed as executable rules. Failed persistence prevents reflection; learning is deferred if a walk holds the self-model lock, but a busy self-model does not prevent storing the outcome. The first eligible callback records a learning receipt; retries and corrected callbacks update the episode without repeatedly training the self-model. Startup reload never replays learning.

Database writes and startup reads have a 750 ms budget. Missing tables, database errors and timeouts are logged without connection details; failed or timed-out callback writes return 503 without retaining the new outcome in memory or reflecting it. There is no background writer or automatic retry: The caller can retry an unpersisted callback. `schema_ready` (used by `/ready`) verifies `rgw_episodes.source_type`, `source_ref`, and a valid non-partial unique index on exactly `(source_type, source_ref)` that supports `ON CONFLICT`; a missing or incompatible schema causes 503.

The learning receipt is committed before reflection, while self-state retains its existing periodic/shutdown persistence. A crash between these operations can lose a learning update; durable outcomes remain available, but are not replayed automatically. This favors avoiding duplicate learning over exactly-once learning.

## Wake and sleep consolidation

Autonomous `POST /walk` uses four root walkers by default. Exploratory walkers can launch Analytical and Contrarian children at a bridge or analogy. The session shares node pheromones, live domain occupancy, bridge beacons, and inhibitory vetoes. Wake caps at 12 walkers, 48 steps, one child generation, and 12 lazy neighborhood loads. Two independent root lineages can reinforce an existing grounded edge by 0.015 when no Contrarian veto applies.

Set `dry_run: true` to walk without graph writes, live self-model changes, or critic updates. To compare modes on an autonomous instance, send the same unsigned 64-bit `seed` with `rgw_mode: "autonomous"` and `rgw_mode: "compliant"`. Dry runs return an `eligibility_trace_id` for response compatibility and leave it unregistered.

In autonomous mode, the self-model maintains an endogenous two-timescale affect engine: fast phasic responses (10-minute relaxation) and slower background mood (6-hour relaxation), plus hourly energy recovery toward resting baselines (`valence = 0.08`, `arousal = 0.25`, `energy = 0.70`). `emotional_state` on `POST /walk` is optional; omitting it lets traversal run directly on the self-model's current endogenous affect, while supplying a finite override re-anchors the live affect state.

Send an explicit verification result with the live walk's `eligibility_trace_id` to `POST /outcomes` or `POST /diverger/outcome` within two hours. Both routes accept `trace_id` and `correlation_id`. Traces live in a bounded in-memory ring and expire on restart. Successful callbacks add 0.05 to traced edges and can establish a `verified_bridge` at 0.35. Failed callbacks with an `error_kind` apply targeted LTD of 0.06 with a 0.05 floor. An omitted `offending_node_ids` list targets cross-domain and analogy hops and records a domain-level lesson. The first accepted result is recorded once. A walk callback can return 503 while the original request is still applying. Retry with the same trace ID to avoid duplicate updates. Recent mistake lessons inhibit Contrarian traversal for 72 hours and stay out of recall.

`POST /diverger/notify` returns 202 with `queued: true, dropped: false` when the inbox accepts the event, and 503 with `queued: false, dropped: true` when the inbox is full or closed.

```json
{"trace_id":"00000000-0000-0000-0000-000000000001","success":false,"error_kind":"temporal_place_bleed","offending_node_ids":[42]}
```

Other failure kinds are `wrong_eta`, `unsupported_claim`, `cliche_loop`, and `operator_reject`.

Autonomous sleep runs via `POST /dream` or an enabled daily schedule at 03:30 in the server's local timezone.

1. NREM downscales stale associative edges by 1.5%, prunes exhausted edges, protects chronological and verified edges, and settles arousal.
2. REM explores read-only with 24 roots, up to 128 walkers, 600 steps, and 64 lazy loads. Seeded noise and a weak-edge boost encourage exploration. It ranks up to ten candidate bridges using distance, dormancy, tension, and node degree.
3. Cortical verification checks contradictions, chronology, grounded text, and stored embedding cosine. It can write four `analogous_to` edges at 0.22 and retain two thematic residues for 24 hours. Successful publication feedback using an outcome of the form `published:<id>` consumes the residues supplied with the walk.

Walker context labels lived episodes, archival flashbacks, reading notes, and metaphors. Excluded sources and disallowed personas are filtered before graph traversal. Each `RGW_PERSONA_ID` stores its snapshot at `rgw_self_model:<persona_id>` and the previous snapshot at `rgw_self_model:<persona_id>:prev`. The default persona can bootstrap from the legacy unscoped row. Compliant walks use deterministic traversal with frozen consolidation, and Compliant sleep is disabled. A seed or `RGW_DETERMINISTIC=1` also disables automatic Wake reinforcement so repeated traversal can use the same graph snapshot.

For an existing database, run the [incoming-edge index migration](docs/migrate-incoming-edge-index.sql) in autocommit mode. Sleep maintenance uses a one-second lock deadline and a five-second deadline per SQL statement. A maintenance timeout rolls back the transaction.

See [the legacy dream edge migration](docs/migrate-dream-insights.sql) for optional cleanup of existing installations.

### Recent audit & hardening fixes

A pre-release audit resolved the following correctness, security, and concurrency issues:

- **Signal & grounding correctness:** Separated internal lifecycle plumbing signals from `kind = "external"` signals so external events with valid domains update attention and beliefs; unified canonical `source_type` classification across grounding checks, Wake consensus reinforcement, and contextual headers; kept unattributed (`persona = ''`) shared graph nodes visible when `RGW_ALLOWED_PERSONAS` is set and added `RGW_EXCLUDED_PERSONAS` for targeted exclusion.
- **Dream verification & plasticity:** Built `dream_residues` strictly from Pass-3 verified pairs with SQL `happened_before` chronology validation; fixed child-walker `SelfModel` delta multiplication and lineage deduplication across `domain_agreement`, `merge_mass`, and `novelty_score`; bounded Mistake-LTD to match both `hop.from` and `hop.to`, preserve Welford `fitness_mean`, and never raise weak edges on failure.
- **Persistence & startup safety:** Validated/sanitized all `SelfModel` floats before JSON serialization so `NaN`/`Infinity` cannot persist as `null`; isolated legacy `rgw_self_model` bootstrap fallback to `persona_id == "default"` (or explicit migration opt-in); filtered malformed `mistake_lesson` JSON and capped startup loading at 256 rows for the active persona.
- **Security, async concurrency & SQL:** Removed rate-limit admission from unauthenticated `/health` and `/ready` probes; moved blocking ONNX embeddings off Tokio async worker threads and skipped embedding synthetic walk-step signals; released the `self_model` lock before full-table sleep SQL; enforced UTC session handling and wildcard escaping in `/recall`; bounded outbound HTTP response reads, UTF-8 truncation, and audio subprocess timeouts; and enforced `GraphScope` and `Compliant`-mode immutability consistently across secondary routes.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | required | Explicit PostgreSQL connection URL |
| `RGW_API_KEY` | required | Full-access admin key; blank/unset fails closed |
| `RGW_READ_KEY` | unset | GET read routes |
| `RGW_INGEST_KEY` | unset | Signal, event, audience and outcome writes |
| `RGW_APPROVE_KEY` | unset | Motor approve/reject |
| `RGW_COGNITIVE_MODE` | `compliant` | `compliant` or `autonomous`; invalid values stop startup |
| `RGW_DREAM_ENABLED` | `false` | Schedule autonomous sleep at 03:30 local time |
| `RGW_CRITIC_APPLY` | `false` | Allow critic mutations; autonomous selection-live/rule-trials-live stages also enable application |
| `RGW_CRITIC_LLM_ENABLED` | `false` | Enable the LLM critic for autonomous walks |
| `RGW_CRITIC_LLM_INTERVAL` | `50` | Periodic LLM critic calibration interval |
| `RGW_MOTOR_MODE` | `shadow` | `off`, `shadow`, `propose`, `live` |
| `RGW_MOTOR_URL` | `http://localhost:8000` | Motor backend URL, also set by `--motor-url` |
| `RGW_MOTOR_BEARER` | unset | Outgoing Bearer credential, for both motor targets |
| `RGW_MOTOR_KEY` | unset | Outgoing X-RGW-Key credential, for both motor targets |
| `RGW_TENSION_MODE` | `observe` | `off`, `observe`, `brakes`, `live` |
| `RGW_SEED_MODE` | `query` | `fixed`, `shadow`, `query` |
| `RGW_EVAL` | off | `1` enables per-request evaluation arms |
| `RGW_DETERMINISTIC` | off | `1` enables deterministic walker execution |
| `RGW_NARRATIVE_EXCLUDE_SOURCE_TYPES` | built-in private-source exclusions | Comma-separated source types excluded from graph reads |
| `RGW_ALLOWED_PERSONAS` | unset | Optional comma-separated allowlist of named graph personas. Unattributed nodes remain visible. |
| `RGW_EXCLUDED_PERSONAS` | unset | Comma-separated exclusions for specific persona tags |
| `RGW_MIGRATE_LEGACY_SELF_MODEL` | unset | Set to `1` to import the unscoped self-model into a new persona |
| `RGW_PERSONA_ID` | `default` | Self-model persistence namespace |
| `WALKER_HOST` / `WALKER_PORT` | `127.0.0.1` / `11435` | Bind address |
| `WALKER_THREADS` | `0` | Auto-detect CPU threads |
| `OLLAMA_URL` / `EXPRESSION_MODEL` | `http://localhost:11434` / `qwen3:14b` | Local expression fallback |
| `DEEPSEEK_API_KEY` | unset | Cloud expression credential |
| `DEEPSEEK_MODEL` / `DEEPSEEK_REASONER_MODEL` | `deepseek-chat` / `deepseek-reasoner` | Cloud models |
| `RGW_MAX_CONCURRENT_WALKS` | `2` | Shared HTTP cap: walk, chat (including bypass), benchmark and dream |
| `RGW_MAX_CONCURRENT_WORK` | `2` | Shared HTTP cap: signal embedding, tools, motor approval, and stats and recall reads |
| `RGW_MAX_CONCURRENT_MAINTENANCE` | `1` | Shared HTTP cap: prune, music generation and speech |
| `RGW_MAX_CONCURRENT_BENCHMARKS` | `1` | Additional benchmark cap; also occupies a walk slot |
| `RGW_RATE_LIMIT_RPS` | `10` | Tokens refilled per second per key |
| `RGW_RATE_LIMIT_BURST` | `30` | Token capacity; one token per authenticated POST and stats or recall read |
| `RGW_RATE_LIMIT_CLIENTS` | `1024` | Maximum retained key/client buckets |
| `RGW_MAX_WALKERS` | `8` | Maximum walkers per HTTP walk/chat/benchmark |
| `RGW_MAX_STEPS` | `32` | Maximum steps per HTTP walk/chat/benchmark |
| `RGW_MAX_BODY_BYTES` | `1048576` | Maximum request body size, including streamed bodies |
| `RGW_MAX_RECALL_LIMIT` | `200` | Recall result ceiling; existing DB ceiling of 200 still applies |
| `RGW_MAX_ENERGY_NODES` | `10000` | Maximum retained diverger node energies |
| `RGW_MAX_MUSIC_SECONDS` | `30` | Maximum requested MusicGen duration |
| `RGW_MAX_COMPLETION_TOKENS` | `4096` | Maximum chat output tokens; absent request value uses 1024 |
| `RGW_MAX_METACOG_PHASES` | `8` | Maximum phase-order entries in a metacognitive config patch |
| `RGW_MAX_CALLS_PER_MIN` | `60` | Process-local successful-call budget |
| `RGW_MAX_DAILY_USD` | `10` | Process-local estimated spend budget |
| `DEEPSEEK_MAX_PROMPT_TOKENS` | `2000` | Approximate prompt budget |
| `RGW_DEDUP_TTL_SECS` | `60` | Completion cache TTL |
| `RGW_REASONER_COMPLEXITY` | `0.85` | Reasoner routing threshold |
| `MUSICGEN_PYTHON` | user MusicGen virtualenv | Music generation Python executable |
| `RUST_LOG` | `info` | Logging filter |

Dream/critic booleans accept `true`/`false` or `1`/`0`; invalid values stop startup. Spend limits are estimates within one process, not distributed hard quotas.

## Admission control

Concurrency saturation returns **503 JSON** with `Retry-After: 1`, without waiting for a slot. A benchmark occupies both a benchmark slot and a walk slot. Permits cover the full handler, including downstream calls; disconnecting does not release a slot while admitted work is still running. Background dream/diverger activity retains its existing controls; these HTTP caps do not constitute a global background-work budget.

All authenticated POST routes share one token bucket per exact `X-RGW-Key` value, across routes and connections. Authentication and scope checks run first. Rate exhaustion returns **429 JSON** with a whole-second `Retry-After`; attempts rejected for concurrency or body size also consume a token. The middleware falls back to the socket peer IP only when no key is supplied, ignores forwarding headers, and uses a shared fallback bucket if peer metadata is unavailable. Existing protected routes still reject missing keys. The bounded bucket table evicts only fully replenished entries; a new identity gets 429 while the table is full of active buckets. Limits are process-local and reset on restart.

GET `/health`, `/ready` and `/metrics` bypass concurrency and rate admission. The body ceiling applies to every registered route, even when its handler ignores the body; oversized bodies return **413 JSON**. Auth errors take precedence on protected routes.

Walk and chat counts clamp to `1..=RGW_MAX_WALKERS` and `1..=RGW_MAX_STEPS` before execution in every cognitive and seeding mode. Zero walkers selects the CPU count, still capped; zero steps becomes one. Benchmark configurations use the same clamps. Existing query-plan step limits remain in effect. Recall limits, music duration and chat output tokens are also clamped. Oversized `phase_order` config patches are rejected atomically with 400; mandatory draft/critique validation is unchanged. Values outside their JSON integer types are rejected by the existing extractors, rather than overflowing. Other retrieval top-k and cascade depth values are internal constants, not caller parameters.

Every diverger energy-map insertion is bounded, including notification endpoints, startup seeds and exploration pulses. Nonpositive IDs and new IDs arriving at capacity are dropped; retained IDs continue receiving updates. Entries are not evicted to admit new IDs, so this cap may need tuning for the graph size. Notification acceptance still means queued, not guaranteed activation.

The new configuration values are positive integers, read once at startup; zero, malformed or out-of-range values stop startup without echoing their contents. Defaults accommodate 4-walker/5-step calls (including 2/3 callers), 500-character stimuli, 2,000-character bridge content and up to five recall notifications. The client accepts arbitrary `context` objects, so unusually large custom contexts remain subject to the body ceiling.

`/metrics` exposes cumulative `admission_concurrency_rejected`, `admission_rate_rejected`, `admission_body_rejected` and `admission_energy_rejected` counters, without key or client labels.

## Schema contract and tests

The host application's migrations define the schema. RGW checks its required subset at readiness using `RGW_SCHEMA_CONTRACT`.

Required tables are `memory_vectors` (including `document` and `embedding vector(768)`), `memory_edges`, `runtime_settings` (`value TEXT`, `description`, `category`), and `rgw_episodes`. `tests/schema.sql` mirrors the relevant schema baseline and episode migration, including NOT NULL columns and cascading edge foreign keys. ORM-only defaults are deliberately absent. Optional knowledge grounding reads `knowledge_vectors`.

The `memory_store` tool and legacy `db::create_memory_node` fail cleanly: node creation must go through the host application's content and embedding pipeline.

For a disposable local PostgreSQL instance only:

```sh
export DATABASE_URL='postgresql://rgw:ci@127.0.0.1:55439/rgw_test'
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f tests/schema.sql
cargo build --locked
cargo test --locked --lib --bins
cargo test --locked --tests
```

The PR-only CI job uses pgvector/PostgreSQL 16 and the same schema. Synthetic graph tests run offline. Four tests are explicitly ignored because they need downloaded embedding weights: `test_digest_philosophy`, `targets_resolve_from_domain_and_embedding`, `observe_mode_logs_would_fire_and_emits_nothing`, and `a_fresh_embedding_bypasses_the_cache`. Run those individually with `--ignored` when the model is available and a disposable database is explicitly configured.

## Speech: not implemented (TTS macOS-only stub, no STT)

The speech module has a macOS `say` adapter, but the API uses disabled configuration and returns 503. Other speech engines are unimplemented. There is no speech-to-text route.

## License

MIT — see [LICENSE](LICENSE).
