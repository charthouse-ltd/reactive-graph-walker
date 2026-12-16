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

Production defaults are **compliant cognition**, **dream loop disabled**, **critic application disabled**, **motor shadow**, **tension observe**, and **latent predictor off**. These prevent autonomous background graph writes. Explicit requests such as walks, validated promotion and pruning can still mutate graph dynamics; compliant mode is not a database read-only role. Walk edge deltas are flushed at the end of that walk.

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
| GET | `/predictor/status` | read | Latent predictor diagnostics |
| POST | `/predictor/plan` | read | Preview bounded trajectories without dispatching or writing |
| GET | `/diverger` | read | Reactor, tension and latent predictor (`jepa`) statistics |
| GET | `/learning` | read | Seeding statistics |
| GET | `/selection/stats` | read | Selection/trial state |
| GET | `/metacog/config` | read | Metacognitive configuration |
| GET | `/tools` | read | Tool catalogue |
| GET | `/music`, `/music/midi`, `/music/prompt` | read | Mood-derived music parameters, MIDI or prompt; `/music/midi?seed=N` replays the same file |
| GET | `/v1/models` | read | OpenAI-compatible model listing |
| GET | `/motor/proposals` | read | Pending/decided proposals, shadow records and recent outcomes |
| POST | `/ingest/signal` | ingest | External cognitive signal |
| POST | `/diverger/notify` | ingest | Edge-change notification |
| POST | `/tom/record` | ingest | Audience interaction |
| POST | `/diverger/outcome`, `/outcomes` | ingest | Motor outcome callback; 202 when accepted, 404 for unknown/unsent correlation IDs, 503 on storage/persistence failure |
| POST | `/outcomes/pin` | ingest | `{"trace_id"}`: keep a published walk's eligibility trace for 7 days (at most 256 pins, oldest evicted); 200 `{"pinned":true,"trace_id","ttl_seconds":604800}`, 404 when missing or expired |
| POST | `/motor/proposals/{id}/approve` | approve | Send held proposal; requires `{"confirm":"yes"}` |
| POST | `/motor/proposals/{id}/reject` | approve | Reject held proposal; optional note |
| POST | `/walk` | admin | Walk and optional critic |
| POST | `/v1/chat/completions` | admin | Walk plus LLM expression; non-streaming. 503 `{"error":"Service Unavailable"}` without `Retry-After` when no model produced text |
| POST | `/benchmark` | admin | Runs multiple walks; GET with an admin key returns 405 |
| POST | `/edge`, `/prune` | admin | Stage edge proposals or decay stale edges |
| POST | `/self/mode`, `/self/save` | admin | Change mode or save self-model |
| POST | `/metacog/config` | admin | Update critic configuration |
| POST | `/selection/stage`, `/selection/rollback` | admin | Selection controls |
| POST | `/tools/execute` | admin | Execute a tool; node creation is disabled |
| POST | `/dream` | admin | Autonomous sleep downscales stale edges by 5% to a 0.05 floor and ranks up to 64 resolved transitions. Reports `weights_downscaled` and `swr_replay_candidates`. Compliant mode skips both |
| POST | `/music/generate` | admin | Retired: always 410. MusicGen weights are CC-BY-NC-4.0 and are never downloaded or run |
| POST | `/music/render` | admin | Local pure-Rust composition and PCM synthesis; returns `audio/wav` |
| POST | `/expression/preview` | admin | Expression frame, grounded fact packet, selected utterance, prosody and music parameters; no side effects |
| POST | `/expression/render` | admin | Renders an approved expression under a correlation ID; 403 for unapproved or out-of-scope content |
| POST | `/speak` | admin | Local TTS through `RGW_TTS_ENGINE`; 503 while disabled (the default) |
| POST | `/reasoning/evaluate` | admin | Deduction over a caller-supplied typed fact graph, with proof chains; 400 beyond 256 nodes or 1024 edges; no side effects |
| POST | `/reasoning/plan` | admin | Deduces, prunes illegal actions with their proofs, ranks legal action sequences toward a goal latent; no side effects |
| POST | `/learning/feedback` | admin | Records an attributed expression outcome; scores the prediction before updating; self-generated origins are quarantined |
| POST | `/learning/teach` | admin | Teaches a scoped label; 403 unless the origin is a listener or an explicit correction; 409 when a meaning would be replaced without one |
| POST | `/learning/resolve` | admin | Looks up a taught label, or a phrase mentioning one, in a listener scope; 404 when nothing matches; no side effects |
| GET | `/goals/state` | read | The bounded queue of intrinsic goals (at most 16) and whether `RGW_GOALS_ENABLED` is set; no side effects |
| POST | `/goals/arbitrate` | admin | Proposes goals from a typed fact graph, decides habit versus deliberate plan, and backward-chains blocked targets to their root causes. A side-effect-free preview unless `commit: true`, which is 409 while goals are disabled. A habit is only ever an approved, legal action taught by the same `listener_scope` |
| GET | `/sandbox/state` | read | Staged, promoted and rejected speculative nodes and edges of this persona and graph |
| POST | `/sandbox/stage` | admin | Stages dream, counterfactual or hypothesis entries in the sandbox sidecar (at most 512 nodes, 1024 edges, each with a time to live); 409 while `RGW_SANDBOX_ENABLED` is off |
| POST | `/sandbox/validate` | admin | Read-only wake preview by default. Only `commit: true` inserts validated edges and records verdicts atomically. Commits reload lived facts, ignore inline graphs and report `promoted_to_memory`. Disabled returns 409 |
| GET | `/learning/stats` | read | External and self-generated observation counts, prequential prediction error against baselines, preference acceptance, vocabulary size |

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

Send an explicit verification result with the live walk's `eligibility_trace_id` to `POST /outcomes` or `POST /diverger/outcome` within two hours. Both routes accept `trace_id` and `correlation_id`. Traces live in a bounded in-memory ring and expire on restart. Successful callbacks add 0.05 to traced edges and can establish a `verified_bridge` at 0.35. Failed callbacks with an `error_kind` apply targeted LTD of 0.06 with a 0.05 floor. An omitted `offending_node_ids` list targets cross-domain and analogy hops and records a domain-level lesson. The first accepted result is recorded once. A walk callback can return 503 while the original request is still applying. Retry with the same trace ID to avoid duplicate updates. Recent mistake lessons inhibit Contrarian traversal for 72 hours and stay out of recall. `error_kind: "audience_flat"` records low engagement without penalty: it changes no edge weight, bias or affect, leaves no lesson and rejects `offending_node_ids`. To receive late platform outcomes (retention, for example), pin the trace with `POST /outcomes/pin` within the two hours; a pinned trace lives 7 days. Only the first accepted outcome per trace is applied.

`POST /diverger/notify` returns 202 with `queued: true, dropped: false` when the inbox accepts the event, and 503 with `queued: false, dropped: true` when the inbox is full or closed.

```json
{"trace_id":"00000000-0000-0000-0000-000000000001","success":false,"error_kind":"temporal_place_bleed","offending_node_ids":[42]}
```

Other failure kinds are `wrong_eta`, `unsupported_claim`, `cliche_loop`, and `operator_reject`.

Autonomous sleep runs via `POST /dream` or an enabled daily schedule at 03:30 in the server's local timezone.

1. NREM downscales stale associative edges by 5% to a 0.05 floor, ranks up to 64 resolved transitions, protects chronological and verified edges, and settles arousal.
2. REM explores read-only with 24 roots, up to 128 walkers, 600 steps, and 64 lazy loads. Seeded noise and a weak-edge boost encourage exploration. It ranks up to ten candidate bridges using distance, dormancy, tension, and node degree.
3. Cortical verification checks contradictions, chronology, grounded text, and stored embedding cosine. It can propose four `analogous_to` edges at 0.22 and retain two thematic residues for 24 hours. Successful publication feedback using an outcome of the form `published:<id>` consumes the residues supplied with the walk.

With `RGW_SANDBOX_ENABLED=true`, manual and scheduled sleep stage verified bridges and long-range `dream_insight` shortcuts from persona-scoped REM paths for wake validation. Disabling staging discards proposals. Staging failures never fall back to memory writes.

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
| `RGW_JEPA_MODE` | `off` | `off`, `observe` or `plan`. Unknown values are `off`. See "Latent predictor" |
| `RGW_JEPA_PERSONA_KEY` | `RGW_PERSONA_ID` | Namespace of the predictor's stored snapshots and projection |
| `RGW_MEMORY_DECAY_ENABLED` | `false` | Multiply walker scores by age, access and importance based salience, bounded to 0.02–1. Missing metadata leaves scores unchanged |
| `RGW_LATERAL_INHIBITION_ENABLED` | `false` | Dampen inhibitory edges under walker competition |
| `RGW_SURPRISE_PLASTICITY_ENABLED` | `false` | Scale spontaneous reinforcement by surprise and eligibility. Otherwise the Hebbian delta is 0.02 |
| `RGW_GOALS_ENABLED` | `false` | Allows explicit arbitration commits and spontaneous autonomous walks to update the shared goal queue. Silent thought reads one local neighborhood with a 100 ms timeout and never dispatches actions. Missing prediction error always requires deliberation |
| `RGW_SANDBOX_ENABLED` | `true` | Enables the speculative sandbox (`rgw_world_sandbox_nodes`, `rgw_world_sandbox_edges`, created on first write). Dreams, `/edge` and `edge_create` stage every relation. Explicit `0`, `false` or `off` disables staging and promotion without allowing direct writes. Edge proposals use weight as coherence unless supplied separately. Live validation requires coherence ≥ 0.6 and any reported prediction error ≤ 0.5 |
| `RGW_ENABLE_AUTO_PRUNE` | off | Opt-in soft decay of stale node importance in the dream loop |
| `RGW_JEPA_GRAPH_PERSONA` | unset | Train only on `memory_vectors` rows with this `persona`. Required when the graph tables hold more than one. Use `:untagged:` for empty persona tags. Blank or unset does not select untagged rows in a mixed graph |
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
| `RGW_MAX_CONCURRENT_MAINTENANCE` | `1` | Shared HTTP cap: prune, music and expression rendering, and speech |
| `RGW_MAX_CONCURRENT_BENCHMARKS` | `1` | Additional benchmark cap; also occupies a walk slot |
| `RGW_RATE_LIMIT_RPS` | `10` | Tokens refilled per second per key |
| `RGW_RATE_LIMIT_BURST` | `30` | Token capacity; one token per authenticated POST and stats or recall read |
| `RGW_RATE_LIMIT_CLIENTS` | `1024` | Maximum retained key/client buckets |
| `RGW_MAX_WALKERS` | `8` | Maximum walkers per HTTP walk/chat/benchmark |
| `RGW_MAX_STEPS` | `32` | Maximum steps per HTTP walk/chat/benchmark |
| `RGW_MAX_BODY_BYTES` | `1048576` | Maximum request body size, including streamed bodies |
| `RGW_MAX_RECALL_LIMIT` | `200` | Recall result ceiling; existing DB ceiling of 200 still applies |
| `RGW_MAX_ENERGY_NODES` | `10000` | Maximum retained diverger node energies |
| `RGW_MAX_MUSIC_SECONDS` | `30` | Maximum length of locally rendered music |
| `RGW_MAX_COMPLETION_TOKENS` | `4096` | Maximum chat output tokens; absent request value uses 1024 |
| `RGW_MAX_METACOG_PHASES` | `8` | Maximum phase-order entries in a metacognitive config patch |
| `RGW_MAX_CALLS_PER_MIN` | `60` | Process-local successful-call budget |
| `RGW_MAX_DAILY_USD` | `10` | Process-local estimated spend budget |
| `DEEPSEEK_MAX_PROMPT_TOKENS` | `2000` | Approximate prompt budget |
| `RGW_DEDUP_TTL_SECS` | `60` | Completion cache TTL |
| `RGW_REASONER_COMPLEXITY` | `0.85` | Reasoner routing threshold |
| `RGW_TTS_ENGINE` | `disabled` | `apple` (macOS `say`), `wav_tone` (deterministic tone contour for offline tests) or `disabled` |
| `RGW_TTS_VOICE` | system default | Voice name for the `apple` engine |
| `RGW_STT_ENGINE` | `disabled` | `whisper_cpp` (the whisper.cpp CLI, MIT) or `disabled` |
| `RGW_WHISPER_BIN` | unset | Absolute path of the whisper.cpp CLI; `whisper_cpp` fails closed without it |
| `RGW_WHISPER_MODEL` | unset | Absolute path of a local whisper.cpp model file; never downloaded |
| `RGW_SPEECH_SAMPLE_RATE` | `24000` | Speech WAV sample rate, clamped to 8000..48000 |
| `RUST_LOG` | `info` | Logging filter |

Dream/critic booleans accept `true`/`false` or `1`/`0`; invalid values stop startup. Spend limits are estimates within one process, not distributed hard quotas.

## Latent predictor

`RGW_JEPA_MODE` defaults to `off`. In `observe`, the CPU predictor fits models and records evidence without changing decisions. In `plan`, structural skill enables trajectory previews and sandbox replay scoring. Motor ranking also requires independent action skill. Planning uses Rust and makes no LLM calls.

**Preview** with a read key and a JSON request such as

```http
POST /predictor/plan
Content-Type: application/json

{"start_node_id":1,"goal_node_id":3,"horizon":3,"beam_width":3,"top_k":2,"allowed_relations":["analogous_to"]}
```

Horizon and beam width default to 3 and range from 1 to 5. The result count defaults to the beam width. Omit `allowed_relations` to consider all trained directions. A trailing `~` denotes the inverse. Each hop shows the nearest visible node within a bounded neighbourhood of the endpoints, a snippet, the relation, uncertainty and any symbolic contradiction. The predictor carries its continuous state across hops. The response includes the scoring weights, energy components and elapsed microseconds. An unskilled model in plan mode returns `effective_mode: "observe"`, a reason and an empty list.

**Skill gates** are reported separately in `GET /predictor/status`. The structural model learns graph relations. The independent `motor.action_mlp` uses current-encoder states from at least 64 verified, scored and encoded outcomes. It reserves the last fifth by decision time for evaluation and excludes training labels observed at or after the cutoff. It must beat persistence and the shrunk action mean on held-out squared error. Only when both gates pass in plan mode can the scout rerank journal, search and explore before metacognitive validation. An idle walk remains idle. The motor gate still controls dispatch.

**Sleep replay** scores up to four independently verified dream pairs in the sandbox. A positive, contradiction-free multi-step arrival supplies the candidate’s prediction error from mean uncertainty. Sandbox sleep skips lived edge and node decay.

**Encoder.** Existing memory embeddings are centred and reduced to 32 dimensions by a PCA projection fitted once per namespace and graph and then frozen, so stored latents stay comparable across restarts. Its revision is a fingerprint of its content, and a stored checkpoint is bound to the graph it was fitted on (database, schema and graph scope). It is refitted only when it is missing, malformed, of another width, for another graph, or when the graph has doubled since it was fitted.

**Graph ownership.** The predictor trains on one persona's graph only. By default the graph tables are taken to be deployment-local: if `memory_vectors` holds more than one `persona`, the predictor refuses to fit and says so in the log. Set `RGW_JEPA_GRAPH_PERSONA` to train on that persona's memories and the edges between them; edges that cross personas are left out. `RGW_JEPA_PERSONA_KEY` separately namespaces the stored snapshots and projections. The process-wide engine is bound to one mode and namespace; a second, different `install` is an error.

**Structural evaluation** compares translation, ridge and a residual MLP against raw cosine, latent cosine and latent L2 persistence on held-out pairs. The gate requires at least 8 nodes, 20 queries, a 10% MRR margin and three standard errors of paired gain over each control. The planner uses full-width states when the full-space MLP wins and the frozen 32-dimensional representation otherwise. Training forces the source as a hard negative for leap relations, while `chrono_next` and `happened_before` allow continuity in both directions.

**Decision snapshots.** When the diverger dispatches a motor command, the predictor records the latent state of the walk (a recency-weighted centroid of its last eight distinct nodes), the two states before it, affect, the goal vector, and what it expects next. Until 20 outcomes have been encoded the expectation is persistence (next = current); after that it is the shrunk mean change observed for that action. An active model also records a three-step, beam-three shadow rollout. Only commands that were actually delivered can become learning samples: dropped, shadowed, failed and rejected commands are excluded, as is a proposal approved more than 15 minutes after its snapshot. Decisions made before the model is in service are not captured and are counted (`decisions_before_ready`).

**Residuals.** After a verified outcome has been durably stored by the existing callback path, its text is embedded on a blocking thread and compared with the expectation. The snapshot keeps the L2 prediction error, the same error for the persistence baseline, and a robustly calibrated surprise value that is recorded but not applied. `success: null` stays unscored. An outcome that cannot be embedded is recorded without a residual.

**Callback order.** Each callback takes the snapshot's next outcome revision synchronously, in the order the motor gate stored the callbacks, before any embedding is scheduled. An outcome is applied only while its revision is still the newest one issued; a slower, older embedding is dropped (`outcomes_superseded`). When too many embeddings are in flight the outcome is recorded at once without an observation, under the same rule. A repeated or corrected callback replaces the earlier evidence.

**Evidence window.** Statistics are computed from the latest 2,048 *executed* snapshots, in decision order, and from nothing else. A snapshot that leaves the window takes its evidence with it. Proposed and excluded decisions are kept in a separate window of 512 and never push an executed sample out. A restart reloads the same windows and computes the same statistics and predictions.

**Storage.** In `observe` and `plan` modes RGW creates two tables of its own if they are missing, `rgw_world_transitions` and `rgw_world_models`, keyed by `RGW_JEPA_PERSONA_KEY`. The read-only `rgw_world_decisions` view exposes the transitions. Sidecar DDL is idempotent and touches no host table. `rgw_episodes` remains the authoritative outcome record. The durable history is not trimmed. Every change of a snapshot bumps a lifecycle revision, and the upsert only moves a row to a higher one of the same encoder, so a delayed write of an earlier state cannot undo a later one. Writes go through one background task with a 750 ms budget; one that fails, times out or finds the queue full is retried from the engine's current copy, up to five times, and counted. On startup the ledger is restored and storage attached before the model is published, and executed snapshots are then reconciled against `rgw_episodes`: an outcome that was stored but never reached the sidecar, or reached it in an older version, is resolved again. Versions are compared by content, not by time: every resolved row stores a fingerprint of the success flag, outcome text and lesson it reflects, so a correction is found whatever it changed and whenever it was made. Reconciliation runs beside live callbacks and never overrides one: an outcome read from the record is applied only if no callback reached that snapshot since the read began. A snapshot is registered before its command is dispatched and marked sent before the gate accepts callbacks for it, so a callback cannot arrive ahead of its snapshot. On graceful shutdown RGW waits, within two seconds, for outcomes still being embedded and then for the writer, and reports the sidecar drained only if nothing was left: a full queue, a write still waiting for a retry and a write given up on all count as not drained. If the sidecar tables cannot be created the ledger stays in memory; if the encoder checkpoint cannot be stored `durability` reads `degraded`. Namespaces never share models, projections or histories, and inside a namespace every row is bound to the graph it was decided on (`graph_key`): two personas whose encoders happen to be identical still never restore each other's history. The graph is loaded from one database snapshot, so the single-owner check and every page see the same rows.

**Isolation.** The predictor uses a database pool of its own (two connections, with statement and lock timeouts), so it cannot take a connection from the motor gate or a request. Boot steps have time limits, the graph is loaded in pages, and fitting, ledger restoration and embedding run on blocking threads. Outcome embeddings run one at a time and never queue on the shared embedder: while it is busy the predictor backs off, and gives up after about a second. A foreground embedding can still wait for one predictor inference that has already started, but it waits off the reactor: request handlers embed on the blocking pool, and synchronous helpers hand their worker over while they wait, so that wait never stalls a Tokio worker.

**Diagnostics.** `GET /diverger` gains a `jepa` object: mode, `durability`, `graph_key`, `scope`, and two sections. `structural` holds the rung in use and `skill` (`baseline_mrr` and the three controls, `predictor_mrr`, `translation_mrr`, `ridge_mrr`, the per-edge gain and its standard error, evaluation coverage, `skilled`, `reason`). `motor` holds the evidence window and the residuals (`mean_prediction_error`, `mean_baseline_error`, `skill_vs_persistence`, the ten most recent). Walk surprise beside the cosine control, snapshot counts by status, counters and per-action statistics are alongside; `model` and `residuals` remain at the top level as before. With the predictor off it is `{"mode":"off"}`.

**Limits.** The structural model is fitted at startup. Surprise along edges the model was fitted on shrinks towards zero by construction, so it must not be used as a reward. The shadow rollout scores trajectories by goal alignment only and is not a plan. Affect in a snapshot is read before the walk runs, and a proposal that expires or fails to send on approval stays `decided` in the ledger.

```sh
cargo run --release --example predictor_bench     # fit time, 1-step and 3-step latency
cargo test --lib predictor -- --nocapture         # unit tests, including the microbenchmark line
```

## Admission control

Concurrency saturation returns **503 JSON** with `Retry-After: 1`, without waiting for a slot. A benchmark occupies both a benchmark slot and a walk slot. Permits cover the full handler, including downstream calls; disconnecting does not release a slot while admitted work is still running. Background dream/diverger activity retains its existing controls; these HTTP caps do not constitute a global background-work budget.

All authenticated POST routes share one token bucket per exact `X-RGW-Key` value, across routes and connections. Authentication and scope checks run first. Rate exhaustion returns **429 JSON** with a whole-second `Retry-After`; attempts rejected for concurrency or body size also consume a token. The middleware falls back to the socket peer IP only when no key is supplied, ignores forwarding headers, and uses a shared fallback bucket if peer metadata is unavailable. Existing protected routes still reject missing keys. The bounded bucket table evicts only fully replenished entries; a new identity gets 429 while the table is full of active buckets. Limits are process-local and reset on restart.

GET `/health`, `/ready` and `/metrics` bypass concurrency and rate admission. The body ceiling applies to every registered route, even when its handler ignores the body; oversized bodies return **413 JSON**. Auth errors take precedence on protected routes.

Walk and chat counts clamp to `1..=RGW_MAX_WALKERS` and `1..=RGW_MAX_STEPS` before execution in every cognitive and seeding mode. Zero walkers selects the CPU count, still capped; zero steps becomes one. Benchmark configurations use the same clamps. Existing query-plan step limits remain in effect. Recall limits, music duration and chat output tokens are also clamped. Oversized `phase_order` config patches are rejected atomically with 400; mandatory draft/critique validation is unchanged. Values outside their JSON integer types are rejected by the existing extractors, rather than overflowing. Other retrieval top-k and cascade depth values are internal constants, not caller parameters.

Every diverger energy-map insertion is bounded, including notification endpoints, startup seeds and exploration pulses. Nonpositive IDs and new IDs arriving at capacity are dropped; retained IDs continue receiving updates. Entries are not evicted to admit new IDs, so this cap may need tuning for the graph size. Notification acceptance still means queued, not guaranteed activation.

The new configuration values are positive integers, read once at startup; zero, malformed or out-of-range values stop startup without echoing their contents. Defaults accommodate 4-walker/5-step calls (including 2/3 callers), 500-character stimuli, 2,000-character bridge content and up to five recall notifications. The client accepts arbitrary `context` objects, so unusually large custom contexts remain subject to the body ceiling.

`/metrics` exposes cumulative `admission_concurrency_rejected`, `admission_rate_rejected`, `admission_body_rejected` and `admission_energy_rejected` counters, without key or client labels.

## Schema contract and tests

Host migrations define the schema. RGW checks its required subset at readiness using `RGW_SCHEMA_CONTRACT`. Learning and optional predictor sidecars are managed separately and do not alter host tables.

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

## Expression: music and grounded speech without a language model

Expression is deterministic and local. No LLM, no generative audio model and no network access are involved.

**Frame.** An expression frame combines affect (valence, arousal, energy) with a summary of the latent trajectory read from the predictor: speed, turn, predicted motion, resolved surprise and familiarity. Only distances and angles between latent states are used, never a coordinate, so a refitted projection does not change the result. Trajectory quantities are rounded to 0.001: that absorbs floating-point noise between bases as a tolerance, not a guarantee, since two values that straddle a rounding boundary can still differ by one step. With `RGW_JEPA_MODE=off` (the default), or without predictor evidence, the frame is affect only; missing prediction evidence is reported as `null`, not as zero. A projection refit invalidates the earlier trajectory: states, action evidence and calibration residuals of the previous projection revision are never mixed with the new one, and the trajectory starts over from decisions captured after the refit.

**Music.** `POST /music/render` composes from a frame and a small composer state (motif, harmonic degree, tension, phrase position, seed) and synthesizes 16-bit mono PCM with additive oscillators. The same state and frame give the same bytes. The body is optional JSON: `frame`, `composer`, `seed` (default 0), `bars` and `sample_rate`. The state to continue from is returned in the `X-RGW-Composer-State` header. `RGW_MAX_MUSIC_SECONDS` is a ceiling on the rendered PCM, release tail included, on `/music/render` and `/expression/render` alike: only whole bars that fit are composed, so the returned state always matches the audio, and a request whose tempo does not fit even one bar is answered with 400 and no audio.

**Speech.** `POST /expression/preview` and `/expression/render` take `listener_scope`, `candidates` (utterances with `id`, `source_nodes`, `text`, `intent`, `approved`, `listener_scope` and optional ranking features) and `relations` (`supersedes`, `conflicts`). The approved inventory is supplied by the caller: there is no stored utterance table yet. A request may carry at most 64 candidates, 64 relations, 32 `source_nodes` per candidate and 512 in total; anything larger is rejected with 400 before composition. Candidates that are unapproved, for another scope, ungrounded or oversized are dropped before ranking, and their text is not returned. One bounded utterance is composed from what remains, with approved text embedded verbatim: a superseded fact is reported with its replacement, an unranked conflict becomes a question, a predicted neighbour is framed as an expectation, and nothing admissible means silence. An utterance with intent `silence` is never spoken, selected or not, and is never quoted through a relation. Asking for a specific `utterance_id` that was not admitted returns 403.

Rendering returns a `correlation_id` and, on request, base64 MIDI or WAV (`"audio": "midi"|"wav"`) and spoken audio (`"speak": true`). Neither endpoint writes to the database, learns, or changes affect. Both report `resources` (`compute_us`, `midi_bytes`, `wav_bytes`, `llm_calls`, the last always 0). `compute_us` is wall-clock microseconds elapsed in the handler, including any waiting and the TTS backend; it is not CPU time and excludes serializing the response.

**TTS.** `POST /speak` accepts `text` (up to 2000 characters) and optional `prosody` (`rate_wpm`, `pitch_shift`, `pause_ms`, `intensity`) and returns `audio/wav`. The `apple` engine applies rate and voice only; `say` and its voices are Apple system components under Apple's terms. The `wav_tone` engine is a tone contour for tests, not intelligible speech.

**STT.** `speech::listen` transcribes WAV audio (up to five minutes at 16 kHz) with the whisper.cpp command-line tool when `RGW_STT_ENGINE=whisper_cpp` and both `RGW_WHISPER_BIN` and `RGW_WHISPER_MODEL` name existing files by absolute path. The tool is run directly (no shell) in a private temporary directory that is removed on success, failure, timeout and cancellation, with a 60 s limit and at most 8 KiB of transcript read back. Neither the binary nor a model is bundled or downloaded, and no HTTP route exposes transcription yet. The tests use a stub script; the real tool has not been exercised by them.

```bash
cargo run --locked --example expression_demo
```

The demo runs a five-step trajectory offline and writes `/tmp/rgw_expression_demo.mid` and `/tmp/rgw_expression_demo.wav`.

## Reasoning and learning without a language model

Reasoning accepts inline facts or loads a bounded neighbourhood from `seed_node_ids`. Graph reads use a read-only snapshot and apply both tenant ownership and RGW persona and source exclusions before following edges. The `rgw_world_node_meta` sidecar supplies fact status and scoped utterances. Learning and deduction work with `RGW_JEPA_MODE=off` (the default).

**Deduction.** `POST /reasoning/evaluate` takes `nodes` (`id`, `label`, `status`: `observed_active`, `observed_failed`, `resolved`, `unknown`) and `edges` (`from`, `relation`, `to`; relations `requires`, `causes`, `blocks`, `supersedes`, `contradicts`, `supports`, `happened_before`). At most 256 nodes and 1024 edges; self-edges, duplicate ids and edges to missing nodes are refused with 400 before evaluation. The report lists, per deduced fact, the proof chain of nodes and edges it rests on:

- a node is `blocked` when something it requires was observed failed or is itself blocked, or when an observed-active node blocks it;
- a node is an `expected_hypothesis` when an unblocked, observed-active node causes it and it is still unknown. It stays unobserved, and a hypothesis causes nothing further;
- a node is `superseded` when another supersedes it, transitively. A superseded node is stale: it blocks, fails and causes nothing;
- a contradiction between two active, unsuperseded nodes, and any cycle of `happened_before` or `supersedes`, is a conflict with intent `clarify` and a question built from the labels verbatim.

`supports` is accepted and fires no rule. Chains are at most 64 hops deep; a longer one is cut and the report says `truncated`. A conflict's question is not approved speech: it becomes an utterance only once the caller approves it for a listener scope, as with any other utterance.

**Planning.** `POST /reasoning/plan` takes the same graph plus `state` and `goal` (32 numbers each) and up to 64 `actions` (`action_id`, `delta`, `requires`, `forbidden`, `approved`, optional `utility`). Legality is decided first, from the deduction alone: an unapproved action, one requiring a failed or blocked node, one forbidden by an observed-active node, or one naming a node the graph lacks is pruned and returned with its reason and proof. The rest are searched with a beam (width up to 8, sequences of up to 3 distinct actions, `horizon` and `beam_width` to narrow) and ranked by reduction of the L2 distance to the goal plus `utility_weight` (default 0.25) times the summed utilities, each clamped to -1..=1. Ties go to the shorter sequence, then to the lower `action_id`s. `best` is absent when no legal sequence scores above doing nothing; `assumptions` lists prerequisites the plan relies on whose status is unknown or superseded. Nothing is executed.

**Learning.** For a server-rendered expression, send the `correlation_id` from `POST /expression/render` to `POST /learning/feedback` with `origin` and optional `feedback` and `reply_text`. The server supplies the recorded expression, listener, context, action and state. Learned preferences can rank eligible candidates, and taught cues can select utterances, motifs or delivery adjustments. Approval and listener scope still apply.

For an expression rendered elsewhere, the feedback fields include `correlation_id`, `origin`, `expression_id`, `action_features` (up to 8), optional `state`, `previous_state` and `observed_embedding` (32 numbers each), `objective` (`listener_response` or `internal_state`), optional `feedback` (`accept`, `reject`, `correct`, `repeat`, `slower`, `faster`, `calmer`, `continue`, `stop`), `listener_scope` and `context`. Three learners are kept apart:

- an action-conditioned linear predictor per objective, updated online with a normalised, norm-clipped ridge step. It is scored before it is updated, against persistence and the per-expression mean displacement, and those prequential scores are what `/learning/stats` reports;
- a per-context preference estimate over expressions, moved only by explicit feedback. Absent feedback is counted as missing evidence and changes nothing. Preference never touches a graph edge or a factual memory;
- a vocabulary of labels taught per listener scope (`/learning/teach`, `/learning/resolve`), each with its origin and revision history. A meaning is replaced only by an `explicit_correction`.

The origin decides what may be learned. `external_listener`, `explicit_correction` and `external_sensor` update prediction and preference; only the first two may teach vocabulary. `self_rendered`, `self_heard` and `internal_replay` are answered with 200 and `quarantined`: they are counted, may be scored read-only as a diagnostic, and change no weight, preference, word or external metric. Outcomes of an older projection revision are not scored; a newer revision resets the predictor. The server restores bounded learning state from `rgw_world_learning` at startup and saves changed JSONB snapshots every 60 seconds and at graceful shutdown. Snapshots are keyed by persona and graph. A failed restore blocks writes to protect stored state.

```bash
cargo run --release --locked --example reasoning_learning_demo
```

The demo prints proof chains and a pruned plan, teaches and resolves vocabulary, shows that 3000 self-generated outcomes leave external learning bit-for-bit unchanged, and runs four arms (affect only; plus trajectory rules; plus learned preference; plus the action-conditioned predictor) prequentially over one recorded sequence. Its listener is synthetic and built with a state-dependent taste, so the arm comparison demonstrates the mechanism and the evaluation protocol, not an effect on real listeners.

## License

MIT — see [LICENSE](LICENSE).
