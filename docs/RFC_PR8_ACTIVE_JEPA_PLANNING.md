# RFC: PR 8 — Active Multi-Step JEPA Planning & Action-Conditioned Reasoning

**Branch:** `feat/rgw-jepa-pr8-planning` (worktree `/Users/from_hell/Github/rgw-jepa-pr8`, branched from PR 1–7 `842e996`)
**Local Test Stack:**
- Postgres 17 + `pgvector 0.8.7` mirror: `postgres://postgres@127.0.0.1:55433/julian_local` (`10,068` vectors, `20,399` edges, `1` world model; NVMe data dir `/Volumes/1tbNvme/rgw-local-dev/pgdata`)
- Local RGW daemon: `http://127.0.0.1:11436` (key `local-dev-rgw-key`, `RGW_MOTOR_MODE=shadow`)

## Motivation

PR 7 (`ed60c63`) proved that a pure-Rust, zero-new-crate `768 -> 128 -> 768` `FullSpaceResidualMlp` clears the strict Occam skill gate on Julian's live 10k-node graph (`skilled = true`, `MRR = 0.1144` vs `0.0817` raw-768 persistence, `+40.1%` lift, `paired_z = +3.03`, `effective_rank = 4.14`, `24 µs` 1-step inference, `1.21 ms` 3-step beam-3 rollout).

However, in PR 1–7, `RGW_JEPA_MODE` only supports `off` and `observe`. JEPA logs predictions and surprise without steering decisions, and training is limited to static graph edges (`analogous_to`, `happened_before`, `verified_bridge`). PR 8 turns JEPA from an observer into a bounded, verifiable **active planner and causal learner** — still pure Rust, zero new crates, zero LLM calls, and strictly gated behind explicit opt-in flags.

## Scope (Four Cohesive Deliverables)

### 1. Opt-In `RGW_JEPA_MODE=plan` (Bounded Latent MPC / Beam Planning)
- Extend `JepaMode` (`off` | `observe` | `plan`, default remains `off`; `plan` fails closed to `observe` whenever `!model.skill.skilled`).
- Add `plan_trajectory(&Model, start_vec, goal_vec, horizon: 1..=5, beam_width: 1..=5) -> PlannedTrajectory` in `src/predictor.rs`:
  - Rolls out candidate multi-step latent paths (`h <= 5`, `beam <= 5`, `< 3 ms` CPU budget) across skilled relations.
  - Scores each trajectory by a transparent, bounded energy functional:
    `score(path) = w_goal * cos(z_end, goal_vec) - w_surprise * mean_step_uncertainty + w_novelty * novelty_bonus - w_contradiction * proof_penalty`
  - Integrates `src/reasoning.rs` symbolic consistency check so candidate steps that violate active logical constraints or proofs incur an explicit contradiction penalty (never silently ignored).
- Exposes read-only preview endpoint `POST /predictor/plan` (no side effects, scoped to existing read/operator auth) returning top-k latent trajectories, nearest memory node IDs per hop, energy breakdown, and latency in microseconds.

### 2. Per-Relation Specialization & Optional `chrono_next` Adapter Isolation
- In PR 7 benchmarking, `analogous_to` jumped to `MRR = 0.1774` (`+141%`, `z = +11.56`) when sharing trunk weights with `chrono_next`, while `chrono_next` suffered from forced self-repulsion (`ids[1] = s`).
- Make self-negative repulsion **relation-type aware** (enable hard self-negative `s` for leap relations like `analogous_to` / `verified_bridge`, disable forced `s`-repulsion for continuity relations like `chrono_next` / `happened_before` where staying close to `s` can be valid) and evaluate whether per-relation alpha/temperature lifts BOTH `analogous_to` AND `chrono_next` simultaneously while preserving `effective_rank >= 4.0`.

### 3. Action-Conditioned Causal Transition Learning (`rgw_world_transitions`)
- Once `rgw_world_transitions` accumulates verified `(state_t, action, state_{t+1}, success, surprise)` rows (`n >= 64` resolved outcomes), fit a separate action-conditioned `FullSpaceResidualMlp` head (strictly disjoint from the structural graph predictor, with its own temporal holdout and Occam skill gate against `persistence` and `action_mean`).
- Expose action-predictor skill independently in `GET /predictor/status` under `motor.action_mlp` so structural skill and motor-causal skill are never conflated.
- Only when `RGW_JEPA_MODE=plan` AND `motor.action_mlp.skilled == true` may action-level rollouts rank motor actions (`journal`, `search`, `blog`, `rest`); otherwise motor planning remains advisory/telemetry-only.

### 4. Overnight Replay Distillation (Sandbox-Safe)
- Wire verified high-value planned trajectories into `dream.rs` sleep replay (strictly respecting the PR 5.1 temporary sandbox boundary: zero direct writes to lived `memory_vectors` / `memory_edges`; host writes remain `0`).

## Verification & Release Gates (`$0.00` CI)
1. `cargo test --locked --lib --test predictor_wiring` passes `100%` with `0` new crates (`Cargo.toml` / `Cargo.lock` untouched).
2. Real-graph benchmark (`jepa_real_graph_bench --snapshot julian_real_graph_snapshot.json`) maintains or beats PR 7 (`MRR >= 0.1143`, `paired_z >= 3.0`, `effective_rank >= 4.0`, `3-step beam-3 p95 < 2.5 ms`).
3. Live local integration test against `127.0.0.1:55433/julian_local` and `http://127.0.0.1:11436/predictor/plan` proves deterministic, bounded multi-step trajectories with zero side effects and fail-closed fallback when `skilled == false`.
