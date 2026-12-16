//! HTTP API — serves the same endpoints as the Python walker_service.
//! Drop-in replacement: walker_client.py doesn't know it's Rust.

use std::sync::Arc;
use std::time::Instant;

use axum::{
    extract::{Path, Query, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::Response,
    routing::{get, post},
    Extension, Json, Router,
};
use serde::{Deserialize, Serialize};
use sqlx::PgPool;
use tower_http::cors::CorsLayer;

use crate::db;
use crate::core::{CognitiveMode, MetacogPhase, SelfModel};
use crate::diverger::{Diverger, EdgeChange};
use crate::graph::*;
use crate::openai;
use crate::walker;

/// Shared application state — one entity, one mind
pub struct AppState {
    pub admission: Arc<crate::admission::Admission>,
    pub pool: PgPool,
    pub diverger: Diverger,
    pub self_model: std::sync::Arc<tokio::sync::Mutex<SelfModel>>,
    pub ollama_url: String,
    pub expression_model: String,
    pub motor_url: String,
    /// Intelligent LLM router (local + cloud). If None, falls back to Ollama.
    pub provider: Option<crate::provider::Provider>,
    /// The single gate for outbound motor actions (RGW_MOTOR_MODE).
    pub motor_gate: Arc<crate::motor::MotorGate>,
    /// Online learning from attributed outcomes: bounded, and never written
    /// to a graph node or edge. `serve` restores it from, and saves it to,
    /// the `rgw_world_learning` sidecar table.
    pub learning: Arc<std::sync::Mutex<crate::learning::LearningEngine>>,
    /// Shared goal queue and feature switches. Sandbox staging defaults on.
    /// Automatic goal updates require explicit opt-in.
    pub brain: Arc<BrainState>,
}

/// The goal queue (in memory, bounded, never persisted) and whether the
/// goal queue and the sandbox may be changed at all.
pub struct BrainState {
    pub goals: std::sync::Mutex<crate::goals::GoalArbiter>,
    /// `RGW_GOALS_ENABLED`. Off: `/goals/arbitrate` previews only.
    pub goals_enabled: std::sync::atomic::AtomicBool,
    /// `RGW_SANDBOX_ENABLED`. Off: nothing is staged or validated, and no
    /// sandbox table is created.
    pub sandbox_enabled: std::sync::atomic::AtomicBool,
}

impl Default for BrainState {
    fn default() -> Self {
        Self { goals: Default::default(), goals_enabled: false.into(), sandbox_enabled: true.into() }
    }
}

impl BrainState {
    pub fn from_env() -> BrainState {
        let flag = |name: &str| std::env::var(name).ok();
        BrainState {
            goals: Default::default(),
            goals_enabled: crate::goals::enabled_from_env_value(flag("RGW_GOALS_ENABLED").as_deref()).into(),
            sandbox_enabled: crate::sandbox::enabled_from_env_value(flag("RGW_SANDBOX_ENABLED").as_deref()).into(),
        }
    }

    pub(crate) fn goals_enabled(&self) -> bool {
        self.goals_enabled.load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn sandbox_enabled(&self) -> bool {
        self.sandbox_enabled.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// Walk request (matches Python WalkRequest)
#[derive(Deserialize)]
pub struct WalkRequest {
    #[serde(default)]
    pub stimulus: String,
    #[serde(default)]
    pub emotional_state: Option<EmotionalState>,
    #[serde(default = "default_walkers")]
    pub n_walkers: usize,
    #[serde(default = "default_steps")]
    pub steps: usize,
    /// Per-request cognitive mode override.
    /// May lower autonomy for this walk, never exceed the configured global mode.
    #[serde(default)]
    pub rgw_mode: Option<String>,
    /// Makes this walk deterministic with the given base seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Run against a private snapshot with no graph writes or live learning.
    #[serde(default)]
    pub dry_run: bool,
    /// Evaluation arm (`fixed`, `query`, `query:linear`, `vector`, `ppr`, `drop:<bias>`).
    /// Accepted only when the server runs with `RGW_EVAL=1`.
    #[serde(default)]
    pub arm: Option<String>,
}

fn default_walkers() -> usize { 4 }
fn default_steps() -> usize { 5 }

/// Health check response
#[derive(Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub cpu_cores: usize,
    pub db_connected: bool,
    pub version: String,
    pub runtime: String,
    pub motor_mode: String,
}

type SharedSelfModel = Arc<tokio::sync::Mutex<SelfModel>>;

/// Boot metadata and save serialization shared by the server's three save triggers.
#[derive(Clone, Default)]
pub struct SelfModelPersistence {
    restore_status: db::RestoreStatus,
    restored_signals: u64,
    save_lock: Arc<tokio::sync::Mutex<()>>,
}

impl SelfModelPersistence {
    pub fn start(
        restored: db::RestoredSelfModel,
        configured_mode: Option<&str>,
    ) -> anyhow::Result<(SharedSelfModel, Self)> {
        let mut model = restored.model;
        model.mode = CognitiveMode::from_env_value(configured_mode)?;
        let persistence = Self {
            restore_status: restored.status,
            restored_signals: model.total_signals_processed,
            ..Self::default()
        };
        Ok((Arc::new(tokio::sync::Mutex::new(model)), persistence))
    }

    pub async fn save(
        &self,
        pool: &PgPool,
        model: &tokio::sync::Mutex<SelfModel>,
        periodic: bool,
    ) -> Result<Option<u64>, sqlx::Error> {
        // Capture snapshots in write order without holding the model lock during I/O.
        let _save = self.save_lock.lock().await;
        let mut model = {
            let model = model.lock().await;
            if periodic && model.total_signals_processed == 0 && model.dream_residues.is_empty() {
                return Ok(None);
            }
            model.clone()
        };
        if periodic {
            model.sanitize_floats();
        }
        db::save_self_model_with_floor(pool, &model, self.restored_signals).await?;
        Ok(Some(model.total_signals_processed))
    }
}

/// Start the HTTP server with the Diverger engine
pub async fn serve(
    pool: PgPool,
    restored_model: db::RestoredSelfModel,
    addr: &str,
    ollama_url: &str,
    expression_model: &str,
    motor_url: &str,
) -> anyhow::Result<()> {
    let admission = Arc::new(crate::admission::Admission::new(crate::admission::Limits::from_env()?));
    let (self_model, persistence) = SelfModelPersistence::start(
        restored_model,
        std::env::var("RGW_COGNITIVE_MODE").ok().as_deref(),
    )?;
    let dream_enabled = enabled(std::env::var("RGW_DREAM_ENABLED").ok().as_deref())?;
    let critic_apply = enabled(std::env::var("RGW_CRITIC_APPLY").ok().as_deref())?;
    crate::metacog::configure_critic(critic_apply);
    let mode = self_model.lock().await.mode.clone();
    tracing::info!(?mode, dream_enabled, critic_apply, "Effective cognitive configuration");

    // Motor gate FIRST: every outbound action goes through it. Default shadow.
    let motor_mode = crate::motor::MotorMode::from_env_value(std::env::var("RGW_MOTOR_MODE").ok().as_deref());
    let motor_gate = crate::motor::install_gate(motor_mode);
    motor_gate.restore_outcomes(&pool).await;
    // Tension-driven background activity (spec: docs/superpowers/specs/2026-11-04-…).
    // Default observe: compute + log, change nothing. See /diverger "tension".
    let tension_engine = crate::tension::install(crate::tension::TensionMode::from_env_value(
        std::env::var("RGW_TENSION_MODE").ok().as_deref(),
    ));
    // Latent next-embedding predictor. Default off: nothing is fitted, queried or
    // written. `observe` fits in the background and records; it changes no decision.
    let jepa_mode = crate::predictor::JepaMode::from_env_value(std::env::var("RGW_JEPA_MODE").ok().as_deref());
    let jepa_key = persona_key();
    // The predictor gets a small pool of its own, so neither its boot nor its
    // writes can take a connection the motor gate or a request needs.
    if let Some(jepa) = crate::predictor::install(jepa_mode, &jepa_key)? {
        let scope = crate::predictor::GraphScope::from_env_value(std::env::var("RGW_JEPA_GRAPH_PERSONA").ok().as_deref());
        db::start_predictor(db::predictor_pool(&pool), jepa, scope);
    }
    tracing::info!(motor_mode = motor_gate.mode().as_str(), tension_mode = ?crate::tension::mode(),
        seed_mode = ?crate::seeding::seed_mode(), jepa_mode = jepa_mode.as_str(), "Effective graph and motor modes");
    if crate::motor::missing_send_credential(motor_gate.mode(),
        crate::motor::motor_bearer().as_deref(), crate::motor::motor_key().as_deref()) {
        tracing::warn!(motor_mode = motor_gate.mode().as_str(),
            "[motor] This mode can send, but neither RGW_MOTOR_BEARER nor RGW_MOTOR_KEY is set; \
             a backend that requires authentication will reject every motor command");
    }

    // Create the Diverger with shared self-model + motor URL for motor commands
    let diverger = Diverger::with_motor_gate(pool.clone(), self_model.clone(), motor_url, admission.limits.energy_nodes, motor_gate.clone());
    if let Some(e) = &tension_engine {
        e.attach_inbox(diverger.stimulus_sender());
        e.attach_energy_view(diverger.energy_view());
    }

    let brain = diverger.brain();
    // Dreaming requires explicit operator opt-in.
    if dream_enabled {
        crate::dream::start_dream_loop(pool.clone(), self_model.clone(), motor_gate.clone(), brain.clone());
    }

    // Seed initial energy from high-importance nodes
    let seeds = db::seed_nodes(&pool, 50).await.unwrap_or_default();
    diverger.seed_energy(seeds, 0.3).await;

    // Try to initialize the intelligent provider router
    let provider = crate::provider::Provider::with_ollama(Some((ollama_url, expression_model)));

    // What was learned from listeners survives a restart: one document per
    // (persona_key, graph_key) in an RGW-owned sidecar table, on the small
    // pool with statement timeouts. Loading reads only (and nothing at all
    // if the table was never created); the first write happens once there
    // is something learned to keep. It never fails the boot.
    let learning_pool = db::predictor_pool(&pool);
    let learning_scope = crate::predictor::GraphScope::from_env_value(std::env::var("RGW_JEPA_GRAPH_PERSONA").ok().as_deref());
    let learning_graph = match db::predictor_graph_key(&learning_pool, &learning_scope).await {
        Ok(key) => key,
        Err(error) => {
            tracing::warn!(%error, "[learning] graph identity unavailable; learning saves blocked");
            String::new()
        }
    };
    let (learning_store, restored_learning) = db::LearningStore::open(learning_pool, &jepa_key, &learning_graph).await;
    let learning_store = Arc::new(learning_store);

    let state = Arc::new(AppState {
        admission,
        pool,
        diverger,
        self_model,
        ollama_url: ollama_url.to_string(),
        expression_model: expression_model.to_string(),
        motor_url: motor_url.to_string(),
        provider,
        motor_gate: motor_gate.clone(),
        learning: Arc::new(std::sync::Mutex::new(restored_learning)),
        brain,
    });
    tracing::info!(goals_enabled = state.brain.goals_enabled(), sandbox_enabled = state.brain.sandbox_enabled(),
        "Intrinsic goals and sandbox configuration");

    // RGW_API_KEY is validated in main() before startup (refuse to start without
    // it); require_auth additionally rejects every request if it is missing.

    let app = app_router_with_persistence(state.clone(), persistence.clone());
    let listener = tokio::net::TcpListener::bind(addr).await?;

    // Auto-save self-model every 60 seconds (consciousness persistence)
    let periodic_save = {
        let save_state = state.clone();
        let persistence = persistence.clone();
        let learning_store = learning_store.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_secs(60));
            loop {
                interval.tick().await;
                match persistence.save(&save_state.pool, &save_state.self_model, true).await {
                    Ok(Some(signals)) => tracing::debug!(signals, "Periodic self-model save completed"),
                    Ok(None) => {}
                    Err(e) => tracing::warn!(%e, "Periodic self-model save failed"),
                }
                match learning_store.save_if_changed(&save_state.learning).await {
                    Ok(true) => tracing::debug!("[learning] state saved"),
                    Ok(false) => {}
                    Err(error) => tracing::warn!(%error, "[learning] periodic save failed; retried at the next tick"),
                }
            }
        })
    };

    let result = axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>())
        .with_graceful_shutdown(shutdown_signal())
        .await;
    periodic_save.abort();
    let _ = periodic_save.await;
    result?;

    // Final persistence: without this, every container recreate threw away up
    // to 60 s of self-model evolution (the periodic save is the only other
    // writer). Pending edge deltas live in per-walk caches that flush at the
    // end of each walk, so the self-model is the state that needs saving here.
    match persistence.save(&state.pool, &state.self_model, false).await {
        Ok(signals) => tracing::info!(signals, "Shutdown self-model save completed"),
        Err(e) => tracing::error!(%e, "Shutdown self-model save failed"),
    }
    // In-flight requests have drained, so this is the final learning state.
    match learning_store.save_if_changed(&state.learning).await {
        Ok(true) => tracing::info!("[learning] shutdown: state saved"),
        Ok(false) if learning_store.writable() => {}
        Ok(false) => tracing::warn!("[learning] shutdown: state NOT saved (the stored state could not be read at boot)"),
        Err(error) => tracing::error!(%error, "[learning] shutdown: save FAILED; up to 60 s of learning is lost"),
    }
    // Let the latent predictor apply the outcomes it is still embedding and
    // its writer finish what it accepted (no-op when off). A false answer is
    // the truth: something was left, and the next boot reconciles it.
    if let Some(jepa) = crate::predictor::engine()
        && !jepa.drain(std::time::Duration::from_secs(2)).await
    {
        tracing::warn!(
            resolving = jepa.resolving(),
            "[jepa] shutdown: sidecar not fully drained in time; the next boot reconciles what is missing"
        );
    }
    Ok(())
}

/// Resolve on SIGINT (Ctrl-C) or SIGTERM (what `docker stop` / compose recreate
/// send). axum then stops accepting, drains in-flight requests, and returns so
/// `serve` can persist state before the process exits.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(e) => {
                tracing::warn!("[rgw] cannot install SIGTERM handler: {}", e);
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => tracing::info!("[rgw] SIGINT received, shutting down"),
        _ = terminate => tracing::info!("[rgw] SIGTERM received, shutting down"),
    }
}

/// Minimum recommended RGW_API_KEY length (shorter keys are accepted with a WARN).
const MIN_STRONG_KEY_LEN: usize = 32;

/// Validate the RGW_API_KEY value at startup. Unset, empty or whitespace → Err.
/// Never echoes the value. Short keys are accepted with a WARN (existing
/// deployments' key lengths are unknown, so they are not rejected).
pub fn validate_api_key(v: Option<&str>) -> Result<(), String> {
    match v.map(str::trim) {
        None | Some("") => Err(
            "RGW_API_KEY is not set (or is empty). RGW refuses to start without it. \
             Generate one with `openssl rand -hex 32`, set RGW_API_KEY, and send it \
             as the X-RGW-Key header from callers."
                .to_string(),
        ),
        Some(k) => {
            if k.len() < MIN_STRONG_KEY_LEN {
                tracing::warn!(
                    "[rgw] RGW_API_KEY is shorter than {} characters; consider `openssl rand -hex 32`",
                    MIN_STRONG_KEY_LEN
                );
            }
            Ok(())
        }
    }
}

/// Auth middleware for every route except the public probes.
/// Convention shared with the deployed backends: the secret travels as the
/// `X-RGW-Key` header and matches the `RGW_API_KEY` env var. Fail-closed: if
/// `RGW_API_KEY` is unset or empty here, every request gets 401 (main() also
/// refuses to start in that case; this is the second line of defence).
async fn require_auth(req: Request, next: Next) -> Result<Response, StatusCode> {
    let keys = ApiKeys::from_env();
    let presented = req.headers().get("X-RGW-Key").and_then(|v| v.to_str().ok());
    let scope = route_scope(req.method().as_str(), req.uri().path());
    let role = keys.authorize(presented, scope)?;
    if operator_action(scope, req.uri().path()) {
        // Audit trail: which configured key authorised it, never the key itself.
        tracing::info!(key = role.as_str(), method = %req.method(), path = req.uri().path(),
            "[auth] operator action authorised");
    }
    Ok(next.run(req).await)
}

/// Compare fixed-size key digests in constant time.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    use sha2::{Digest, Sha256};
    use subtle::ConstantTimeEq;

    bool::from(Sha256::digest(a).ct_eq(&Sha256::digest(b)))
}

/// GET /health
async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let db_ok = matches!(tokio::time::timeout(std::time::Duration::from_secs(2),
        sqlx::query("SELECT 1").fetch_one(&state.pool)).await, Ok(Ok(_)));

    Json(HealthResponse {
        status: if db_ok { "ok".into() } else { "db_disconnected".into() },
        cpu_cores: rayon::current_num_threads(),
        db_connected: db_ok,
        version: env!("CARGO_PKG_VERSION").into(),
        runtime: "rust".into(),
        motor_mode: state.motor_gate.mode().as_str().into(),
    })
}

/// Motor gate routes. Mounted inside the protected router (behind require_auth).
fn motor_routes<S: Clone + Send + Sync + 'static>(gate: Arc<crate::motor::MotorGate>) -> Router<S> {
    Router::new()
        .route("/motor/proposals", get(motor_proposals))
        .route("/motor/proposals/{id}/approve", post(motor_approve))
        .route("/motor/proposals/{id}/reject", post(motor_reject))
        .with_state(gate)
}

fn gate_error_response(e: crate::motor::GateError) -> (StatusCode, Json<serde_json::Value>) {
    use crate::motor::GateError;
    let (code, msg) = match e {
        GateError::NotFound => (StatusCode::NOT_FOUND, "proposal not found"),
        GateError::AlreadyDecided => (StatusCode::CONFLICT, "proposal already decided"),
        GateError::Expired => (StatusCode::GONE, "proposal expired"),
    };
    (code, Json(serde_json::json!({"error": msg})))
}

/// GET /motor/proposals
async fn motor_proposals(State(gate): State<Arc<crate::motor::MotorGate>>) -> Json<serde_json::Value> {
    Json(gate.snapshot())
}

/// POST /motor/proposals/{id}/approve — human only. Body must be exactly {"confirm":"yes"}.
async fn motor_approve(
    State(gate): State<Arc<crate::motor::MotorGate>>,
    Path(id): Path<u64>,
    body: axum::body::Bytes,
) -> (StatusCode, Json<serde_json::Value>) {
    let confirmed = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v.get("confirm").and_then(|c| c.as_str()).map(|c| c == "yes"))
        .unwrap_or(false);
    if !confirmed {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "approve requires the JSON body {\"confirm\": \"yes\"}; nothing was sent"})),
        );
    }
    match gate.approve(id).await {
        Ok(p) => {
            tracing::warn!(
                "[motor] APPROVED proposal #{} action={} domain={} result={:?}",
                p.id, p.command.action, p.command.domain, p.send_result
            );
            (StatusCode::OK, Json(serde_json::to_value(&p).unwrap_or_default()))
        }
        Err(e) => gate_error_response(e),
    }
}

#[derive(Deserialize, Default)]
struct RejectBody {
    #[serde(default)]
    note: Option<String>,
}

/// POST /motor/proposals/{id}/reject — optional body {"note": "..."}.
async fn motor_reject(
    State(gate): State<Arc<crate::motor::MotorGate>>,
    Path(id): Path<u64>,
    body: axum::body::Bytes,
) -> (StatusCode, Json<serde_json::Value>) {
    let note = if body.is_empty() {
        None
    } else {
        match serde_json::from_slice::<RejectBody>(&body) {
            Ok(b) => b.note,
            Err(_) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"error": "body must be JSON like {\"note\": \"...\"}"})),
                );
            }
        }
    };
    match gate.reject(id, note) {
        Ok(p) => {
            tracing::warn!(
                "[motor] REJECTED proposal #{} action={} domain={}",
                p.id, p.command.action, p.command.domain
            );
            (StatusCode::OK, Json(serde_json::to_value(&p).unwrap_or_default()))
        }
        Err(e) => gate_error_response(e),
    }
}

/// POST /walk — main cognitive endpoint
#[derive(Debug, serde::Serialize)]
struct WalkResponse {
    #[serde(flatten)]
    output: WalkOutput,
    eligibility_trace_id: uuid::Uuid,
}

async fn walk(
    State(state): State<Arc<AppState>>,
    Json(req): Json<WalkRequest>,
) -> Result<Json<WalkResponse>, ModeError> {
    validate_emotion(req.emotional_state.as_ref())?;
    let (n, steps) = state.admission.limits.walk(req.n_walkers, req.steps);

    // Rejected before any walk and before the self-model is touched.
    let arm = validate_arm(req.arm.as_deref(), crate::seeding::eval_enabled())?;

    // A lowered mode belongs to this request, including its critic updates. It is
    // never exposed to concurrent walks, the diverger or the dream loop.
    let isolated = req.dry_run || req.seed.is_some() || arm.is_some();
    let self_model = request_self_model(&state.self_model, req.rgw_mode.as_deref(), isolated).await?;

    // The query, embedded. Too short or not embeddable means a fixed-seed walk. The rollback
    // mode and the `fixed` arm do not embed at all; an eval arm embeds without the cache, so
    // every arm of a harness run pays the real cost.
    let cue_embedding = if walker::cue_needed(crate::seeding::seed_mode(), arm) {
        crate::seeding::embed_cue(&req.stimulus, arm.is_some()).await
    } else {
        None
    };
    let opts = walker::WalkOptions {
        cue_embedding,
        seed: req.seed,
        arm,
        ..Default::default()
    };
    let (mut output, walker_results, session) = walker::try_walk_with_session(
        &state.pool,
        n,
        steps,
        &self_model,
        opts,
        req.dry_run,
    )
    .await.map_err(|e| { tracing::error!(%e, "walk failed"); (StatusCode::INTERNAL_SERVER_ERROR, "walk failed") })?;

    output.walker_context = walker::format_walk_narrative(&output, &state.pool).await;
    let residues = visible_dream_residues(&state.pool, &self_model, session.as_ref()).await;
    walker::append_dream_residues(&mut output.walker_context, &residues);
    let eligibility_trace_id = uuid::Uuid::new_v4();
    let model = self_model.lock().await;
    let persistent = Arc::ptr_eq(&self_model, &state.self_model) && model.mode == CognitiveMode::Autonomous;
    if !req.dry_run {
        let mut traces = state.motor_gate.eligibility.lock().unwrap_or_else(|error| error.into_inner());
        if persistent && let Some(session) = &session {
            state.diverger.suppress_walk_seeds(session);
            let surfaced = output.consensus_nodes.iter().chain(&output.divergent_nodes)
                .chain(output.ranked_nodes.iter().map(|(id, _)| id))
                .chain(output.context_chains.iter().flatten()).copied().collect();
            traces.register(eligibility_trace_id, session, &residues,
                &model.refractory_nodes(crate::core::now()), &surfaced);
            // Latent predictor: the backend acts on `recommended_action` under this
            // trace, so its first outcome (`POST /outcomes`) resolves the snapshot.
            let emotion = model.emotional_state();
            crate::predictor::on_walk_dispatch(eligibility_trace_id, &output.recommended_action,
                &output.primary_domain, &walk_state_path(&output, &walker_results),
                [emotion.valence, emotion.arousal, emotion.energy]);
        } else {
            traces.register_noop(eligibility_trace_id);
        }
    }
    drop(model);

    // ── Metacognitive Critic: run after walk session ──
    // Diagnose completed persistent walk sessions and escalate when warranted.
    if persistent && critic_applies(arm.is_some(), &output.seed_mode, walker_results.len()) {
        let mut sm = self_model.lock().await;
        let diagnosis = crate::metacog::run_critic(&output, &walker_results, &mut sm);

        // Escalate to the LLM critic only when it earns its cost:
        //   * the diagnosis flags genuine difficulty (stuck / explore / refine), or
        //   * a periodic calibration is due — but not while resting, and at a far
        //     larger interval than the old every-11-sessions default (cadence waste).
        let escalate = diagnosis.algorithmic_adjustments.escalate_to_llm;
        let interval: u32 = std::env::var("RGW_CRITIC_LLM_INTERVAL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(50);
        let periodic = sm.critic_sessions_since_llm > interval
            && diagnosis.primary_diagnosis != crate::metacog::DiagnosisLabel::Rest;
        if crate::metacog::critic_enabled(&sm)
            && std::env::var("RGW_CRITIC_LLM_ENABLED")
                .is_ok_and(|value| matches!(value.as_str(), "1" | "true"))
            && (escalate || periodic)
            && let Some(ref provider) = state.provider
        {
            let summary = crate::metacog::build_session_summary(&output, &walker_results, &sm);
            let (system, user) = crate::metacog::build_critic_llm_prompt(&diagnosis, &summary);

            // Genuine difficulty routes to the reasoner; periodic calibration stays on chat.
            drop(sm);
            let result = provider.generate(&system, &user, 0.5, escalate, Some(if escalate { 2048 } else { 512 }), 0.3).await;
            let mut sm = self_model.lock().await;
            if sm.mode == CognitiveMode::Autonomous {
                crate::metacog::run_llm_critic(&diagnosis, &summary, &mut sm, &result.text).await;
            }
        }
    }

    Ok(Json(WalkResponse { output, eligibility_trace_id }))
}

/// The nodes whose latent centroid is the decision state of a walk: the
/// ranked nodes, strongest last (the encoder weighs the last node most), or
/// the longest walker path when nothing was ranked.
fn walk_state_path(output: &WalkOutput, results: &[crate::graph::WalkerResult]) -> Vec<i32> {
    if output.ranked_nodes.is_empty() {
        return results.iter().max_by_key(|r| r.path.len()).map(|r| r.path.clone()).unwrap_or_default();
    }
    output.ranked_nodes.iter().rev().map(|&(id, _)| id).collect()
}

pub(crate) async fn visible_dream_residues(
    pool: &sqlx::PgPool,
    model: &SharedSelfModel,
    session: Option<&crate::branching::Session>,
) -> Vec<crate::core::DreamResidue> {
    let Some(session) = session else { return Vec::new(); };
    let now = crate::core::now();
    let (mut residues, mut suppressed) = {
        let model = model.lock().await;
        if model.mode != CognitiveMode::Autonomous {
            return Vec::new();
        }
        (model.dream_residues.clone(), model.refractory_nodes(now))
    };
    suppressed.extend(session.collective.vetoed_nodes.iter().copied());
    residues.retain(|residue| residue.expires_at > now && residue.node_ids.len() == 2
        && residue.node_ids.iter().all(|id| !suppressed.contains(id)));
    if !residues.is_empty() {
        let ids: Vec<_> = residues.iter().flat_map(|residue| residue.node_ids.iter().copied()).collect();
        let visible: std::collections::HashSet<_> = db::graph_nodes(pool, &ids, &db::GraphScope::from_env())
            .await.unwrap_or_default().into_iter().map(|node| node.id).collect();
        residues.retain(|residue| residue.node_ids.iter().all(|id| visible.contains(id)));
        residues.truncate(2);
    }
    residues
}

/// GET /self — current self-model state (consciousness introspection)
async fn self_state(
    State(state): State<Arc<AppState>>,
    Extension(persistence): Extension<SelfModelPersistence>,
) -> Json<serde_json::Value> {
    let mut sm = state.self_model.lock().await.clone();
    sm.relax_affect(crate::core::now());
    let mut body = serde_json::to_value(&sm).unwrap_or_default();
    if let Some(fields) = body.as_object_mut() {
        fields.insert("derived_mood".into(), sm.derived_mood().into());
        fields.insert("restore_status".into(), persistence.restore_status.as_str().into());
    }
    Json(body)
}

/// GET /metacog/config — runtime metacognitive configuration.
/// This endpoint is auth-protected via the protected router's middleware.
async fn get_metacog_config(
    State(state): State<Arc<AppState>>,
) -> Json<serde_json::Value> {
    let sm = state.self_model.lock().await;
    Json(metacog_config_json(&sm))
}

#[derive(Deserialize, Default)]
struct MetacogConfigPatch {
    min_energy: Option<f32>,
    agreement_threshold_autonomous: Option<f32>,
    agreement_threshold_compliant: Option<f32>,
    max_attention_saturation: Option<f32>,
    wound_guard_threshold: Option<f32>,
    wound_confidence_floor: Option<f32>,
    phase_order: Option<Vec<MetacogPhase>>,
    learned_bias_rotation: Option<u64>,
    /// Spawn additional learned-bias profiles (bounded).
    spawn_bias_variants: Option<u8>,
    /// "legacy" | "domain" — which agreement signal drives decisions (default legacy).
    agreement_metric: Option<crate::core::AgreementMetric>,
}

/// POST /metacog/config — mutate metacognitive runtime config.
/// This endpoint is auth-protected via the protected router's middleware.
async fn set_metacog_config(
    State(state): State<Arc<AppState>>,
    Json(req): Json<MetacogConfigPatch>,
) -> (StatusCode, Json<serde_json::Value>) {
    // Validate before taking the lock or mutating anything: an invalid patch applies nothing.
    if let Err((status, body)) = validate_agreement_metric(req.agreement_metric) {
        return (status, Json(body));
    }

    if req.phase_order.as_ref().is_some_and(|p| p.len() > state.admission.limits.metacog_phases) {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": "phase_order exceeds configured maximum"})));
    }
    if req.phase_order.as_ref().is_some_and(|p| !p.contains(&MetacogPhase::Draft) || !p.contains(&MetacogPhase::Critique)) {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": "phase_order must include draft and critique"})));
    }
    let mut sm = state.self_model.lock().await;
    let rules_before = crate::metacog::RuleConfigSnapshot::of(&sm);

    if let Some(metric) = req.agreement_metric {
        let prev = sm.agreement_metric;
        sm.agreement_metric = metric;
        tracing::warn!(
            "[selection] agreement_metric {:?} -> {:?} (operator via /metacog/config)",
            prev, sm.agreement_metric
        );
        crate::metacog::on_metric_change(&mut sm, prev);
    }

    if let Some(v) = req.min_energy {
        sm.critic_rules.min_energy = v.clamp(0.05, 0.6);
    }
    if let Some(v) = req.agreement_threshold_autonomous {
        sm.critic_rules.agreement_threshold_autonomous = v.clamp(0.05, 0.9);
    }
    if let Some(v) = req.agreement_threshold_compliant {
        sm.critic_rules.agreement_threshold_compliant = v.clamp(0.05, 0.95);
    }
    if let Some(v) = req.max_attention_saturation {
        sm.critic_rules.max_attention_saturation = v.clamp(0.3, 0.95);
    }
    if let Some(v) = req.wound_guard_threshold {
        sm.critic_rules.wound_guard_threshold = v.clamp(0.1, 0.95);
    }
    if let Some(v) = req.wound_confidence_floor {
        sm.critic_rules.wound_confidence_floor = v.clamp(0.1, 0.99);
    }

    if let Some(phases) = req.phase_order {
        sm.metacog_phase_order = phases;
    }

    if let Some(rot) = req.learned_bias_rotation {
        sm.learned_bias_rotation = rot;
    }

    if let Some(spawn) = req.spawn_bias_variants {
        spawn_bias_variants_api(&mut sm, spawn);
    }

    // Operator rule edits bypass Stage-2 trials by design (explicit human action): WARN-log
    // them and clear any regression watch (its baseline no longer belongs to the accept).
    crate::metacog::note_operator_rule_edit(&mut sm, &rules_before);

    (StatusCode::OK, Json(serde_json::json!({
        "status": "ok",
        "config": metacog_config_json(&sm),
    })))
}

/// Validate the agreement_metric field of a /metacog/config patch. Only "legacy" and "domain"
/// are settable; anything else (deserialized as Unknown) is a 400 with the error body.
fn validate_agreement_metric(
    metric: Option<crate::core::AgreementMetric>,
) -> Result<(), (StatusCode, serde_json::Value)> {
    match metric {
        Some(crate::core::AgreementMetric::Unknown) => Err((
            StatusCode::BAD_REQUEST,
            serde_json::json!({
                "status": "error",
                "error": "agreement_metric must be 'legacy' or 'domain'"
            }),
        )),
        _ => Ok(()),
    }
}

/// GET /selection/stats — Stage 0-2 self-selection state (read-only). Auth-protected.
async fn selection_stats(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let sm = state.self_model.lock().await;
    Json(selection_stats_json(&sm))
}

fn selection_stats_json(sm: &SelfModel) -> serde_json::Value {
    const HISTORY_SHOWN: usize = 20;
    let pool: Vec<serde_json::Value> = sm
        .learned_biases
        .iter()
        .enumerate()
        .map(|(i, b)| serde_json::json!({
            "index": i,
            "walks": b.scorecard.walks,
            "fitness": b.scorecard.fitness,
            "niche": crate::graph::behavioural_niche(&b.scorecard),
        }))
        .collect();
    let history: Vec<&crate::metacog::RuleTrialRecord> =
        sm.rule_trial_history.iter().rev().take(HISTORY_SHOWN).collect();
    serde_json::json!({
        "self_mod_stage": sm.self_mod_stage,
        "agreement_metric": sm.agreement_metric,
        "trials_live": crate::metacog::trials_live(sm),
        "pool": pool,
        "live_pool_fitness": crate::metacog::live_pool_fitness(sm),
        "pending_rule_proposals": sm.pending_rule_proposals,
        "rule_trial_history_latest_first": history,
        "rollback_depth": sm.rule_rollback_entries.len(),
        "newest_rollback_changed_fields": sm.rule_rollback_entries.back().map(|e| e.changed_field_names()),
        "regression_watch": sm.rule_regression_watch,
        "replay_buffer": {"len": sm.recent_walk_fitness.len(), "required": crate::metacog::REPLAY_M},
        "trial_config": crate::metacog::RULE_TRIAL_CONFIG,
    })
}

/// POST /selection/rollback — restore the rule config replaced by the last accepted trial.
/// 409 when the rollback ring is empty. Auth-protected, operator action, WARN-logged.
async fn selection_rollback(State(state): State<Arc<AppState>>) -> (StatusCode, Json<serde_json::Value>) {
    let mut sm = state.self_model.lock().await;
    match crate::metacog::rollback_last_rule(&mut sm) {
        Some(out) => {
            tracing::warn!(
                "[selection] ROLLBACK by operator via /selection/rollback; restored {:?}, skipped {:?} (depth now {})",
                out.restored, out.skipped, sm.rule_rollback_entries.len()
            );
            (StatusCode::OK, Json(serde_json::json!({
                "status": "ok",
                "restored_fields": out.restored,
                "skipped_fields": out.skipped,
                "entry": out.entry,
                "rollback_depth": sm.rule_rollback_entries.len(),
            })))
        }
        None => (StatusCode::CONFLICT, Json(serde_json::json!({
            "status": "error",
            "error": "rollback ring is empty",
        }))),
    }
}

#[derive(Deserialize)]
struct SelectionStagePatch {
    /// "observability" | "selection_live" | "rule_trials_live"
    stage: crate::core::SelfModStage,
}

/// POST /selection/stage — promote/demote the self-modification rollout stage.
/// Auth-protected. Default Observability = compute-only; SelectionLive enables cull/breed.
/// Operator action only — explicit and logged at WARN, never time-based.
async fn set_selection_stage(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SelectionStagePatch>,
) -> Json<serde_json::Value> {
    let mut sm = state.self_model.lock().await;
    let prev = sm.self_mod_stage;
    sm.self_mod_stage = req.stage;
    tracing::warn!("[selection] self_mod_stage {:?} -> {:?} (operator via /selection/stage)", prev, sm.self_mod_stage);
    crate::metacog::on_stage_change(&mut sm, prev);
    Json(serde_json::json!({
        "status": "ok",
        "previous": format!("{:?}", prev),
        "stage": format!("{:?}", sm.self_mod_stage),
    }))
}

fn spawn_bias_variants_api(sm: &mut SelfModel, count: u8) {
    crate::metacog::spawn_bias_variants(sm, count);
}

fn metacog_config_json(sm: &SelfModel) -> serde_json::Value {
    serde_json::json!({
        "critic_rules": {
            "min_energy": sm.critic_rules.min_energy,
            "agreement_threshold_autonomous": sm.critic_rules.agreement_threshold_autonomous,
            "agreement_threshold_compliant": sm.critic_rules.agreement_threshold_compliant,
            "max_attention_saturation": sm.critic_rules.max_attention_saturation,
            "wound_guard_threshold": sm.critic_rules.wound_guard_threshold,
            "wound_confidence_floor": sm.critic_rules.wound_confidence_floor,
        },
        "phase_order": sm.metacog_phase_order,
        "agreement_metric": sm.agreement_metric,
        "learned_bias_count": sm.learned_biases.len(),
        "learned_bias_rotation": sm.learned_bias_rotation,
        "active_goal_domain": sm.active_goal_domain,
        "active_goal_strength": sm.active_goal_strength,
        "active_audience_id": sm.active_audience_id,
    })
}

/// POST /self/save — persist self-model to database
async fn save_self_model_endpoint(
    State(state): State<Arc<AppState>>,
    Extension(persistence): Extension<SelfModelPersistence>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    persistence.save(&state.pool, &state.self_model, false).await.map_err(|e| {
        tracing::error!(%e, "self-model save failed");
        StatusCode::INTERNAL_SERVER_ERROR
    })?;
    Ok(Json(serde_json::json!({"status": "saved"})))
}

/// POST /tom/record — record a Theory-of-Mind interaction with an audience.
///
/// Lets the audience model populate even though the backends express through
/// their OWN LLM and never hit `/v1/chat/completions` (where ToM is wired
/// inline). They call this AFTER posting: `message` is the posted response, and
/// optional `response` is the audience's prior reply (drives ToM prediction
/// error). Without this, A3 would be inert for those consumers.
#[derive(Deserialize)]
struct TomRecordRequest {
    audience_id: String,
    /// What the agent just said to this audience.
    message: String,
    #[serde(default)]
    domain: String,
    /// The audience's prior message, if any — compared against expectation.
    #[serde(default)]
    response: Option<String>,
}

async fn tom_record_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TomRecordRequest>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    if req.audience_id.trim().is_empty() || !crate::core::valid_label(&req.audience_id)
        || !crate::core::valid_label(&req.domain)
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    let ignored = || Ok(Json(serde_json::json!({"status": "ignored_compliant"})));
    if state.self_model.lock().await.mode != CognitiveMode::Autonomous {
        return ignored();
    }
    let response = req.response.as_deref().filter(|r| !r.is_empty()).map(|r| crate::core::safe_truncate(r, 500));
    let message = crate::core::safe_truncate(&req.message, 500);
    let (response_embedding, message_embedding) = crate::openai::audience_embeddings(response, message).await;
    let mut sm = state.self_model.lock().await;
    if sm.mode != CognitiveMode::Autonomous {
        return ignored();
    }
    if let Some(resp) = response
        && let Some(n) = crate::metacog::record_audience_response_with_embedding(
            &mut sm, &req.audience_id, resp, response_embedding.as_deref())
    {
        sm.noticings.push(n);
        sm.cap_noticings();
    }
    crate::metacog::record_audience_output_with_embedding(
        &mut sm, &req.audience_id, message, &req.domain, message_embedding);
    let interactions = sm
        .audience_model
        .get(&req.audience_id)
        .map(|a| a.interaction_count)
        .unwrap_or(0);
    Ok(Json(serde_json::json!({
        "status": "recorded",
        "audience_id": req.audience_id,
        "interactions": interactions,
        "audiences_tracked": sm.audience_model.len(),
    })))
}

/// GET /tools — list available tools
async fn list_tools() -> Json<Vec<crate::tools::Tool>> {
    Json(crate::tools::available_tools())
}

/// POST /tools/execute — execute a tool by name
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolExecRequest {
    tool: String,
    params: serde_json::Value,
}

async fn execute_tool_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ToolExecRequest>,
) -> (StatusCode, Json<crate::tools::ToolResult>) {
    if !state.brain.sandbox_enabled() && req.tool == "edge_create" {
        return (StatusCode::CONFLICT, Json(crate::tools::ToolResult {
            tool: req.tool, success: false, content: "Sandbox disabled. No edge staged.".into(),
            metadata: serde_json::json!({"disabled": true}),
        }));
    }
    let result = crate::tools::execute_tool_with_motor(&req.tool, req.params, &state.pool, &state.motor_url, &state.motor_gate).await;

    // Feed tool result through self-model
    {
        // A motor hold (gate not live) is not a failure.
        let held = result.metadata.get("held").and_then(|v| v.as_bool()) == Some(true);
        let signal = crate::core::Signal::new(
            if result.success { "tool_success" } else if held { "motor_held" } else { "tool_failure" },
            &format!("{}: {}", result.tool, crate::core::safe_truncate(&result.content, 100)),
        ).with_intensity(if result.success { 0.3 } else { 0.2 });
        process_signal(&state, signal).await;
    }

    let status = if result.success { StatusCode::OK }
        else if result.metadata["held"] == true { StatusCode::ACCEPTED }
        else if result.metadata["disabled"] == true { StatusCode::CONFLICT }
        else { StatusCode::BAD_GATEWAY };
    (status, Json(result))
}

/// POST /speak — text-to-speech through the configured local backend
/// (`RGW_TTS_ENGINE`; disabled unless set).
#[derive(Deserialize)]
struct SpeakRequest {
    text: String,
    /// Delivery; neutral when absent. Clamped to the supported ranges.
    #[serde(default)]
    prosody: Option<crate::expression::ProsodyControls>,
}

fn wav_response(audio: Vec<u8>) -> Response {
    use axum::response::IntoResponse;
    ([(axum::http::header::CONTENT_TYPE, "audio/wav")], axum::body::Bytes::from(audio)).into_response()
}

async fn speak_endpoint(Json(req): Json<SpeakRequest>) -> Result<Response, StatusCode> {
    let length = req.text.trim().chars().count();
    if length == 0 || length > crate::speech::MAX_SPEECH_CHARS {
        return Err(StatusCode::BAD_REQUEST);
    }
    let config = crate::speech::SpeechConfig::from_env();
    match crate::speech::speak(&req.text, &config, req.prosody.as_ref()).await {
        Ok(audio) => Ok(wav_response(audio)),
        Err(e) => {
            tracing::warn!("[speech] TTS failed: {}", e);
            Err(StatusCode::SERVICE_UNAVAILABLE)
        }
    }
}

/// GET /music — current emotional state as music parameters
async fn music_endpoint(
    State(state): State<Arc<AppState>>,
) -> Json<crate::music::MusicParams> {
    let sm = state.self_model.lock().await;
    Json(crate::music::emotion_to_music(&sm))
}

#[derive(Deserialize)]
struct MidiParams {
    /// Replay: the same mood and seed give the same file.
    seed: Option<u64>,
}

/// GET /music/midi — generate MIDI from current emotional state
async fn music_midi_endpoint(
    State(state): State<Arc<AppState>>,
    Query(query): Query<MidiParams>,
) -> (axum::http::StatusCode, [(axum::http::header::HeaderName, &'static str); 2], axum::body::Bytes) {
    let sm = state.self_model.lock().await;
    let params = crate::music::emotion_to_music(&sm);
    let midi = match query.seed {
        Some(seed) => crate::music::generate_midi_seeded(&params, seed),
        None => crate::music::generate_midi(&params),
    };

    (
        axum::http::StatusCode::OK,
        [
            (axum::http::header::CONTENT_TYPE, "audio/midi"),
            (axum::http::header::CONTENT_DISPOSITION, "attachment; filename=\"rgw_mood.mid\""),
        ],
        axum::body::Bytes::from(midi),
    )
}

/// GET /music/prompt — the agent's mood as a music production brief
async fn music_prompt_endpoint(
    State(state): State<Arc<AppState>>,
) -> Json<serde_json::Value> {
    let sm = state.self_model.lock().await;
    let prompt = crate::music::emotion_to_prompt(&sm);
    let params = crate::music::emotion_to_music(&sm);
    Json(serde_json::json!({
        "prompt": prompt,
        "params": params,
    }))
}

/// POST /music/generate — retired. MusicGen's pretrained weights are
/// CC-BY-NC-4.0, so nothing is downloaded or run; the caller is pointed at
/// the local renderer. A refusal is not an experience: affect is untouched.
async fn music_generate_endpoint() -> (StatusCode, Json<serde_json::Value>) {
    let error = crate::music::generate_musicgen("", 0).await.err().unwrap_or_default();
    (StatusCode::GONE, Json(serde_json::json!({ "error": error, "alternative": "POST /music/render" })))
}

/// What to compose from. Everything is optional: without a frame the current
/// affect (and, in observe mode, latent trajectory) is used; without composer
/// state a fresh one is seeded with `seed` (0 by default), so an identical
/// request replays identical bytes.
#[derive(Deserialize, Default)]
struct ComposeRequest {
    #[serde(default)]
    frame: Option<crate::expression::ExpressionFrame>,
    /// State returned by an earlier call, to continue the same piece.
    #[serde(default)]
    composer: Option<crate::music::ComposerState>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    bars: Option<u16>,
    #[serde(default)]
    sample_rate: Option<u32>,
}

const DEFAULT_RENDER_BARS: u16 = 8;
const DEFAULT_RENDER_SAMPLE_RATE: u32 = 44_100;

async fn request_frame(state: &AppState, frame: Option<crate::expression::ExpressionFrame>) -> crate::expression::ExpressionFrame {
    match frame {
        Some(frame) => frame.sanitized(),
        // Read under the lock, never written.
        None => crate::expression::current_frame(&*state.self_model.lock().await),
    }
}

/// Compose within the admission limit on music length (`RGW_MAX_MUSIC_SECONDS`),
/// capped further by [`crate::music::MAX_WAV_SECONDS`] when synthesizing PCM.
///
/// Only whole bars are composed, as many as fit in the effective ceiling once
/// rendered (release tail included), so the returned composer state is exactly
/// the state after what is rendered. When not even one bar fits at the frame's
/// tempo the request is refused with 400 and nothing is composed: a cut-off
/// bar would leave the state ahead of the audio.
fn compose(
    limits: &crate::admission::Limits,
    frame: &crate::expression::ExpressionFrame,
    req: ComposeRequest,
    wav: bool,
) -> Result<(crate::music::Composition, crate::music::ComposerState), StatusCode> {
    let frame = frame.sanitized();
    let tempo = crate::music::affect_to_music(frame.valence, frame.arousal, frame.energy).tempo_bpm;
    let max_seconds = if wav {
        (limits.music_seconds as f64).min(crate::music::MAX_WAV_SECONDS as f64)
    } else {
        limits.music_seconds as f64
    };
    let most = crate::music::bars_within(tempo, max_seconds);
    if most == 0 {
        return Err(StatusCode::BAD_REQUEST);
    }
    let mut composer = req.composer.unwrap_or_else(|| crate::music::ComposerState::new(req.seed.unwrap_or(0)));
    let composition = crate::music::compose_from_frame(&mut composer, &frame, req.bars.unwrap_or(DEFAULT_RENDER_BARS).clamp(1, most));
    Ok((composition, composer))
}

/// Synthesis is CPU work: keep it off the reactor. The PCM is never longer
/// than `RGW_MAX_MUSIC_SECONDS`, whatever the score says.
async fn synthesize(
    limits: &crate::admission::Limits,
    composition: crate::music::Composition,
    sample_rate: Option<u32>,
) -> Result<Vec<u8>, StatusCode> {
    let rate = sample_rate.unwrap_or(DEFAULT_RENDER_SAMPLE_RATE);
    let max_seconds = limits.music_seconds as f64;
    tokio::task::spawn_blocking(move || crate::music::render_wav_within(&composition, rate, max_seconds))
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

/// POST /music/render — local PCM synthesis, pure Rust, no model. Returns
/// `audio/wav`; the composer state to continue from is in `X-RGW-Composer-State`.
async fn music_render_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ComposeRequest>,
) -> Result<Response, StatusCode> {
    let frame = request_frame(&state, req.frame).await;
    let sample_rate = req.sample_rate;
    let (composition, composer) = compose(&state.admission.limits, &frame, req, true)?;
    let mut response = wav_response(synthesize(&state.admission.limits, composition, sample_rate).await?);
    if let Ok(value) = serde_json::to_string(&composer).unwrap_or_default().parse() {
        response.headers_mut().insert("x-rgw-composer-state", value);
    }
    Ok(response)
}

#[derive(Deserialize, Default, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum AudioFormat {
    #[default]
    None,
    Midi,
    Wav,
}

#[derive(Deserialize)]
struct ExpressionRequest {
    /// Who would hear it. Only utterances approved for exactly this scope are considered.
    #[serde(default)]
    listener_scope: String,
    #[serde(default)]
    candidates: Vec<crate::expression::Candidate>,
    #[serde(default)]
    relations: Vec<crate::expression::Relation>,
    /// Ask for one utterance in particular; refused if it is not admissible.
    #[serde(default)]
    utterance_id: Option<i64>,
    /// Render only: music to attach.
    #[serde(default)]
    audio: AudioFormat,
    /// Render only: also speak the utterance through the configured TTS.
    #[serde(default)]
    speak: bool,
    /// The situation within the listener scope (a time of day, a room).
    /// Learned preferences are kept and read per scope and context.
    #[serde(default)]
    context: String,
    /// What the listener asked for, in their own taught words: "Play
    /// aurora, calmer". Resolved against the vocabulary of `listener_scope`.
    #[serde(default)]
    cue_text: Option<String>,
    /// Also offer the utterances recorded for these nodes in
    /// `rgw_world_node_meta`. They pass the same gates as inline candidates.
    #[serde(default)]
    seed_node_ids: Vec<i32>,
    #[serde(flatten)]
    compose: ComposeRequest,
}

/// A taught label found in the cue text, and what it did to this expression.
#[derive(Serialize, Debug, Clone, PartialEq)]
struct AppliedCue {
    label: String,
    target: crate::learning::VocabTarget,
    /// `motif`, `prosody`, `utterance`, or `none` when it changed nothing.
    effect: &'static str,
}

#[derive(Serialize)]
struct ExpressionResponse {
    #[serde(flatten)]
    plan: crate::expression::ExpressionPlan,
    /// Candidates whose `listener_utility` came from learned preference.
    learned_utilities: usize,
    /// Present when the request carried a `cue_text`.
    #[serde(skip_serializing_if = "Option::is_none")]
    cues: Option<Vec<AppliedCue>>,
    /// The taught motif the music is composed from, when a cue named one.
    #[serde(skip_serializing_if = "Option::is_none")]
    motif: Option<i64>,
    jepa_mode: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    correlation_id: Option<uuid::Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    midi_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wav_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speech_wav_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speech_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    composer_state: Option<crate::music::ComposerState>,
    resources: crate::expression::ResourceMetrics,
}

const MAX_LISTENER_SCOPE_CHARS: usize = 128;

/// The sidecar namespace of this instance (`RGW_JEPA_PERSONA_KEY`).
pub(crate) fn persona_key() -> String {
    crate::sandbox::persona_key_from_env()
}

/// An expression as decided, with what learning contributed to the decision.
struct PlannedExpression {
    plan: crate::expression::ExpressionPlan,
    learned_utilities: usize,
    cues: Option<Vec<AppliedCue>>,
    motif: Option<i64>,
}

/// Decide what to express. This is where learned state reaches a choice:
///
///   * a candidate without an explicit `listener_utility` gets the utility
///     this listener's feedback gave it in this context, so preference
///     changes the ranking (never the gates: approval and scope come first);
///   * a `cue_text` is resolved against the listener's taught vocabulary. A
///     node label asks for the utterance grounded in that node, softly: if
///     it is not admissible the ordinary ranking stands. A delivery
///     adjustment changes the prosody. A motif is reported for the composer.
///
/// Reads the learning engine and, for `seed_node_ids`, the node metadata
/// table. Writes nothing.
async fn expression_plan(state: &AppState, req: &mut ExpressionRequest) -> Result<PlannedExpression, StatusCode> {
    use crate::expression::{ExpressionStatus, MAX_CANDIDATES};
    use crate::learning::{MAX_CONTEXT_CHARS, MAX_RESOLVE_CHARS, VocabTarget};
    // Sizes first, from lengths alone: nothing is loaded, ranked, composed or
    // cloned for a request with too many candidates, relations or provenance ids.
    if req.listener_scope.contains('\0') || req.context.contains('\0')
        || req.listener_scope.chars().count() > MAX_LISTENER_SCOPE_CHARS
        || req.context.chars().count() > MAX_CONTEXT_CHARS
        || req.cue_text.as_ref().is_some_and(|cue| cue.chars().count() > MAX_RESOLVE_CHARS)
        || req.seed_node_ids.len() > MAX_CANDIDATES
        || crate::expression::check_bounds(&req.candidates, &req.relations).is_err()
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    if !req.seed_node_ids.is_empty() {
        let stored = db::load_utterance_candidates(&state.pool, &persona_key(), &req.seed_node_ids).await.map_err(|error| {
            tracing::warn!(%error, "utterance candidates unavailable");
            StatusCode::SERVICE_UNAVAILABLE
        })?;
        req.candidates.extend(stored);
        if crate::expression::check_bounds(&req.candidates, &req.relations).is_err() {
            return Err(StatusCode::BAD_REQUEST);
        }
    }
    let (learned_utilities, taught) = {
        let learning = learning(state);
        let filled = learning.fill_listener_utilities(&req.listener_scope, &req.context, &mut req.candidates);
        let taught: Option<Vec<crate::learning::VocabEntry>> =
            req.cue_text.as_deref().map(|cue| learning.resolve_all(&req.listener_scope, cue).into_iter().cloned().collect());
        (filled, taught)
    };
    let frame = request_frame(state, req.compose.frame).await;

    // An explicit utterance_id is a demand and may be refused. A cue is a
    // wish: it is tried, and dropped if the gates do not admit it.
    let wished = taught.iter().flatten().find_map(|entry| match entry.current.target {
        VocabTarget::Node(node) => req.candidates.iter().find(|c| c.utterance.source_nodes.contains(&node)).map(|c| c.utterance.id),
        _ => None,
    });
    let mut plan = crate::expression::plan(frame, &req.candidates, &req.relations, &req.listener_scope, req.utterance_id.or(wished));
    let mut wish_granted = req.utterance_id.is_none() && wished.is_some();
    if wish_granted && plan.status == ExpressionStatus::Refused {
        plan = crate::expression::plan(frame, &req.candidates, &req.relations, &req.listener_scope, None);
        wish_granted = false;
    }

    let mut motif = None;
    let cues = taught.map(|entries| {
        entries
            .into_iter()
            .map(|entry| {
                let effect = match entry.current.target {
                    VocabTarget::Motif(id) if motif.is_none() => {
                        motif = Some(id);
                        "motif"
                    }
                    VocabTarget::ProsodyAdjust { delta_tempo, delta_velocity } => {
                        plan.prosody = plan.prosody.adjusted(delta_tempo, delta_velocity);
                        "prosody"
                    }
                    VocabTarget::Node(node) if wish_granted && plan.utterance.source_nodes.contains(&node) => "utterance",
                    _ => "none",
                };
                AppliedCue { label: entry.label, target: entry.current.target, effect }
            })
            .collect()
    });
    Ok(PlannedExpression { plan, learned_utilities, cues, motif })
}

fn jepa_mode() -> &'static str {
    crate::predictor::engine().map_or("off", |engine| engine.mode().as_str())
}

/// POST /expression/preview — what would be expressed, and how. Renders
/// nothing and changes nothing: no learning, no affect, no write. It reads
/// what was learned (preferences, taught vocabulary) and, when asked for
/// `seed_node_ids`, the node metadata table.
async fn expression_preview_endpoint(
    State(state): State<Arc<AppState>>,
    Json(mut req): Json<ExpressionRequest>,
) -> Result<Json<ExpressionResponse>, StatusCode> {
    let started = Instant::now();
    let PlannedExpression { plan, learned_utilities, cues, motif } = expression_plan(&state, &mut req).await?;
    Ok(Json(ExpressionResponse {
        plan,
        learned_utilities,
        cues,
        motif,
        jepa_mode: jepa_mode(),
        correlation_id: None,
        midi_base64: None,
        wav_base64: None,
        speech_wav_base64: None,
        speech_error: None,
        composer_state: None,
        resources: crate::expression::ResourceMetrics::since(started, 0, 0),
    }))
}

/// POST /expression/render — render an expression under a correlation id.
/// Speech is produced only for an utterance that passed approval and scope;
/// a refused request gets 403 and no audio at all. Music carries no facts and
/// accompanies silence as well.
///
/// Rendering proves nothing about a listener, so nothing is learned here.
/// What was rendered is remembered, though: the server records the id with
/// the expression, the listener, the context and the latent state of the
/// moment, so that later feedback naming the id is attributed from the
/// server's own record and not from the reporter's account of it.
async fn expression_render_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ExpressionRequest>,
) -> Result<(StatusCode, Json<ExpressionResponse>), StatusCode> {
    render_expression(&state, crate::predictor::engine(), req).await
}

/// The latent state an expression was chosen in, with the revision of the
/// projection it belongs to: where the trajectory currently is, or failing
/// that where the nodes being spoken about lie. `(None, None)` without a
/// fitted projection.
fn render_state(engine: Option<&Arc<crate::predictor::Engine>>, source_nodes: &[i32]) -> (Option<crate::predictor::Latent>, Option<i64>) {
    let Some(engine) = engine else { return (None, None) };
    let model = engine.model();
    let Some(revision) = model.projection().map(|projection| projection.revision()) else { return (None, None) };
    let state = engine
        .trajectory_observation()
        .filter(|observation| observation.revision == revision)
        .and_then(|observation| observation.states.last().copied())
        .or_else(|| model.encode_path(source_nodes))
        .filter(crate::reasoning::valid_latent);
    (state, Some(revision))
}

async fn render_expression(
    state: &AppState,
    engine: Option<Arc<crate::predictor::Engine>>,
    mut req: ExpressionRequest,
) -> Result<(StatusCode, Json<ExpressionResponse>), StatusCode> {
    use crate::expression::{ExpressionStatus, ResourceMetrics, base64, speakable};
    let started = Instant::now();
    let PlannedExpression { plan, learned_utilities, cues, motif } = expression_plan(state, &mut req).await?;
    if learning(state).learning_save_blocked() {
        return Err(StatusCode::SERVICE_UNAVAILABLE);
    }
    let correlation_id = uuid::Uuid::new_v4();
    let mut response = ExpressionResponse {
        learned_utilities,
        cues,
        motif,
        jepa_mode: jepa_mode(),
        correlation_id: Some(correlation_id),
        midi_base64: None,
        wav_base64: None,
        speech_wav_base64: None,
        speech_error: None,
        composer_state: None,
        resources: ResourceMetrics::since(started, 0, 0),
        plan,
    };
    if response.plan.status == ExpressionStatus::Refused {
        // Nothing was expressed, so there is nothing to attribute feedback to.
        return Ok((StatusCode::FORBIDDEN, Json(response)));
    }
    let (state_latent, projection_revision) = render_state(engine.as_ref(), &response.plan.utterance.source_nodes);
    let rendered = crate::learning::RenderedExpression {
        correlation_id,
        expression_id: response.plan.utterance.id,
        listener_scope: req.listener_scope.clone(),
        context: req.context.clone(),
        state_latent,
        projection_revision,
        affect: response.plan.affect(),
        action_features: response.plan.action_features().to_vec(),
        rendered_at: chrono::Utc::now(),
    };
    // A taught motif is the composer's seed: the same label, the same motif.
    if let Some(motif) = response.motif {
        req.compose.seed = Some(motif as u64);
        if let Some(composer) = req.compose.composer.as_mut() {
            composer.motif.clear();
            composer.seed = motif as u64;
        }
    }
    let (mut midi_bytes, mut wav_bytes) = (0, 0);
    if req.audio != AudioFormat::None {
        let sample_rate = req.compose.sample_rate;
        let (composition, composer) = compose(
            &state.admission.limits,
            &response.plan.frame,
            std::mem::take(&mut req.compose),
            req.audio == AudioFormat::Wav,
        )?;
        response.composer_state = Some(composer);
        if req.audio == AudioFormat::Midi {
            let midi = composition.to_midi();
            midi_bytes = midi.len();
            response.midi_base64 = Some(base64(&midi));
        } else {
            let wav = synthesize(&state.admission.limits, composition, sample_rate).await?;
            wav_bytes = wav.len();
            response.wav_base64 = Some(base64(&wav));
        }
    }
    // The gate is checked again here, at the last step before a voice.
    if req.speak && response.plan.status == ExpressionStatus::Approved
        && speakable(&response.plan.utterance, &req.listener_scope) {
        let config = crate::speech::SpeechConfig::from_env();
        match crate::speech::speak(&response.plan.utterance.text, &config, Some(&response.plan.prosody)).await {
            Ok(audio) => {
                wav_bytes += audio.len();
                response.speech_wav_base64 = Some(base64(&audio));
            }
            Err(error) => response.speech_error = Some(error),
        }
    }
    let mut learner = learning(state);
    if learner.learning_save_blocked() {
        return Err(StatusCode::SERVICE_UNAVAILABLE);
    }
    if let Err(error) = learner.record_rendered(rendered) {
        // Every field was bounded above, so this is a bug, not a bad request.
        tracing::error!(%error, "rendering could not be recorded for attribution");
        return Err(StatusCode::INTERNAL_SERVER_ERROR);
    }
    response.resources = ResourceMetrics::since(started, midi_bytes, wav_bytes);
    Ok((StatusCode::OK, Json(response)))
}

// ── Reasoning and learning ─────────────────────────────────────────────────

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictorPlanRequest {
    #[serde(alias = "start", alias = "start_id")]
    start_node_id: i32,
    #[serde(alias = "goal", alias = "goal_id")]
    goal_node_id: i32,
    horizon: Option<usize>,
    beam_width: Option<usize>,
    top_k: Option<usize>,
    allowed_relations: Option<Vec<String>>,
}

async fn predictor_plan_endpoint(
    State(state): State<Arc<AppState>>, Json(req): Json<PredictorPlanRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    predictor_preview(&state.pool, crate::predictor::engine(), req).await
}

fn predictor_status(mut status: serde_json::Value) -> Json<serde_json::Value> {
    if status["mode"] == "off" { status["effective_mode"] = "off".into(); }
    Json(status)
}

fn plan_response(
    mode: crate::predictor::JepaMode, skilled: bool,
    trajectories: Vec<crate::predictor::PlannedTrajectory>, reason: Option<&str>, latency_us: u128,
) -> Json<serde_json::Value> {
    let effective = mode.effective(skilled);
    Json(serde_json::json!({
            "mode": mode, "effective_mode": effective, "skilled": skilled,
            "trajectories": trajectories, "reason": reason, "latency_us": latency_us,
            "nearest_scope": "visible_start_goal_neighborhood",
            "weights": crate::predictor::PLAN_WEIGHTS
        }))
}

async fn predictor_preview(
    pool: &PgPool, engine: Option<Arc<crate::predictor::Engine>>, req: PredictorPlanRequest,
) -> Result<Json<serde_json::Value>, ApiError> {
    use crate::predictor::{JepaMode, MAX_RELATIONS};
    let now = Instant::now();
    let mode = engine.as_ref().map_or(JepaMode::Off, |e| e.mode());
    let model = engine.as_ref().map(|e| e.model());
    let skilled = model.as_ref().is_some_and(|m| m.skill().skilled);
    let effective = mode.effective(skilled);
    let response = |trajectories: Vec<crate::predictor::PlannedTrajectory>, reason: Option<&str>| {
        plan_response(mode, skilled, trajectories, reason, now.elapsed().as_micros())
    };
    if effective != JepaMode::Plan {
        return Ok(response(vec![], Some(if mode == JepaMode::Plan { "structural_model_unskilled" } else { "planning_disabled" })));
    }
    let model = model.unwrap();
    let (start, goal) = (req.start_node_id, req.goal_node_id);
    let (horizon, width) = (req.horizon.unwrap_or(3), req.beam_width.unwrap_or(3));
    let k = req.top_k.unwrap_or(width);
    if !(1..=5).contains(&horizon) || !(1..=5).contains(&width) || !(1..=width).contains(&k)
        || req.allowed_relations.as_ref().is_some_and(|a| a.is_empty() || a.len() > MAX_RELATIONS
            || a.iter().any(|name| model.relation_named(name).is_none())) {
        return Err(api_error(StatusCode::BAD_REQUEST, "invalid planning bounds or relations"));
    }
    let seeds = model.plan_seeds(start, goal);
    let loaded = db::load_reasoning_graph_for_nodes(pool, &persona_key(), &seeds, DEFAULT_REASONING_HOPS)
        .await.map_err(|_| api_error(StatusCode::SERVICE_UNAVAILABLE, RequestError::GraphUnavailable))?;
    if loaded.truncated {
        return Ok(response(vec![], Some("incomplete_reasoning_graph")));
    }
    let mut paths = model.plan_trajectory(start, goal, horizon, width, req.allowed_relations.as_deref(), &loaded.graph);
    paths.truncate(k);
    let reason = paths.is_empty().then_some("no_visible_supported_path");
    Ok(response(paths, reason))
}

type ApiError = (StatusCode, Json<serde_json::Value>);

fn api_error(status: StatusCode, error: impl std::fmt::Display + Serialize) -> ApiError {
    (status, Json(serde_json::json!({ "error": error.to_string(), "reason": error })))
}

/// Never held across an await. A panic while it was held leaves bounded,
/// finite state behind, so a poisoned lock is still usable.
fn learning(state: &AppState) -> std::sync::MutexGuard<'_, crate::learning::LearningEngine> {
    state.learning.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Where the graph of a reasoning request comes from: inline, or loaded.
#[derive(Deserialize, Default)]
struct GraphSource {
    /// Inline graph, as top-level `nodes` and `edges`...
    #[serde(default)]
    nodes: Vec<crate::reasoning::FactNode>,
    #[serde(default)]
    edges: Vec<crate::reasoning::CausalEdge>,
    /// ...or as one `graph` object.
    #[serde(default)]
    graph: Option<crate::reasoning::ReasoningGraph>,
    /// Instead of an inline graph: load the typed neighbourhood of these
    /// nodes from the database (`memory_vectors`, `memory_edges`, and
    /// statuses from `rgw_world_node_meta`).
    #[serde(default)]
    seed_node_ids: Option<Vec<i32>>,
    /// How far to follow causal edges from the seeds (default 2).
    #[serde(default)]
    max_hops: Option<u32>,
}

/// Why a reasoning or feedback request was refused before any work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum RequestError {
    /// Both an inline graph and `seed_node_ids` were given.
    AmbiguousGraph,
    TooManySeeds { limit: usize },
    GraphUnavailable,
    /// The loaded neighbourhood hit a size limit, so a blocker may be
    /// missing from it: nothing is planned from an incomplete graph.
    GraphTruncated,
    MissingLatent { field: &'static str },
    /// `state_nodes` / `goal_nodes` need a fitted latent model that knows them.
    UnknownLatentNodes { field: &'static str },
    TooManyLatentNodes { field: &'static str, limit: usize },
    ReplyTooLong { limit: usize },
    /// `reply_text` can only be attributed to an expression this server rendered.
    UnknownCorrelationId,
    MissingExpressionId,
    AttributionMismatch,
    ProjectionReplacementForbidden,
    LearningUnavailable,
    TooMany { field: &'static str, limit: usize },
    /// `commit` needs `RGW_GOALS_ENABLED`.
    GoalsDisabled,
    /// Staging and validation need `RGW_SANDBOX_ENABLED`.
    SandboxDisabled,
    SandboxUnavailable,
}

impl std::fmt::Display for RequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AmbiguousGraph => write!(f, "give either an inline graph or seed_node_ids, not both"),
            Self::TooManySeeds { limit } => write!(f, "more than {limit} seed_node_ids"),
            Self::GraphUnavailable => write!(f, "the graph could not be loaded"),
            Self::GraphTruncated => write!(f, "the loaded graph hit a size limit and is incomplete; use fewer seeds or hops"),
            Self::MissingLatent { field } => write!(f, "{field} is required, as a latent or as node ids"),
            Self::UnknownLatentNodes { field } => write!(f, "{field} needs a fitted latent model that knows at least one of the nodes"),
            Self::TooManyLatentNodes { field, limit } => write!(f, "{field} names more than {limit} nodes"),
            Self::ReplyTooLong { limit } => write!(f, "reply_text is longer than {limit} characters"),
            Self::UnknownCorrelationId => write!(f, "reply_text needs the correlation_id of an expression this server rendered"),
            Self::AttributionMismatch => write!(f, "feedback identifiers do not match the rendering"),
            Self::ProjectionReplacementForbidden => write!(f, "feedback cannot replace a projection"),
            Self::LearningUnavailable => write!(f, "learning persistence is blocked"),
            Self::TooMany { field, limit } => write!(f, "{field} holds more than {limit} entries"),
            Self::GoalsDisabled => write!(f, "the goal queue is read-only: set RGW_GOALS_ENABLED to commit, or omit commit to preview"),
            Self::SandboxDisabled => write!(f, "the sandbox is disabled: set RGW_SANDBOX_ENABLED to stage or validate"),
            Self::SandboxUnavailable => write!(f, "the sandbox could not be read or written"),
            Self::MissingExpressionId => write!(f, "expression_id is required when correlation_id is not one this server rendered"),
        }
    }
}

const DEFAULT_REASONING_HOPS: u32 = 2;

/// The graph a request reasons over, whether it was loaded from the
/// database, and whether loading cut it short. Bounded before any work.
async fn request_graph(state: &AppState, source: GraphSource) -> Result<(crate::reasoning::ReasoningGraph, bool, bool), ApiError> {
    use crate::reasoning::{MAX_REASONING_NODES, ReasoningGraph};
    let inline = !source.nodes.is_empty() || !source.edges.is_empty() || source.graph.is_some();
    let Some(seeds) = source.seed_node_ids else {
        if source.graph.is_some() && (!source.nodes.is_empty() || !source.edges.is_empty()) {
            return Err(api_error(StatusCode::BAD_REQUEST, RequestError::AmbiguousGraph));
        }
        let graph = source.graph.unwrap_or(ReasoningGraph { nodes: source.nodes, edges: source.edges });
        graph.validate().map_err(|error| api_error(StatusCode::BAD_REQUEST, error))?;
        return Ok((graph, false, false));
    };
    if inline {
        return Err(api_error(StatusCode::BAD_REQUEST, RequestError::AmbiguousGraph));
    }
    if seeds.len() > MAX_REASONING_NODES {
        return Err(api_error(StatusCode::BAD_REQUEST, RequestError::TooManySeeds { limit: MAX_REASONING_NODES }));
    }
    let hops = source.max_hops.unwrap_or(DEFAULT_REASONING_HOPS);
    let loaded = db::load_reasoning_graph_for_nodes(&state.pool, &persona_key(), &seeds, hops).await.map_err(|error| {
        // Database errors are logged, not echoed.
        tracing::warn!(%error, "reasoning graph unavailable");
        api_error(StatusCode::SERVICE_UNAVAILABLE, RequestError::GraphUnavailable)
    })?;
    loaded.graph.validate().map_err(|error| api_error(StatusCode::BAD_REQUEST, error))?;
    Ok((loaded.graph, true, loaded.truncated))
}

/// POST /reasoning/evaluate — deduce over a typed graph of facts. The graph
/// comes with the request, or is loaded from the database for
/// `seed_node_ids`; either way it is bounded before anything is evaluated
/// (400). Changes nothing: no write, no learning, no affect.
///
/// A loaded graph is returned with the report, because proofs cite edges by
/// their position in it.
async fn reasoning_evaluate_endpoint(
    State(state): State<Arc<AppState>>,
    Json(source): Json<GraphSource>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let started = Instant::now();
    let (graph, loaded, truncated) = request_graph(&state, source).await?;
    let report = crate::reasoning::evaluate_graph(&graph);
    let mut body = serde_json::json!({
        "report": report,
        "resources": crate::expression::ResourceMetrics::since(started, 0, 0),
    });
    if loaded {
        body["graph"] = serde_json::json!(graph);
        body["graph_truncated"] = truncated.into();
    }
    Ok(Json(body))
}

/// Most node ids `state_nodes` or `goal_nodes` may name.
const MAX_LATENT_NODES: usize = 32;

#[derive(Deserialize)]
struct PlanRequest {
    #[serde(flatten)]
    source: GraphSource,
    /// Current latent state and the state to move toward. Each is given
    /// either as a latent, or as node ids the live latent model encodes
    /// (`state_nodes`, `goal_nodes`): a caller without access to the
    /// projection cannot produce a latent, but it knows which nodes it means.
    #[serde(default)]
    state: Option<crate::predictor::Latent>,
    #[serde(default)]
    goal: Option<crate::predictor::Latent>,
    #[serde(default)]
    state_nodes: Vec<i32>,
    #[serde(default)]
    goal_nodes: Vec<i32>,
    #[serde(default)]
    actions: Vec<crate::reasoning::PlanAction>,
    #[serde(default)]
    horizon: Option<usize>,
    #[serde(default)]
    beam_width: Option<usize>,
    #[serde(default)]
    utility_weight: Option<f32>,
    /// Whose learned preferences fill a missing action `utility`.
    #[serde(default)]
    listener_scope: String,
    #[serde(default)]
    context: String,
}

/// POST /reasoning/plan — deduce, prune every action the deduction rules
/// out, then rank what is left by progress toward the goal. Planning is not
/// acting: nothing is executed, stored or learned.
///
/// Two kinds of learned state are read here. An action without a `utility`
/// that names an `expression_id` gets the preference this listener's
/// feedback gave that expression. And while observe or plan mode has a
/// model that showed skill, an action that names a `relation` moves the
/// state the way that model predicts; otherwise, and for every other
/// action, the effect is the action's own `delta`.
async fn reasoning_plan_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PlanRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    plan_request(&state, crate::predictor::engine(), req).await
}

async fn plan_request(
    state: &AppState,
    engine: Option<Arc<crate::predictor::Engine>>,
    mut req: PlanRequest,
) -> Result<Json<serde_json::Value>, ApiError> {
    use crate::predictor::{JepaMode, Latent, ModelKind};
    use crate::reasoning::{MAX_PLAN_ACTIONS, PlanAction, PlanConfig, PlanError};
    let started = Instant::now();
    let refuse = |error: RequestError| api_error(StatusCode::BAD_REQUEST, error);
    if req.actions.len() > MAX_PLAN_ACTIONS {
        return Err(api_error(StatusCode::BAD_REQUEST, PlanError::TooManyActions { limit: MAX_PLAN_ACTIONS }));
    }
    if req.listener_scope.chars().count() > crate::learning::MAX_CONTEXT_CHARS || req.context.chars().count() > crate::learning::MAX_CONTEXT_CHARS {
        return Err(api_error(StatusCode::BAD_REQUEST, crate::learning::LearnError::InvalidContext { limit: crate::learning::MAX_CONTEXT_CHARS }));
    }
    for (field, nodes) in [("state_nodes", &req.state_nodes), ("goal_nodes", &req.goal_nodes)] {
        if nodes.len() > MAX_LATENT_NODES {
            return Err(refuse(RequestError::TooManyLatentNodes { field, limit: MAX_LATENT_NODES }));
        }
    }
    // One snapshot of the model for the whole request.
    let model = engine.as_ref().filter(|engine| engine.mode() != JepaMode::Off).map(|engine| engine.model());
    let latent = |given: Option<Latent>, nodes: &[i32], field: &'static str, nodes_field: &'static str| match given {
        Some(z) => Ok(z),
        None if nodes.is_empty() => Err(refuse(RequestError::MissingLatent { field })),
        None => model.as_ref().and_then(|m| m.encode_path(nodes)).ok_or_else(|| refuse(RequestError::UnknownLatentNodes { field: nodes_field })),
    };
    let z_state = latent(req.state, &req.state_nodes, "state", "state_nodes")?;
    let z_goal = latent(req.goal, &req.goal_nodes, "goal", "goal_nodes")?;

    let (graph, loaded, truncated) = request_graph(state, std::mem::take(&mut req.source)).await?;
    if truncated {
        return Err(refuse(RequestError::GraphTruncated));
    }
    let report = crate::reasoning::evaluate_graph(&graph);
    let defaults = PlanConfig::default();
    let config = PlanConfig {
        horizon: req.horizon.unwrap_or(defaults.horizon),
        beam_width: req.beam_width.unwrap_or(defaults.beam_width),
        utility_weight: req.utility_weight.unwrap_or(defaults.utility_weight),
    };
    let learned_utilities = learning(state).fill_action_utilities(&req.listener_scope, &req.context, &mut req.actions);

    // The live transition model, only once it has shown skill. A gated model
    // predicts "no change", which would silently replace every delta.
    let skilled = model.filter(|m| m.skill().skilled && m.kind() != ModelKind::Copy);
    let relations: std::collections::HashMap<&str, usize> = skilled
        .iter()
        .flat_map(|m| req.actions.iter().filter_map(move |a| Some((a.action_id.as_str(), m.relation_named(a.relation.as_deref()?)?))))
        .collect();
    let transition = |z: &Latent, action: &PlanAction| {
        let relation = *relations.get(action.action_id.as_str())?;
        skilled.as_ref().map(|m| m.predict(z, relation))
    };
    let plan = crate::reasoning::plan_with_model(&z_state, &z_goal, &req.actions, &report, config, &transition)
        // A deduction cut short cannot rule an action in: that is the graph's fault, not the server's.
        .map_err(|error| api_error(StatusCode::BAD_REQUEST, error))?;
    let transition_model = match skilled.as_ref().filter(|_| !relations.is_empty()).map(|m| m.kind()) {
        Some(ModelKind::Translation) => "translation",
        Some(ModelKind::Ridge) => "ridge",
        Some(ModelKind::ResidualMlp) => "residual_mlp",
        Some(ModelKind::FullSpaceResidualMlp) => "full_space_residual_mlp",
        _ => "delta",
    };
    let mut body = serde_json::json!({
        "best": plan.best,
        "ranked": plan.ranked,
        "pruned": plan.pruned,
        "initial_distance": plan.initial_distance,
        "report": report,
        "transition_model": transition_model,
        "predicted_actions": relations.len(),
        "learned_utilities": learned_utilities,
        "resources": crate::expression::ResourceMetrics::since(started, 0, 0),
    });
    if loaded {
        body["graph"] = serde_json::json!(graph);
    }
    Ok(Json(body))
}

// ── Intrinsic goals and the habit-or-plan gate ───────────────────

/// Never held across an await; see [`learning`].
fn goal_queue(state: &AppState) -> std::sync::MutexGuard<'_, crate::goals::GoalArbiter> {
    state.brain.goals.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// GET /goals/state — the queue of active goals, best first. Reads only.
async fn goals_state_endpoint(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let mut queue = goal_queue(&state).clone();
    queue.expire(crate::core::now());
    Json(serde_json::json!({
        "enabled": state.brain.goals_enabled(),
        "max_active_goals": crate::goals::MAX_ACTIVE_GOALS,
        "goals": queue.goals(),
        "completed_total": queue.completed_total(),
        "expired_total": queue.expired_total(),
        "llm_calls": 0,
    }))
}

#[derive(Deserialize)]
struct ArbitrateRequest {
    #[serde(flatten)]
    source: GraphSource,
    /// Nodes that are wanted. A blocked one becomes an unblocking goal.
    #[serde(default)]
    targets: Vec<i32>,
    /// Prediction error per region over two windows; only falling error
    /// (learning progress) makes a region worth exploring.
    #[serde(default)]
    learning_progress: Vec<crate::goals::LearningProgress>,
    /// Recent prediction error (surprise) in `0..=1`. Missing surprise requires deliberation.
    #[serde(default)]
    prediction_error: Option<f32>,
    /// What could be done. A habit is only ever one of these, and only one
    /// that is `approved` and legal under the deduction.
    #[serde(default)]
    actions: Vec<crate::reasoning::PlanAction>,
    /// Whose learned preferences a habit is read from.
    #[serde(default)]
    listener_scope: String,
    #[serde(default)]
    context: String,
    #[serde(default)]
    config: Option<crate::goals::GoalConfig>,
    #[serde(default)]
    thresholds: Option<crate::goals::GateThresholds>,
    /// `false` (the default) previews: the queue is not changed. `true`
    /// takes the observation into the queue, and needs `RGW_GOALS_ENABLED`.
    #[serde(default)]
    commit: bool,
}

/// POST /goals/arbitrate — what the four drives want now, and whether the
/// learned habit may go ahead or the situation needs a deliberate plan.
///
/// The observation is the graph of the request (inline or loaded, as for
/// `/reasoning/evaluate`), deduced with multi-hop consequences, together
/// with the self-model's energy, friction and open questions. No model is
/// called, and nothing is executed, rendered, approved or stored: the
/// answer is a recommendation. A habit is chosen only among the request's
/// approved, legal actions, from what `listener_scope` taught in `context`.
///
/// By default this is a preview and changes nothing at all. With
/// `"commit": true` the goal queue (in memory) takes the observation in;
/// that needs `RGW_GOALS_ENABLED` and is refused (409) without it.
async fn goals_arbitrate_endpoint(
    State(state): State<Arc<AppState>>,
    Json(mut req): Json<ArbitrateRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    use crate::goals::{GateSignals, MAX_GOAL_TARGETS, MAX_PROGRESS_REGIONS, Observation};
    let started = Instant::now();
    let refuse = |error: RequestError| api_error(StatusCode::BAD_REQUEST, error);
    for (field, len, limit) in [
        ("targets", req.targets.len(), MAX_GOAL_TARGETS),
        ("learning_progress", req.learning_progress.len(), MAX_PROGRESS_REGIONS),
        ("actions", req.actions.len(), crate::reasoning::MAX_PLAN_ACTIONS),
    ] {
        if len > limit {
            return Err(refuse(RequestError::TooMany { field, limit }));
        }
    }
    if req.listener_scope.chars().count() > crate::learning::MAX_CONTEXT_CHARS || req.context.chars().count() > crate::learning::MAX_CONTEXT_CHARS {
        return Err(api_error(StatusCode::BAD_REQUEST, crate::learning::LearnError::InvalidContext { limit: crate::learning::MAX_CONTEXT_CHARS }));
    }
    if req.commit && !state.brain.goals_enabled() {
        return Err(api_error(StatusCode::CONFLICT, RequestError::GoalsDisabled));
    }

    let (graph, loaded, truncated) = request_graph(&state, std::mem::take(&mut req.source)).await?;
    if truncated {
        return Err(refuse(RequestError::GraphTruncated));
    }
    let report = crate::reasoning::deduce(&graph);
    let (energy, friction, open_questions) = {
        let model = state.self_model.lock().await;
        (model.energy, crate::goals::friction_of(&model.wounds), model.open_questions.clone())
    };
    let obs = Observation {
        graph: Some(&graph),
        report: Some(&report),
        targets: &req.targets,
        open_questions: &open_questions,
        learning_progress: &req.learning_progress,
        energy,
        friction,
        now_secs: crate::core::now(),
    };
    let signals = GateSignals::from_observation(&obs, req.prediction_error);
    let habit = crate::goals::habit_candidate(
        learning(&state).bandit(),
        &crate::learning::preference_context(&req.listener_scope, &req.context),
        &req.actions,
        &report,
    );
    let decision = crate::goals::arbitrate(&signals, habit, &req.thresholds.unwrap_or_default());
    let chains = crate::goals::unblocking_chains(&obs);
    let sub_goals = crate::goals::ordered_sub_goals(&chains);
    let config = req.config.unwrap_or_default();
    let (queue, update) = if req.commit {
        let mut queue = goal_queue(&state);
        let update = queue.observe(&obs, &config);
        (queue.clone(), update)
    } else {
        goal_queue(&state).preview(&obs, &config)
    };

    let mut body = serde_json::json!({
        "arbitration": decision,
        "signals": signals,
        "goals": queue.goals(),
        "top_goal": queue.top(),
        "update": update,
        "sub_goals": sub_goals,
        "chains": chains,
        "committed": req.commit,
        "energy": energy,
        "friction": friction,
        "report": report,
        "resources": crate::expression::ResourceMetrics::since(started, 0, 0),
    });
    if loaded {
        body["graph"] = serde_json::json!(graph);
    }
    Ok(Json(body))
}

// ── Sandbox: staged dreams, counterfactuals and hypotheses ───────

/// The `(persona_key, graph_key)` the sandbox of this instance is stored under.
async fn sandbox_namespace(state: &AppState) -> Result<(String, String), ApiError> {
    let scope = crate::predictor::GraphScope::from_env_value(std::env::var("RGW_JEPA_GRAPH_PERSONA").ok().as_deref());
    let graph_key = db::predictor_graph_key(&state.pool, &scope).await.map_err(sandbox_unavailable)?;
    Ok((persona_key(), graph_key))
}

fn sandbox_unavailable(error: sqlx::Error) -> ApiError {
    // Database errors are logged, not echoed.
    tracing::warn!(%error, "sandbox unavailable");
    api_error(StatusCode::SERVICE_UNAVAILABLE, RequestError::SandboxUnavailable)
}

fn sandbox_limits() -> serde_json::Value {
    serde_json::json!({
        "max_nodes": crate::sandbox::MAX_SANDBOX_NODES,
        "max_edges": crate::sandbox::MAX_SANDBOX_EDGES,
        "default_ttl_secs": crate::sandbox::DEFAULT_SANDBOX_TTL_SECS,
        "max_ttl_secs": crate::sandbox::MAX_SANDBOX_TTL_SECS,
    })
}

/// GET /sandbox/state — what is staged, promoted and rejected. Reads only,
/// and creates nothing: a database that never staged anything has no
/// sandbox tables and reports an empty sandbox.
async fn sandbox_state_endpoint(State(state): State<Arc<AppState>>) -> Result<Json<serde_json::Value>, ApiError> {
    let (persona_key, graph_key) = sandbox_namespace(&state).await?;
    let sandbox = db::load_sandbox(&state.pool, &persona_key, &graph_key).await.map_err(sandbox_unavailable)?;
    Ok(Json(serde_json::json!({
        "enabled": state.brain.sandbox_enabled(),
        "counts": sandbox.counts(),
        "nodes": sandbox.nodes(),
        "edges": sandbox.edges(),
        "limits": sandbox_limits(),
        "host_writes": 0,
    })))
}

#[derive(Deserialize)]
struct StageRequest {
    #[serde(default)]
    nodes: Vec<crate::sandbox::NodeCandidate>,
    #[serde(default)]
    edges: Vec<crate::sandbox::EdgeCandidate>,
}

/// Stage every candidate, or none: the first one the sandbox refuses undoes
/// the ones before it.
fn stage_all(
    sandbox: &mut crate::sandbox::SandboxGraph,
    nodes: &[crate::sandbox::NodeCandidate],
    edges: &[crate::sandbox::EdgeCandidate],
    now_secs: f64,
) -> Result<(Vec<i64>, Vec<i64>), crate::sandbox::SandboxError> {
    let before = sandbox.clone();
    let staged = (|| {
        let nodes = nodes.iter().map(|candidate| sandbox.stage_node(candidate.clone(), now_secs)).collect::<Result<Vec<_>, _>>()?;
        let edges = edges.iter().map(|candidate| sandbox.stage_edge(candidate.clone(), now_secs)).collect::<Result<Vec<_>, _>>()?;
        Ok((nodes, edges))
    })();
    if staged.is_err() {
        *sandbox = before;
    }
    staged
}

/// POST /sandbox/stage — put speculative nodes and edges in the sandbox, as
/// `hypothetical` entries with an expiry. All of the request is staged, or
/// none of it. Needs `RGW_SANDBOX_ENABLED` (409 without it).
///
/// The sandbox is two sidecar tables of RGW's own, created by the first
/// staging. Nothing here reads or writes `memory_vectors` or `memory_edges`.
async fn sandbox_stage_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<StageRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    use crate::sandbox::{MAX_SANDBOX_EDGES, MAX_SANDBOX_NODES, SandboxGraph};
    let refuse = |error: RequestError| api_error(StatusCode::BAD_REQUEST, error);
    if req.nodes.len() > MAX_SANDBOX_NODES {
        return Err(refuse(RequestError::TooMany { field: "nodes", limit: MAX_SANDBOX_NODES }));
    }
    if req.edges.len() > MAX_SANDBOX_EDGES {
        return Err(refuse(RequestError::TooMany { field: "edges", limit: MAX_SANDBOX_EDGES }));
    }
    let now_secs = crate::core::now();
    // Every candidate is checked against an empty sandbox first, so a
    // malformed request is refused before the database is asked anything.
    stage_all(&mut SandboxGraph::new(), &req.nodes, &req.edges, now_secs).map_err(|error| api_error(StatusCode::BAD_REQUEST, error))?;
    if !state.brain.sandbox_enabled() {
        return Err(api_error(StatusCode::CONFLICT, RequestError::SandboxDisabled));
    }
    let (persona_key, graph_key) = sandbox_namespace(&state).await?;
    let (staged, counts) = db::update_sandbox(&state.pool, &persona_key, &graph_key, |sandbox| {
        let staged = stage_all(sandbox, &req.nodes, &req.edges, now_secs);
        (staged, sandbox.counts())
    })
    .await
    .map_err(sandbox_unavailable)?;
    // Valid candidates, but no room left among live staged entries.
    let (nodes, edges) = staged.map_err(|error| api_error(StatusCode::CONFLICT, error))?;
    Ok(Json(serde_json::json!({
        "staged_nodes": nodes,
        "staged_edges": edges,
        "counts": counts,
        "host_writes": 0,
    })))
}

#[derive(Deserialize)]
struct ValidateRequest {
    /// The lived graph to validate against, inline or loaded.
    #[serde(flatten)]
    source: GraphSource,
    /// Nodes observed while awake. When given, an entry whose nodes are not
    /// among them is left staged.
    #[serde(default)]
    observed_nodes: Option<Vec<i32>>,
    #[serde(default)]
    gate: Option<crate::sandbox::PromotionGate>,
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    commit: bool,
}

/// Admin only. Inline graphs are previews. A commit always reloads lived
/// facts inside the transaction, regardless of the supplied preview.
async fn sandbox_validate_endpoint(
    State(state): State<Arc<AppState>>,
    Json(mut req): Json<ValidateRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    use crate::sandbox::MAX_SANDBOX_NODES;
    let started = Instant::now();
    let refuse = |error: RequestError| api_error(StatusCode::BAD_REQUEST, error);
    let observed_limit = crate::reasoning::MAX_REASONING_NODES + MAX_SANDBOX_NODES;
    if req.observed_nodes.as_ref().is_some_and(|nodes| nodes.len() > observed_limit) {
        return Err(refuse(RequestError::TooMany { field: "observed_nodes", limit: observed_limit }));
    }
    let gate = req.gate.unwrap_or_default();
    if !(0.0..=1.0).contains(&gate.min_coherence) || !gate.max_prediction_error.is_finite() || gate.max_prediction_error < 0.0 {
        return Err(api_error(StatusCode::BAD_REQUEST, crate::sandbox::SandboxError::InvalidCoherence));
    }
    if !state.brain.sandbox_enabled() {
        return Err(api_error(StatusCode::CONFLICT, RequestError::SandboxDisabled));
    }
    let commit = req.commit && !req.dry_run;
    let observed = req.observed_nodes.as_deref();
    let (persona_key, graph_key) = sandbox_namespace(&state).await?;
    let (promotion, counts) = if !commit && (req.source.graph.is_some() || req.source.seed_node_ids.is_some()
        || !req.source.nodes.is_empty() || !req.source.edges.is_empty()) {
        let (graph, _, truncated) = request_graph(&state, std::mem::take(&mut req.source)).await?;
        if truncated {
            return Err(refuse(RequestError::GraphTruncated));
        }
        let mut copy = db::load_sandbox(&state.pool, &persona_key, &graph_key).await.map_err(sandbox_unavailable)?;
        let batch = copy.validate_and_promote(&graph, &crate::reasoning::deduce(&graph), observed, &gate, crate::core::now());
        (batch, copy.counts())
    } else {
        db::wake_edges(&state.pool, &persona_key, &graph_key, observed, &gate, commit).await.map_err(sandbox_unavailable)?
    };
    Ok(Json(serde_json::json!({
        "promotion": promotion, "counts": counts, "dry_run": !commit,
        "promoted_to_memory": promotion.host_writes, "host_writes": promotion.host_writes,
        "resources": crate::expression::ResourceMetrics::since(started, 0, 0),
    })))
}

#[derive(Serialize)]
struct FeedbackResponse {
    #[serde(flatten)]
    receipt: crate::learning::OutcomeReceipt,
    /// Whether anything was learned from this outcome.
    update_applied: bool,
    /// Self-generated: counted as a diagnostic and kept away from learning.
    quarantined: bool,
    /// The expression, listener, context and state came from the server's
    /// record of the rendering, not from this request.
    attributed: bool,
    /// `reply_text` was embedded and projected into the latent space.
    reply_projected: bool,
    resources: crate::expression::ResourceMetrics,
}

/// Longest reply that is embedded.
const MAX_REPLY_CHARS: usize = 2000;

/// What a reporter observed after an expression.
///
/// For an expression this server rendered, four fields are the whole
/// report: `correlation_id`, `origin`, `feedback` and `reply_text`. The
/// rest is the server's: which expression it was, for whom, in which
/// context and latent state, under which projection. A reporter cannot
/// produce a latent and is not asked to.
///
/// The remaining fields describe an expression the server has no record of
/// (rendered elsewhere, or in a test). For a known rendering any supplied
/// identity fields must match, and the ledger supplies the action and state.
#[derive(Deserialize)]
struct FeedbackRequest {
    correlation_id: uuid::Uuid,
    origin: crate::learning::ObservationOrigin,
    #[serde(default)]
    feedback: Option<crate::learning::Feedback>,
    /// What the listener said in return. Embedded and projected here.
    #[serde(default)]
    reply_text: Option<String>,
    #[serde(default)]
    expression_id: Option<i64>,
    #[serde(default)]
    projection_revision: Option<i64>,
    #[serde(default)]
    action_features: Vec<f32>,
    #[serde(default)]
    source_nodes: Vec<i32>,
    /// An already projected observation, when there is no `reply_text`.
    #[serde(default)]
    observed_embedding: Option<Vec<f32>>,
    #[serde(default)]
    objective: crate::learning::Objective,
    #[serde(default)]
    state: Option<Vec<f32>>,
    #[serde(default)]
    previous_state: Option<Vec<f32>>,
    #[serde(default)]
    affect: [f32; crate::learning::AFFECT_DIM],
    #[serde(default)]
    listener_scope: Option<String>,
    #[serde(default)]
    context: Option<String>,
    /// Recognized only to reject legacy requests that attempt a reset.
    #[serde(default)]
    previous_projection_revision: Option<i64>,
}

/// POST /learning/feedback — report what followed an expression. The
/// prediction is scored before it is updated. An outcome the system produced
/// itself is answered with 200 and `quarantined`: it is counted, and it
/// changes no prediction, preference or vocabulary.
async fn learning_feedback_endpoint(
    State(state): State<Arc<AppState>>,
    Json(request): Json<FeedbackRequest>,
) -> Result<Json<FeedbackResponse>, ApiError> {
    record_feedback(&state, crate::predictor::engine(), request).await
}

async fn record_feedback(
    state: &AppState,
    engine: Option<Arc<crate::predictor::Engine>>,
    request: FeedbackRequest,
) -> Result<Json<FeedbackResponse>, ApiError> {
    use crate::learning::{Disposition, ExpressionOutcome, Objective};
    let started = Instant::now();
    if request.previous_projection_revision.is_some() {
        return Err(api_error(StatusCode::FORBIDDEN, RequestError::ProjectionReplacementForbidden));
    }
    let reply = request.reply_text.as_deref();
    if reply.is_some_and(|text| text.chars().count() > MAX_REPLY_CHARS) {
        return Err(api_error(StatusCode::BAD_REQUEST, RequestError::ReplyTooLong { limit: MAX_REPLY_CHARS }));
    }
    let reply = reply.map(str::trim).filter(|text| !text.is_empty());
    let rendered = {
        let learner = learning(state);
        if learner.learning_save_blocked() {
            return Err(api_error(StatusCode::SERVICE_UNAVAILABLE, RequestError::LearningUnavailable));
        }
        learner.rendered(request.correlation_id).cloned()
    };
    let active = engine.as_ref().and_then(|engine| engine.model().projection().map(|p| p.revision()));
    let mut reply_projected = false;
    let outcome = match &rendered {
        Some(rendered) => {
            if request.expression_id.is_some_and(|id| id != rendered.expression_id)
                || request.listener_scope.as_ref().is_some_and(|scope| scope != &rendered.listener_scope)
                || request.context.as_ref().is_some_and(|context| context != &rendered.context)
                || request.projection_revision.is_some_and(|r| Some(r) != rendered.projection_revision)
                || (reply.is_none() && request.observed_embedding.is_some()
                    && (request.projection_revision.is_none() || request.projection_revision != active))
            {
                return Err(api_error(StatusCode::CONFLICT, RequestError::AttributionMismatch));
            }
            let (observed, objective) = match reply {
                Some(text) => {
                    // Only worth embedding when there is a state to predict
                    // from, and only usable in that state's projection.
                    let projected = match (&engine, rendered.state_latent, rendered.projection_revision) {
                        (Some(engine), Some(_), Some(revision)) if active == Some(revision) => engine.project_text(text.to_string()).await,
                        _ => None,
                    };
                    let observed = projected.filter(|(z, revision)| rendered.projection_revision == Some(*revision) && crate::reasoning::valid_latent(z)).map(|(z, _)| z);
                    reply_projected = observed.is_some();
                    (observed, Objective::ListenerResponse)
                }
                None => {
                    let observed = request.observed_embedding.as_deref().map(<[f32]>::to_vec);
                    let observed = observed.map(|v| crate::predictor::Latent::try_from(v).map_err(|_| crate::learning::LearnError::InvalidVector { field: "observed_embedding" }));
                    (observed.transpose().map_err(|error| api_error(StatusCode::BAD_REQUEST, error))?, request.objective)
                }
            };
            rendered.outcome(request.origin, request.feedback, observed, objective)
        }
        None if reply.is_some() => return Err(api_error(StatusCode::NOT_FOUND, RequestError::UnknownCorrelationId)),
        None => {
            let expression_id = request.expression_id.ok_or_else(|| api_error(StatusCode::BAD_REQUEST, RequestError::MissingExpressionId))?;
            ExpressionOutcome {
                correlation_id: request.correlation_id,
                projection_revision: request.projection_revision.unwrap_or_default(),
                expression_id,
                action_features: request.action_features,
                source_nodes: request.source_nodes,
                origin: request.origin,
                observed_embedding: request.observed_embedding,
                feedback: request.feedback,
                objective: request.objective,
                state: request.state,
                previous_state: request.previous_state,
                affect: request.affect,
                listener_scope: request.listener_scope.unwrap_or_default(),
                context: request.context.unwrap_or_default(),
            }
        }
    };
    // Recheck after asynchronous inference. A refit must never roll back
    // the learner to the projection observed before the await.
    let mut learner = learning(state);
    if learner.learning_save_blocked() {
        return Err(api_error(StatusCode::SERVICE_UNAVAILABLE, RequestError::LearningUnavailable));
    }
    let active = engine.as_ref().and_then(|engine| engine.model().projection().map(|p| p.revision()));
    if rendered.as_ref() != learner.rendered(outcome.correlation_id)
        || (rendered.is_some() && outcome.observed_embedding.is_some() && active != Some(outcome.projection_revision))
    {
        return Err(api_error(StatusCode::CONFLICT, RequestError::AttributionMismatch));
    }
    // Even a caller that knows the new live revision cannot replace
    // previously learned heads through the unrendered compatibility path.
    if rendered.is_none() && outcome.state.is_some() && outcome.observed_embedding.is_some()
        && active == Some(outcome.projection_revision)
        && learner.stats().projection_revision.is_some_and(|old| old != outcome.projection_revision)
    {
        return Err(api_error(StatusCode::CONFLICT, RequestError::AttributionMismatch));
    }
    let receipt = learner.record_with_projection(&outcome, active, None)
        .map_err(|error| {
            let status = match error {
                crate::learning::LearnError::CapacityExceeded { .. } => StatusCode::INSUFFICIENT_STORAGE,
                _ => StatusCode::BAD_REQUEST,
            };
            api_error(status, error)
        })?;
    Ok(Json(FeedbackResponse {
        update_applied: receipt.disposition == Disposition::Applied,
        quarantined: receipt.disposition == Disposition::Quarantined,
        attributed: rendered.is_some(),
        reply_projected,
        receipt,
        resources: crate::expression::ResourceMetrics::since(started, 0, 0),
    }))
}

#[derive(Deserialize)]
struct TeachRequest {
    listener_scope: String,
    label: String,
    target: crate::learning::VocabTarget,
    origin: crate::learning::ObservationOrigin,
    #[serde(default)]
    correlation_id: Option<uuid::Uuid>,
}

/// POST /learning/teach — a listener says what a label means, for their own
/// scope. 403 when the origin is not a person teaching (nothing the system
/// said or heard itself say becomes vocabulary), 409 when the label already
/// means something else and this is not an explicit correction.
async fn learning_teach_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TeachRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    use crate::learning::TeachError;
    let started = Instant::now();
    if req.label.chars().count() > crate::learning::MAX_RESOLVE_CHARS {
        return Err(api_error(StatusCode::BAD_REQUEST, TeachError::InvalidLabel { limit: crate::learning::MAX_VOCAB_LABEL_CHARS }));
    }
    let mut learner = learning(&state);
    if learner.learning_save_blocked() {
        return Err(api_error(StatusCode::SERVICE_UNAVAILABLE, RequestError::LearningUnavailable));
    }
    let taught = learner.teach(req.origin, &req.listener_scope, &req.label, req.target, req.correlation_id);
    match taught {
        Ok((status, entry)) => Ok(Json(serde_json::json!({
            "status": status,
            "entry": entry,
            "resources": crate::expression::ResourceMetrics::since(started, 0, 0),
        }))),
        Err(error) => {
            let status = match error {
                TeachError::Quarantined { .. } => StatusCode::FORBIDDEN,
                TeachError::NeedsExplicitCorrection { .. } => StatusCode::CONFLICT,
                TeachError::Full { .. } => StatusCode::INSUFFICIENT_STORAGE,
                TeachError::InvalidLabel { .. } | TeachError::InvalidScope { .. } | TeachError::InvalidTarget => StatusCode::BAD_REQUEST,
            };
            let quarantined = status == StatusCode::FORBIDDEN;
            let (status, Json(mut body)) = api_error(status, error);
            body["quarantined"] = quarantined.into();
            Err((status, Json(body)))
        }
    }
}

#[derive(Deserialize)]
struct ResolveRequest {
    listener_scope: String,
    /// A label, or a phrase that mentions one ("Play aurora").
    label: String,
}

/// POST /learning/resolve — what a taught label means in this listener's
/// scope, and who taught it. Reads only. 404 when nothing was taught.
async fn learning_resolve_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ResolveRequest>,
) -> (StatusCode, Json<serde_json::Value>) {
    if req.label.chars().count() > crate::learning::MAX_RESOLVE_CHARS
        || req.listener_scope.chars().count() > crate::learning::MAX_CONTEXT_CHARS
    {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({ "error": "label or listener_scope too long" })));
    }
    match learning(&state).resolve(&req.listener_scope, &req.label) {
        Some(entry) => (StatusCode::OK, Json(serde_json::json!({ "found": true, "entry": entry }))),
        None => (StatusCode::NOT_FOUND, Json(serde_json::json!({ "found": false, "error": "no taught label matches in this scope" }))),
    }
}

/// GET /learning/stats — external and self-generated observations counted
/// apart, prequential prediction error against its baselines, preference
/// acceptance, and the size of the taught vocabulary.
async fn learning_engine_stats(State(state): State<Arc<AppState>>) -> Json<crate::learning::LearningStats> {
    Json(learning(&state).stats())
}

/// POST /dream — enter REM sleep, run Monte Carlo graph exploration
async fn dream_endpoint(
    State(state): State<Arc<AppState>>,
) -> Json<crate::dream::DreamReport> {
    let config = crate::dream::DreamConfig::default();
    let report = crate::dream::dream_with_sandbox(&state.pool, &state.self_model, &state.motor_gate, config, state.brain.sandbox_enabled()).await;
    Json(report)
}

/// GET /metrics — live DeepSeek cost scorecard.
/// tokens/call, calls/min, est. cost, % reasoner, and dedup (duplicate-call) rate.
async fn metrics_endpoint() -> Json<crate::metrics::MetricsSnapshot> {
    Json(crate::metrics::snapshot())
}

/// GET /stats — graph topology
async fn stats(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    match db::detailed_stats(&state.pool).await {
        Ok(stats) => Ok(Json(stats)),
        Err(e) => {
            tracing::error!("Stats query failed: {}", e);
            Err(StatusCode::INTERNAL_SERVER_ERROR)
        }
    }
}

/// Query params for `GET /recall`.
#[derive(Deserialize)]
struct RecallParams {
    from: Option<String>,
    to: Option<String>,
    place: Option<String>,
    limit: Option<i32>,
}

/// GET /recall — read-only autobiographical recall (§7 of the
/// autobiographical-timeline design).
///
/// `?from&to&place&limit` → `{ where, where_since, episodes, texture }`.
/// `where`/`where_since` are the location in effect at-or-before `to` (the
/// most-recent `kind='location'` episode); `episodes` are events in `[from, to]`
/// (optionally filtered by `place`), chronological, capped at `limit`
/// (default 20). `texture` is reserved for a future associative `/walk`
/// colouring — null in v1. Strictly read-only: reads only the prune-exempt
/// `rgw_episodes` table; never touches the awake-loop, energy, walk cadence, or
/// selection. Invalid dates return 400; database failures return 500.
async fn recall(
    State(state): State<Arc<AppState>>,
    Query(params): Query<RecallParams>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    // Open-ended defaults: `infinity` for `to` means "as of now" (no episode is
    // future-dated); `-infinity` for `from` means "since the beginning".
    let to = params.to.filter(|s| !s.is_empty()).unwrap_or_else(|| "infinity".to_string());
    let from = params.from.filter(|s| !s.is_empty()).unwrap_or_else(|| "-infinity".to_string());
    let place = params.place.filter(|s| !s.is_empty());
    let limit = params.limit.unwrap_or(20).clamp(1, state.admission.limits.recall.min(200) as i32);

    let location = db::location_as_of(&state.pool, &to).await.map_err(database_status)?;
    let episodes = db::recall_window(&state.pool, &from, &to, place.as_deref(), limit)
        .await.map_err(database_status)?;

    Ok(Json(serde_json::json!({
        "where": location.as_ref().and_then(|l| l.location.clone()),
        "where_since": location.as_ref().map(|l| l.occurred_at.clone()),
        "episodes": serde_json::to_value(&episodes).unwrap_or_else(|_| serde_json::json!([])),
        "texture": serde_json::Value::Null,
    })))
}

/// GET /diverger — self-propagating reactive graph stats
/// GET /learning — what the learning stages have measured. Plan P1 fills the `seed` block.
async fn learning_stats() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "seed": crate::seeding::seed_stats_json() }))
}

async fn diverger_stats(
    State(state): State<Arc<AppState>>,
) -> Json<serde_json::Value> {
    let stats = state.diverger.stats().await;
    let tension = match crate::tension::engine() {
        Some(e) => {
            let sm = state.self_model.lock().await.clone();
            serde_json::to_value(e.stats(&sm).await).unwrap_or_default()
        }
        None => serde_json::json!({ "mode": "off" }),
    };
    Json(serde_json::json!({
        "tension": tension,
        "jepa": crate::predictor::diagnostics(),
        "status": if stats.alive { "alive" } else { "stopped" },
        "active_nodes": stats.active_nodes,
        "total_energy": stats.total_energy,
        "walks_fired": stats.walks_fired,
        "cascades_total": stats.cascades_total,
        "edges_changed": stats.edges_changed,
        "emotional_state": stats.emotional_state,
        "hottest_nodes": stats.hottest_nodes,
    }))
}

/// Notification that an edge changed — the Diverger reacts
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NotifyRequest {
    edge_id: i32,
    source_id: i32,
    target_id: i32,
    delta: f32,
    #[serde(default)]
    edge_type: String,
}

/// POST /diverger/notify — external systems notify edge changes
async fn diverger_notify(
    State(state): State<Arc<AppState>>,
    Json(req): Json<NotifyRequest>,
) -> Result<(StatusCode, Json<serde_json::Value>), StatusCode> {
    if !req.delta.is_finite() {
        return Err(StatusCode::BAD_REQUEST);
    }
    if state.brain.sandbox_enabled() && crate::sandbox::speculative_relation(&req.edge_type) {
        return Err(StatusCode::CONFLICT);
    }
    let queued = state.diverger.notify_edge_change(EdgeChange {
        edge_id: req.edge_id,
        source_id: req.source_id,
        target_id: req.target_id,
        delta: req.delta.clamp(-1.0, 1.0),
        edge_type: req.edge_type,
    });
    let status = if queued { StatusCode::ACCEPTED } else { StatusCode::SERVICE_UNAVAILABLE };
    Ok((status, Json(serde_json::json!({"queued": queued, "dropped": !queued}))))
}

/// POST /edge stages every relation pending wake-validation.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CreateEdgeRequest {
    source_id: i32,
    target_id: i32,
    edge_type: String,
    #[serde(default = "default_weight")]
    weight: f32,
    #[serde(default)]
    emotional_charge: f32,
    coherence: Option<f32>,
    prediction_error: Option<f32>,
}

impl CreateEdgeRequest {
    pub(crate) async fn stage(self, pool: &sqlx::PgPool) -> Result<serde_json::Value, sqlx::Error> {
        let (id, status) = db::stage_proposed_edge(pool, self.source_id, self.target_id, &self.edge_type,
            self.weight, self.emotional_charge, self.coherence.unwrap_or(self.weight), self.prediction_error).await?;
        Ok(serde_json::json!({
            "status": status, "sandbox_edge_id": id, "host_writes": 0,
            "awaiting_wake_validation": status == crate::sandbox::SandboxStatus::Staged,
        }))
    }
}
fn default_weight() -> f32 { 0.5 }

async fn create_edge_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreateEdgeRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if !state.brain.sandbox_enabled() {
        return Err(api_error(StatusCode::CONFLICT, RequestError::SandboxDisabled));
    }
    req.stage(&state.pool).await.map(Json).map_err(|error| {
        if let sqlx::Error::Decode(inner) = &error
            && let Some(reason) = inner.downcast_ref::<crate::sandbox::SandboxError>()
        {
            return api_error(StatusCode::BAD_REQUEST, *reason);
        }
        sandbox_unavailable(error)
    })
}

/// POST /prune — soft decay of neglected edges
async fn prune(State(state): State<Arc<AppState>>) -> Result<Json<serde_json::Value>, StatusCode> {
    let (decayed, deleted) = db::prune_edges(&state.pool, 0.02, 0.01).await
        .map_err(|e| { tracing::error!(%e, "pruning failed"); StatusCode::INTERNAL_SERVER_ERROR })?;
    Ok(Json(serde_json::json!({"status":"ok", "decayed":decayed, "deleted":deleted})))
}

/// POST /ingest/signal — inject an external signal into the cognitive loop.
///
/// Use this for RSS feed items, inbound emails, webhooks, calendar events,
/// or any external data source that should enter the agent's awareness.
///
/// The signal flows through core::process(), meaning the self-model observes it,
/// and in Autonomous mode, it can trigger emotional shifts, focus changes,
/// and downstream diverger activity.
#[derive(Deserialize)]
struct IngestSignalRequest {
    /// Signal kind: "rss", "email", "webhook", "calendar", "social_mention", "analytics", etc.
    kind: String,
    /// The content (human-readable text that the agent will process)
    content: String,
    /// Domain tag for attention tracking
    #[serde(default)]
    domain: String,
    /// Signal strength (0.0-1.0, default 0.5)
    #[serde(default = "default_intensity")]
    intensity: f32,
    #[serde(default)]
    valence: Option<f32>,
}
fn default_intensity() -> f32 { 0.5 }

async fn process_signal(state: &AppState, signal: crate::core::Signal) {
    let embedding = signal_embedding(&signal).await;
    let mut sm = state.self_model.lock().await;
    crate::core::process_with_embedding(signal, &mut sm, embedding);
}

async fn signal_embedding(signal: &crate::core::Signal) -> Option<Vec<f32>> {
    if !crate::core::signal_needs_embedding(signal) {
        return None;
    }
    match crate::embed::embed_text_async(&signal.content).await {
        Ok(embedding) => Some(embedding),
        Err(error) => {
            tracing::debug!(%error, "signal embedding unavailable");
            None
        }
    }
}

async fn ingest_signal_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<IngestSignalRequest>,
) -> Result<Json<serde_json::Value>, ModeError> {
    if !req.intensity.is_finite() || req.valence.is_some_and(|valence| !valence.is_finite()) {
        return Err((StatusCode::BAD_REQUEST, "intensity and valence must be finite"));
    }
    if req.kind.trim().is_empty() || !crate::core::valid_label(&req.kind) || !crate::core::valid_label(&req.domain) {
        return Err((StatusCode::BAD_REQUEST, "invalid kind or domain"));
    }
    let domain = if req.domain.is_empty() { &req.kind } else { &req.domain };
    let mut signal = crate::core::Signal::new(&req.kind, &req.content)
        .with_domain(domain)
        .with_intensity(req.intensity.clamp(0.0, 1.0));
    let embedding = signal_embedding(&signal).await;
    let mut matched_nodes = Vec::new();
    if let Some(embedding) = &embedding {
        match db::find_similar_nodes(&state.pool, embedding, 5, 0.7).await {
            Ok(nodes) => {
                for (id, similarity, _) in nodes {
                    state.diverger.notify_edge_change(EdgeChange {
                        edge_id: 0,
                        source_id: id,
                        target_id: 0,
                        delta: similarity * signal.intensity,
                        edge_type: "activated_by".into(),
                    });
                    matched_nodes.push((id, similarity));
                }
            }
            Err(error) => tracing::debug!(%error, "similar-node lookup failed"),
        }
    }
    let mut valence = req.valence.map(|value| value.clamp(-1.0, 1.0));
    if valence.is_none() && req.kind == "external" && !matched_nodes.is_empty() {
        let similarities: std::collections::HashMap<_, _> = matched_nodes.iter().copied().collect();
        let ids: Vec<_> = matched_nodes.iter().map(|&(id, _)| id).collect();
        match db::graph_nodes(&state.pool, &ids, &db::GraphScope::for_documents(&[])).await {
            Ok(nodes) => valence = infer_neighborhood_valence(&nodes, &similarities, chrono::Utc::now()),
            Err(error) => tracing::debug!(%error, "similar-node affect lookup failed"),
        }
    }
    let mut sm = state.self_model.lock().await;
    if let Some(valence) = valence {
        signal.meta.insert("valence".into(), valence.into());
    }
    let semantic_surprise = embedding.as_deref().zip(sm.mind_centroid.as_deref())
        .map_or(0.5, |(cue, centroid)| (1.0 - crate::embed::cosine_similarity(cue, centroid)).clamp(0.0, 2.0));
    signal.meta.insert("semantic_surprise".into(), semantic_surprise.into());
    let (output, noticing) = crate::core::process_with_embedding(signal, &mut sm, embedding);

    Ok(Json(serde_json::json!({
        "status": "ingested",
        "kind": req.kind,
        "output_intensity": output.intensity,
        "noticing": noticing.as_ref().map(|n| serde_json::json!({
            "kind": n.kind,
            "observation": n.observation,
            "significance": n.significance,
        })),
        "matched_nodes": matched_nodes.len(),
        "self_model": {
            "derived_mood": sm.derived_mood(),
            "mood_valence": sm.mood_valence,
            "mood_arousal": sm.mood_arousal,
            "rpe_momentum": sm.rpe_momentum,
            "valence": sm.valence,
            "arousal": sm.arousal,
            "energy": sm.energy,
            "focus": sm.current_focus,
            "mode": format!("{:?}", sm.mode),
        },
    })))
}

fn infer_neighborhood_valence(
    nodes: &[db::GraphNode],
    similarities: &std::collections::HashMap<i32, f32>,
    now: chrono::DateTime<chrono::Utc>,
) -> Option<f32> {
    let (weighted, total) = nodes.iter().filter(|node| node.valence.is_finite())
        .filter_map(|node| similarities.get(&node.id).map(|similarity| (node, similarity)))
        .fold((0.0, 0.0), |(weighted, total), (node, similarity)| {
            let weight = similarity * node.affect_weight(now);
            (weighted + weight * node.valence, total + weight)
        });
    (total >= 1e-4).then(|| (weighted / total).clamp(-1.0, 1.0))
}

/// Fixed errors never echo caller-controlled values or request bodies.
pub(crate) type ModeError = (StatusCode, &'static str);

/// Whether the metacognitive critic runs after this walk. It does not run for an eval arm
/// (a measurement, which must neither change the self-model nor be timed with an LLM call),
/// nor when the query decided the result and no walker ran. An empty fixed walk still
/// reaches the critic, as before.
pub(crate) fn critic_applies(arm_present: bool, seed_mode: &str, n_results: usize) -> bool {
    !(arm_present || seed_mode == "query" && n_results == 0)
}

/// The eval arm of a request: `Ok(None)` when none was sent. An arm sent without
/// `RGW_EVAL=1`, or one that does not parse, is a 400.
pub(crate) fn validate_arm(arm: Option<&str>, eval_enabled: bool) -> Result<Option<walker::EvalArm>, ModeError> {
    let Some(arm) = arm else { return Ok(None); };
    if !eval_enabled {
        return Err((StatusCode::BAD_REQUEST, "arm requires RGW_EVAL=1"));
    }
    match walker::EvalArm::parse(arm) {
        Some(parsed) => Ok(Some(parsed)),
        None => Err((StatusCode::BAD_REQUEST, "unknown arm")),
    }
}

pub(crate) fn validate_request_mode(
    requested: Option<&str>, configured: &CognitiveMode,
) -> Result<Option<CognitiveMode>, ModeError> {
    let Some(requested) = requested else { return Ok(None); };
    let Some(target) = parse_mode(requested) else {
        tracing::warn!("[rgw] rejected invalid rgw_mode");
        return Err((StatusCode::BAD_REQUEST, "rgw_mode must be autonomous or compliant"));
    };
    if *configured == CognitiveMode::Compliant && target == CognitiveMode::Autonomous {
        tracing::warn!("[rgw] rejected rgw_mode autonomy escalation");
        return Err((StatusCode::FORBIDDEN, "rgw_mode exceeds the configured instance mode"));
    }
    Ok(Some(target))
}

pub(crate) fn validate_emotion(emotion: Option<&EmotionalState>) -> Result<(), ModeError> {
    if emotion.is_some_and(|state| !state.is_finite()) {
        return Err((StatusCode::BAD_REQUEST, "emotional_state values must be finite"));
    }
    Ok(())
}

/// Compliant and evaluation requests use a private snapshot for their entire walk.
pub(crate) async fn request_self_model(
    shared: &SharedSelfModel, requested: Option<&str>, isolated: bool,
) -> Result<SharedSelfModel, ModeError> {
    let sm = shared.lock().await;
    let mode = validate_request_mode(requested, &sm.mode)?.unwrap_or_else(|| sm.mode.clone());
    if mode == CognitiveMode::Compliant || isolated {
        let mut snapshot = sm.clone();
        snapshot.mode = mode;
        Ok(Arc::new(tokio::sync::Mutex::new(snapshot)))
    } else {
        Ok(Arc::clone(shared))
    }
}

/// Parse a mode string ("autonomous", "compliant") into CognitiveMode
fn parse_mode(s: &str) -> Option<CognitiveMode> {
    match s.to_lowercase().as_str() {
        "autonomous" => Some(CognitiveMode::Autonomous),
        "compliant" => Some(CognitiveMode::Compliant),
        _ => None,
    }
}

/// POST /self/mode — switch cognitive mode globally
#[derive(Deserialize)]
struct SetModeRequest {
    mode: String,
}

async fn set_mode_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SetModeRequest>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    match parse_mode(&req.mode) {
        Some(mode) => {
            let prev = {
                let mut sm = state.self_model.lock().await;
                let prev = sm.mode.clone();
                sm.mode = mode.clone();
                prev
            };
            tracing::info!("[rgw] Cognitive mode: {:?} → {:?}", prev, mode);
            Ok(Json(serde_json::json!({
                "status": "ok",
                "previous": format!("{:?}", prev),
                "current": format!("{:?}", mode),
            })))
        }
        None => Err(StatusCode::BAD_REQUEST),
    }
}

/// POST /benchmark — run multiple walk configs and report performance
async fn benchmark(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let mut snapshot = state.self_model.lock().await.clone();
    snapshot.mode = CognitiveMode::Compliant;
    let snapshot = Arc::new(tokio::sync::Mutex::new(snapshot));
    let emotion = EmotionalState::default();
    let mut results = Vec::new();

    for n_walkers in [1, 2, 4, rayon::current_num_threads().min(8)] {
        let (n_walkers, steps) = state.admission.limits.walk(n_walkers, 5);
        let mut times = Vec::new();

        for _ in 0..3 {
            let start = Instant::now();
            let (output, _) = walker::try_walk_parallel_with(
                &state.pool,
                &emotion,
                n_walkers,
                steps,
                &snapshot,
                walker::WalkOptions::default(),
            )
            .await.map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            times.push((elapsed, output.total_hops));
        }

        let avg_ms = times.iter().map(|(t, _)| t).sum::<f64>() / times.len() as f64;
        let avg_hops = times.iter().map(|(_, hops)| hops).sum::<usize>() as f64 / times.len() as f64;
        let total_hops = avg_hops as usize;
        let hops_per_sec = avg_hops * 1000.0 / avg_ms;

        results.push(serde_json::json!({
            "walkers": n_walkers,
            "steps": steps,
            "total_hops": total_hops,
            "avg_ms": (avg_ms * 10.0).round() / 10.0,
            "min_ms": (times.iter().map(|(t, _)| *t).fold(f64::INFINITY, f64::min) * 10.0).round() / 10.0,
            "max_ms": (times.iter().map(|(t, _)| *t).fold(0.0_f64, f64::max) * 10.0).round() / 10.0,
            "hops_per_sec": hops_per_sec.round(),
            "ticks_per_sec": (1000.0 / avg_ms * 10.0).round() / 10.0,
        }));
    }

    let fastest = results.iter().min_by(|a, b| {
        a["avg_ms"].as_f64().unwrap_or(f64::INFINITY).total_cmp(&b["avg_ms"].as_f64().unwrap_or(f64::INFINITY))
    }).cloned();

    Ok(Json(serde_json::json!({
        "cpu_cores": rayon::current_num_threads(),
        "runtime": "rust",
        "results": results,
        "summary": {
            "fastest": fastest,
        },
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::http::StatusCode;
    use axum::routing::get;

    /// Serialises tests that mutate RGW_API_KEY (process env is shared across test threads).
    static API_KEY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct ApiKeyGuard {
        previous: Option<String>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl ApiKeyGuard {
        fn set(value: Option<&str>) -> Self {
            let lock = API_KEY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let previous = std::env::var("RGW_API_KEY").ok();
            match value {
                Some(v) => {
                    // Safety: tests set process env in a narrow scope and restore on Drop.
                    unsafe { std::env::set_var("RGW_API_KEY", v) };
                }
                None => {
                    // Safety: tests set process env in a narrow scope and restore on Drop.
                    unsafe { std::env::remove_var("RGW_API_KEY") };
                }
            }
            Self { previous, _lock: lock }
        }
    }

    impl Drop for ApiKeyGuard {
        fn drop(&mut self) {
            match &self.previous {
                Some(v) => {
                    // Safety: restore prior value after test completes.
                    unsafe { std::env::set_var("RGW_API_KEY", v) };
                }
                None => {
                    // Safety: restore prior unset state after test completes.
                    unsafe { std::env::remove_var("RGW_API_KEY") };
                }
            }
        }
    }

    async fn spawn_auth_test_app() -> (String, tokio::task::JoinHandle<()>) {
        let app = Router::new()
            .route("/metacog/config", get(|| async { StatusCode::OK }))
            .route_layer(middleware::from_fn(require_auth));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{}", addr), handle)
    }


    #[tokio::test]
    async fn liveness_routes_do_not_enter_admission() {
        use tower::ServiceExt;
        let mut state = super::failure_status_tests::state().await;
        Arc::get_mut(&mut state).unwrap().admission = Arc::new(crate::admission::Admission::new(
            crate::admission::Limits { body_bytes: 1, ..Default::default() },
        ));
        let app = app_router(state);
        for path in ["/health", "/ready"] {
            let response = app.clone().oneshot(Request::post(path)
                .body(axum::body::Body::from("body")).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
        }
    }

    #[tokio::test]
    async fn benchmark_requires_post() {
        use tower::ServiceExt;
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let app = app_router(super::failure_status_tests::state().await);
        let response = app.oneshot(Request::get("/benchmark")
            .header("X-RGW-Key", "test-admin-key")
            .body(axum::body::Body::empty()).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
    }

    fn assert_json_approx_eq(actual: &serde_json::Value, expected: &serde_json::Value, path: &str) {
        use serde_json::Value;
        const EPSILON: f64 = 1e-6;
        match (actual, expected) {
            (Value::Number(a), Value::Number(e)) => {
                let (a, e) = (a.as_f64().unwrap(), e.as_f64().unwrap());
                assert!((a - e).abs() <= EPSILON, "{path}: {a} differs from {e} by more than {EPSILON}");
            }
            (Value::Array(a), Value::Array(e)) => {
                assert_eq!(a.len(), e.len(), "{path}: array length");
                for (i, (a, e)) in a.iter().zip(e).enumerate() {
                    assert_json_approx_eq(a, e, &format!("{path}[{i}]"));
                }
            }
            (Value::Object(a), Value::Object(e)) => {
                assert_eq!(a.keys().collect::<Vec<_>>(), e.keys().collect::<Vec<_>>(), "{path}: object keys");
                for (key, a) in a {
                    assert_json_approx_eq(a, &e[key], &format!("{path}.{key}"));
                }
            }
            _ => assert_eq!(actual, expected, "{path}"),
        }
    }

    #[tokio::test]
    async fn self_reports_boot_restore_status() {
        use tower::ServiceExt;
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let state = super::failure_status_tests::state().await;
        for (status, expected) in [
            (db::RestoreStatus::Restored, "restored"),
            (db::RestoreStatus::FreshEmpty, "fresh_empty"),
        ] {
            let persistence = SelfModelPersistence { restore_status: status, ..Default::default() };
            let response = app_router_with_persistence(state.clone(), persistence)
                .oneshot(Request::get("/self")
                    .header("X-RGW-Key", "test-admin-key")
                    .body(axum::body::Body::empty()).unwrap())
                .await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), 100_000).await.unwrap();
            let mut body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body.as_object_mut().unwrap().remove("restore_status").unwrap(), expected);
            let model = state.self_model.lock().await;
            assert_eq!(body.as_object_mut().unwrap().remove("derived_mood").unwrap(), model.derived_mood());
            // /self widens f32 fields to f64 (0.3f32 -> 0.30000001192...), so compare numbers
            // within a tolerance and everything else exactly.
            let expected = serde_json::from_str::<serde_json::Value>(
                &serde_json::to_string(&*model).unwrap()
            ).unwrap();
            assert_json_approx_eq(&body, &expected, "$");
        }
    }

    #[tokio::test]
    async fn registered_router_keeps_probes_available_when_work_and_rate_are_full() {
        use tower::ServiceExt;
        use axum::body::{Body, to_bytes};
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let mut state = super::failure_status_tests::state().await;
        Arc::get_mut(&mut state).unwrap().admission = Arc::new(crate::admission::Admission::new(
            crate::admission::Limits { concurrent_walks: 1, body_bytes: 128,
                rate_burst: 3, rate_rps: 1, ..Default::default() }));
        let app = app_router(state.clone());
        let request = |path: &str, body: String| Request::post(path)
            .header("X-RGW-Key", "test-admin-key").header("content-type", "application/json")
            .body(Body::from(body)).unwrap();
        let oversized = app.clone().oneshot(request("/self/save", "x".repeat(129))).await.unwrap();
        assert_eq!(oversized.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(oversized.headers()["content-type"], "application/json");

        let lock = state.self_model.lock().await;
        let mut held = Box::pin(app.clone().oneshot(request("/dream", "{}".into())));
        assert!(tokio::time::timeout(std::time::Duration::from_millis(20), &mut held).await.is_err());
        let response = tokio::time::timeout(std::time::Duration::from_millis(100),
            app.clone().oneshot(request("/walk", "{}".into()))).await.unwrap().unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.headers()["retry-after"], "1");
        let response = app.clone().oneshot(request("/self/save", "{}".into())).await.unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()["retry-after"], "1");
        for (path, expected) in [("/health", StatusCode::OK), ("/ready", StatusCode::SERVICE_UNAVAILABLE), ("/metrics", StatusCode::OK)] {
            let response = app.clone().oneshot(Request::get(path).header("X-RGW-Key", "test-admin-key")
                .body(Body::empty()).unwrap()).await.unwrap();
            assert_eq!(response.status(), expected, "{path}");
            assert!(!response.headers().contains_key("retry-after"));
            let body: serde_json::Value = serde_json::from_slice(&to_bytes(response.into_body(), 100_000).await.unwrap()).unwrap();
            if path == "/ready" { assert_eq!(body["ready"], false); }
            if path == "/metrics" {
                for counter in ["admission_rate_rejected", "admission_concurrency_rejected", "admission_body_rejected"] {
                    assert!(body[counter].as_u64().unwrap() > 0, "{counter}");
                }
            }
        }
        drop(lock);
        assert_eq!(held.await.unwrap().status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn scoped_keys_cover_the_registered_router() {
        use tower::ServiceExt;
        use axum::body::Body;
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        struct OptionalKeys(Vec<(&'static str, Option<String>)>);
        impl Drop for OptionalKeys {
            fn drop(&mut self) {
                for (name, previous) in &self.0 {
                    // Serialized by API_KEY_LOCK, like the existing auth tests.
                    unsafe { match previous { Some(v) => std::env::set_var(name, v), None => std::env::remove_var(name) } }
                }
            }
        }
        let _optional = OptionalKeys(["RGW_READ_KEY", "RGW_INGEST_KEY", "RGW_APPROVE_KEY"]
            .into_iter().map(|n| (n, std::env::var(n).ok())).collect());
        for (name, key) in [("RGW_READ_KEY", "test-read-key"), ("RGW_INGEST_KEY", "test-ingest-key"), ("RGW_APPROVE_KEY", "test-approve-key")] {
            unsafe { std::env::set_var(name, key); }
        }
        let app = app_router(super::failure_status_tests::state().await);
        for path in ["/health", "/ready"] {
            let response = app.clone().oneshot(Request::get(path).body(Body::empty()).unwrap()).await.unwrap();
            assert_eq!(response.status(), if path == "/health" { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE });
            assert!(response.headers()["content-type"].to_str().unwrap().starts_with("application/json"));
        }
        for (method, path, key, body, expected) in [
            ("GET", "/self", "test-read-key", "{}", StatusCode::OK),
            ("GET", "/predictor/status", "test-read-key", "{}", StatusCode::OK),
            ("POST", "/predictor/plan", "test-read-key", r#"{"start":1,"goal":3}"#, StatusCode::OK),
            ("POST", "/outcomes", "test-ingest-key",
                r#"{"correlation_id":"f0f5b293-7f08-4d2b-8461-5fd76c8ae371","outcome":"completed"}"#, StatusCode::SERVICE_UNAVAILABLE),
            ("POST", "/diverger/outcome", "test-ingest-key",
                r#"{"correlation_id":"f0f5b293-7f08-4d2b-8461-5fd76c8ae371","outcome":"completed","success":true}"#, StatusCode::SERVICE_UNAVAILABLE),
            ("POST", "/motor/proposals/1/reject", "test-approve-key", "{}", StatusCode::NOT_FOUND),
            ("POST", "/self/save", "test-admin-key", "{}", StatusCode::INTERNAL_SERVER_ERROR),
        ] {
            let request = Request::builder().method(method).uri(path).header("X-RGW-Key", key)
                .header("content-type", "application/json").body(Body::from(body)).unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), expected, "{method} {path}");
            assert!(response.headers()["content-type"].to_str().unwrap().starts_with("application/json"));
        }
        for (method, path, scope) in [
            ("GET", "/self", Scope::Read), ("GET", "/stats", Scope::Read),
            ("GET", "/recall", Scope::Read), ("GET", "/metrics", Scope::Read),
            ("GET", "/predictor/status", Scope::Read), ("POST", "/predictor/plan", Scope::Read),
            ("GET", "/diverger", Scope::Read), ("GET", "/learning", Scope::Read),
            ("GET", "/selection/stats", Scope::Read), ("GET", "/metacog/config", Scope::Read),
            ("GET", "/tools", Scope::Read), ("GET", "/music", Scope::Read),
            ("GET", "/music/midi", Scope::Read), ("GET", "/music/prompt", Scope::Read),
            ("GET", "/v1/models", Scope::Read), ("GET", "/motor/proposals", Scope::Read),
            ("POST", "/ingest/signal", Scope::Ingest), ("POST", "/diverger/notify", Scope::Ingest),
            ("POST", "/tom/record", Scope::Ingest), ("POST", "/outcomes", Scope::Ingest),
            ("POST", "/outcomes/pin", Scope::Ingest), ("POST", "/diverger/outcome", Scope::Ingest),
            ("POST", "/motor/proposals/1/approve", Scope::Approve),
            ("POST", "/motor/proposals/1/reject", Scope::Approve),
            ("POST", "/walk", Scope::Admin), ("POST", "/prune", Scope::Admin),
            ("POST", "/edge", Scope::Admin), ("POST", "/self/mode", Scope::Admin),
            ("POST", "/self/save", Scope::Admin), ("POST", "/metacog/config", Scope::Admin),
            ("POST", "/selection/stage", Scope::Admin), ("POST", "/selection/rollback", Scope::Admin),
            ("POST", "/tools/execute", Scope::Admin), ("POST", "/speak", Scope::Admin),
            ("POST", "/dream", Scope::Admin), ("POST", "/music/generate", Scope::Admin),
            ("POST", "/music/render", Scope::Admin), ("POST", "/expression/preview", Scope::Admin),
            ("POST", "/expression/render", Scope::Admin),
            ("POST", "/v1/chat/completions", Scope::Admin), ("POST", "/benchmark", Scope::Admin),
        ] {
            for (key, owned) in [("test-read-key", Scope::Read), ("test-ingest-key", Scope::Ingest), ("test-approve-key", Scope::Approve)] {
                // Wrong scopes must be rejected before JSON validation, handlers, or spend.
                if owned == scope { continue; }
                let request = Request::builder().method(method).uri(path).header("X-RGW-Key", key)
                    .body(Body::empty()).unwrap();
                let response = app.clone().oneshot(request).await.unwrap();
                assert_eq!(response.status(), StatusCode::FORBIDDEN, "{method} {path} {owned:?}");
                assert!(response.headers()["content-type"].to_str().unwrap().starts_with("application/json"));
            }
        }
    }

    /// Sets environment variables for one test and puts them back. Only used
    /// while `API_KEY_LOCK` is held.
    struct EnvGuard(Vec<(&'static str, Option<String>)>);
    impl EnvGuard {
        fn set(values: &[(&'static str, Option<&str>)]) -> EnvGuard {
            let previous = values.iter().map(|(name, _)| (*name, std::env::var(name).ok())).collect();
            for (name, value) in values {
                unsafe { match value { Some(v) => std::env::set_var(name, v), None => std::env::remove_var(name) } }
            }
            EnvGuard(previous)
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (name, previous) in &self.0 {
                unsafe { match previous { Some(v) => std::env::set_var(name, v), None => std::env::remove_var(name) } }
            }
        }
    }

    async fn send(app: &Router, method: &str, path: &str, body: serde_json::Value)
        -> (StatusCode, axum::http::HeaderMap, axum::body::Bytes) {
        use tower::ServiceExt;
        let request = Request::builder().method(method).uri(path).header("X-RGW-Key", "test-admin-key")
            .header("content-type", "application/json").body(axum::body::Body::from(body.to_string())).unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let (parts, body) = response.into_parts();
        (parts.status, parts.headers, axum::body::to_bytes(body, 16 * 1024 * 1024).await.unwrap())
    }

    fn json(body: &[u8]) -> serde_json::Value {
        serde_json::from_slice(body).unwrap()
    }

    fn latent_json(first: f32) -> serde_json::Value {
        let mut z = vec![0.0f32; crate::predictor::LATENT_DIM];
        z[0] = first;
        serde_json::json!(z)
    }

    #[tokio::test]
    async fn reasoning_routes_deduce_and_plan_with_proofs_and_without_side_effects() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let state = super::failure_status_tests::state().await;
        let app = app_router(state.clone());
        let before = (serde_json::to_value(&*state.self_model.lock().await).unwrap(), serde_json::to_value(learning(&state).stats()).unwrap());

        // The sensor (1) failed; calibration (2) requires it. Two dates contradict.
        let graph = serde_json::json!({
            "nodes": [
                {"id": 1, "label": "sensor online", "status": "observed_failed"},
                {"id": 2, "label": "calibration"},
                {"id": 3, "label": "spare sensor", "status": "observed_active"},
                {"id": 41, "label": "The meeting is on Friday", "status": "observed_active"},
                {"id": 87, "label": "The meeting is on Monday", "status": "observed_active"},
            ],
            "edges": [
                {"from": 2, "relation": "requires", "to": 1},
                {"from": 41, "relation": "contradicts", "to": 87},
            ],
        });
        let (status, _, body) = send(&app, "POST", "/reasoning/evaluate", graph.clone()).await;
        let body = json(&body);
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["report"]["deductions"], serde_json::json!([{
            "node": 2, "fact": "blocked",
            "proof": [
                {"step": "node", "node": 1, "status": "observed_failed"},
                {"step": "edge", "edge": 0, "from": 2, "relation": "requires", "to": 1},
            ],
        }]));
        let conflict = &body["report"]["conflicts"][0];
        assert_eq!((conflict["kind"].as_str(), conflict["intent"].as_str()), (Some("contradiction"), Some("clarify")));
        assert!(conflict["question"].as_str().unwrap().contains("\"The meeting is on Friday\" and \"The meeting is on Monday\""));
        assert_eq!((body["resources"]["llm_calls"].as_u64(), body["report"]["truncated"].as_bool()), (Some(0), Some(false)));

        // Planning: the action that needs calibration is pruned with its
        // proof, although it alone would reach the goal; the repair is chosen.
        let mut request = graph.clone();
        request["state"] = latent_json(0.0);
        request["goal"] = latent_json(4.0);
        request["actions"] = serde_json::json!([
            {"action_id": "measure", "delta": latent_json(4.0), "requires": [2], "approved": true},
            {"action_id": "swap_sensor", "delta": latent_json(3.0), "requires": [3], "approved": true},
            {"action_id": "guess", "delta": latent_json(4.0)},
        ]);
        let (status, _, body) = send(&app, "POST", "/reasoning/plan", request.clone()).await;
        let body = json(&body);
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["best"]["steps"].as_array().unwrap().len(), 1);
        assert_eq!((body["best"]["steps"][0]["action_id"].as_str(), body["best"]["final_distance"].as_f64()), (Some("swap_sensor"), Some(1.0)));
        assert_eq!(body["pruned"], serde_json::json!([
            {"action_id": "guess", "reason": {"kind": "not_approved"}, "proof": []},
            {"action_id": "measure", "reason": {"kind": "prerequisite_blocked", "node": 2}, "proof": [
                {"step": "node", "node": 1, "status": "observed_failed"},
                {"step": "edge", "edge": 0, "from": 2, "relation": "requires", "to": 1},
                {"step": "derived", "node": 2, "fact": "blocked"},
            ]},
        ]));
        assert_eq!((body["initial_distance"].as_f64(), body["resources"]["llm_calls"].as_u64()), (Some(4.0), Some(0)));
        assert_eq!(body["report"]["deductions"].as_array().unwrap().len(), 1);

        // Bounds are enforced before evaluation, on both routes.
        let nodes = |n: usize| (0..n).map(|id| serde_json::json!({"id": id})).collect::<Vec<_>>();
        let edges = |n: usize| vec![serde_json::json!({"from": 0, "relation": "supports", "to": 1}); n];
        let actions = |n: usize| (0..n).map(|i| serde_json::json!({"action_id": format!("a{i}"), "approved": true})).collect::<Vec<_>>();
        use crate::reasoning::{MAX_PLAN_ACTIONS, MAX_REASONING_EDGES, MAX_REASONING_NODES};
        for (nodes, edges, actions, expected) in [
            (nodes(MAX_REASONING_NODES), edges(MAX_REASONING_EDGES), actions(MAX_PLAN_ACTIONS), StatusCode::OK),
            (nodes(MAX_REASONING_NODES + 1), edges(0), actions(0), StatusCode::BAD_REQUEST),
            (nodes(2), edges(MAX_REASONING_EDGES + 1), actions(0), StatusCode::BAD_REQUEST),
            (nodes(1), edges(1), actions(0), StatusCode::BAD_REQUEST),
        ] {
            let graph = serde_json::json!({"nodes": nodes, "edges": edges});
            let (status, headers, body) = send(&app, "POST", "/reasoning/evaluate", graph.clone()).await;
            assert_eq!(status, expected, "{}", String::from_utf8_lossy(&body));
            assert!(headers["content-type"].to_str().unwrap().starts_with("application/json"));
            assert!(status == StatusCode::OK || json(&body)["reason"]["kind"].is_string());
            let mut plan = graph;
            plan["state"] = latent_json(0.0);
            plan["goal"] = latent_json(1.0);
            plan["actions"] = serde_json::json!(actions);
            assert_eq!(send(&app, "POST", "/reasoning/plan", plan).await.0, expected);
        }
        let mut too_many = request.clone();
        too_many["actions"] = serde_json::json!(actions(MAX_PLAN_ACTIONS + 1));
        assert_eq!(send(&app, "POST", "/reasoning/plan", too_many).await.0, StatusCode::BAD_REQUEST);
        let mut huge = request.clone();
        huge["goal"] = serde_json::json!(vec![1e38f32; crate::predictor::LATENT_DIM]);
        assert_eq!(send(&app, "POST", "/reasoning/plan", huge).await.0, StatusCode::BAD_REQUEST);
        let mut short = request;
        short["state"] = serde_json::json!([0.0, 1.0]);
        assert!(send(&app, "POST", "/reasoning/plan", short).await.0.is_client_error(), "a latent of the wrong length is refused");

        let after = (serde_json::to_value(&*state.self_model.lock().await).unwrap(), serde_json::to_value(learning(&state).stats()).unwrap());
        assert_eq!(after, before, "reasoning reads nothing and writes nothing");
    }

    #[tokio::test]
    async fn learning_routes_learn_from_outside_and_quarantine_the_systems_own_output() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let state = super::failure_status_tests::state().await;
        let app = app_router(state.clone());
        let outcome = |origin: &str, feedback: Option<&str>| {
            serde_json::json!({
                "correlation_id": uuid::Uuid::new_v4(),
                "projection_revision": 1,
                "expression_id": 7,
                "action_features": [1.0, 0.0],
                "source_nodes": [41],
                "origin": origin,
                "observed_embedding": latent_json(2.0),
                "feedback": feedback,
                "state": latent_json(0.0),
                "listener_scope": "household",
                "context": "evening",
            })
        };
        let stats = || async { json(&send(&app, "GET", "/learning/stats", serde_json::json!({})).await.2) };

        // External: scored first (against persistence, error 2), then learned.
        let first = outcome("external_listener", Some("accept"));
        let (status, _, body) = send(&app, "POST", "/learning/feedback", first.clone()).await;
        let body = json(&body);
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!((body["disposition"].as_str(), body["update_applied"].as_bool(), body["quarantined"].as_bool()), (Some("applied"), Some(true), Some(false)));
        assert_eq!((body["prediction"]["error"].as_f64(), body["prediction"]["persistence_error"].as_f64()), (Some(2.0), Some(2.0)));
        assert_eq!((body["preference_utility"].as_f64(), body["resources"]["llm_calls"].as_u64()), (Some(1.0), Some(0)));
        let (_, _, body) = send(&app, "POST", "/learning/feedback", outcome("external_listener", None)).await;
        let second = json(&body);
        assert!(second["prediction"]["error"].as_f64().unwrap() < 2.0, "the first outcome was learned from: {second}");
        assert_eq!((second["prediction_update_applied"].as_bool(), second["preference_update_applied"].as_bool()), (Some(true), Some(false)));
        // A replay of the same report is not learned twice.
        let (_, _, body) = send(&app, "POST", "/learning/feedback", first).await;
        assert_eq!((json(&body)["disposition"].as_str(), json(&body)["update_applied"].as_bool()), (Some("duplicate"), Some(false)));

        // Self-generated: 200, quarantined, and the external metrics do not move.
        let before = stats().await;
        for origin in ["self_heard", "self_rendered", "internal_replay"] {
            let (status, _, body) = send(&app, "POST", "/learning/feedback", outcome(origin, Some("reject"))).await;
            let body = json(&body);
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!((body["disposition"].as_str(), body["quarantined"].as_bool(), body["update_applied"].as_bool()), (Some("quarantined"), Some(true), Some(false)));
            assert_eq!((body["prediction_update_applied"].as_bool(), body["preference_update_applied"].as_bool()), (Some(false), Some(false)));
        }
        let after = stats().await;
        for unchanged in ["listener_response", "internal_state", "external_observations", "preference_feedback",
            "preference_acceptance_rate", "missing_feedback", "vocabulary_entries", "projection_revision"] {
            assert_eq!(after[unchanged], before[unchanged], "{unchanged}");
        }
        assert_eq!((after["external_observations"].as_u64(), after["quarantined_observations"].as_u64()), (Some(2), Some(3)));
        assert_eq!((after["observations"]["self_heard"].as_u64(), after["self_diagnostics"]["scored"].as_u64()), (Some(1), Some(3)));
        assert_eq!((after["listener_response"]["scored"].as_u64(), after["preference_acceptance_rate"].as_f64()), (Some(2), Some(1.0)));
        assert_eq!((after["duplicate_observations"].as_u64(), after["llm_calls"].as_u64()), (Some(1), Some(0)));
        assert!(after["listener_response"]["mean_error"].as_f64().unwrap() < after["listener_response"]["mean_persistence_error"].as_f64().unwrap());

        // Invalid reports are refused whole.
        for (field, value) in [("correlation_id", serde_json::json!(uuid::Uuid::nil())), ("state", serde_json::json!([1.0])),
            ("action_features", serde_json::json!(vec![0.0; 9]))] {
            let mut bad = outcome("external_listener", Some("accept"));
            bad[field] = value;
            assert_eq!(send(&app, "POST", "/learning/feedback", bad).await.0, StatusCode::BAD_REQUEST, "{field}");
        }
        let mut unknown = outcome("external_listener", None);
        unknown["origin"] = "oracle".into();
        assert!(send(&app, "POST", "/learning/feedback", unknown).await.0.is_client_error(), "an origin outside the list is refused");
        assert_eq!(stats().await["external_observations"], 2);

        // Teaching: a listener may, the system itself may not.
        let teach = |origin: &str, scope: &str, label: &str, target: serde_json::Value| {
            serde_json::json!({"listener_scope": scope, "label": label, "target": target, "origin": origin})
        };
        let motif = |id: i64| serde_json::json!({"kind": "motif", "value": id});
        let (status, _, body) = send(&app, "POST", "/learning/teach", teach("external_listener", "household", "Aurora", motif(7))).await;
        let body = json(&body);
        assert_eq!((status, body["status"].as_str(), body["entry"]["label"].as_str()), (StatusCode::OK, Some("taught"), Some("aurora")));
        for origin in ["self_heard", "self_rendered", "internal_replay", "external_sensor"] {
            for label in ["aurora", "nova"] {
                let (status, _, body) = send(&app, "POST", "/learning/teach", teach(origin, "household", label, motif(666))).await;
                let body = json(&body);
                assert_eq!((status, body["quarantined"].as_bool(), body["reason"]["kind"].as_str()),
                    (StatusCode::FORBIDDEN, Some(true), Some("quarantined")), "{origin} {label}");
            }
        }
        let (status, _, body) = send(&app, "POST", "/learning/teach", teach("external_listener", "household", "aurora", motif(9))).await;
        assert_eq!((status, json(&body)["reason"]["current"]["value"].as_i64()), (StatusCode::CONFLICT, Some(7)));
        let slower = serde_json::json!({"kind": "prosody_adjust", "value": {"delta_tempo": -20.0, "delta_velocity": -0.2}});
        assert_eq!(send(&app, "POST", "/learning/teach", teach("external_listener", "household", "calmer", slower)).await.0, StatusCode::OK);
        assert_eq!(send(&app, "POST", "/learning/teach", teach("external_listener", "", "x", motif(1))).await.0, StatusCode::BAD_REQUEST);
        assert_eq!(send(&app, "POST", "/learning/teach", teach("external_listener", "household", &"x".repeat(600), motif(1))).await.0, StatusCode::BAD_REQUEST);

        // Resolving: deterministic, scoped, with provenance; reads only.
        let resolve = |scope: &str, label: &str| serde_json::json!({"listener_scope": scope, "label": label});
        let (status, _, body) = send(&app, "POST", "/learning/resolve", resolve("household", "Play aurora")).await;
        let body = json(&body);
        assert_eq!((status, body["found"].as_bool()), (StatusCode::OK, Some(true)));
        assert_eq!(body["entry"]["target"], motif(7), "the refused teachings changed nothing");
        assert_eq!((body["entry"]["origin"].as_str(), body["entry"]["revision"].as_u64()), (Some("external_listener"), Some(1)));
        for (scope, label) in [("office", "Play aurora"), ("household", "nova"), ("household", "play something")] {
            let (status, _, body) = send(&app, "POST", "/learning/resolve", resolve(scope, label)).await;
            assert_eq!((status, json(&body)["found"].as_bool()), (StatusCode::NOT_FOUND, Some(false)), "{scope} {label}");
        }
        assert_eq!(send(&app, "POST", "/learning/resolve", resolve("household", &"x".repeat(600))).await.0, StatusCode::BAD_REQUEST);

        // An explicit correction replaces the meaning and keeps the old one.
        let (status, _, body) = send(&app, "POST", "/learning/teach", teach("explicit_correction", "household", "aurora", motif(9))).await;
        let body = json(&body);
        assert_eq!((status, body["status"].as_str(), body["entry"]["revision"].as_u64()), (StatusCode::OK, Some("corrected"), Some(2)));
        assert_eq!(body["entry"]["history"][0]["target"], motif(7));
        let end = stats().await;
        assert_eq!((end["vocabulary_entries"].as_u64(), end["vocabulary_corrections"].as_u64(), end["quarantined_teachings"].as_u64()), (Some(2), Some(1), Some(8)));
    }

    #[tokio::test]
    async fn feedback_separates_objectives_verdicts_and_authorized_projection_changes() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let state = super::failure_status_tests::state().await;
        let app = app_router(state.clone());
        let post = |body| send(&app, "POST", "/learning/feedback", body);
        let mut event = serde_json::json!({
            "correlation_id": uuid::Uuid::from_u128(1), "expression_id": 7,
            "origin": "external_listener", "listener_scope": "a", "context": "b",
            "state": latent_json(0.0), "observed_embedding": latent_json(1.0),
            "feedback": "accept", "projection_revision": 9
        });
        let mut bad = event.clone();
        bad["observed_embedding"] = serde_json::json!(vec![1e38f32; crate::predictor::LATENT_DIM]);
        assert_eq!(post(bad.clone()).await.0, StatusCode::BAD_REQUEST);
        bad["observed_embedding"] = serde_json::Value::Null;
        bad["action_features"] = serde_json::json!(vec![0.0; 9]);
        assert_eq!(post(bad).await.0, StatusCode::BAD_REQUEST);
        assert_eq!(learning(&state).stats().external_observations, 0);
        assert_eq!(post(event.clone()).await.0, StatusCode::OK);
        event["objective"] = "internal_state".into();
        let second = json(&post(event.clone()).await.2);
        assert_eq!(second["prediction_update_applied"], true);
        assert_eq!(second["preference_update_applied"], false);
        event["correlation_id"] = serde_json::json!(uuid::Uuid::from_u128(2));
        event["feedback"] = serde_json::Value::Null;
        assert_eq!(json(&post(event.clone()).await.2)["prediction_update_applied"], true);
        event["feedback"] = "accept".into();
        let late = json(&post(event.clone()).await.2);
        assert_eq!(late["prediction_update_applied"], false);
        assert_eq!(late["preference_update_applied"], true);
        let stats = learning(&state).stats();
        assert_eq!((stats.listener_response.scored, stats.internal_state.scored, stats.preference_feedback), (1, 2, 2));

        event["feedback"] = serde_json::Value::Null;
        event["correlation_id"] = serde_json::json!(uuid::Uuid::from_u128(3));
        event["projection_revision"] = i64::MAX.into();
        assert_eq!(json(&post(event.clone()).await.2)["stale_projection"], true);
        for (id, from, to) in [(4, 9, 2), (5, 2, i64::MAX), (6, i64::MAX, 7)] {
            event["correlation_id"] = serde_json::json!(uuid::Uuid::from_u128(id));
            event["previous_projection_revision"] = from.into();
            event["projection_revision"] = to.into();
            assert_eq!(post(event.clone()).await.0, StatusCode::FORBIDDEN);
            assert_eq!(learning(&state).stats().projection_revision, Some(9));
            assert_eq!(learning(&state).stats().internal_state.scored, 2);
        }
    }

    fn blocker_and_contradiction() -> serde_json::Value {
        // The projector (1) failed and the talk (2) requires it; the room (3)
        // requires the talk. Two dates (41, 87) contradict each other.
        serde_json::json!({
            "nodes": [
                {"id": 1, "label": "projector works", "status": "observed_failed"},
                {"id": 2, "label": "talk can start"},
                {"id": 3, "label": "room is used"},
                {"id": 41, "label": "The meeting is on Friday", "status": "observed_active"},
                {"id": 87, "label": "The meeting is on Monday", "status": "observed_active"},
            ],
            "edges": [
                {"from": 2, "relation": "requires", "to": 1},
                {"from": 3, "relation": "requires", "to": 2},
                {"from": 41, "relation": "contradicts", "to": 87},
            ],
        })
    }

    #[tokio::test]
    async fn goal_and_sandbox_routes_are_scoped_and_change_nothing_by_default() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let _keys = EnvGuard::set(&[("RGW_READ_KEY", Some("test-read-key")), ("RGW_INGEST_KEY", Some("test-ingest-key")),
            ("RGW_APPROVE_KEY", Some("test-approve-key")), ("RGW_GOALS_ENABLED", None), ("RGW_SANDBOX_ENABLED", None)]);
        let state = super::failure_status_tests::state().await;
        let app = app_router(state.clone());
        let call = |method: &'static str, path: &'static str, key: Option<&'static str>| {
            use tower::ServiceExt;
            let mut request = Request::builder().method(method).uri(path).header("content-type", "application/json");
            if let Some(key) = key {
                request = request.header("X-RGW-Key", key);
            }
            app.clone().oneshot(request.body(axum::body::Body::from("{}")).unwrap())
        };
        // Reads need the read scope; everything that could change something is admin only.
        for path in ["/goals/state", "/sandbox/state"] {
            assert_eq!(route_scope("GET", path), Scope::Read, "{path}");
            assert_eq!(call("GET", path, None).await.unwrap().status(), StatusCode::UNAUTHORIZED, "{path}");
            for key in ["test-ingest-key", "test-approve-key"] {
                assert_eq!(call("GET", path, Some(key)).await.unwrap().status(), StatusCode::FORBIDDEN, "{path} {key}");
            }
            assert_ne!(call("GET", path, Some("test-read-key")).await.unwrap().status(), StatusCode::FORBIDDEN, "{path}");
        }
        for path in ["/goals/arbitrate", "/sandbox/stage", "/sandbox/validate"] {
            assert_eq!(route_scope("POST", path), Scope::Admin, "{path}");
            assert_eq!(call("POST", path, None).await.unwrap().status(), StatusCode::UNAUTHORIZED, "{path}");
            for key in ["test-read-key", "test-ingest-key", "test-approve-key"] {
                assert_eq!(call("POST", path, Some(key)).await.unwrap().status(), StatusCode::FORBIDDEN, "{path} {key}");
            }
        }

        // Only staging is enabled by default.
        let defaults = BrainState::from_env();
        assert!(!defaults.goals_enabled() && defaults.sandbox_enabled());
        state.brain.sandbox_enabled.store(false, std::sync::atomic::Ordering::Release);
        let (status, _, body) = send(&app, "GET", "/goals/state", serde_json::json!({})).await;
        let body = json(&body);
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!((body["enabled"].as_bool(), body["goals"].as_array().map(Vec::len), body["llm_calls"].as_u64()), (Some(false), Some(0), Some(0)));
        assert_eq!(body["max_active_goals"], crate::goals::MAX_ACTIVE_GOALS);

        // Disabled: a commit is refused, staging and validation are refused, and the queue stays empty.
        let mut commit = blocker_and_contradiction();
        commit["targets"] = serde_json::json!([3]);
        commit["commit"] = true.into();
        let (status, _, body) = send(&app, "POST", "/goals/arbitrate", commit).await;
        assert_eq!((status, json(&body)["reason"]["kind"].as_str()), (StatusCode::CONFLICT, Some("goals_disabled")));
        assert!(goal_queue(&state).goals().is_empty());
        let dream = serde_json::json!({"edges": [{"origin": "dream", "source_node": 1, "target_node": 2, "relation": "dream_insight", "coherence": 0.9}]});
        let (status, _, body) = send(&app, "POST", "/sandbox/stage", dream.clone()).await;
        assert_eq!((status, json(&body)["reason"]["kind"].as_str()), (StatusCode::CONFLICT, Some("sandbox_disabled")));
        let (status, _, body) = send(&app, "POST", "/sandbox/validate", blocker_and_contradiction()).await;
        assert_eq!((status, json(&body)["reason"]["kind"].as_str()), (StatusCode::CONFLICT, Some("sandbox_disabled")));

        let ordinary = serde_json::json!({"source_id":1,"target_id":2,"edge_type":"related"});
        assert_eq!(send(&app, "POST", "/edge", ordinary.clone()).await.0, StatusCode::CONFLICT);
        let tool = serde_json::json!({"tool":"edge_create", "params":ordinary});
        assert_eq!(send(&app, "POST", "/tools/execute", tool).await.0, StatusCode::CONFLICT);

        // Malformed staging is refused before the switch or the database is consulted.
        let stage = |edge: serde_json::Value| send(&app, "POST", "/sandbox/stage", serde_json::json!({"edges": [edge]}));
        for (bad, kind) in [
            (serde_json::json!({"origin": "dream", "source_node": 1, "target_node": 2, "relation": "similar", "coherence": 2.0}), "invalid_coherence"),
            (serde_json::json!({"origin": "dream", "source_node": 1, "target_node": 1, "relation": "similar", "coherence": 0.5}), "self_edge"),
            (serde_json::json!({"origin": "dream", "source_node": 1, "target_node": 2, "relation": "", "coherence": 0.5}), "invalid_relation"),
            (serde_json::json!({"origin": "dream", "source_node": 1, "target_node": 2, "relation": "similar", "coherence": 0.5, "ttl_secs": -1.0}), "invalid_ttl"),
            (serde_json::json!({"origin": "dream", "source_node": 1, "target_node": 2, "relation": "similar", "coherence": 0.5, "prediction_error": -0.5}), "invalid_prediction_error"),
        ] {
            let (status, _, body) = stage(bad).await;
            assert_eq!((status, json(&body)["reason"]["kind"].as_str()), (StatusCode::BAD_REQUEST, Some(kind)));
        }
        // An origin that is not speculation cannot be staged at all.
        let memory = serde_json::json!({"origin": "memory", "source_node": 1, "target_node": 2, "relation": "similar", "coherence": 0.5});
        assert_eq!(stage(memory).await.0, StatusCode::UNPROCESSABLE_ENTITY);
        let many = vec![dream["edges"][0].clone(); crate::sandbox::MAX_SANDBOX_EDGES + 1];
        assert_eq!(send(&app, "POST", "/sandbox/stage", serde_json::json!({"edges": many})).await.0, StatusCode::BAD_REQUEST);
        let observed = serde_json::json!({"observed_nodes": vec![1; crate::reasoning::MAX_REASONING_NODES + crate::sandbox::MAX_SANDBOX_NODES + 1]});
        assert_eq!(send(&app, "POST", "/sandbox/validate", observed).await.0, StatusCode::BAD_REQUEST);

        // Enabled, with the database gone: unavailable, said plainly, and nothing falls back to anywhere else.
        state.brain.sandbox_enabled.store(true, std::sync::atomic::Ordering::Release);
        let edge = serde_json::json!({"source_id": 1, "target_id": 2, "edge_type": " Dream_Insight "});
        for relation in ["related", " Dream_Insight "] {
            let mut proposal = edge.clone();
            proposal["edge_type"] = relation.into();
            assert_eq!(send(&app, "POST", "/edge", proposal.clone()).await.0, StatusCode::SERVICE_UNAVAILABLE);
            let tool = serde_json::json!({"tool":"edge_create", "params":proposal});
            assert_eq!(send(&app, "POST", "/tools/execute", tool).await.0, StatusCode::BAD_GATEWAY);
        }
        let notify = serde_json::json!({"edge_id":1,"source_id":1,"target_id":2,"delta":0.2,"edge_type":"hypothesis"});
        assert_eq!(send(&app, "POST", "/diverger/notify", notify).await.0, StatusCode::CONFLICT);
        for (method, path, body) in [("GET", "/sandbox/state", serde_json::json!({})), ("POST", "/sandbox/stage", dream), ("POST", "/sandbox/validate", blocker_and_contradiction())] {
            let (status, _, body) = send(&app, method, path, body).await;
            let text = String::from_utf8_lossy(&body).to_string();
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{path}: {text}");
            assert!(text.contains("sandbox_unavailable") && !text.contains("postgresql"), "{text}");
        }
    }

    #[tokio::test]
    async fn arbitration_previews_goals_escalates_on_a_blocker_and_commits_only_when_enabled() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let state = super::failure_status_tests::state().await;
        let app = app_router(state.clone());
        let before = (serde_json::to_value(&*state.self_model.lock().await).unwrap(), serde_json::to_value(learning(&state).stats()).unwrap());

        let mut request = blocker_and_contradiction();
        request["targets"] = serde_json::json!([3, 41]);
        request["learning_progress"] = serde_json::json!([
            {"region": "orbits", "e_prev": 0.8, "e_recent": 0.2},
            {"region": "static", "e_prev": 0.9, "e_recent": 0.9},
        ]);
        let (status, _, body) = send(&app, "POST", "/goals/arbitrate", request.clone()).await;
        let body = json(&body);
        assert_eq!(status, StatusCode::OK, "{body}");
        // A blocked goal and a contradiction: no habit goes ahead, and every reason is given.
        assert_eq!(body["arbitration"], serde_json::json!({"decision": "deliberate_plan", "reasons": [
            {"reason": "conflict", "count": 1}, {"reason": "goal_blocked"}, {"reason": "unknown_surprise"}, {"reason": "no_habit"},
        ]}));
        assert_eq!(body["signals"], serde_json::json!({"conflict_count": 1, "goal_blocked": true, "prediction_error": null}));
        // Backward chaining: the room needs the talk, the talk needs the projector, the projector failed.
        assert_eq!(body["sub_goals"], serde_json::json!([{"node": 1, "kind": "restore_prerequisite", "unblocks": 2, "depth": 2, "edge": 0}]));
        assert_eq!((body["chains"][0]["goal"].as_i64(), body["chains"][0]["goal_blocked"].as_bool()), (Some(3), Some(true)));
        let kinds: Vec<(String, String)> = body["goals"].as_array().unwrap().iter()
            .map(|goal| (goal["drive"].as_str().unwrap().to_owned(), goal["kind"].as_str().unwrap().to_owned())).collect();
        for expected in [("dependency_unblocking", "unblock"), ("epistemic_coherence", "resolve_conflict"), ("predictive_curiosity", "explore_region")] {
            assert!(kinds.contains(&(expected.0.to_owned(), expected.1.to_owned())), "{expected:?} in {kinds:?}");
        }
        let unblock = body["goals"].as_array().unwrap().iter().find(|goal| goal["kind"] == "unblock").unwrap();
        assert_eq!((unblock["target"].as_i64(), unblock["root_cause"].as_i64()), (Some(3), Some(1)));
        assert_eq!(unblock["predicate"], serde_json::json!({"check": "node_unblocked", "node": 3}));
        assert!(unblock["expires_at_secs"].as_f64().unwrap() > unblock["created_at_secs"].as_f64().unwrap());
        assert_eq!(body["goals"].as_array().unwrap().iter().filter(|goal| goal["kind"] == "explore_region").count(), 1, "flat error is not curiosity");
        assert_eq!((body["committed"].as_bool(), body["resources"]["llm_calls"].as_u64()), (Some(false), Some(0)));

        // A preview: no queue, no self-model, no learning changed.
        assert!(goal_queue(&state).goals().is_empty());
        let after = (serde_json::to_value(&*state.self_model.lock().await).unwrap(), serde_json::to_value(learning(&state).stats()).unwrap());
        assert_eq!(before, after);

        // Enabled and committed: the queue takes the observation in.
        state.brain.goals_enabled.store(true, std::sync::atomic::Ordering::Release);
        request["commit"] = true.into();
        let (status, _, body) = send(&app, "POST", "/goals/arbitrate", request.clone()).await;
        let committed = json(&body);
        assert_eq!((status, committed["committed"].as_bool()), (StatusCode::OK, Some(true)));
        let queued = goal_queue(&state).goals().len();
        assert_eq!(queued, committed["update"]["added"].as_array().unwrap().len());
        assert!((3..=crate::goals::MAX_ACTIVE_GOALS).contains(&queued));
        let listed = json(&send(&app, "GET", "/goals/state", serde_json::json!({})).await.2);
        assert_eq!((listed["enabled"].as_bool(), listed["goals"].as_array().map(Vec::len)), (Some(true), Some(queued)));

        // The projector is repaired: the unblocking goal is verified done, the contradiction stays.
        request["nodes"][0]["status"] = "resolved".into();
        let repaired = json(&send(&app, "POST", "/goals/arbitrate", request.clone()).await.2);
        assert_eq!(repaired["update"]["completed"].as_array().unwrap().len(), 1, "{repaired}");
        assert_eq!(repaired["signals"]["goal_blocked"], false);
        assert!(repaired["sub_goals"].as_array().unwrap().is_empty());
        assert!(goal_queue(&state).goals().iter().all(|goal| !matches!(goal.proposal.kind, crate::goals::GoalKind::Unblock { .. })));
        assert_eq!(goal_queue(&state).completed_total(), 1);

        // Bounds are enforced before any work.
        for (field, len) in [("targets", crate::goals::MAX_GOAL_TARGETS + 1), ("actions", crate::reasoning::MAX_PLAN_ACTIONS + 1)] {
            let mut over = serde_json::json!({});
            over[field] = if field == "targets" { serde_json::json!(vec![1; len]) } else {
                (0..len).map(|i| serde_json::json!({"action_id": format!("a{i}")})).collect::<Vec<_>>().into()
            };
            assert_eq!(send(&app, "POST", "/goals/arbitrate", over).await.0, StatusCode::BAD_REQUEST, "{field}");
        }
        let regions: Vec<_> = (0..=crate::goals::MAX_PROGRESS_REGIONS).map(|i| serde_json::json!({"region": format!("r{i}"), "e_prev": 0.5, "e_recent": 0.1})).collect();
        assert_eq!(send(&app, "POST", "/goals/arbitrate", serde_json::json!({"learning_progress": regions})).await.0, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn a_taught_habit_is_released_only_for_its_listener_when_approved_and_calm() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let _env = EnvGuard::set(&[("RGW_TTS_ENGINE", None)]);
        let state = super::failure_status_tests::state().await;
        let app = app_router(state.clone());
        let arbitrate = |extra: serde_json::Value| {
            let mut body = serde_json::json!({
                "listener_scope": "household", "context": "evening", "prediction_error": 0.1,
                "actions": [
                    {"action_id": "say-friday", "approved": true, "expression_id": 41},
                    {"action_id": "say-nine", "approved": true, "expression_id": 87},
                ],
            });
            for (key, value) in extra.as_object().unwrap() {
                body[key] = value.clone();
            }
            let app = app.clone();
            async move { json(&send(&app, "POST", "/goals/arbitrate", body).await.2)["arbitration"].clone() }
        };
        let reasons = |arbitration: &serde_json::Value| arbitration["reasons"].as_array().unwrap().iter().map(|r| r["reason"].as_str().unwrap().to_owned()).collect::<Vec<_>>();

        // Nothing was ever taught: there is no habit to release.
        let untaught = arbitrate(serde_json::json!({})).await;
        assert_eq!((untaught["decision"].as_str(), reasons(&untaught)), (Some("deliberate_plan"), vec!["no_habit".to_owned()]));

        // The household hears the Friday line and accepts it, six evenings running.
        for round in 0..6 {
            let rendered = json(&send(&app, "POST", "/expression/render", two_utterances()).await.2);
            assert_eq!(rendered["utterance"]["id"].as_i64(), Some(41), "round {round}");
            let report = serde_json::json!({"correlation_id": rendered["correlation_id"], "origin": "external_listener", "feedback": "accept", "reply_text": "Yes, thanks."});
            assert_eq!(send(&app, "POST", "/learning/feedback", report).await.0, StatusCode::OK);
            if round == 0 {
                // One acceptance is a preference, not yet a habit.
                let early = arbitrate(serde_json::json!({})).await;
                assert_eq!(reasons(&early), ["low_habit_confidence"]);
            }
        }
        let habit = arbitrate(serde_json::json!({})).await;
        assert_eq!((habit["decision"].as_str(), habit["habit"]["action_id"].as_str(), habit["habit"]["expression_id"].as_i64()), (Some("habit"), Some("say-friday"), Some(41)));
        assert_eq!((habit["habit"]["evidence"].as_u64(), habit["habit"]["utility"].as_f64()), (Some(6), Some(1.0)));

        let omitted = serde_json::json!({
            "listener_scope": "household", "context": "evening",
            "actions": [{"action_id": "say-friday", "approved": true, "expression_id": 41}],
        });
        let (status, _, body) = send(&app, "POST", "/goals/arbitrate", omitted).await;
        assert_eq!(status, StatusCode::OK);
        let held = &json(&body)["arbitration"];
        assert_eq!(held["decision"], "deliberate_plan");
        assert_eq!(reasons(held), ["unknown_surprise"]);
        assert_eq!(reasons(&arbitrate(serde_json::json!({"prediction_error": null})).await), ["unknown_surprise"]);

        // Another listener's scope, or another situation, has no such habit.
        for scope in [serde_json::json!({"listener_scope": "office"}), serde_json::json!({"context": "morning"})] {
            assert_eq!(reasons(&arbitrate(scope).await), ["no_habit"]);
        }
        // An action that is not approved is never a habit, however well liked.
        let unapproved = serde_json::json!({"actions": [{"action_id": "say-friday", "approved": false, "expression_id": 41}]});
        assert_eq!(reasons(&arbitrate(unapproved).await), ["no_habit"]);
        // Nor is one whose prerequisite failed.
        let illegal = serde_json::json!({
            "nodes": [{"id": 9, "status": "observed_failed"}],
            "actions": [{"action_id": "say-friday", "approved": true, "expression_id": 41, "requires": [9]}],
        });
        assert_eq!(reasons(&arbitrate(illegal).await), ["no_habit"]);
        // Surprise, a contradiction or a blocked goal each hold the habit back.
        assert_eq!(reasons(&arbitrate(serde_json::json!({"prediction_error": 0.9})).await), ["surprise"]);
        let mut troubled = blocker_and_contradiction();
        troubled["targets"] = serde_json::json!([2]);
        assert_eq!(reasons(&arbitrate(troubled).await), ["conflict", "goal_blocked"]);
        // Arbitration rendered nothing and taught nothing.
        let stats = learning(&state).stats();
        assert_eq!((stats.rendered_expressions, stats.preference_feedback), (6, 6));
    }

    fn two_utterances() -> serde_json::Value {
        serde_json::json!({
            "listener_scope": "household",
            "context": "evening",
            "candidates": [
                {"id": 41, "source_nodes": [41], "text": "The meeting is on Friday.",
                 "approved": true, "listener_scope": "household", "relevance": 0.5},
                {"id": 87, "source_nodes": [87], "text": "The plan is to leave at nine.",
                 "approved": true, "listener_scope": "household", "relevance": 0.5},
            ],
        })
    }

    #[tokio::test]
    async fn blocked_learning_refuses_mutations_but_keeps_preview_available() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let state = super::failure_status_tests::state().await;
        learning(&state).save_blocked.store(true, std::sync::atomic::Ordering::Release);
        let app = app_router(state.clone());
        let teach = serde_json::json!({"origin":"external_listener", "listener_scope":"room", "label":"tone",
            "target":{"kind":"motif", "value":1}});
        let feedback = serde_json::json!({"origin":"external_listener", "expression_id":41,
            "correlation_id":uuid::Uuid::new_v4(), "feedback":"accept"});
        for (route, body) in [("/expression/render", two_utterances()), ("/learning/teach", teach), ("/learning/feedback", feedback)] {
            assert_eq!(send(&app, "POST", route, body).await.0, StatusCode::SERVICE_UNAVAILABLE, "{route}");
        }
        assert_eq!(send(&app, "POST", "/expression/preview", two_utterances()).await.0, StatusCode::OK);
        assert_eq!(learning(&state).generation(), 0);
    }

    #[tokio::test]
    async fn rendered_feedback_without_caller_latents_flips_the_next_ranking() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let _env = EnvGuard::set(&[("RGW_TTS_ENGINE", None)]);
        let state = super::failure_status_tests::state().await;
        let app = app_router(state.clone());
        let request = two_utterances();
        let preview = |body: serde_json::Value| async { json(&send(&app, "POST", "/expression/preview", body).await.2) };

        // Before any feedback the two tie, and the lower id leads.
        let before = preview(request.clone()).await;
        assert_eq!((before["utterance"]["id"].as_i64(), before["learned_utilities"].as_u64()), (Some(41), Some(0)));
        assert_eq!(before["utterance"]["text"], "The meeting is on Friday.");

        // Render it. The server records what it rendered; nothing is learned yet.
        let (status, _, body) = send(&app, "POST", "/expression/render", request.clone()).await;
        let rendered = json(&body);
        assert_eq!((status, rendered["utterance"]["id"].as_i64()), (StatusCode::OK, Some(41)));
        let correlation_id = rendered["correlation_id"].clone();
        let stats = learning(&state).stats();
        assert_eq!((stats.rendered_expressions, stats.external_observations, stats.preference_feedback), (1, 0, 0));

        // The listener did not want that one. The whole report is four fields.
        let report = serde_json::json!({
            "correlation_id": correlation_id, "origin": "external_listener",
            "feedback": "reject", "reply_text": "No, not that one.",
        });
        for (field, claim) in [("listener_scope", serde_json::json!("other")), ("context", "other".into()),
                               ("expression_id", 87.into()), ("projection_revision", 3.into())] {
            let mut mismatch = report.clone();
            mismatch[field] = claim;
            assert_eq!(send(&app, "POST", "/learning/feedback", mismatch).await.0, StatusCode::CONFLICT);
        }
        assert_eq!(learning(&state).stats().preference_feedback, 0);
        let (status, _, body) = send(&app, "POST", "/learning/feedback", report.clone()).await;
        let receipt = json(&body);
        assert_eq!(status, StatusCode::OK, "{receipt}");
        assert_eq!((receipt["attributed"].as_bool(), receipt["disposition"].as_str()), (Some(true), Some("applied")));
        assert_eq!((receipt["preference_update_applied"].as_bool(), receipt["preference_utility"].as_f64()), (Some(true), Some(-1.0)));
        // No projection is fitted (JEPA off): the reply is not turned into a latent, and nothing pretends it was.
        assert_eq!((receipt["reply_projected"].as_bool(), receipt["prediction_update_applied"].as_bool()), (Some(false), Some(false)));
        assert_eq!(learning(&state).bandit().utility(&crate::learning::preference_context("household", "evening"), 41), Some(-1.0));

        // The next choice is different, because of what was learned.
        let after = preview(request.clone()).await;
        assert_eq!((after["utterance"]["id"].as_i64(), after["learned_utilities"].as_u64()), (Some(87), Some(1)));
        assert_eq!(after["utterance"]["text"], "The plan is to leave at nine.");
        assert_eq!(after["packet"]["facts"][1]["utterance"]["id"], 41);
        assert!(after["packet"]["facts"][1]["score"].as_f64().unwrap() < after["packet"]["facts"][0]["score"].as_f64().unwrap());
        let rerendered = json(&send(&app, "POST", "/expression/render", request.clone()).await.2);
        assert_eq!(rerendered["utterance"]["id"], 87);
        // Learned per situation: the morning knows nothing of the evening.
        let mut morning = request.clone();
        morning["context"] = "morning".into();
        assert_eq!(preview(morning).await["utterance"]["id"], 41);
        // An explicit value from the caller is not overridden by learning.
        let mut explicit = request.clone();
        explicit["candidates"][0]["listener_utility"] = 1.0.into();
        let overridden = preview(explicit).await;
        assert_eq!((overridden["utterance"]["id"].as_i64(), overridden["learned_utilities"].as_u64()), (Some(41), Some(0)));
        // Learning never opens a gate: an unapproved favourite stays out.
        let mut gated = request.clone();
        gated["candidates"][1]["approved"] = false.into();
        gated["candidates"][1]["listener_utility"] = 1.0.into();
        assert_eq!(preview(gated).await["utterance"]["id"], 41);

        // The rendering voted once. A replay, and the same id dressed up as
        // another scope, expression and verdict, cannot vote again.
        let mut spoofed = report.clone();
        spoofed["feedback"] = "accept".into();
        spoofed["listener_scope"] = "office".into();
        spoofed["expression_id"] = 87.into();
        assert_eq!(send(&app, "POST", "/learning/feedback", spoofed).await.0, StatusCode::CONFLICT);
        for retry in [report.clone(), report.clone()] {
            let again = json(&send(&app, "POST", "/learning/feedback", retry).await.2);
            assert_eq!((again["disposition"].as_str(), again["update_applied"].as_bool()), (Some("duplicate"), Some(false)));
        }
        let stats = learning(&state).stats();
        assert_eq!((stats.preference_feedback, stats.external_observations, stats.duplicate_observations), (1, 1, 2));
        assert_eq!(learning(&state).bandit().utility(&crate::learning::preference_context("office", ""), 87), None);

        // A reply can only be attributed to something this server rendered.
        let mut unknown = report.clone();
        unknown["correlation_id"] = serde_json::json!(uuid::Uuid::new_v4());
        let (status, _, body) = send(&app, "POST", "/learning/feedback", unknown.clone()).await;
        assert_eq!((status, json(&body)["reason"]["kind"].as_str()), (StatusCode::NOT_FOUND, Some("unknown_correlation_id")));
        unknown["reply_text"] = serde_json::Value::Null;
        let (status, _, body) = send(&app, "POST", "/learning/feedback", unknown).await;
        assert_eq!((status, json(&body)["reason"]["kind"].as_str()), (StatusCode::BAD_REQUEST, Some("missing_expression_id")));
        let mut long = report.clone();
        long["reply_text"] = "x".repeat(MAX_REPLY_CHARS + 1).into();
        assert_eq!(send(&app, "POST", "/learning/feedback", long).await.0, StatusCode::BAD_REQUEST);
        // A refusal rendered nothing, so its id attributes nothing.
        let mut refused = request.clone();
        refused["utterance_id"] = 999.into();
        let (status, _, body) = send(&app, "POST", "/expression/render", refused).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let mut about_refusal = report.clone();
        about_refusal["correlation_id"] = json(&body)["correlation_id"].clone();
        assert_eq!(send(&app, "POST", "/learning/feedback", about_refusal).await.0, StatusCode::NOT_FOUND);
        // The system's own account of a rendering is quarantined like any other.
        let third = json(&send(&app, "POST", "/expression/render", request.clone()).await.2);
        let own = serde_json::json!({"correlation_id": third["correlation_id"], "origin": "self_heard", "feedback": "accept", "reply_text": "lovely"});
        let own = json(&send(&app, "POST", "/learning/feedback", own).await.2);
        assert_eq!((own["quarantined"].as_bool(), own["preference_update_applied"].as_bool()), (Some(true), Some(false)));
        assert_eq!(learning(&state).stats().preference_feedback, 1);
        assert!(crate::predictor::engine().is_none(), "RGW_JEPA_MODE stays off by default");
    }

    /// An observing engine of its own (not the process-wide one) over the
    /// synthetic graph, which is structured enough for the model to show skill.
    fn local_engine(seed: u64) -> (Arc<crate::predictor::Engine>, Vec<crate::predictor::NodeInput>) {
        let (nodes, edges) = crate::predictor::synthetic_graph(seed, 20, 64);
        let engine = Arc::new(crate::predictor::Engine::new(crate::predictor::JepaMode::Observe, "live-loop-test"));
        engine.publish(crate::predictor::Model::fit(&nodes, &edges, None));
        (engine, nodes)
    }

    #[tokio::test]
    async fn a_reply_is_embedded_and_projected_by_the_server_when_a_projection_is_fitted() {
        let state = super::failure_status_tests::state().await;
        let (engine, nodes) = local_engine(7);
        let revision = engine.model().revision();
        assert!(revision != 0);
        // The reply embeds to the neighbourhood of node 5. This test's runtime
        // has one thread, the one running this function: inference must
        // happen on another (the blocking pool), never on the reactor.
        let reply_embedding = nodes[4].embedding.clone();
        let reactor = std::thread::current().id();
        let off_reactor = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = off_reactor.clone();
        engine.set_embedder(Arc::new(move |text: &str| {
            if std::thread::current().id() != reactor {
                counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            (!text.is_empty()).then(|| reply_embedding.clone())
        }));
        let mut request = two_utterances();
        // Grounded in nodes the latent model knows.
        request["candidates"][0]["source_nodes"] = serde_json::json!([1]);
        request["candidates"][1]["source_nodes"] = serde_json::json!([2]);
        let render = |engine: Arc<crate::predictor::Engine>| {
            let request: ExpressionRequest = serde_json::from_value(request.clone()).unwrap();
            let state = state.clone();
            async move { render_expression(&state, Some(engine), request).await.ok().unwrap().1.0.correlation_id.unwrap() }
        };
        let feedback = |engine: Arc<crate::predictor::Engine>, id: uuid::Uuid, verdict: &str| {
            let request: FeedbackRequest = serde_json::from_value(serde_json::json!({
                "correlation_id": id, "origin": "external_listener", "feedback": verdict, "reply_text": "Friday works for me.",
            })).unwrap();
            let state = state.clone();
            async move { record_feedback(&state, Some(engine), request).await.unwrap().0 }
        };

        let first = render(engine.clone()).await;
        let record = learning(&state).rendered(first).unwrap().clone();
        assert_eq!((record.expression_id, record.listener_scope.as_str(), record.context.as_str()), (41, "household", "evening"));
        assert_eq!(record.projection_revision, Some(revision));
        assert_eq!(record.state_latent, engine.model().encode_path(&[1]), "the state is the server's, from the live model");
        assert_eq!(record.action_features.len(), crate::expression::PLAN_ACTION_FEATURES);

        let receipt = feedback(engine.clone(), first, "accept").await;
        assert!(receipt.attributed && receipt.reply_projected);
        assert_eq!(off_reactor.load(std::sync::atomic::Ordering::SeqCst), 1, "embedded once, off the reactor");
        assert!(receipt.receipt.prediction_update_applied && receipt.receipt.preference_update_applied);
        let score = receipt.receipt.prediction.unwrap();
        let expected = crate::reasoning::distance(&record.state_latent.unwrap(), &engine.model().project(&nodes[4].embedding).unwrap()).unwrap() as f32;
        assert_eq!(score.persistence_error, expected, "scored against the projected reply, before the update");
        let stats = learning(&state).stats();
        assert_eq!((stats.listener_response.scored, stats.projection_revision, stats.stale_projection_observations), (1, Some(revision), 0));

        // Rendered under one projection, answered under another: the verdict
        // still counts, the latents are not compared across projections.
        let second = render(engine.clone()).await;
        let (other, _) = crate::predictor::synthetic_graph(8, 20, 64);
        let (_, edges) = crate::predictor::synthetic_graph(8, 20, 64);
        engine.publish(crate::predictor::Model::fit(&other, &edges, None));
        assert_ne!(engine.model().revision(), revision);
        let legacy = serde_json::from_value(serde_json::json!({
            "correlation_id": uuid::Uuid::new_v4(), "expression_id": 41, "origin": "external_listener",
            "projection_revision": engine.model().projection().unwrap().revision(),
            "state": latent_json(0.0), "observed_embedding": latent_json(1.0)
        })).unwrap();
        assert!(matches!(record_feedback(&state, Some(engine.clone()), legacy).await, Err((StatusCode::CONFLICT, _))));
        let late = feedback(engine.clone(), second, "reject").await;
        assert!(late.attributed && !late.reply_projected && !late.receipt.prediction_update_applied && late.receipt.preference_update_applied);
        assert_eq!(learning(&state).stats().listener_response.scored, 1);
        assert_eq!(learning(&state).stats().projection_resets, 0, "a reply never resets the predictor");
    }

    #[tokio::test]
    async fn a_cue_in_taught_words_changes_motif_prosody_and_utterance() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let _env = EnvGuard::set(&[("RGW_TTS_ENGINE", None)]);
        let state = super::failure_status_tests::state().await;
        let app = app_router(state.clone());
        let teach = |label: &str, target: serde_json::Value| {
            let body = serde_json::json!({"listener_scope": "household", "label": label, "target": target, "origin": "external_listener"});
            async { send(&app, "POST", "/learning/teach", body).await.0 }
        };
        let calmer = serde_json::json!({"kind": "prosody_adjust", "value": {"delta_tempo": -20.0, "delta_velocity": -0.2}});
        assert_eq!(teach("aurora", serde_json::json!({"kind": "motif", "value": 7})).await, StatusCode::OK);
        assert_eq!(teach("calmer", calmer.clone()).await, StatusCode::OK);
        assert_eq!(teach("the plan", serde_json::json!({"kind": "node", "value": 87})).await, StatusCode::OK);

        let request = two_utterances();
        let preview = |body: serde_json::Value| async { json(&send(&app, "POST", "/expression/preview", body).await.2) };
        let plain = preview(request.clone()).await;
        assert!(plain.get("cues").is_none() && plain.get("motif").is_none());
        let (rate, intensity) = (plain["prosody"]["rate_wpm"].as_i64().unwrap(), plain["prosody"]["intensity"].as_f64().unwrap());

        let mut cued = request.clone();
        cued["cue_text"] = "Play aurora, calmer".into();
        let heard = preview(cued.clone()).await;
        assert_eq!(heard["cues"], serde_json::json!([
            {"label": "aurora", "target": {"kind": "motif", "value": 7}, "effect": "motif"},
            {"label": "calmer", "target": calmer, "effect": "prosody"},
        ]));
        assert_eq!(heard["motif"], 7);
        assert_eq!(heard["prosody"]["rate_wpm"].as_i64(), Some(rate - 20));
        assert!((heard["prosody"]["intensity"].as_f64().unwrap() - (intensity - 0.2)).abs() < 1e-6);
        assert_eq!(heard["utterance"], plain["utterance"], "a cue about delivery changes how, not what");
        assert_eq!(preview(cued.clone()).await["prosody"], heard["prosody"], "deterministic");

        // Rendered: the taught motif is the composer's seed, the same every time.
        let mut render = cued.clone();
        render["audio"] = "midi".into();
        render["bars"] = 2.into();
        let composed = json(&send(&app, "POST", "/expression/render", render.clone()).await.2);
        assert_eq!(composed["motif"], 7);
        assert_eq!(json(&send(&app, "POST", "/expression/render", render.clone()).await.2)["midi_base64"], composed["midi_base64"]);
        // It is the piece a composer seeded with 7 writes, whatever seed the request carried...
        let mut seeded = request.clone();
        seeded["audio"] = "midi".into();
        seeded["bars"] = 2.into();
        seeded["seed"] = 7.into();
        let by_seed = json(&send(&app, "POST", "/expression/render", seeded.clone()).await.2);
        assert_eq!(composed["midi_base64"], by_seed["midi_base64"]);
        assert_eq!(composed["composer_state"], by_seed["composer_state"]);
        render["seed"] = 1234.into();
        assert_eq!(json(&send(&app, "POST", "/expression/render", render.clone()).await.2)["composer_state"], by_seed["composer_state"]);
        // ...and not the piece the same request gets without the cue.
        seeded["seed"] = 1234.into();
        assert_ne!(json(&send(&app, "POST", "/expression/render", seeded).await.2)["composer_state"]["motif"], composed["composer_state"]["motif"]);

        // A label that names a node asks for the utterance grounded there.
        let mut wish = request.clone();
        wish["cue_text"] = "tell me the plan, calmer".into();
        let granted = preview(wish.clone()).await;
        assert_eq!((granted["utterance"]["id"].as_i64(), granted["cues"][0]["effect"].as_str()), (Some(87), Some("utterance")));
        assert_eq!(granted["prosody"]["rate_wpm"].as_i64(), Some(rate - 20));
        // A wish is not a demand: when the gates do not admit it, the ranking stands.
        wish["candidates"][1]["approved"] = false.into();
        let denied = preview(wish).await;
        assert_eq!((denied["status"].as_str(), denied["utterance"]["id"].as_i64(), denied["cues"][0]["effect"].as_str()), (Some("approved"), Some(41), Some("none")));

        // Another listener never taught these words.
        let mut office = cued.clone();
        office["listener_scope"] = "office".into();
        let stranger = preview(office).await;
        assert_eq!((stranger["cues"].as_array().map(Vec::len), stranger.get("motif").is_none()), (Some(0), true));
        let mut long = request.clone();
        long["cue_text"] = "x".repeat(crate::learning::MAX_RESOLVE_CHARS + 1).into();
        assert_eq!(send(&app, "POST", "/expression/preview", long).await.0, StatusCode::BAD_REQUEST);
        assert_eq!(learning(&state).stats().vocabulary_entries, 3, "resolving reads only");
    }

    #[tokio::test]
    async fn the_planner_reads_learned_preference_and_the_live_transition_model() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let state = super::failure_status_tests::state().await;
        let app = app_router(state.clone());
        // The household came to like expression 5 and to dislike expression 6, in the evening.
        for (id, expression_id, verdict) in [(1u128, 5, "accept"), (2, 6, "stop")] {
            let body = serde_json::json!({"correlation_id": uuid::Uuid::from_u128(id), "expression_id": expression_id,
                "origin": "external_listener", "feedback": verdict, "listener_scope": "household", "context": "evening"});
            assert_eq!(send(&app, "POST", "/learning/feedback", body).await.0, StatusCode::OK);
        }
        let limit = crate::reasoning::MAX_LATENT_ABS;
        let mut request = serde_json::json!({
            "state": latent_json(0.0), "goal": latent_json(2.0), "horizon": 1,
            "listener_scope": "household", "context": "evening",
            "actions": [
                // Equal progress: only preference can tell these apart.
                {"action_id": "a_disliked", "delta": latent_json(1.0), "approved": true, "expression_id": 6},
                {"action_id": "b_liked", "delta": latent_json(1.0), "approved": true, "expression_id": 5},
                {"action_id": "c_unknown", "delta": latent_json(1.0), "approved": true, "expression_id": 9},
                {"action_id": "d_explicit", "delta": latent_json(1.0), "approved": true, "expression_id": 5, "utility": -0.5},
                // Valid deltas whose sum leaves the latent range.
                {"action_id": "far", "delta": latent_json(limit), "approved": true},
                {"action_id": "farther", "delta": latent_json(limit), "approved": true},
            ],
        });
        let (status, _, body) = send(&app, "POST", "/reasoning/plan", request.clone()).await;
        let plan = json(&body);
        assert_eq!(status, StatusCode::OK, "{plan}");
        assert_eq!((plan["best"]["steps"][0]["action_id"].as_str(), plan["best"]["steps"][0]["utility"].as_f64()), (Some("b_liked"), Some(1.0)));
        assert_eq!((plan["learned_utilities"].as_u64(), plan["transition_model"].as_str(), plan["predicted_actions"].as_u64()), (Some(2), Some("delta"), Some(0)));
        let order: Vec<&str> = plan["ranked"].as_array().unwrap().iter().map(|p| p["steps"][0]["action_id"].as_str().unwrap()).take(4).collect();
        assert_eq!(order, ["b_liked", "c_unknown", "d_explicit", "a_disliked"], "liked, no evidence, the caller's own -0.5, disliked");
        // Without a listener there is nothing learned to read: the tie goes to the lower id.
        let mut anonymous = request.clone();
        anonymous["listener_scope"] = "".into();
        let plain = json(&send(&app, "POST", "/reasoning/plan", anonymous).await.2);
        assert_eq!((plain["best"]["steps"][0]["action_id"].as_str(), plain["learned_utilities"].as_u64()), (Some("a_disliked"), Some(0)));

        // A longer horizon walks into the out-of-range branch and the plan survives it.
        request["horizon"] = 3.into();
        let (status, _, body) = send(&app, "POST", "/reasoning/plan", request.clone()).await;
        let deep = json(&body);
        assert_eq!(status, StatusCode::OK, "{deep}");
        assert_eq!(deep["best"]["final_distance"].as_f64(), Some(0.0));
        for ranked in deep["ranked"].as_array().unwrap() {
            let steps: Vec<&str> = ranked["steps"].as_array().unwrap().iter().map(|s| s["action_id"].as_str().unwrap()).collect();
            assert!(!(steps.contains(&"far") && steps.contains(&"farther")), "{steps:?}");
        }
        // Invalid inputs are still refused up front.
        let mut invalid = request.clone();
        invalid["actions"][4]["delta"] = latent_json(limit * 2.0);
        assert_eq!(send(&app, "POST", "/reasoning/plan", invalid).await.0, StatusCode::BAD_REQUEST);

        // Graph and latent sources are checked before any work.
        let reason = |body: serde_json::Value| async { let (status, _, body) = send(&app, "POST", "/reasoning/plan", body).await; (status, json(&body)["reason"]["kind"].as_str().map(str::to_owned)) };
        let mut by_nodes = request.clone();
        by_nodes["state"] = serde_json::Value::Null;
        assert_eq!(reason(by_nodes.clone()).await, (StatusCode::BAD_REQUEST, Some("missing_latent".into())));
        by_nodes["state_nodes"] = serde_json::json!([1]);
        assert_eq!(reason(by_nodes.clone()).await, (StatusCode::BAD_REQUEST, Some("unknown_latent_nodes".into())), "no fitted model while JEPA is off");
        let mut both = request.clone();
        both["seed_node_ids"] = serde_json::json!([1]);
        both["nodes"] = serde_json::json!([{"id": 1}]);
        assert_eq!(reason(both).await, (StatusCode::BAD_REQUEST, Some("ambiguous_graph".into())));
        let mut seeded = request.clone();
        seeded["seed_node_ids"] = serde_json::json!([1, 2]);
        assert_eq!(reason(seeded.clone()).await, (StatusCode::SERVICE_UNAVAILABLE, Some("graph_unavailable".into())), "this test has no database");
        seeded["seed_node_ids"] = serde_json::json!((0..=crate::reasoning::MAX_REASONING_NODES as i32).collect::<Vec<_>>());
        assert_eq!(reason(seeded).await, (StatusCode::BAD_REQUEST, Some("too_many_seeds".into())));
        let wrapped = serde_json::json!({"graph": {"nodes": [{"id": 1, "status": "observed_failed"}, {"id": 2}],
            "edges": [{"from": 2, "relation": "requires", "to": 1}]}});
        let evaluated = json(&send(&app, "POST", "/reasoning/evaluate", wrapped).await.2);
        assert_eq!(evaluated["report"]["deductions"][0]["fact"], "blocked");
        assert!(evaluated.get("graph").is_none(), "an inline graph is not echoed");
        let mut meta = two_utterances();
        meta["seed_node_ids"] = serde_json::json!([41]);
        assert_eq!(send(&app, "POST", "/expression/preview", meta).await.0, StatusCode::SERVICE_UNAVAILABLE);

        // With an observing engine whose model showed skill, an action that
        // names a relation moves the state the way that model predicts.
        let (engine, _) = local_engine(7);
        let model = engine.model();
        assert!(model.skill().skilled);
        let live: PlanRequest = serde_json::from_value(serde_json::json!({
            "state_nodes": [1], "goal_nodes": [2], "horizon": 1,
            "actions": [
                {"action_id": "follow", "relation": "leads_to", "approved": true},
                {"action_id": "guess", "relation": "no_such_relation", "delta": latent_json(0.0), "approved": true},
            ],
        })).unwrap();
        let planned = plan_request(&state, Some(engine.clone()), live).await.unwrap().0;
        let (start, goal) = (model.encode_path(&[1]).unwrap(), model.encode_path(&[2]).unwrap());
        let predicted = model.predict(&start, model.relation_named("leads_to").unwrap());
        let expected = crate::reasoning::distance(&predicted, &goal).unwrap() as f32;
        assert_eq!((planned["best"]["steps"][0]["action_id"].as_str(), planned["predicted_actions"].as_u64()), (Some("follow"), Some(1)));
        assert_eq!(planned["best"]["final_distance"].as_f64(), Some(expected as f64), "the step is the live model's prediction");
        assert!(expected < planned["initial_distance"].as_f64().unwrap() as f32 * 0.5, "and the model is good at this graph");
        assert_ne!(planned["transition_model"], "delta");
    }

    #[tokio::test]
    async fn reasoning_and_learning_routes_keep_the_existing_key_scopes() {
        use tower::ServiceExt;
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let _keys = EnvGuard::set(&[("RGW_READ_KEY", Some("test-read-key")), ("RGW_INGEST_KEY", Some("test-ingest-key")),
            ("RGW_APPROVE_KEY", Some("test-approve-key"))]);
        let app = app_router(super::failure_status_tests::state().await);
        let call = |method: &'static str, path: &'static str, key: Option<&'static str>| {
            let mut request = Request::builder().method(method).uri(path).header("content-type", "application/json");
            if let Some(key) = key {
                request = request.header("X-RGW-Key", key);
            }
            app.clone().oneshot(request.body(axum::body::Body::from("{}")).unwrap())
        };
        for path in ["/reasoning/evaluate", "/reasoning/plan", "/learning/feedback", "/learning/teach", "/learning/resolve"] {
            assert_eq!(route_scope("POST", path), Scope::Admin, "{path}");
            assert_eq!(call("POST", path, None).await.unwrap().status(), StatusCode::UNAUTHORIZED, "{path}");
            for key in ["test-read-key", "test-ingest-key", "test-approve-key"] {
                assert_eq!(call("POST", path, Some(key)).await.unwrap().status(), StatusCode::FORBIDDEN, "{path} {key}");
            }
            // With the admin key the request reaches the handler (and its validation).
            assert_ne!(call("POST", path, Some("test-admin-key")).await.unwrap().status(), StatusCode::FORBIDDEN, "{path}");
        }
        assert_eq!(route_scope("GET", "/learning/stats"), Scope::Read);
        assert_eq!(call("GET", "/learning/stats", None).await.unwrap().status(), StatusCode::UNAUTHORIZED);
        for (key, expected) in [("test-read-key", StatusCode::OK), ("test-admin-key", StatusCode::OK),
            ("test-ingest-key", StatusCode::FORBIDDEN), ("test-approve-key", StatusCode::FORBIDDEN)] {
            assert_eq!(call("GET", "/learning/stats", Some(key)).await.unwrap().status(), expected, "{key}");
        }
        assert_eq!(call("POST", "/reasoning/evaluate", Some("test-admin-key")).await.unwrap().status(), StatusCode::OK, "an empty graph is a valid graph");

        // The shared rate limit applies to the new routes like any other.
        let mut limited = super::failure_status_tests::state().await;
        Arc::get_mut(&mut limited).unwrap().admission = Arc::new(crate::admission::Admission::new(
            crate::admission::Limits { rate_burst: 2, rate_rps: 1, ..Default::default() }));
        let app = app_router(limited);
        let mut statuses = Vec::new();
        for _ in 0..4 {
            let request = Request::post("/reasoning/evaluate").header("X-RGW-Key", "test-admin-key")
                .header("content-type", "application/json").body(axum::body::Body::from("{}")).unwrap();
            statuses.push(app.clone().oneshot(request).await.unwrap().status());
        }
        assert_eq!(statuses[0], StatusCode::OK);
        assert_eq!(statuses[3], StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn speak_honours_the_configured_engine_and_fails_closed_without_one() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let app = app_router(super::failure_status_tests::state().await);
        let hello = serde_json::json!({"text": "I remember Friday. The newer information says Monday."});
        {
            let _env = EnvGuard::set(&[("RGW_TTS_ENGINE", None)]);
            let (status, headers, _) = send(&app, "POST", "/speak", hello.clone()).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "disabled unless configured");
            assert!(headers["content-type"].to_str().unwrap().starts_with("application/json"));
        }
        let _env = EnvGuard::set(&[("RGW_TTS_ENGINE", Some("wav_tone")), ("RGW_SPEECH_SAMPLE_RATE", Some("8000")),
            ("RGW_TTS_VOICE", None)]);
        let (status, headers, neutral) = send(&app, "POST", "/speak", hello.clone()).await;
        assert_eq!((status, headers["content-type"].to_str().unwrap()), (StatusCode::OK, "audio/wav"));
        assert_eq!((&neutral[0..4], &neutral[8..12]), (&b"RIFF"[..], &b"WAVE"[..]));
        assert_eq!(u32::from_le_bytes(neutral[24..28].try_into().unwrap()), 8000, "RGW_SPEECH_SAMPLE_RATE is used");

        let mut slow = hello.clone();
        slow["prosody"] = serde_json::json!({"rate_wpm": 1, "pitch_shift": 0.0, "pause_ms": 150, "intensity": 0.6});
        let (status, _, slowed) = send(&app, "POST", "/speak", slow).await;
        assert_eq!(status, StatusCode::OK);
        assert!(slowed.len() > neutral.len(), "prosody override applied (and clamped, not rejected)");

        for text in ["   ".to_string(), "x".repeat(crate::speech::MAX_SPEECH_CHARS + 1)] {
            let (status, _, _) = send(&app, "POST", "/speak", serde_json::json!({"text": text})).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn music_renders_locally_and_musicgen_is_gone() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let state = super::failure_status_tests::state().await;
        let app = app_router(state.clone());
        let before = serde_json::to_value(&*state.self_model.lock().await).unwrap();

        let request = serde_json::json!({"bars": 2, "sample_rate": 8000, "seed": 7});
        let (status, headers, wav) = send(&app, "POST", "/music/render", request.clone()).await;
        assert_eq!((status, headers["content-type"].to_str().unwrap()), (StatusCode::OK, "audio/wav"));
        assert_eq!((&wav[0..4], &wav[8..16], &wav[36..40]), (&b"RIFF"[..], &b"WAVEfmt "[..], &b"data"[..]));
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize, wav.len() - 44);
        assert!(wav[44..].iter().any(|b| *b != 0), "not silence");
        assert_eq!(send(&app, "POST", "/music/render", request.clone()).await.2, wav, "replayable");

        // The returned state continues the piece: same motif, next phrase position.
        let composer = json(headers["x-rgw-composer-state"].as_bytes());
        assert_eq!((composer["phrase_position"].as_u64(), composer["motif"].as_array().unwrap().len()), (Some(2), 4));
        let next = serde_json::json!({"bars": 2, "sample_rate": 8000, "composer": composer});
        let (status, headers, continued) = send(&app, "POST", "/music/render", next).await;
        assert_eq!(status, StatusCode::OK);
        assert_ne!(continued, wav);
        let after = json(headers["x-rgw-composer-state"].as_bytes());
        assert_eq!((after["phrase_position"].as_u64(), &after["motif"]), (Some(4), &composer["motif"]));

        // An explicit frame is honoured; length stays inside RGW_MAX_MUSIC_SECONDS (30 s by default).
        let long = serde_json::json!({"bars": 60000, "sample_rate": 8000,
            "frame": {"valence": -0.8, "arousal": 0.0, "energy": 0.2, "resolved_surprise": 0.9}});
        let (status, _, capped) = send(&app, "POST", "/music/render", long).await;
        assert_eq!(status, StatusCode::OK);
        let seconds = (capped.len() - 44) as f64 / 16_000.0;
        assert!(seconds > 20.0 && seconds < 30.0, "{seconds}");

        let (status, _, body) = send(&app, "POST", "/music/generate", serde_json::json!({"duration_secs": 5})).await;
        assert_eq!(status, StatusCode::GONE);
        let body = json(&body);
        assert!(body["error"].as_str().unwrap().contains("CC-BY-NC-4.0"));
        assert_eq!(body["alternative"], "POST /music/render");

        // Seeded MIDI replays; the unseeded route still answers.
        let (status, headers, midi) = send(&app, "GET", "/music/midi?seed=5", serde_json::json!({})).await;
        assert_eq!((status, headers["content-type"].to_str().unwrap()), (StatusCode::OK, "audio/midi"));
        assert!(midi.starts_with(b"MThd"));
        assert_eq!(send(&app, "GET", "/music/midi?seed=5", serde_json::json!({})).await.2, midi);
        assert_eq!(send(&app, "GET", "/music/midi", serde_json::json!({})).await.0, StatusCode::OK);
        assert_eq!(send(&app, "GET", "/music", serde_json::json!({})).await.0, StatusCode::OK);

        assert_eq!(serde_json::to_value(&*state.self_model.lock().await).unwrap(), before, "no affect was touched");
    }

    async fn app_with_music_seconds(music_seconds: usize) -> Router {
        let mut state = super::failure_status_tests::state().await;
        Arc::get_mut(&mut state).unwrap().admission = Arc::new(crate::admission::Admission::new(
            crate::admission::Limits { music_seconds, ..Default::default() }));
        app_router(state)
    }

    /// Standard base64 length → decoded length (with padding).
    fn base64_len(text: &str) -> usize {
        text.len() / 4 * 3 - text.bytes().rev().take_while(|b| *b == b'=').count()
    }

    #[tokio::test]
    async fn configured_music_seconds_bound_the_rendered_pcm_on_both_routes() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        const RATE: usize = 8000;
        let frame = |arousal: f64| serde_json::json!({"valence": 0.0, "arousal": arousal, "energy": 0.5});
        let request = |arousal: f64| serde_json::json!({"bars": 60000, "sample_rate": RATE, "seed": 3, "frame": frame(arousal)});
        for (arousal, tempo) in [(0.0, 60), (0.6, 120), (1.0, 160)] {
            assert_eq!(crate::music::affect_to_music(0.0, arousal as f32, 0.5).tempo_bpm, tempo);
        }

        // One 60 BPM bar is 4.09 s rendered. Under a 1 s or 3 s ceiling nothing
        // is composed at all: 400, no audio, no composer state to continue from.
        for music_seconds in [1, 3] {
            let app = app_with_music_seconds(music_seconds).await;
            let (status, headers, body) = send(&app, "POST", "/music/render", request(0.0)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{music_seconds} s");
            assert!(headers.get("x-rgw-composer-state").is_none() && !body.starts_with(b"RIFF"));
            for audio in ["wav", "midi"] {
                let mut expression = request(0.0);
                expression["audio"] = audio.into();
                let (status, _, body) = send(&app, "POST", "/expression/render", expression).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{music_seconds} s {audio}");
                assert!(!String::from_utf8_lossy(&body).contains("composer_state"));
            }
            // Without music the expression itself is unaffected.
            assert_eq!(send(&app, "POST", "/expression/render", request(0.0)).await.0, StatusCode::OK);
        }
        // A faster tempo has shorter bars: one 1.5 s bar fits in 3 s, none in 1 s.
        let (status, headers, wav) = send(&app_with_music_seconds(3).await, "POST", "/music/render", request(1.0)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(((wav.len() - 44) as f64 / (2 * RATE) as f64 - 1.59).abs() < 1e-3);
        assert_eq!(json(headers["x-rgw-composer-state"].as_bytes())["phrase_position"], 1);
        assert_eq!(send(&app_with_music_seconds(1).await, "POST", "/music/render", request(1.0)).await.0, StatusCode::BAD_REQUEST);
        assert_eq!(send(&app_with_music_seconds(0).await, "POST", "/music/render", request(1.0)).await.0, StatusCode::BAD_REQUEST);

        // 30 s: whole bars whose rendering, release tail included, stays inside.
        // (It used to be 15 bars at 120 BPM and 20 at 160: 30.09 s both times.)
        let app = app_with_music_seconds(30).await;
        for (arousal, bars, seconds) in [(0.0, 7, 28.09), (0.6, 14, 28.09), (1.0, 19, 28.59)] {
            let (status, headers, wav) = send(&app, "POST", "/music/render", request(arousal)).await;
            assert_eq!(status, StatusCode::OK);
            let wav_duration_secs = (wav.len() - 44) as f64 / (2 * RATE) as f64;
            assert!(wav_duration_secs <= 30.0, "{wav_duration_secs}");
            assert!((wav_duration_secs - seconds).abs() < 1e-3, "{wav_duration_secs}");
            assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize, wav.len() - 44);
            // The state returned is the state after exactly the bars rendered.
            assert_eq!(json(headers["x-rgw-composer-state"].as_bytes())["phrase_position"], bars);

            let mut expression = request(arousal);
            expression["audio"] = "wav".into();
            let (status, _, body) = send(&app, "POST", "/expression/render", expression.clone()).await;
            let rendered = json(&body);
            assert_eq!((status, &rendered["composer_state"]["phrase_position"]), (StatusCode::OK, &serde_json::json!(bars)));
            assert_eq!(base64_len(rendered["wav_base64"].as_str().unwrap()), wav.len(), "same clamp on both routes");
            assert_eq!(rendered["resources"]["wav_bytes"].as_u64(), Some(wav.len() as u64));
            expression["audio"] = "midi".into();
            let midi = json(&send(&app, "POST", "/expression/render", expression).await.2);
            assert_eq!(midi["composer_state"]["phrase_position"], bars, "MIDI is sized by the same budget");
        }

        // Configured limit above MAX_WAV_SECONDS (90 s at 60 BPM): WAV routes
        // budget against min(music_seconds, MAX_WAV_SECONDS) = 60 s -> 14 whole
        // bars (56.09 s), matching an independently composed, untruncated score
        // so composer state never runs ahead of rendered audio.
        let app_90 = app_with_music_seconds(90).await;
        let expected_frame = crate::expression::ExpressionFrame::from_affect(0.0, 0.0, 0.5);
        let mut expected_state = crate::music::ComposerState::new(3);
        let expected_comp = crate::music::compose_from_frame(&mut expected_state, &expected_frame, 14);
        let expected_wav = crate::music::render_wav(&expected_comp, RATE as u32);
        let expected_state_json = serde_json::to_value(&expected_state).unwrap();
        assert_eq!(expected_state.phrase_position, 14);

        let (status, headers, wav) = send(&app_90, "POST", "/music/render", request(0.0)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(wav, expected_wav, "WAV must be untruncated 14-bar score");
        let wav_duration_secs = (wav.len() - 44) as f64 / (2 * RATE) as f64;
        assert!((wav_duration_secs - 56.09).abs() < 1e-3, "{wav_duration_secs}");
        assert_eq!(json(headers["x-rgw-composer-state"].as_bytes()), expected_state_json);

        let mut expr_90 = request(0.0);
        expr_90["audio"] = "wav".into();
        let (status, _, body) = send(&app_90, "POST", "/expression/render", expr_90).await;
        let rendered = json(&body);
        assert_eq!(status, StatusCode::OK);
        assert_eq!(rendered["composer_state"], expected_state_json);
        assert_eq!(rendered["wav_base64"].as_str(), Some(crate::expression::base64(&expected_wav).as_str()));
        assert_eq!(rendered["resources"]["wav_bytes"].as_u64(), Some(expected_wav.len() as u64));
    }

    #[tokio::test]
    async fn oversized_expression_requests_are_rejected_before_composition() {
        use crate::expression::{MAX_CANDIDATES, MAX_RELATIONS, MAX_SOURCE_NODES_PER_UTTERANCE, MAX_TOTAL_SOURCE_NODES};
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let _env = EnvGuard::set(&[("RGW_TTS_ENGINE", None)]);
        let app = app_router(super::failure_status_tests::state().await);
        let candidate = |id: usize, nodes: usize| serde_json::json!({
            "id": id, "source_nodes": (0..nodes).collect::<Vec<_>>(), "text": "The meeting is on Friday.",
            "approved": true, "listener_scope": "household"});
        let request = |candidates: Vec<serde_json::Value>, relations: usize| serde_json::json!({
            "listener_scope": "household", "candidates": candidates,
            "relations": vec![serde_json::json!({"type": "conflicts", "a": 0, "b": 1}); relations]});

        let per = MAX_TOTAL_SOURCE_NODES / MAX_CANDIDATES;
        let full = || (0..MAX_CANDIDATES).map(|id| candidate(id, per)).collect::<Vec<_>>();
        let mut one_more_node = full();
        one_more_node[0] = candidate(0, per + 1);
        let mut one_more_candidate = full();
        one_more_candidate.push(candidate(MAX_CANDIDATES, 1));
        // 100 000 distinct ids fit in the 1 MiB body limit; they must not reach the composer.
        let cases = [
            ("at every limit", request(full(), MAX_RELATIONS), StatusCode::OK),
            ("largest provenance", request(vec![candidate(1, MAX_SOURCE_NODES_PER_UTTERANCE)], 0), StatusCode::OK),
            ("provenance per utterance", request(vec![candidate(1, MAX_SOURCE_NODES_PER_UTTERANCE + 1)], 0), StatusCode::BAD_REQUEST),
            ("huge provenance", request(vec![candidate(1, 100_000)], 0), StatusCode::BAD_REQUEST),
            ("total provenance", request(one_more_node, 0), StatusCode::BAD_REQUEST),
            ("candidates", request(one_more_candidate, 0), StatusCode::BAD_REQUEST),
            ("relations", request(full(), MAX_RELATIONS + 1), StatusCode::BAD_REQUEST),
        ];
        for (what, body, expected) in cases {
            assert!(body.to_string().len() < 1024 * 1024, "{what}: inside the body limit");
            for path in ["/expression/preview", "/expression/render"] {
                let (status, _, response) = send(&app, "POST", path, body.clone()).await;
                assert_eq!(status, expected, "{what} {path}");
                if expected == StatusCode::BAD_REQUEST {
                    assert!(!String::from_utf8_lossy(&response).contains("Friday"), "{what}: nothing was composed");
                }
            }
        }

        // Provenance comes back deduplicated in first-seen order.
        let mut pair = request(vec![candidate(41, 0), candidate(87, 0)], 0);
        pair["candidates"][0]["source_nodes"] = serde_json::json!([9, 3, 9, 7, 3]);
        pair["candidates"][0]["relevance"] = 0.9.into();
        pair["candidates"][1]["source_nodes"] = serde_json::json!([7, 1, 9, 2, 1]);
        pair["relations"] = serde_json::json!([{"type": "supersedes", "newer": 87, "older": 41}]);
        let preview = json(&send(&app, "POST", "/expression/preview", pair.clone()).await.2);
        assert_eq!(preview["utterance"]["source_nodes"], serde_json::json!([9, 3, 7, 1, 2]));

        // A silent utterance is not voiced through a relation, on either route.
        pair["candidates"][0]["intent"] = "silence".into();
        pair["candidates"][0]["text"] = "The party is on Saturday.".into();
        pair["speak"] = true.into();
        for (utterance_id, status, text) in [(None, "silence", ""), (Some(41), "silence", ""), (Some(87), "approved", "The meeting is on Friday.")] {
            pair["utterance_id"] = utterance_id.into();
            for path in ["/expression/preview", "/expression/render"] {
                let (code, _, body) = send(&app, "POST", path, pair.clone()).await;
                let response = json(&body);
                assert_eq!((code, response["status"].as_str()), (StatusCode::OK, Some(status)), "{utterance_id:?} {path}");
                assert_eq!(response["utterance"]["text"], text);
                assert!(!response["utterance"]["source_nodes"].as_array().unwrap().contains(&serde_json::json!(3)));
                assert!(response.get("speech_wav_base64").is_none());
            }
        }
    }

    #[tokio::test]
    async fn expression_preview_is_free_of_side_effects_and_render_enforces_the_gates() {
        let _guard = ApiKeyGuard::set(Some("test-admin-key"));
        let _env = EnvGuard::set(&[("RGW_TTS_ENGINE", Some("wav_tone")), ("RGW_SPEECH_SAMPLE_RATE", Some("8000"))]);
        let state = super::failure_status_tests::state().await;
        let app = app_router(state.clone());
        let before = serde_json::to_value(&*state.self_model.lock().await).unwrap();
        let jepa = crate::predictor::diagnostics();

        let request = serde_json::json!({
            "listener_scope": "household",
            "candidates": [
                {"id": 41, "source_nodes": [41], "text": "The meeting is scheduled for Friday.",
                 "approved": true, "listener_scope": "household", "relevance": 0.9},
                {"id": 87, "source_nodes": [87], "text": "The meeting was moved to Monday.",
                 "approved": true, "listener_scope": "household", "relevance": 0.5},
                {"id": 5, "source_nodes": [5], "text": "The safe code is 4471.",
                 "approved": false, "listener_scope": "household", "relevance": 1.0, "consensus": 1.0},
                {"id": 6, "source_nodes": [6], "text": "The audit found a shortfall.",
                 "approved": true, "listener_scope": "board", "relevance": 1.0, "consensus": 1.0},
            ],
            "relations": [{"type": "supersedes", "newer": 87, "older": 41}],
            "bars": 1, "sample_rate": 8000,
        });

        let (status, _, body) = send(&app, "POST", "/expression/preview", request.clone()).await;
        assert_eq!(status, StatusCode::OK);
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(!text.contains("4471") && !text.contains("shortfall"), "rejected text never leaves");
        let preview = json(&body);
        assert_eq!((preview["status"].as_str(), preview["jepa_mode"].as_str()), (Some("approved"), Some("off")));
        assert_eq!(preview["utterance"]["text"],
            "I remember: The meeting is scheduled for Friday. The newer information says: The meeting was moved to Monday.");
        assert_eq!(preview["utterance"]["source_nodes"], serde_json::json!([41, 87]));
        assert_eq!(preview["packet"]["rejected"], serde_json::json!([
            {"utterance_id": 5, "reason": "not_approved"}, {"utterance_id": 6, "reason": "out_of_scope"}]));
        // Predictor off: an affect-only frame, with missing evidence reported as missing.
        assert!(preview["frame"]["predicted_motion"].is_null() && preview["frame"]["resolved_surprise"].is_null());
        assert!(preview["prosody"]["rate_wpm"].is_u64() && preview["music"]["tempo_bpm"].is_u64());
        assert_eq!(preview["resources"]["llm_calls"], 0);
        assert_eq!((preview["resources"]["midi_bytes"].as_u64(), preview["resources"]["wav_bytes"].as_u64()), (Some(0), Some(0)));
        for absent in ["correlation_id", "wav_base64", "midi_base64", "speech_wav_base64", "composer_state"] {
            assert!(preview.get(absent).is_none(), "{absent}");
        }

        // Render: the same decision, now with a correlation id and local audio.
        let mut render = request.clone();
        render["audio"] = "wav".into();
        render["speak"] = true.into();
        let (status, _, body) = send(&app, "POST", "/expression/render", render.clone()).await;
        assert_eq!(status, StatusCode::OK);
        let rendered = json(&body);
        assert_eq!(rendered["utterance"], preview["utterance"]);
        let id: uuid::Uuid = serde_json::from_value(rendered["correlation_id"].clone()).unwrap();
        assert!(!id.is_nil());
        // "UklGR" is "RIFF" in base64.
        assert!(rendered["wav_base64"].as_str().unwrap().starts_with("UklGR"));
        assert!(rendered["speech_wav_base64"].as_str().unwrap().starts_with("UklGR"));
        assert_eq!(rendered["composer_state"]["phrase_position"], 1);
        assert!(rendered["resources"]["wav_bytes"].as_u64().unwrap() > 88);
        assert_eq!(rendered["resources"]["llm_calls"], 0);
        let again = json(&send(&app, "POST", "/expression/render", render.clone()).await.2);
        assert_ne!(again["correlation_id"], rendered["correlation_id"], "one id per rendering");
        assert_eq!(again["wav_base64"], rendered["wav_base64"]);

        render["audio"] = "midi".into();
        let midi = json(&send(&app, "POST", "/expression/render", render.clone()).await.2);
        // "TVRoZA" is "MThd" in base64.
        assert!(midi["midi_base64"].as_str().unwrap().starts_with("TVRoZA") && midi.get("wav_base64").is_none());
        assert!(midi["resources"]["midi_bytes"].as_u64().unwrap() > 22);

        // Asking for unapproved or out-of-scope content is refused outright: no voice, no music.
        for (utterance_id, scope, reason) in [(5, "household", "not_approved"), (6, "household", "out_of_scope"),
            (41, "board", "out_of_scope"), (999, "household", "unknown")] {
            let mut refused = render.clone();
            refused["utterance_id"] = utterance_id.into();
            refused["listener_scope"] = scope.into();
            let (status, _, body) = send(&app, "POST", "/expression/render", refused).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{utterance_id} for {scope}");
            let text = String::from_utf8(body.to_vec()).unwrap();
            assert!(!text.contains("4471"));
            let refusal = json(&body);
            assert_eq!((refusal["status"].as_str(), refusal["refusal"].as_str()), (Some("refused"), Some(reason)));
            assert_eq!((refusal["utterance"]["intent"].as_str(), refusal["utterance"]["text"].as_str()), (Some("silence"), Some("")));
            assert!(refusal["correlation_id"].is_string(), "a refusal is traceable too");
            for absent in ["wav_base64", "midi_base64", "speech_wav_base64"] {
                assert!(refusal.get(absent).is_none(), "{absent}");
            }
        }

        // Nothing approved for this listener: silence. Music may still play; nothing is spoken.
        let mut nobody = render.clone();
        nobody["listener_scope"] = "street".into();
        let (status, _, body) = send(&app, "POST", "/expression/render", nobody).await;
        let silent = json(&body);
        assert_eq!((status, silent["status"].as_str()), (StatusCode::OK, Some("silence")));
        assert!(silent["packet"]["facts"].as_array().unwrap().is_empty());
        assert!(silent.get("speech_wav_base64").is_none() && silent["midi_base64"].is_string());

        let long_scope = serde_json::json!({"listener_scope": "x".repeat(129)});
        assert_eq!(send(&app, "POST", "/expression/preview", long_scope).await.0, StatusCode::BAD_REQUEST);

        // With TTS off the expression still renders; the voice reports why it is absent.
        {
            let _off = EnvGuard::set(&[("RGW_TTS_ENGINE", None)]);
            let quiet = json(&send(&app, "POST", "/expression/render", render.clone()).await.2);
            assert_eq!((quiet["status"].as_str(), quiet["speech_error"].as_str()), (Some("approved"), Some("TTS disabled")));
            assert!(quiet.get("speech_wav_base64").is_none());
        }

        assert_eq!(serde_json::to_value(&*state.self_model.lock().await).unwrap(), before, "affect untouched");
        assert_eq!(crate::predictor::diagnostics(), jepa, "predictor untouched");
        assert!(crate::predictor::engine().is_none(), "RGW_JEPA_MODE stays off by default");
    }

    #[tokio::test]
    async fn auth_normalizes_configured_key_like_backend_sender() {
        let _guard = ApiKeyGuard::set(Some("  test-key  "));
        let (base, server) = spawn_auth_test_app().await;
        let client = crate::provider::http_client();
        let response = client.get(format!("{base}/metacog/config"))
            .header("X-RGW-Key", "test-key").send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let wrong = client.get(format!("{base}/metacog/config"))
            .header("X-RGW-Key", "wrong-key").send().await.unwrap();
        assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);
        server.abort();
    }

    #[tokio::test]
    async fn metacog_config_auth_respects_rgw_api_key() {
        let guard = ApiKeyGuard::set(Some("test-key"));
        let (base_url, server) = spawn_auth_test_app().await;
        let client = crate::provider::http_client();

        // Missing key should be rejected when RGW_API_KEY is set.
        let res = client
            .get(format!("{}/metacog/config", base_url))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

        // Wrong key should also be rejected.
        let res = client
            .get(format!("{}/metacog/config", base_url))
            .header("X-RGW-Key", "wrong")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

        // Correct key should be accepted.
        let res = client
            .get(format!("{}/metacog/config", base_url))
            .header("X-RGW-Key", "test-key")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        // Fail-closed when the key is unset: 401 even with a header.
        // Safety: scoped mutation restored by guard drop.
        unsafe { std::env::remove_var("RGW_API_KEY") };
        let res = client
            .get(format!("{}/metacog/config", base_url))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
        let res = client
            .get(format!("{}/metacog/config", base_url))
            .header("X-RGW-Key", "")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

        // Empty key configured → also 401.
        // Safety: scoped mutation restored by guard drop.
        unsafe { std::env::set_var("RGW_API_KEY", "") };
        let res = client
            .get(format!("{}/metacog/config", base_url))
            .header("X-RGW-Key", "")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

        server.abort();
        drop(guard);
    }

    #[test]
    fn validate_api_key_table() {
        assert!(validate_api_key(None).is_err());
        assert!(validate_api_key(Some("")).is_err());
        assert!(validate_api_key(Some("   ")).is_err());
        assert!(validate_api_key(Some("short")).is_ok(), "short keys warn, not reject");
        let dummy = "0123456789abcdef".repeat(4); // 64-hex dummy
        assert!(validate_api_key(Some(&dummy)).is_ok());

        let msg = validate_api_key(Some("  ")).unwrap_err();
        assert!(msg.contains("RGW_API_KEY"));
        assert!(msg.contains("openssl rand -hex 32"));
    }

    #[tokio::test]
    async fn t5_motor_routes_auth_and_confirm() {
        use crate::motor::{DispatchOutcome, MotorGate, MotorMode, test_support};
        use std::sync::atomic::Ordering;

        let guard = ApiKeyGuard::set(Some("test-key"));
        let (capture_url, hits, capture) = test_support::spawn_capture().await;

        let gate = Arc::new(MotorGate::new(MotorMode::Propose));
        let DispatchOutcome::Queued(id) = gate.dispatch("diverger", &capture_url, test_support::cmd("journal")).await
        else {
            panic!("expected Queued")
        };

        let app: Router = motor_routes(gate.clone()).route_layer(middleware::from_fn(require_auth));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = crate::provider::http_client();

        // No key → 401.
        let res = client.get(format!("{}/motor/proposals", base)).send().await.unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

        // With key → snapshot shows the pending proposal.
        let res = client
            .get(format!("{}/motor/proposals", base))
            .header("X-RGW-Key", "test-key")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let snap: serde_json::Value = res.json().await.unwrap();
        assert_eq!(snap["mode"], "propose");
        assert_eq!(snap["pending"].as_array().unwrap().len(), 1);

        let approve = format!("{}/motor/proposals/{}/approve", base, id);
        // Missing body, wrong value, wrong case → 400, nothing sent.
        for body in [None, Some(r#"{"confirm":"y"}"#), Some(r#"{"confirm":"YES"}"#), Some("not json")] {
            let mut req = client.post(&approve).header("X-RGW-Key", "test-key");
            if let Some(b) = body {
                req = req.header("content-type", "application/json").body(b);
            }
            let res = req.send().await.unwrap();
            assert_eq!(res.status(), StatusCode::BAD_REQUEST, "body {:?}", body);
        }
        assert_eq!(hits.load(Ordering::SeqCst), 0);

        // Approve with confirm but without the key → 401, nothing sent.
        let res = client.post(&approve).json(&serde_json::json!({"confirm": "yes"})).send().await.unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(hits.load(Ordering::SeqCst), 0);

        // Proper approve → 200, exactly one POST.
        let res = client
            .post(&approve)
            .header("X-RGW-Key", "test-key")
            .json(&serde_json::json!({"confirm": "yes"}))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let p: serde_json::Value = res.json().await.unwrap();
        assert_eq!(p["status"], "approved_sent");
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // Again → 409; unknown → 404; neither sends.
        let res = client
            .post(&approve)
            .header("X-RGW-Key", "test-key")
            .json(&serde_json::json!({"confirm": "yes"}))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::CONFLICT);
        let res = client
            .post(format!("{}/motor/proposals/9999/reject", base))
            .header("X-RGW-Key", "test-key")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        server.abort();
        capture.abort();
        drop(guard);
    }

    #[test]
    fn selection_stats_json_reports_stage2_state() {
        let sm = SelfModel::new();
        let v = selection_stats_json(&sm);
        assert_eq!(v["self_mod_stage"], "observability");
        assert_eq!(v["agreement_metric"], "legacy");
        assert_eq!(v["trials_live"], false);
        assert_eq!(v["rollback_depth"], 0);
        assert_eq!(v["replay_buffer"]["required"], crate::metacog::REPLAY_M);
        assert!(v["regression_watch"].is_null());
    }

    #[test]
    fn validate_agreement_metric_accepts_legacy_domain_rejects_unknown_with_400() {
        use crate::core::AgreementMetric;
        assert!(validate_agreement_metric(None).is_ok(), "field absent: nothing to validate");
        assert!(validate_agreement_metric(Some(AgreementMetric::Legacy)).is_ok());
        assert!(validate_agreement_metric(Some(AgreementMetric::Domain)).is_ok());
        let (status, body) = validate_agreement_metric(Some(AgreementMetric::Unknown)).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["status"], "error");

        // The patch's own deserialization maps an unknown string to Unknown (→ 400), not a 422.
        let patch: MetacogConfigPatch = serde_json::from_str(r#"{"agreement_metric":"domian"}"#).unwrap();
        assert!(validate_agreement_metric(patch.agreement_metric).is_err());
        let ok: MetacogConfigPatch = serde_json::from_str(r#"{"agreement_metric":"domain"}"#).unwrap();
        assert!(validate_agreement_metric(ok.agreement_metric).is_ok());
    }
}

#[cfg(test)]
mod mode_ceiling_tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    async fn state(mode: CognitiveMode) -> Arc<AppState> {
        // Closed pool proves rejection requires no database or running services.
        let pool = sqlx::postgres::PgPoolOptions::new()
            .connect_lazy("postgresql://rgw:ci@127.0.0.1:55439/rgw_test").unwrap();
        pool.close().await;
        let mut sm = SelfModel::new();
        sm.mode = mode;
        let self_model = Arc::new(tokio::sync::Mutex::new(sm));
        Arc::new(AppState {
            admission: Arc::new(crate::admission::Admission::new(Default::default())),
            motor_gate: Arc::new(crate::motor::MotorGate::new(crate::motor::MotorMode::Propose)),
            diverger: Diverger::new(pool.clone(), self_model.clone(), ""),
            pool, self_model, ollama_url: String::new(),
            expression_model: String::new(), motor_url: String::new(), provider: None,
            learning: Default::default(),
            brain: Default::default(),
        })
    }

    #[tokio::test]
    async fn http_rejects_nonfinite_affect_and_ignores_finite_walk_emotion() {
        let state = state(CognitiveMode::Autonomous).await;
        let app = Router::new()
            .route("/walk", post(walk))
            .route("/v1/chat/completions", post(openai::chat_completions))
            .route("/ingest/signal", post(ingest_signal_endpoint))
            .with_state(state.clone());
        let before = serde_json::to_value(&*state.self_model.lock().await).unwrap();
        let send = |path: &str, body: &'static str| app.clone().oneshot(Request::post(path)
            .header("content-type", "application/json").body(Body::from(body)).unwrap());

        for path in ["/walk", "/v1/chat/completions"] {
            let response = send(path, r#"{"messages":[],"emotional_state":{"valence":1e40,"arousal":0.2,"energy":0.5}}"#)
                .await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
        }
        let response = send("/v1/chat/completions", r#"{"messages":[],"rgw_emotion":{"valence":0,"arousal":1e40,"energy":0.5}}"#)
            .await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        for body in [
            r#"{"kind":"external","content":"note","intensity":1e40}"#,
            r#"{"kind":"external","content":"note","valence":1e40}"#,
        ] {
            assert_eq!(send("/ingest/signal", body).await.unwrap().status(), StatusCode::BAD_REQUEST);
        }
        let response = send("/walk", r#"{"rgw_mode":"compliant","emotional_state":{"valence":-0.9,"arousal":0.99,"energy":0.1}}"#)
            .await.unwrap();
        assert_ne!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(serde_json::to_value(&*state.self_model.lock().await).unwrap(), before);
    }

    #[tokio::test]
    async fn explicit_external_valence_moves_mood_and_tom_respects_compliant_mode() {
        let state = state(CognitiveMode::Autonomous).await;
        let app = Router::new()
            .route("/ingest/signal", post(ingest_signal_endpoint))
            .route("/tom/record", post(tom_record_endpoint))
            .with_state(state.clone());
        let send = |path: &str, body: &'static str| app.clone().oneshot(Request::post(path)
            .header("content-type", "application/json").body(Body::from(body)).unwrap());
        let response = send("/ingest/signal", r#"{"kind":"external","content":"note","intensity":1,"valence":-0.9}"#)
            .await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 8192).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(body["self_model"]["valence"].as_f64().unwrap() < 0.0);
        assert!(body["self_model"]["derived_mood"].is_string());

        state.self_model.lock().await.mode = CognitiveMode::Compliant;
        let before = serde_json::to_value(&*state.self_model.lock().await).unwrap();
        let response = send("/tom/record", r#"{"audience_id":"reader","message":"note","domain":"archive"}"#)
            .await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 8192).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["status"], "ignored_compliant");
        assert_eq!(serde_json::to_value(&*state.self_model.lock().await).unwrap(), before);
    }

    #[test]
    fn neighborhood_valence_weights_episodes_above_records() {
        let now = chrono::Utc::now();
        let node = |id, source_type: &str, valence| db::GraphNode {
            id,
            domain: "notes".into(),
            source_type: source_type.into(),
            occurred_at: now.to_rfc3339(),
            access_count: 0,
            valence,
            arousal: 0.3,
        };
        let nodes = [
            node(1, "manual", 0.8),
            node(2, "record", -0.8),
            node(3, "mistake_lesson", -1.0),
        ];
        let similarities = [(1, 0.8), (2, 0.5), (3, 1.0)].into();
        let inferred = infer_neighborhood_valence(&nodes, &similarities, now).unwrap();
        assert!((inferred - (0.8 * 0.8 - 0.5 * 0.2 * 0.8) / (0.8 + 0.5 * 0.2)).abs() < 1e-6);
        assert_eq!(infer_neighborhood_valence(&nodes[2..], &similarities, now), None);
    }

    #[test]
    fn mode_matrix() {
        for configured in [CognitiveMode::Compliant, CognitiveMode::Autonomous] {
            assert_eq!(validate_request_mode(None, &configured), Ok(None));
            for input in ["compliant", "COMPLIANT", "Compliant"] {
                assert_eq!(validate_request_mode(Some(input), &configured), Ok(Some(CognitiveMode::Compliant)));
            }
            for input in ["autonomous", "AUTONOMOUS", "Autonomous", "AuToNoMoUs"] {
                let result = validate_request_mode(Some(input), &configured);
                if configured == CognitiveMode::Compliant {
                    assert_eq!(result.unwrap_err().0, StatusCode::FORBIDDEN);
                } else {
                    assert_eq!(result, Ok(Some(CognitiveMode::Autonomous)));
                }
            }
            for input in ["", "unknown", " autonomous ", "autonomous\n", "compliant\0autonomous"] {
                assert_eq!(validate_request_mode(Some(input), &configured).unwrap_err().0, StatusCode::BAD_REQUEST);
            }
        }
    }

    #[tokio::test]
    async fn both_routes_reject_before_execution_including_bypass_and_bad_types() {
        let state = state(CognitiveMode::Compliant).await;
        let app = Router::new()
            .route("/walk", post(walk))
            .route("/v1/chat/completions", post(openai::chat_completions))
            .with_state(state.clone());
        let before = serde_json::to_value(&*state.self_model.lock().await).unwrap();
        for path in ["/walk", "/v1/chat/completions"] {
            for bypass in [false, true] {
                for (value, expected) in [
                    (serde_json::json!("autonomous"), StatusCode::FORBIDDEN),
                    (serde_json::json!("AuToNoMoUs"), StatusCode::FORBIDDEN),
                    (serde_json::json!("unknown"), StatusCode::BAD_REQUEST),
                    (serde_json::json!(["autonomous"]), StatusCode::UNPROCESSABLE_ENTITY),
                    (serde_json::json!({"mode": "autonomous"}), StatusCode::UNPROCESSABLE_ENTITY),
                    (serde_json::json!(true), StatusCode::UNPROCESSABLE_ENTITY),
                    (serde_json::json!(1), StatusCode::UNPROCESSABLE_ENTITY),
                ] {
                    let body = serde_json::json!({"messages": [], "rgw_mode": value, "rgw_bypass": bypass});
                    let response = app.clone().oneshot(Request::post(path)
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string())).unwrap()).await.unwrap();
                    assert_eq!(response.status(), expected, "{path}: {body}");
                    assert_eq!(serde_json::to_value(&*state.self_model.lock().await).unwrap(), before);
                }
            }
        }
    }

    #[tokio::test]
    async fn both_handlers_keep_shared_mode_and_learn_only_at_the_instance_mode() {
        for configured in [CognitiveMode::Compliant, CognitiveMode::Autonomous] {
            for requested in [None, Some("compliant"), Some(match configured {
                CognitiveMode::Compliant => "compliant", CognitiveMode::Autonomous => "autonomous",
            })] {
                for chat in [false, true] {
                    let state = state(configured.clone()).await;
                    let before = serde_json::to_value(&*state.self_model.lock().await).unwrap();
                    let mut body = serde_json::json!({"messages": []});
                    if let Some(requested) = requested {
                        body["rgw_mode"] = serde_json::json!(requested);
                    }
                    if chat {
                        let req = serde_json::from_value(body).unwrap();
                        assert_eq!(openai::chat_completions(State(state.clone()), Json(req)).await.unwrap_err().0, StatusCode::INTERNAL_SERVER_ERROR);
                    } else {
                        let req = serde_json::from_value(body).unwrap();
                        assert_eq!(walk(State(state.clone()), Json(req)).await.unwrap_err().0, StatusCode::INTERNAL_SERVER_ERROR);
                    }
                    let sm = state.self_model.lock().await;
                    assert_eq!(sm.mode, configured);
                    let lowered = requested == Some("compliant") && configured == CognitiveMode::Autonomous;
                    let shared_learns = !lowered && configured == CognitiveMode::Autonomous;
                    if shared_learns {
                        assert!(sm.total_signals_processed > 0, "{configured:?} {requested:?} chat={chat}");
                    } else {
                        assert_eq!(serde_json::to_value(&*sm).unwrap(), before, "{configured:?} {requested:?} chat={chat}");
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn lowered_overrides_are_request_local_and_never_restored() {
        let shared = Arc::new(tokio::sync::Mutex::new(SelfModel::new()));
        let (first, second) = tokio::join!(
            request_self_model(&shared, Some("compliant"), false),
            request_self_model(&shared, Some("compliant"), false),
        );
        let (first, second) = (first.unwrap(), second.unwrap());
        assert!(!Arc::ptr_eq(&first, &shared) && !Arc::ptr_eq(&first, &second));
        assert_eq!(first.lock().await.mode, CognitiveMode::Compliant);
        assert_eq!(shared.lock().await.mode, CognitiveMode::Autonomous);
        // An operator change while the override is in flight survives the request.
        shared.lock().await.mode = CognitiveMode::Compliant;
        drop((first, second)); // cancellation: there is no stale mode to restore
        assert_eq!(shared.lock().await.mode, CognitiveMode::Compliant);
    }

    #[tokio::test]
    async fn seeded_walks_take_independent_snapshots() {
        let shared = Arc::new(tokio::sync::Mutex::new(SelfModel::new()));
        let snapshot = request_self_model(&shared, None, true).await.unwrap();
        snapshot.lock().await.learned_bias_rotation += 1;
        assert_eq!(shared.lock().await.learned_bias_rotation, 0);
    }

    #[tokio::test]
    async fn unseeded_dry_run_skips_live_session_start() {
        let state = state(CognitiveMode::Autonomous).await;
        let before = serde_json::to_value(&*state.self_model.lock().await).unwrap();
        let req: WalkRequest = serde_json::from_value(serde_json::json!({"dry_run": true})).unwrap();
        assert_eq!(req.seed, None);
        // The fixture DB is unavailable, so verify the path up to the first read.
        assert_eq!(walk(State(state.clone()), Json(req)).await.unwrap_err().0, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(serde_json::to_value(&*state.self_model.lock().await).unwrap(), before);
    }

    #[tokio::test]
    async fn notify_reports_queue_admission_and_drop() {
        let state = state(CognitiveMode::Compliant).await;
        let notify = || NotifyRequest {
            edge_id: 1, source_id: 1, target_id: 2, delta: 0.1, edge_type: "related".into(),
        };
        let sender = state.diverger.stimulus_sender();
        let permits = sender.try_reserve_many(sender.max_capacity()).unwrap();
        let (status, Json(body)) = diverger_notify(State(state.clone()), Json(notify())).await.unwrap();
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body, serde_json::json!({"queued": false, "dropped": true}));
        drop(permits);
        let (status, Json(body)) = diverger_notify(State(state), Json(notify())).await.unwrap();
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(body, serde_json::json!({"queued": true, "dropped": false}));
    }

    #[tokio::test]
    async fn absent_or_same_mode_walks_the_shared_model() {
        let shared = Arc::new(tokio::sync::Mutex::new(SelfModel::new()));
        for requested in [None, Some("autonomous"), Some("AUTONOMOUS")] {
            assert!(Arc::ptr_eq(&request_self_model(&shared, requested, false).await.unwrap(), &shared));
        }
    }

    #[tokio::test]
    async fn rejected_overrides_leave_the_shared_model_untouched() {
        let shared = Arc::new(tokio::sync::Mutex::new(SelfModel::new()));
        shared.lock().await.mode = CognitiveMode::Compliant;
        let before = serde_json::to_value(&*shared.lock().await).unwrap();
        assert_eq!(request_self_model(&shared, Some("autonomous"), false).await.unwrap_err().0, StatusCode::FORBIDDEN);
        assert_eq!(request_self_model(&shared, Some("unknown"), false).await.unwrap_err().0, StatusCode::BAD_REQUEST);
        assert_eq!(serde_json::to_value(&*shared.lock().await).unwrap(), before);
    }

    use crate::walker::EvalArm;

    #[tokio::test]
    async fn arm_is_rejected_without_eval_and_when_unknown() {
        let state = state(CognitiveMode::Autonomous).await;
        let app = Router::new().route("/walk", post(walk)).with_state(state);
        let send = |body: serde_json::Value| app.clone().oneshot(Request::post("/walk")
            .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap());
        // RGW_EVAL is not set in the test process.
        assert_eq!(send(serde_json::json!({"arm": "query"})).await.unwrap().status(), StatusCode::BAD_REQUEST);
        assert_eq!(validate_arm(Some("nonsense"), true).unwrap_err().0, StatusCode::BAD_REQUEST);
        assert_eq!(validate_arm(Some("ppr"), true).unwrap(), Some(EvalArm::Ppr));
        assert_eq!(validate_arm(None, false).unwrap(), None);
    }

    #[test]
    fn critic_runs_only_for_real_walk_sessions() {
        assert!(critic_applies(false, "shadow", 2));
        assert!(critic_applies(false, "query", 3));
        assert!(critic_applies(false, "fixed", 0), "an empty fixed walk reaches the critic as before");
        assert!(!critic_applies(false, "query", 0), "no walker ran: below the floor");
        assert!(!critic_applies(true, "query", 4), "eval arms are measurements, not sessions");
        assert!(!critic_applies(true, "fixed", 4));
    }
}

#[cfg(test)]
mod phase1_config_tests {
    #[test]
    fn background_features_require_explicit_enable() {
        assert!(!super::enabled(None).unwrap());
        assert!(!super::enabled(Some("false")).unwrap());
        assert!(super::enabled(Some("true")).unwrap());
        assert!(super::enabled(Some("yes")).is_err());
    }
}

/// Strict booleans avoid silently enabling background writes on typos.
fn enabled(value: Option<&str>) -> anyhow::Result<bool> {
    match value.unwrap_or("false").trim().to_ascii_lowercase().as_str() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        _ => anyhow::bail!("feature flags must be true/false or 1/0"),
    }
}

#[cfg(test)]
mod scope_tests {
    use super::*;
    #[test]
    fn keys_are_scoped_and_admin_remains_compatible() {
        let keys = ApiKeys { admin: Some("test-admin-key".into()), read: Some("test-read-key".into()),
            ingest: Some("test-ingest-key".into()), approve: Some("test-approve-key".into()) };
        let routes = [("GET", "/self", Scope::Read), ("POST", "/benchmark", Scope::Admin),
            ("POST", "/ingest/signal", Scope::Ingest), ("POST", "/outcomes", Scope::Ingest),
            ("POST", "/outcomes/pin", Scope::Ingest), ("POST", "/diverger/outcome", Scope::Ingest), ("POST", "/tom/record", Scope::Ingest),
            ("POST", "/motor/proposals/1/approve", Scope::Approve),
            ("POST", "/motor/proposals/1/reject", Scope::Approve),
            ("POST", "/self/mode", Scope::Admin), ("POST", "/walk", Scope::Admin)];
        for (method, path, scope) in routes {
            assert_eq!(route_scope(method, path), scope);
            if scope == Scope::Approve {
                assert_eq!(keys.authorize(Some("test-admin-key"), scope), Err(StatusCode::FORBIDDEN),
                    "a configured approve key separates approval from admin");
            } else {
                assert!(keys.authorize(Some("test-admin-key"), scope).is_ok());
            }
            assert_eq!(keys.authorize(None, scope), Err(StatusCode::UNAUTHORIZED));
            assert_eq!(keys.authorize(Some("invalid"), scope), Err(StatusCode::UNAUTHORIZED));
            for (key, owned) in [("test-read-key", Scope::Read), ("test-ingest-key", Scope::Ingest),
                ("test-approve-key", Scope::Approve)] {
                assert_eq!(keys.authorize(Some(key), scope).map(|_| ()), if owned == scope { Ok(()) } else { Err(StatusCode::FORBIDDEN) });
            }
        }
        let legacy = ApiKeys { admin: Some("test-admin-key".into()), read: None, ingest: None, approve: None };
        assert!(legacy.authorize(Some("test-admin-key"), Scope::Approve).is_ok(), "single-key deployments keep working");
        let absent = ApiKeys { admin: None, ..keys };
        assert_eq!(absent.authorize(Some("test-read-key"), Scope::Read), Err(StatusCode::UNAUTHORIZED));
    }

    #[test]
    fn operator_actions_are_attributed_to_the_key_that_authorised_them() {
        let split = ApiKeys { admin: Some("test-admin-key".into()), read: Some("test-read-key".into()),
            ingest: Some("test-ingest-key".into()), approve: Some("test-approve-key".into()) };
        assert_eq!(split.authorize(Some("test-admin-key"), Scope::Admin), Ok(KeyRole::Admin));
        assert_eq!(split.authorize(Some("test-admin-key"), Scope::Read), Ok(KeyRole::Admin));
        assert_eq!(split.authorize(Some("test-read-key"), Scope::Read), Ok(KeyRole::Read));
        assert_eq!(split.authorize(Some("test-ingest-key"), Scope::Ingest), Ok(KeyRole::Ingest));
        assert_eq!(split.authorize(Some("test-approve-key"), Scope::Approve), Ok(KeyRole::Approve));
        let legacy = ApiKeys { admin: Some("test-admin-key".into()), read: None, ingest: None, approve: None };
        assert_eq!(legacy.authorize(Some("test-admin-key"), Scope::Approve), Ok(KeyRole::Admin),
            "without an approve key the log shows that the admin key approved");
        for role in [KeyRole::Admin, KeyRole::Read, KeyRole::Ingest, KeyRole::Approve] {
            assert!(!role.as_str().contains("test-"), "the label is a role name, never key material");
        }

        for (method, path) in [("POST", "/motor/proposals/7/approve"), ("POST", "/motor/proposals/7/reject"),
            ("POST", "/self/mode"), ("POST", "/self/save"), ("POST", "/selection/stage"),
            ("POST", "/selection/rollback"), ("POST", "/metacog/config"), ("POST", "/prune"),
            ("POST", "/dream"), ("POST", "/edge"), ("POST", "/tools/execute"), ("POST", "/benchmark")] {
            assert!(operator_action(route_scope(method, path), path), "{method} {path}");
        }
        for (method, path) in [("POST", "/walk"), ("POST", "/v1/chat/completions"), ("GET", "/self"),
            ("GET", "/metacog/config"), ("POST", "/ingest/signal"), ("POST", "/outcomes")] {
            assert!(!operator_action(route_scope(method, path), path), "{method} {path}");
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scope { Read, Ingest, Admin, Approve }

fn route_scope(method: &str, path: &str) -> Scope {
    if method == "POST" && path.starts_with("/motor/proposals/")
        && (path.ends_with("/approve") || path.ends_with("/reject")) {
        Scope::Approve
    } else if (matches!(method, "GET" | "HEAD") && path != "/benchmark") || (method == "POST" && path == "/predictor/plan") {
        Scope::Read
    } else if method == "POST" && matches!(path,
        "/ingest/signal" | "/diverger/notify" | "/diverger/outcome" | "/outcomes" | "/outcomes/pin" | "/tom/record") {
        Scope::Ingest
    } else { Scope::Admin }
}

/// Which configured key authorised a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyRole { Admin, Read, Ingest, Approve }

impl KeyRole {
    fn as_str(self) -> &'static str {
        match self { Self::Admin => "admin", Self::Read => "read", Self::Ingest => "ingest", Self::Approve => "approve" }
    }
}

/// Requests that change what the instance is allowed to do or decide a motor
/// proposal: approvals, and every admin route except routine cognition.
fn operator_action(scope: Scope, path: &str) -> bool {
    match scope {
        Scope::Approve => true,
        Scope::Admin => !matches!(path, "/walk" | "/v1/chat/completions"),
        Scope::Read | Scope::Ingest => false,
    }
}

struct ApiKeys {
    admin: Option<String>,
    read: Option<String>,
    ingest: Option<String>,
    approve: Option<String>,
}

impl ApiKeys {
    fn from_env() -> Self {
        let key = |name| std::env::var(name).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty());
        Self { admin: key("RGW_API_KEY"), read: key("RGW_READ_KEY"),
            ingest: key("RGW_INGEST_KEY"), approve: key("RGW_APPROVE_KEY") }
    }

    fn authorize(&self, presented: Option<&str>, scope: Scope) -> Result<KeyRole, StatusCode> {
        if self.admin.is_none() { return Err(StatusCode::UNAUTHORIZED); }
        let presented = presented.ok_or(StatusCode::UNAUTHORIZED)?;
        let matches = |key: &Option<String>| key.as_ref()
            .is_some_and(|k| constant_time_eq(presented.as_bytes(), k.as_bytes()));
        // Evaluate every key before deciding: a key may intentionally grant several scopes.
        let admin = matches(&self.admin);
        let read = matches(&self.read);
        let ingest = matches(&self.ingest);
        let approve = matches(&self.approve);
        // Once a dedicated approve key is configured, approval is separated:
        // the admin key can no longer approve or reject motor proposals.
        let admin_allowed = admin && !(scope == Scope::Approve && self.approve.is_some());
        match scope {
            _ if admin_allowed => Ok(KeyRole::Admin),
            Scope::Read if read => Ok(KeyRole::Read),
            Scope::Ingest if ingest => Ok(KeyRole::Ingest),
            Scope::Approve if approve => Ok(KeyRole::Approve),
            _ if admin || read || ingest || approve => Err(StatusCode::FORBIDDEN),
            _ => Err(StatusCode::UNAUTHORIZED),
        }
    }
}

async fn ready(State(state): State<Arc<AppState>>) -> (StatusCode, Json<serde_json::Value>) {
    readiness(&state.pool).await
}

pub async fn readiness(pool: &PgPool) -> (StatusCode, Json<serde_json::Value>) {
    let ready = matches!(tokio::time::timeout(std::time::Duration::from_secs(2),
        db::schema_ready(pool)).await, Ok(Ok(())));
    (if ready { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE },
        Json(serde_json::json!({"ready": ready, "schema_version": db::RGW_SCHEMA_CONTRACT})))
}

#[cfg(test)]
mod outcome_tests {
    use super::*;
    #[tokio::test]
    async fn outcomes_validate_bounds_and_do_not_accept_storage_failure() {
        let state = super::failure_status_tests::state().await;
        let gate = &state.motor_gate;
        let id = uuid::Uuid::new_v4();
        let request: OutcomeRequest = serde_json::from_value(serde_json::json!({
            "correlation_id": id, "outcome": "completed", "success": true, "lesson": "use the result"
        })).unwrap();
        assert_eq!(outcome_endpoint(State(state.clone()), Json(request)).await.0, StatusCode::SERVICE_UNAVAILABLE);
        assert!(serde_json::from_value::<OutcomeRequest>(serde_json::json!({"correlation_id":"invalid", "outcome":"ok"})).is_err());
        let empty = OutcomeRequest { correlation_id: Some(id), trace_id: None, outcome: String::new(), lesson: None, success: None, error_kind: None, offending_node_ids: vec![] };
        assert_eq!(outcome_endpoint(State(state.clone()), Json(empty)).await.0, StatusCode::SERVICE_UNAVAILABLE);
        for (outcome, lesson) in [("ok".into(), "x".repeat(501)), ("x".repeat(501), "".into())] {
            let req = OutcomeRequest { correlation_id: Some(id), trace_id: None, outcome, lesson: Some(lesson), success: None, error_kind: None, offending_node_ids: vec![] };
            assert_eq!(outcome_endpoint(State(state.clone()), Json(req)).await.0, StatusCode::BAD_REQUEST);
        }
        assert_eq!(gate.snapshot()["outcomes"].as_array().unwrap().len(), 0);
    }

    fn register(state: &AppState, id: uuid::Uuid) {
        let session = crate::branching::Session {
            pool_generation: 0, trails: Vec::new(), collective: crate::graph::WalkerCollective::new() };
        let empty = std::collections::HashSet::new();
        state.motor_gate.eligibility.lock().unwrap().register(id, &session, &[], &empty, &empty);
    }

    fn walk_outcome(id: uuid::Uuid, kind: Option<crate::consolidation::ErrorKind>, offending: Vec<i32>) -> OutcomeRequest {
        OutcomeRequest { correlation_id: None, trace_id: Some(id), outcome: "beats: b1 0.94".into(), lesson: None,
            success: Some(kind.is_none()), error_kind: kind, offending_node_ids: offending }
    }

    #[tokio::test]
    async fn pin_keeps_a_published_trace_for_late_outcomes() {
        use crate::consolidation::{ErrorKind, PINNED_TRACE_TTL};
        let state = super::failure_status_tests::state().await;
        let pin = |id| outcome_pin_endpoint(State(state.clone()), Json(PinRequest { trace_id: id }));
        let (status, body) = pin(uuid::Uuid::new_v4()).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body.0["error"], "eligibility trace is missing or expired");
        assert_eq!(pin(uuid::Uuid::nil()).await.0, StatusCode::BAD_REQUEST);
        assert!(serde_json::from_value::<PinRequest>(serde_json::json!({"trace_id":"invalid"})).is_err());

        let (pinned, unpinned) = (uuid::Uuid::new_v4(), uuid::Uuid::new_v4());
        register(&state, pinned);
        register(&state, unpinned);
        let (status, body) = pin(pinned).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.0, serde_json::json!({"pinned": true, "trace_id": pinned, "ttl_seconds": 604800}));
        // Three days later the unpinned trace is gone; the pinned one still
        // takes a late, non-penalty outcome.
        state.motor_gate.eligibility.lock().unwrap().elapse(std::time::Duration::from_secs(3 * 24 * 60 * 60));
        let late = outcome_endpoint(State(state.clone()), Json(walk_outcome(pinned, Some(ErrorKind::AudienceFlat), vec![]))).await;
        assert_eq!(late.0, StatusCode::ACCEPTED);
        assert_eq!(late.1.0["correlation_id"], serde_json::json!(pinned));
        let expired = outcome_endpoint(State(state.clone()), Json(walk_outcome(unpinned, None, vec![]))).await;
        assert_ne!(expired.0, StatusCode::ACCEPTED);
        assert_eq!(pin(unpinned).await.0, StatusCode::NOT_FOUND);
        state.motor_gate.eligibility.lock().unwrap().elapse(PINNED_TRACE_TTL);
        assert_eq!(pin(pinned).await.0, StatusCode::NOT_FOUND);
    }

    #[test]
    fn walk_state_path_puts_the_strongest_ranked_node_last() {
        let mut output = crate::walker::empty_output();
        assert!(walk_state_path(&output, &[]).is_empty());
        output.ranked_nodes = vec![(7, 0.6), (3, 0.3), (9, 0.1)];
        assert_eq!(walk_state_path(&output, &[]), vec![9, 3, 7]);
    }

    #[tokio::test]
    async fn audience_flat_rejects_offending_nodes() {
        use crate::consolidation::ErrorKind;
        let state = super::failure_status_tests::state().await;
        let id = uuid::Uuid::new_v4();
        register(&state, id);
        let req = walk_outcome(id, Some(ErrorKind::AudienceFlat), vec![7]);
        assert_eq!(outcome_endpoint(State(state.clone()), Json(req)).await.0, StatusCode::BAD_REQUEST);
        let req = walk_outcome(id, Some(ErrorKind::AudienceFlat), vec![]);
        assert_eq!(outcome_endpoint(State(state.clone()), Json(req)).await.0, StatusCode::ACCEPTED);
    }
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
struct OutcomeRequest {
    correlation_id: Option<uuid::Uuid>,
    trace_id: Option<uuid::Uuid>,
    #[serde(default)]
    outcome: String,
    success: Option<bool>,
    lesson: Option<String>,
    error_kind: Option<crate::consolidation::ErrorKind>,
    #[serde(default)]
    offending_node_ids: Vec<i32>,
}

async fn outcome_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<OutcomeRequest>,
) -> (StatusCode, Json<serde_json::Value>) {
    let bad = |error| (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": error})));
    if req.correlation_id.zip(req.trace_id).is_some_and(|(a, b)| a != b) {
        return bad("trace_id and correlation_id must agree");
    }
    let Some(id) = req.trace_id.or(req.correlation_id).filter(|id| !id.is_nil()) else {
        return bad("a non-nil trace_id or correlation_id is required");
    };
    let explicit = req.trace_id.is_some() || req.error_kind.is_some() || !req.offending_node_ids.is_empty();
    let known = state.motor_gate.eligibility.lock().unwrap_or_else(|e| e.into_inner()).get(id).is_some();
    let walk_outcome = explicit || known;
    if req.outcome.chars().count() > 500 || req.lesson.as_ref().is_some_and(|s| s.chars().count() > 500)
        || req.offending_node_ids.len() > 600 || req.offending_node_ids.iter().any(|&id| id <= 0)
    {
        return bad("outcome and lesson must be at most 500 characters; offending nodes must be positive IDs");
    }
    let accepted = || (StatusCode::ACCEPTED, Json(serde_json::json!({"status":"accepted", "correlation_id":id})));
    let unavailable = || (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"error":"outcome persistence unavailable"})));
    if walk_outcome {
        let Some(success) = req.success else { return bad("walk outcomes require success"); };
        if !success && req.error_kind.is_none() {
            return bad("failed walk outcomes require error_kind");
        }
        if success && (req.error_kind.is_some() || !req.offending_node_ids.is_empty()) {
            return bad("error_kind and offending_node_ids apply to failed walk outcomes");
        }
        if req.error_kind.is_some_and(|kind| !kind.penalizes()) && !req.offending_node_ids.is_empty() {
            return bad("offending_node_ids do not apply to non-penalty outcomes");
        }
        let outcome = if req.outcome.trim().is_empty() {
            if success { "Verified wake outcome".into() } else { "Rejected wake outcome".into() }
        } else { req.outcome };
        let callback = crate::consolidation::WalkCallback {
            id, success, outcome, error_kind: req.error_kind, offending: req.offending_node_ids,
        };
        let result = tokio::time::timeout(std::time::Duration::from_secs(2),
            state.motor_gate.record_walk_outcome(&state.pool, &state.self_model, callback)).await;
        return match result {
            Ok(Ok(true)) => accepted(),
            Ok(Ok(false)) => (StatusCode::NOT_FOUND, Json(serde_json::json!({"error":"eligibility trace is missing or expired"}))),
            _ => unavailable(),
        };
    }
    if req.outcome.trim().is_empty() {
        return match crate::db::wake_feedback_exists(&state.pool, id).await {
            Ok(true) => accepted(),
            Ok(false) => bad("outcome is required"),
            Err(_) => unavailable(),
        };
    }
    let result = state.motor_gate.record_outcome(&state.pool, &state.self_model,
        crate::motor::MotorOutcome { correlation_id: id,
            outcome: req.outcome, success: req.success, lesson: req.lesson }).await;
    match result {
        Ok(()) => accepted(),
        Err(crate::motor::OutcomeError::Unmatched) => {
            match crate::db::wake_feedback_exists(&state.pool, id).await {
                Ok(true) => accepted(),
                Ok(false) => (StatusCode::NOT_FOUND, Json(serde_json::json!({"error":"no sent command matches correlation_id"}))),
                Err(_) => unavailable(),
            }
        }
        Err(crate::motor::OutcomeError::Storage(_)) => unavailable(),
    }
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
#[serde(deny_unknown_fields)]
struct PinRequest {
    trace_id: uuid::Uuid,
}

/// Keep the eligibility trace of a published post or video for late platform
/// outcomes (retention, for example) for 7 days instead of 2 hours.
async fn outcome_pin_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PinRequest>,
) -> (StatusCode, Json<serde_json::Value>) {
    if req.trace_id.is_nil() {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error":"a non-nil trace_id is required"})));
    }
    if !state.motor_gate.eligibility.lock().unwrap_or_else(|e| e.into_inner()).pin(req.trace_id) {
        return (StatusCode::NOT_FOUND, Json(serde_json::json!({"error":"eligibility trace is missing or expired"})));
    }
    (StatusCode::OK, Json(serde_json::json!(PinResponse::new(req.trace_id))))
}

#[derive(Serialize)]
struct PinResponse {
    pinned: bool,
    trace_id: uuid::Uuid,
    ttl_seconds: u64,
}

impl PinResponse {
    fn new(trace_id: uuid::Uuid) -> Self {
        Self { pinned: true, trace_id, ttl_seconds: crate::consolidation::PINNED_TRACE_TTL.as_secs() }
    }
}

async fn json_errors(req: Request, next: Next) -> Response {
    use axum::response::IntoResponse;
    let response = next.run(req).await;
    let status = response.status();
    if (status.is_client_error() || status.is_server_error())
        && !response.headers().get("content-type").is_some_and(|v| v.as_bytes().starts_with(b"application/json")) {
        (status, Json(serde_json::json!({"error": status.canonical_reason().unwrap_or("request failed")}))).into_response()
    } else { response }
}

#[cfg(test)]
mod failure_status_tests {
    #[tokio::test]
    async fn pr8_plan_unskilled_never_queries_the_closed_pool() {
        use crate::predictor::{Engine, JepaMode};
        let state = state().await;
        let engine = Arc::new(Engine::new(JepaMode::Plan, "test"));
        let req = serde_json::from_value(serde_json::json!({"start_node_id":1,"goal_node_id":3})).unwrap();
        let Json(body) = predictor_preview(&state.pool, Some(engine), req).await.unwrap();
        assert_eq!(body["mode"], "plan");
        assert_eq!(body["effective_mode"], "observe");
        assert_eq!(body["skilled"], false);
        assert_eq!(body["reason"], "structural_model_unskilled");
        assert_eq!(body["trajectories"], serde_json::json!([]));
        assert!(body["latency_us"].is_number());
    }

    use super::*;
    pub(super) async fn state() -> Arc<AppState> {
        let pool = sqlx::postgres::PgPoolOptions::new().connect_lazy("postgresql://rgw:ci@127.0.0.1:55439/rgw_test").unwrap();
        pool.close().await;
        let mut model = SelfModel::new();
        model.mode = CognitiveMode::Compliant;
        let self_model = Arc::new(tokio::sync::Mutex::new(model));
        Arc::new(AppState { admission: Arc::new(crate::admission::Admission::new(Default::default())), diverger: Diverger::new(pool.clone(), self_model.clone(), ""),
            pool, self_model, ollama_url: String::new(), expression_model: String::new(),
            motor_url: String::new(), provider: None,
            motor_gate: Arc::new(crate::motor::MotorGate::new(crate::motor::MotorMode::Off)),
            learning: Default::default(), brain: Default::default() })
    }

    #[tokio::test]
    async fn failed_mutations_have_error_statuses_and_invalid_patch_is_atomic() {
        use axum::response::IntoResponse;
        let state = state().await;
        assert_eq!(
            save_self_model_endpoint(State(state.clone()), Extension(SelfModelPersistence::default()))
                .await.into_response().status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(prune(State(state.clone())).await.into_response().status(), StatusCode::INTERNAL_SERVER_ERROR);
        let recall = recall(State(state.clone()), Query(RecallParams { from: None, to: None, place: None, limit: None })).await;
        assert_eq!(recall.into_response().status(), StatusCode::INTERNAL_SERVER_ERROR);
        let before = serde_json::to_value(&*state.self_model.lock().await).unwrap();
        let patch = serde_json::from_value(serde_json::json!({"min_energy":0.2,"phase_order":["draft"]})).unwrap();
        assert_eq!(set_metacog_config(State(state.clone()), Json(patch)).await.0, StatusCode::BAD_REQUEST);
        assert_eq!(serde_json::to_value(&*state.self_model.lock().await).unwrap(), before);
        let mut phases = vec!["draft"; 100];
        phases.push("critique");
        let patch = serde_json::from_value(serde_json::json!({"min_energy":0.2,"phase_order":phases})).unwrap();
        assert_eq!(set_metacog_config(State(state.clone()), Json(patch)).await.0, StatusCode::BAD_REQUEST);
        assert_eq!(serde_json::to_value(&*state.self_model.lock().await).unwrap(), before);
        let result = crate::tools::execute_tool("memory_store", serde_json::json!({"content":"test"}), &state.pool).await;
        assert!(!result.success);
        assert_eq!(result.metadata["disabled"], true);
    }

    #[tokio::test]
    async fn unavailable_database_is_live_but_not_ready() {
        let state = state().await;
        assert!(!health(State(state.clone())).await.0.db_connected);
        let (status, body) = readiness(&state.pool).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body.0["ready"], false);
        assert_eq!(body.0["schema_version"], db::RGW_SCHEMA_CONTRACT);
        assert!(!body.0.to_string().contains("postgresql"));
    }
}

fn database_status(error: sqlx::Error) -> StatusCode {
    if let sqlx::Error::Database(ref db) = error
        && db.code().is_some_and(|code| matches!(code.as_ref(), "22007" | "22008" | "22P02")) {
        return StatusCode::BAD_REQUEST;
    }
    tracing::error!(%error, "database request failed");
    StatusCode::INTERNAL_SERVER_ERROR
}

pub fn app_router(state: Arc<AppState>) -> Router {
    app_router_with_persistence(state, SelfModelPersistence::default())
}

fn app_router_with_persistence(state: Arc<AppState>, persistence: SelfModelPersistence) -> Router {
    // Public probes expose no database errors or connection details.
    let public = Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready));

    // ── Protected endpoints (always require X-RGW-Key) ──
    // Everything except public probes: introspection AND mutations / actions
    // / LLM-spend. Fail-closed: no key configured → 401. See audit C1/S3.
    let protected = Router::new()
        // read-only introspection
        .route("/stats", get(stats))
        .route("/recall", get(recall))
        .route("/metrics", get(metrics_endpoint))
        .route("/predictor/plan", post(predictor_plan_endpoint))
        .route("/predictor/status", get(|| async {
            predictor_status(crate::predictor::diagnostics())
        }))
        .route("/diverger", get(diverger_stats))
        .route("/learning", get(learning_stats))
        .route("/self", get(self_state))
        .route("/metacog/config", get(get_metacog_config).post(set_metacog_config))
        .route("/selection/stage", post(set_selection_stage))
        .route("/selection/stats", get(selection_stats))
        .route("/selection/rollback", post(selection_rollback))
        .route("/tools", get(list_tools))
        .route("/music", get(music_endpoint))
        .route("/music/midi", get(music_midi_endpoint))
        .route("/music/prompt", get(music_prompt_endpoint))
        .route("/v1/models", get(openai::list_models))
        .route("/benchmark", post(benchmark))
        // mutations / actions / cost
        .route("/walk", post(walk))
        .route("/prune", post(prune))
        .route("/edge", post(create_edge_endpoint))
        .route("/diverger/notify", post(diverger_notify))
        .route("/self/mode", post(set_mode_endpoint))
        .route("/self/save", post(save_self_model_endpoint))
        .route("/tools/execute", post(execute_tool_endpoint))
        .route("/speak", post(speak_endpoint))
        .route("/dream", post(dream_endpoint))
        .route("/music/generate", post(music_generate_endpoint))
        .route("/music/render", post(music_render_endpoint))
        .route("/expression/preview", post(expression_preview_endpoint))
        .route("/expression/render", post(expression_render_endpoint))
        // Typed reasoning and planning (read-only), attributed learning (durable sidecar)
        .route("/reasoning/evaluate", post(reasoning_evaluate_endpoint))
        .route("/reasoning/plan", post(reasoning_plan_endpoint))
        .route("/learning/feedback", post(learning_feedback_endpoint))
        .route("/learning/teach", post(learning_teach_endpoint))
        .route("/learning/resolve", post(learning_resolve_endpoint))
        .route("/learning/stats", get(learning_engine_stats))
        // Intrinsic goals (in memory, preview by default) and the sandbox of
        // staged hypotheses (explicit admin commit for validated edges)
        .route("/goals/state", get(goals_state_endpoint))
        .route("/goals/arbitrate", post(goals_arbitrate_endpoint))
        .route("/sandbox/state", get(sandbox_state_endpoint))
        .route("/sandbox/stage", post(sandbox_stage_endpoint))
        .route("/sandbox/validate", post(sandbox_validate_endpoint))
        // Signal ingest — external events feed into the cognitive loop
        .route("/ingest/signal", post(ingest_signal_endpoint))
        .route("/tom/record", post(tom_record_endpoint))
        .route("/outcomes", post(outcome_endpoint))
        .route("/outcomes/pin", post(outcome_pin_endpoint))
        .route("/diverger/outcome", post(outcome_endpoint))
        // OpenAI-compatible chat (triggers a walk + paid LLM expression)
        .route("/v1/chat/completions", post(openai::chat_completions))
        // Motor gate: inspect / approve / reject held actions (human only)
        .merge(motor_routes(state.motor_gate.clone()))
        .route_layer(middleware::from_fn_with_state(state.admission.clone(), crate::admission::admit))
        .route_layer(middleware::from_fn(require_auth));

    public
        .merge(protected)
        .with_state(state.clone())
        .layer(Extension(persistence))
        // Closed CORS. Callers are server-side and do not send Origin.
        // A permissive layer echoed any Origin.
        .layer(CorsLayer::new())
        .layer(middleware::from_fn(json_errors))

}

#[cfg(test)]
mod contract {
    use super::*;
    use crate::predictor::{Energy, JepaMode, PlannedHop, PlannedTrajectory};
    use serde_json::json;

    fn golden(name: &str, value: &impl Serialize) {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/contract");
        let path = dir.join(format!("{name}.json"));
        let mut bytes = serde_json::to_vec_pretty(value).unwrap();
        bytes.push(b'\n');
        if std::env::var("UPDATE_CONTRACT").as_deref() == Ok("1") {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(&path, &bytes).unwrap();
        }
        assert_eq!(std::fs::read(&path).unwrap(), bytes, "contract drift: {name}");
    }

    #[test]
    fn golden_wire_payloads() {
        let id = uuid::Uuid::from_u128(0x12345678_1234_4234_8234_123456789abc);
        let mut w = crate::walker::empty_output();
        w.recommended_action = "explore".into();
        w.primary_domain = "travel".into();
        w.domain_distribution.insert("travel".into(), 4);
        w.agreement_score = 0.5;
        w.domain_agreement_score = 0.75;
        w.novelty_score = 0.25;
        w.emotional_resonance = 0.125;
        w.search_query = Some("Lisbon ferries".into());
        w.expression_seeds = vec![json!({"id":7,"content":"Ferry landing"})];
        w.novel_connections = 3;
        w.consensus_nodes = vec![7, 9];
        w.divergent_nodes = vec![11];
        w.blind_spots = vec![13];
        w.walker_count = 4;
        w.total_hops = 20;
        w.walk_ms = 12.5;
        w.total_ms = 18.75;
        w.hops_per_sec = 1600.0;
        w.walker_context = "Lisbon ferry landing".into();
        w.walk_id = id.simple().to_string();
        w.walked = true;
        w.seed_mode = "query".into();
        w.ranked_nodes = vec![(7, 0.5)];
        w.context_chains = vec![vec![7, 9]];
        w.telemetry = crate::graph::WalkTelemetry {
            path_overlap: 0.25, hub_visit_share: Some(0.5), branching_factor: 1.5,
            duplicate_claims: 2, cache_miss_stops: 1,
        };
        w.derived_mood = "curious".into();
        w.mood_valence = 0.25;
        w.mood_arousal = 0.5;
        w.rpe_momentum = -0.125;
        w.affect_valence = 0.375;
        w.affect_arousal = 0.625;
        w.affect_energy = 0.875;
        golden("walk", &WalkResponse { output: w, eligibility_trace_id: id });

        let path = PlannedTrajectory {
            hops: vec![PlannedHop {
                relation: "supports".into(), node_id: 9, snippet: "Landing".into(),
                uncertainty: 0.25, contradiction: true,
            }],
            energy: Energy {
                goal_alignment: 0.75, mean_uncertainty: 0.25, novelty_bonus: 0.125,
                contradiction_penalty: 0.25, total: 0.5,
            },
        };
        golden("plan", &plan_response(JepaMode::Plan, true, vec![path], None, 42).0);
        golden("predictor_status_off", &predictor_status(crate::predictor::diagnostics()).0);
        for (name, body) in [
            ("outcome_success", json!({"trace_id":id,"success":true,"outcome":"Published"})),
            ("outcome_failure", json!({"trace_id":id,"success":false,"error_kind":"wrong_eta",
                "offending_node_ids":[7],"outcome":"Incorrect arrival time"})),
            ("outcome_correlation", json!({"correlation_id":id,"outcome":"Arrived","lesson":"Check tides"})),
            ("outcome_audience_flat", json!({"trace_id":id,"success":false,"error_kind":"audience_flat",
                "outcome":"Engagement below the trailing median"})),
        ] {
            golden(name, &serde_json::from_value::<OutcomeRequest>(body).unwrap());
        }
        golden("outcome_pin", &json!({
            "request": serde_json::from_value::<PinRequest>(json!({"trace_id":id})).unwrap(),
            "response": PinResponse::new(id),
        }));
    }
}
