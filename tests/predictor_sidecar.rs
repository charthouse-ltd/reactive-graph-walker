//! The predictor's sidecar tables and the full callback path, against a real
//! schema. Needs `DATABASE_URL` (a throwaway test database), like the other
//! database-backed suites.
mod common;

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use common::fixture::{A1, A2, A3, HUB};
use rgw::{
    api::{AppState, app_router},
    core::SelfModel,
    db,
    motor::{DispatchOutcome, MotorCommand, MotorGate, MotorMode, ProposalStatus},
    predictor::{self, Delivery, Engine, JepaMode, Model, Resolution, TransitionStatus},
};
use serde_json::{Value, json};
use std::sync::Arc;
use tower::ServiceExt;
use uuid::Uuid;

const WALK: [i32; 3] = [HUB, A1, A2];

/// `(status, outcome_revision)` of a stored snapshot, if it is there.
async fn stored(pool: &sqlx::PgPool, persona: &str, id: Uuid) -> anyhow::Result<Option<(String, i64)>> {
    Ok(sqlx::query_as(
        "SELECT status, outcome_revision FROM rgw_world_transitions \
         WHERE persona_key = $1 AND correlation_id = $2::uuid",
    )
    .bind(persona)
    .bind(id.to_string())
    .fetch_optional(pool)
    .await?)
}

/// Wait for the background writer to bring a snapshot to this state.
async fn wait_stored(pool: &sqlx::PgPool, persona: &str, id: Uuid, status: &str, revision: i64) -> anyhow::Result<()> {
    for _ in 0..400 {
        if stored(pool, persona, id).await? == Some((status.to_string(), revision)) {
            return Ok(());
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    anyhow::bail!("snapshot {id} of {persona} never reached {status}/{revision}: {:?}", stored(pool, persona, id).await?)
}

async fn count(pool: &sqlx::PgPool, sql: &str) -> anyhow::Result<i64> {
    Ok(sqlx::query_scalar(sql).fetch_one(pool).await?)
}

fn observing(key: &str, model: &Model, pool: &sqlx::PgPool) -> Arc<Engine> {
    let engine = Arc::new(Engine::new(JepaMode::Observe, key));
    engine.publish(model.clone());
    engine.attach_store(Arc::new(db::PgTransitionStore::new(pool.clone(), &engine)));
    engine
}

#[tokio::test]
async fn sidecar_is_additive_idempotent_isolated_and_survives_restart() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_sidecar").await?;

    // Nothing exists until the predictor is enabled; creating it twice is harmless.
    let present = "SELECT count(*) FROM pg_tables WHERE schemaname = 'jepa_sidecar' \
                   AND tablename IN ('rgw_world_transitions', 'rgw_world_models')";
    assert_eq!(count(&pool, present).await?, 0);
    db::ensure_predictor_schema(&pool).await?;
    db::ensure_predictor_schema(&pool).await?;
    assert_eq!(count(&pool, present).await?, 2);
    // The host's tables are untouched.
    db::schema_ready(&pool).await?;

    // One batched load brings every node with its embedding, and every edge.
    let (nodes, edges) = db::predictor_graph(&pool, db::PREDICTOR_MAX_NODES, db::PREDICTOR_MAX_EDGES).await?;
    assert_eq!((nodes.len(), edges.len()), (9, 11));
    assert!(nodes.iter().all(|n| n.embedding.len() == common::fixture::DIM));
    let model = Model::fit(&nodes, &edges, None);
    assert!(model.is_fitted());
    println!("fixture graph skill: {:?}", model.skill());

    // The projection checkpoint round-trips; a corrupt newer one is refused.
    let projection = model.projection().unwrap();
    db::save_projection(&pool, "one", projection).await?;
    db::save_projection(&pool, "one", projection).await?;
    let loaded = db::load_projection(&pool, "one").await?.expect("stored projection");
    assert_eq!(loaded.revision(), projection.revision());
    assert_eq!(loaded.basis(), projection.basis());
    assert_eq!(loaded.mean(), projection.mean());
    assert!(db::load_projection(&pool, "two").await?.is_none(), "checkpoints are per namespace");
    sqlx::query(
        "INSERT INTO rgw_world_models (persona_key, revision, encoder_version, embedding_dim, latent_rank, \
            fitted_nodes, mean, basis) VALUES ('one', $1, $2, 768, 8, 9, ARRAY[0]::real[], ARRAY[0]::real[])",
    )
    .bind(projection.revision() + 1)
    .bind(predictor::ENCODER_VERSION)
    .execute(&pool)
    .await?;
    assert!(db::load_projection(&pool, "one").await?.is_none(), "a malformed checkpoint is not used");

    // Two namespaces record the same correlation id independently.
    let one = observing("one", &model, &pool);
    let two = observing("two", &model, &pool);
    let id = Uuid::new_v4();
    for engine in [&one, &two] {
        let pending = engine.capture(id, "search", "alpha", &WALK, Some([0.1, 0.5, 0.9]), None).expect("captured");
        engine.finish(pending, Delivery::Sent);
    }
    wait_stored(&pool, "one", id, "sent", 0).await?;
    wait_stored(&pool, "two", id, "sent", 0).await?;

    // An outcome in one namespace leaves the other alone.
    let observation = nodes.iter().find(|n| n.id == A3).unwrap().embedding.clone();
    let resolved = one.resolve(id, Some(observation.as_slice()), Some(true));
    assert!(matches!(resolved, Resolution::Resolved { revision: 1, prediction_error: Some(_), .. }), "{resolved:?}");
    wait_stored(&pool, "one", id, "ready", 1).await?;
    assert_eq!(stored(&pool, "two", id).await?, Some(("sent".to_string(), 0)));

    // A duplicate callback updates the row; it never adds one.
    one.resolve(id, Some(observation.as_slice()), Some(true));
    wait_stored(&pool, "one", id, "ready", 2).await?;
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_transitions WHERE persona_key = 'one'").await?, 1);
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_transitions").await?, 2);
    assert_eq!(
        count(&pool, "SELECT count(*) FROM rgw_world_transitions WHERE cardinality(state_history) = 96 \
                      AND cardinality(predicted_next) = 32 AND NOT surprise_applied").await?,
        2
    );

    // Restart: the ledger and its statistics come back; nothing is replayed.
    let rows = db::recent_world_transitions(&pool, "one", model.revision(), 100).await?;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].status, TransitionStatus::Ready);
    assert_eq!(rows[0].outcome_revision, 2);
    assert_eq!(rows[0].affect, Some(vec![0.1, 0.5, 0.9]));
    assert_eq!(rows[0].state_history, one.transition(id).unwrap().state_history);
    let restarted = Engine::new(JepaMode::Observe, "one");
    restarted.publish(model.clone());
    assert_eq!(restarted.restore(rows.clone()), 1);
    assert_eq!(restarted.diagnostics()["residuals"]["n"], 1);
    assert_eq!(restarted.counters().outcomes_resolved, 0);
    // Another namespace cannot load them, and a query for it returns only its own.
    let stranger = Engine::new(JepaMode::Observe, "two");
    stranger.publish(model.clone());
    assert_eq!(stranger.restore(rows), 0);
    let theirs = db::recent_world_transitions(&pool, "two", model.revision(), 100).await?;
    assert_eq!(theirs.len(), 1);
    assert_eq!((theirs[0].persona_key.as_str(), theirs[0].status), ("two", TransitionStatus::Sent));
    assert!(db::recent_world_transitions(&pool, "one", model.revision() + 1, 100).await?.is_empty());

    // The table refuses rows of the wrong shape.
    let malformed = sqlx::query(
        "INSERT INTO rgw_world_transitions (persona_key, correlation_id, decision_at, action, domain, \
            model_revision, encoder_version, predictor, state_history, history_len, predicted_next, status) \
         VALUES ('one', gen_random_uuid(), now(), 'search', 'alpha', 1, 1, 'persistence', \
            ARRAY[0]::real[], 1, ARRAY[0]::real[], 'decided')",
    )
    .execute(&pool)
    .await;
    assert!(malformed.is_err());

    // Unavailable storage: decisions and outcomes proceed, a counter moves.
    let closed = sqlx::postgres::PgPoolOptions::new().connect_lazy_with(sqlx::postgres::PgConnectOptions::new());
    closed.close().await;
    let broken = observing("broken", &model, &closed);
    let lost = Uuid::new_v4();
    let pending = broken.capture(lost, "search", "alpha", &WALK, None, None).expect("captured");
    assert_eq!(broken.finish(pending, Delivery::Sent).status, TransitionStatus::Sent);
    assert!(matches!(
        broken.resolve(lost, Some(observation.as_slice()), Some(true)),
        Resolution::Resolved { revision: 1, .. }
    ));
    for _ in 0..400 {
        if broken.counters().storage_failures >= 2 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(broken.counters().storage_failures, 2);
    assert_eq!(broken.transition(lost).unwrap().status, TransitionStatus::Ready);
    Ok(())
}

// An isolated fake execution backend; never contact a running service.
async fn backend() -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = axum::Router::new().route("/api/admin/rgw/execute", axum::routing::post(|| async { "ok" }));
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (url, task)
}

async fn request(state: Arc<AppState>, request: Request<Body>) -> anyhow::Result<(StatusCode, Value)> {
    let response = app_router(state).oneshot(request).await?;
    let status = response.status();
    let body = to_bytes(response.into_body(), 1_000_000).await?;
    Ok((status, serde_json::from_slice(&body).unwrap_or(Value::Null)))
}

async fn callback(state: Arc<AppState>, body: Value) -> anyhow::Result<StatusCode> {
    let post = Request::post("/diverger/outcome")
        .header("content-type", "application/json")
        .header("X-RGW-Key", "test-jepa-key")
        .body(Body::from(body.to_string()))?;
    Ok(request(state, post).await?.0)
}

/// Boot → decision → approval → verified callback → diagnostics, through the
/// process-wide engine and the real router. This test owns both.
#[tokio::test]
async fn observed_decision_is_resolved_by_a_verified_callback() -> anyhow::Result<()> {
    // One router test in this binary owns the authentication environment.
    unsafe {
        std::env::set_var("RGW_API_KEY", "test-jepa-key");
    }
    let pool = common::fixture::fixture_pool("jepa_router").await?;

    // Boot as `api::serve` does in observe mode.
    let engine = predictor::install(JepaMode::Observe, "router").expect("observe installs an engine");
    db::start_predictor(pool.clone(), engine.clone()).await?;
    assert!(engine.model().is_fitted());
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_models WHERE persona_key = 'router'").await?, 1);
    engine.set_embedder(Arc::new(|_text: &str| -> Option<Vec<f32>> { Some(common::fixture::axis(3)) }));

    let self_model = Arc::new(tokio::sync::Mutex::new(SelfModel::new()));
    let gate = Arc::new(MotorGate::new(MotorMode::Propose));
    let state = Arc::new(AppState {
        admission: Arc::new(rgw::admission::Admission::new(Default::default())),
        diverger: rgw::diverger::Diverger::new(pool.clone(), self_model.clone(), ""),
        pool: pool.clone(),
        self_model,
        motor_gate: gate.clone(),
        ollama_url: String::new(),
        expression_model: String::new(),
        julian_url: String::new(),
        provider: None,
    });
    let (url, server) = backend().await;

    // The diverger's call site: snapshot, dispatch, record.
    let cmd = MotorCommand {
        correlation_id: Uuid::new_v4(),
        action: "search".into(),
        domain: "alpha".into(),
        walker_context: String::new(),
        expression_seeds: vec![],
        confidence: 0.8,
        novelty: 0.5,
        search_query: None,
        params: None,
        audience_id: None,
    };
    let id = cmd.correlation_id;
    let pending = predictor::capture(&cmd, &WALK, [0.0, 0.5, 1.0], None);
    assert!(pending.is_some());
    let dispatched = gate.dispatch("diverger", &url, cmd).await;
    predictor::on_dispatch(pending, &dispatched);
    let DispatchOutcome::Queued(proposal) = dispatched else { panic!("propose mode queues") };
    wait_stored(&pool, "router", id, "decided", 0).await?;

    // A callback before the command ran is refused by the gate and resolves nothing.
    let early = callback(state.clone(), json!({ "correlation_id": id, "outcome": "too early", "success": true })).await?;
    assert_ne!(early, StatusCode::ACCEPTED);
    assert_eq!(engine.transition(id).unwrap().status, TransitionStatus::Decided);

    // Approval sends the command; the gate tells the predictor.
    assert_eq!(gate.approve(proposal).await.expect("approve").status, ProposalStatus::ApprovedSent);
    wait_stored(&pool, "router", id, "sent", 0).await?;

    // The verified, durably stored outcome resolves the snapshot.
    let done = json!({ "correlation_id": id, "outcome": "found it", "success": true, "lesson": "keep it" });
    assert_eq!(callback(state.clone(), done.clone()).await?, StatusCode::ACCEPTED);
    wait_stored(&pool, "router", id, "ready", 1).await?;
    assert_eq!(
        count(&pool, "SELECT count(*) FROM rgw_episodes WHERE source_type = 'motor_outcome'").await?,
        1,
        "the authoritative outcome record is written as before"
    );
    // A repeated callback updates both records in place.
    assert_eq!(callback(state.clone(), done).await?, StatusCode::ACCEPTED);
    wait_stored(&pool, "router", id, "ready", 2).await?;
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_transitions").await?, 1);
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_episodes WHERE source_type = 'motor_outcome'").await?, 1);

    // An unknown correlation id is still refused, and leaves no trace.
    let unknown = callback(state.clone(), json!({ "correlation_id": Uuid::new_v4(), "outcome": "?", "success": true })).await?;
    assert_ne!(unknown, StatusCode::ACCEPTED);
    assert_eq!(engine.ledger_len(), 1);

    // GET /diverger shows skill, both MRRs and the residual.
    let get = Request::get("/diverger").header("X-RGW-Key", "test-jepa-key").body(Body::empty())?;
    let (status, body) = request(state.clone(), get).await?;
    assert_eq!(status, StatusCode::OK);
    let jepa = &body["jepa"];
    assert_eq!(jepa["mode"], "observe");
    assert_eq!(jepa["durable"], true);
    assert_eq!(jepa["model"]["fitted"], true);
    assert!(jepa["model"]["skill"]["skilled"].is_boolean());
    assert!(jepa["model"]["skill"]["baseline_mrr"].is_number());
    assert!(jepa["model"]["skill"]["predictor_mrr"].is_number());
    assert_eq!(jepa["residuals"]["n"], 1);
    assert!(jepa["residuals"]["mean_prediction_error"].is_number());
    assert!(jepa["residuals"]["mean_baseline_error"].is_number());
    assert_eq!(jepa["transitions"]["by_status"]["ready"], 1);
    assert!(body["tension"].is_object() && body["status"].is_string(), "the existing fields are still there");

    // A second boot reuses the stored projection and rehydrates the ledger.
    let rebooted = Arc::new(Engine::new(JepaMode::Observe, "router"));
    db::start_predictor(pool.clone(), rebooted.clone()).await?;
    assert_eq!(rebooted.model().revision(), engine.model().revision());
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_models WHERE persona_key = 'router'").await?, 1);
    assert_eq!(rebooted.ledger_len(), 1);
    assert_eq!(rebooted.diagnostics()["residuals"]["n"], 1);
    assert_eq!(rebooted.counters().restored, 1);
    assert_eq!(rebooted.counters().outcomes_resolved, 0, "a restart replays nothing");

    server.abort();
    Ok(())
}
