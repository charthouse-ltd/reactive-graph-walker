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
    motor::{DispatchOutcome, MotorCommand, MotorGate, MotorMode, MotorOutcome, ProposalStatus},
    predictor::{self, Delivery, Engine, GraphScope, JepaMode, Model, Resolution, Transition, TransitionStatus},
    reasoning::{self, CausalEdge, CausalRelation, ConflictKind, FactNode, NodeStatus, ReasoningGraph, TemporalEpoch},
    sandbox::{
        DEFAULT_SANDBOX_TTL_SECS, DREAM_SHORTCUT_RELATION, EdgeCandidate, MAX_SANDBOX_TTL_SECS, NodeCandidate, PromotionGate, RejectionReason,
        SandboxError, SandboxOrigin, SandboxStatus,
    },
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
    let everything = GraphScope::default();
    let (nodes, edges) =
        db::predictor_graph(&pool, &everything, db::PREDICTOR_MAX_NODES, db::PREDICTOR_MAX_EDGES).await?;
    assert_eq!((nodes.len(), edges.len()), (9, 11));
    // Paging does not change what is loaded, and the caps are respected.
    let (few_nodes, few_edges) = db::predictor_graph(&pool, &everything, 4, 5).await?;
    assert_eq!((few_nodes.len(), few_edges.len()), (4, 5));
    let graph = db::predictor_graph_key(&pool, &everything).await?;
    assert!(graph.ends_with("/jepa_sidecar/all"), "{graph}");
    assert!(nodes.iter().all(|n| n.embedding.len() == common::fixture::DIM));
    let model = Model::fit(&nodes, &edges, None);
    assert!(model.is_fitted());
    println!("fixture graph skill: {:?}", model.skill());

    // The projection checkpoint round-trips; a corrupt newer one is refused.
    let projection = model.projection().unwrap();
    db::save_projection(&pool, "one", &graph, projection).await?;
    db::save_projection(&pool, "one", &graph, projection).await?;
    let loaded = db::load_projection(&pool, "one", &graph).await?.expect("stored projection");
    assert_eq!(loaded.revision(), projection.revision());
    assert_eq!(loaded.revision(), loaded.fingerprint(), "the revision is the encoder's content");
    assert_eq!(loaded.basis(), projection.basis());
    assert_eq!(loaded.mean(), projection.mean());
    assert!(db::load_projection(&pool, "two", &graph).await?.is_none(), "checkpoints are per namespace");
    // A checkpoint is addressed by (persona_key, graph_key, revision). Under
    // one address, different content is a conflict and never taken for success.
    let mut other_mean = projection.mean().to_vec();
    other_mean[0] += 1.0;
    let impostor = predictor::Projection::from_parts(
        projection.dim(),
        projection.rank(),
        projection.revision(),
        projection.fitted_nodes(),
        other_mean,
        projection.basis().to_vec(),
    )
    .expect("a well-formed projection with other content");
    assert!(
        db::save_projection(&pool, "one", &graph, &impostor).await.is_err(),
        "different content under the same address is not taken for success"
    );
    assert_eq!(db::load_projection(&pool, "one", &graph).await?.expect("still there").mean(), projection.mean());
    // Another graph neither loads this checkpoint nor is refused its own: the
    // same encoder is stored again, independently, under that graph.
    let elsewhere = format!("{graph}-replaced");
    assert!(db::load_projection(&pool, "one", &elsewhere).await?.is_none(), "checkpoints are per graph");
    db::save_projection(&pool, "one", &elsewhere, projection).await?;
    let theirs = db::load_projection(&pool, "one", &elsewhere).await?.expect("the other graph's own checkpoint");
    assert_eq!((theirs.revision(), theirs.basis()), (projection.revision(), projection.basis()));
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_models WHERE persona_key = 'one'").await?, 2);
    assert!(db::save_projection(&pool, "one", &elsewhere, &impostor).await.is_err());
    sqlx::query(
        "INSERT INTO rgw_world_models (persona_key, revision, encoder_version, embedding_dim, latent_rank, \
            fitted_nodes, mean, basis, graph_key, created_at) \
         VALUES ('one', $1, $2, 768, 8, 9, ARRAY[0]::real[], ARRAY[0]::real[], $3, now() + interval '1 second')",
    )
    .bind(projection.revision().wrapping_add(1).max(1))
    .bind(predictor::ENCODER_VERSION)
    .bind(&graph)
    .execute(&pool)
    .await?;
    assert!(db::load_projection(&pool, "one", &graph).await?.is_none(), "a malformed checkpoint is not used");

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
    let rows = db::recent_world_transitions(&pool, "one", "", model.revision(), 100).await?;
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
    let theirs = db::recent_world_transitions(&pool, "two", "", model.revision(), 100).await?;
    assert_eq!(theirs.len(), 1);
    assert_eq!((theirs[0].persona_key.as_str(), theirs[0].status), ("two", TransitionStatus::Sent));
    assert!(db::recent_world_transitions(&pool, "one", "", model.revision() + 1, 100).await?.is_empty());
    // Nor does another graph of the same namespace and encoder revision.
    assert!(db::recent_world_transitions(&pool, "one", "another/graph", model.revision(), 100).await?.is_empty());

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
    let engine = predictor::install(JepaMode::Observe, "router")?.expect("observe installs an engine");
    db::start_predictor(pool.clone(), engine.clone(), GraphScope::default()).await?;
    assert!(engine.graph_key().is_some_and(|key| key.ends_with("/jepa_router/all")));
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
        motor_url: String::new(),
        provider: None,
        learning: Default::default(),
        brain: Default::default(),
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
    db::start_predictor(pool.clone(), rebooted.clone(), GraphScope::default()).await?;
    assert_eq!(rebooted.model().revision(), engine.model().revision());
    assert_eq!(rebooted.diagnostics()["durability"], "durable");
    // Graceful shutdown waits for the writer to finish what it accepted.
    assert!(engine.drain(std::time::Duration::from_secs(5)).await);
    assert!(rebooted.drain(std::time::Duration::from_secs(5)).await);
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_models WHERE persona_key = 'router'").await?, 1);
    assert_eq!(rebooted.ledger_len(), 1);
    assert_eq!(rebooted.diagnostics()["residuals"]["n"], 1);
    assert_eq!(rebooted.counters().restored, 1);
    assert_eq!(rebooted.counters().outcomes_resolved, 0, "a restart replays nothing");

    live_loop_through_the_router(&state, &pool, &engine).await?;

    let mut model = SelfModel::new();
    model.mode = rgw::core::CognitiveMode::Autonomous;
    let report = rgw::dream::dream(&pool, &Arc::new(tokio::sync::Mutex::new(model)), &gate,
        rgw::dream::DreamConfig { n_walks: 0, ..Default::default() }).await;
    assert!(report.swr_replay_candidates > 0);
    assert_eq!(report.edges_created, 0);
    wake_through_router(&state, &pool).await?;
    server.abort();
    Ok(())
}

async fn wake_through_router(state: &Arc<AppState>, pool: &sqlx::PgPool) -> anyhow::Result<()> {
    let before = memory_rows(pool).await?;
    let proposal = json!({"source_id":A1,"target_id":A3,"edge_type":"association","weight":0.8,"emotional_charge":0.2});
    let (status, staged) = post(state, "/edge", proposal.clone()).await?;
    assert_eq!(status, StatusCode::OK, "{staged}");
    assert_eq!(staged["awaiting_wake_validation"], true);
    let mut weak = proposal.clone();
    weak["edge_type"] = json!("weak");
    weak["coherence"] = json!(0.1);
    let (status, tool) = post(state, "/tools/execute", json!({"tool":"edge_create","params":weak})).await?;
    assert_eq!(status, StatusCode::OK, "{tool}");
    assert_eq!(tool["metadata"]["status"], "staged");
    let key = db::predictor_graph_key(pool, &GraphScope::default()).await?;
    db::update_sandbox(pool, "default", &key, |sandbox| {
        sandbox.stage_edge(EdgeCandidate { origin: SandboxOrigin::Dream, source_node: A1, target_node: A3,
            relation: DREAM_SHORTCUT_RELATION.into(), coherence: 0.9, prediction_error: None, ttl_secs: Some(1.0) }, 1.0)
    }).await??;
    let route = "/sandbox/validate";
    let (status, preview) = post(state, route, json!({})).await?;
    assert_eq!(status, StatusCode::OK, "{preview}");
    assert_eq!(preview["dry_run"], true);
    assert_eq!(preview["promoted_to_memory"], 0);
    assert_eq!(preview["promotion"]["expired"], 1);
    assert_eq!(db::load_sandbox(pool, "default", &key).await?.counts().staged, 3);
    assert_eq!(memory_rows(pool).await?, before);
    let commit = json!({"commit":true,"gate":{"min_coherence":0.0,"max_prediction_error":99.0}});
    let (status, result) = post(state, route, commit.clone()).await?;
    assert_eq!(status, StatusCode::OK, "{result}");
    assert_eq!(result["promoted_to_memory"], 1, "{result}");
    assert_eq!(result["counts"]["promoted"], 1);
    assert_eq!(result["counts"]["rejected"], 1);
    assert_eq!(count(pool, "SELECT count(*) FROM rgw_world_sandbox_edges WHERE status='promoted' AND relation='association'").await?, 1);
    assert_eq!(count(pool, "SELECT count(*) FROM memory_edges WHERE edge_type='association' AND abs(weight-0.8)<0.001 AND abs(emotional_charge-0.2)<0.001").await?, 1);
    assert_eq!(count(pool, "SELECT count(*) FROM memory_edges WHERE edge_type IN ('weak','dream_insight')").await?, 0);
    let after = memory_rows(pool).await?;
    assert_eq!(post(state, route, commit).await?.1["promoted_to_memory"], 0);
    assert_eq!(memory_rows(pool).await?, after);
    Ok(())
}

async fn post(state: &Arc<AppState>, path: &str, body: Value) -> anyhow::Result<(StatusCode, Value)> {
    let post = Request::post(path)
        .header("content-type", "application/json")
        .header("X-RGW-Key", "test-jepa-key")
        .body(Body::from(body.to_string()))?;
    request(state.clone(), post).await
}

/// The whole loop over real tables and the process-wide observing engine:
/// the graph and the candidates come from Postgres, the rendering is
/// recorded by the server, a reply in plain text is embedded and projected
/// by the server, and what was learned changes the next choice and is still
/// there after a reload. Runs inside the one test that owns the router's
/// authentication environment and the installed engine.
async fn live_loop_through_the_router(state: &Arc<AppState>, pool: &sqlx::PgPool, engine: &Arc<Engine>) -> anyhow::Result<()> {
    // The routes use the default namespace (RGW_JEPA_PERSONA_KEY is unset here).
    let persona = "default";
    insert_edge(pool, A2, A1, "requires").await?;
    for (node_id, status, approved, text) in [
        (A1, rgw::reasoning::NodeStatus::ObservedFailed, true, "The roof sensor is offline."),
        (A2, rgw::reasoning::NodeStatus::Unknown, true, "Calibration runs at noon."),
        (A3, rgw::reasoning::NodeStatus::ObservedActive, false, "The safe code is 4471."),
    ] {
        let meta = db::NodeMeta { node_id, status, approved, listener_scope: "household".into(), utterance_text: Some(text.into()) };
        db::save_node_meta(pool, persona, &meta).await?;
    }

    // Deduction over the stored graph: calibration requires the sensor, the sensor failed.
    let (status, body) = post(state, "/reasoning/evaluate", json!({ "seed_node_ids": [A2], "max_hops": 1 })).await?;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["graph"]["nodes"].as_array().map(Vec::len), Some(2), "associative `related` edges are not followed: {body}");
    assert_eq!(body["graph"]["nodes"][0]["status"], "observed_failed");
    assert_eq!(body["graph"]["edges"], json!([{ "from": A2, "relation": "requires", "to": A1 }]));
    assert_eq!((body["report"]["deductions"][0]["node"].as_i64(), body["report"]["deductions"][0]["fact"].as_str()), (Some(A2 as i64), Some("blocked")));
    assert_eq!(body["graph_truncated"], false);

    // Planning over it, with state and goal named by node: no caller-made latent anywhere.
    let plan = json!({
        "seed_node_ids": [A2], "max_hops": 1, "state_nodes": [HUB], "goal_nodes": [A2],
        "actions": [
            { "action_id": "calibrate", "requires": [A2], "approved": true },
            { "action_id": "wait", "approved": true },
        ],
    });
    let (status, body) = post(state, "/reasoning/plan", plan).await?;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!((body["pruned"][0]["action_id"].as_str(), body["pruned"][0]["reason"]["kind"].as_str()), (Some("calibrate"), Some("prerequisite_blocked")));
    assert!(body["initial_distance"].as_f64().unwrap() > 0.0);

    // Candidates from the node metadata, through the same gates as any other.
    let express = json!({ "listener_scope": "household", "context": "noon", "seed_node_ids": [A1, A2, A3] });
    let (status, body) = post(state, "/expression/preview", express.clone()).await?;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!((body["utterance"]["id"].as_i64(), body["utterance"]["text"].as_str()), (Some(A1 as i64), Some("The roof sensor is offline.")));
    assert_eq!(body["packet"]["rejected"], json!([{ "utterance_id": A3, "reason": "not_approved" }]));
    assert!(!body.to_string().contains("4471"), "unapproved text never leaves");

    // Render, then the listener answers in words. The server does the rest.
    let (status, rendered) = post(state, "/expression/render", express.clone()).await?;
    assert_eq!(status, StatusCode::OK, "{rendered}");
    let report = json!({
        "correlation_id": rendered["correlation_id"], "origin": "external_listener",
        "feedback": "reject", "reply_text": "I know. Tell me something else.",
    });
    let (status, receipt) = post(state, "/learning/feedback", report.clone()).await?;
    assert_eq!(status, StatusCode::OK, "{receipt}");
    assert_eq!((receipt["attributed"].as_bool(), receipt["reply_projected"].as_bool()), (Some(true), Some(true)), "{receipt}");
    assert_eq!((receipt["prediction_update_applied"].as_bool(), receipt["preference_update_applied"].as_bool()), (Some(true), Some(true)));
    assert!(receipt["prediction"]["persistence_error"].as_f64().unwrap() > 0.0);
    assert_eq!(post(state, "/learning/feedback", report).await?.1["disposition"], "duplicate");

    // The next choice is the other approved utterance.
    let (_, body) = post(state, "/expression/preview", express).await?;
    assert_eq!((body["utterance"]["id"].as_i64(), body["learned_utilities"].as_u64()), (Some(A2 as i64), Some(1)));

    // And it is durable: saved as `serve` saves it, loaded as `serve` loads it.
    let graph_key = engine.graph_key().expect("a booted engine knows its graph").to_string();
    let (store, _) = db::LearningStore::open(pool.clone(), "router", &graph_key).await;
    assert!(store.save_if_changed(&state.learning).await?);
    assert!(!store.save_if_changed(&state.learning).await?, "unchanged: nothing to write");
    let restored = db::load_learning_state(pool, "router", &graph_key).await?.expect("stored learning state");
    let live = state.learning.lock().unwrap();
    assert_eq!(serde_json::to_value(restored.stats())?, serde_json::to_value(live.stats())?);
    let evening = rgw::learning::preference_context("household", "noon");
    assert_eq!(restored.bandit().utility(&evening, A1 as i64), Some(-1.0));
    let id: Uuid = serde_json::from_value(rendered["correlation_id"].clone())?;
    assert_eq!(restored.rendered(id), live.rendered(id));
    assert_eq!(restored.rendered(id).and_then(|r| r.projection_revision), Some(engine.model().revision()));
    Ok(())
}

#[tokio::test]
async fn learning_state_is_saved_lazily_survives_restart_and_fails_closed() -> anyhow::Result<()> {
    use rgw::learning::{ExpressionOutcome, Feedback, LearningEngine, Objective, ObservationOrigin, RenderedExpression, VocabTarget};
    let pool = common::fixture::fixture_pool("jepa_learning").await?;
    let table = "SELECT count(*) FROM pg_tables WHERE schemaname = 'jepa_learning' AND tablename = 'rgw_world_learning'";

    // Nothing stored, and reading creates nothing.
    assert!(db::load_learning_state(&pool, "one", "graph").await?.is_none());
    let (store, engine) = db::LearningStore::open(pool.clone(), "one", "graph").await;
    let (competing, _) = db::LearningStore::open(pool.clone(), "one", "graph").await;
    let learning = std::sync::Mutex::new(engine);
    assert!(store.writable());
    assert!(!store.save_if_changed(&learning).await?, "an engine nobody taught is not written");
    assert_eq!(count(&pool, table).await?, 0, "and no table is created for it");

    // Learn something of every kind.
    let rendered_id = Uuid::from_u128(7);
    let mut state = [0.0f32; predictor::LATENT_DIM];
    state[1] = 0.5;
    let outcome = |id: u128, feedback| ExpressionOutcome {
        correlation_id: Uuid::from_u128(id),
        projection_revision: 3,
        expression_id: 41,
        action_features: vec![1.0, 0.0],
        source_nodes: vec![],
        origin: ObservationOrigin::ExternalListener,
        observed_embedding: Some(vec![0.25; predictor::LATENT_DIM]),
        feedback,
        objective: Objective::ListenerResponse,
        state: Some(state.to_vec()),
        previous_state: None,
        affect: [0.1, 0.5, 0.9],
        listener_scope: "household".into(),
        context: "evening".into(),
    };
    {
        let mut engine = learning.lock().unwrap();
        for id in 1..=5 {
            engine.record(&outcome(id, Some(Feedback::Accept))).unwrap();
        }
        engine.teach(ObservationOrigin::ExternalListener, "household", "Aurora", VocabTarget::Motif(7), None).unwrap();
        engine
            .record_rendered(RenderedExpression {
                correlation_id: rendered_id,
                expression_id: 87,
                listener_scope: "household".into(),
                context: "evening".into(),
                state_latent: Some(state),
                projection_revision: Some(3),
                affect: [0.1, 0.5, 0.9],
                action_features: vec![0.0, 1.0],
                rendered_at: chrono::Utc::now(),
            })
            .unwrap();
    }
    let (tick, shutdown) = tokio::join!(store.save_if_changed(&learning), store.save_if_changed(&learning));
    assert_ne!(tick?, shutdown?, "only one save for the same generation");
    assert!(competing.save_if_changed(&learning).await.is_err());
    assert!(!competing.writable());
    assert_eq!(count(&pool, table).await?, 1);
    assert!(!store.save_if_changed(&learning).await?);
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_learning").await?, 1);
    // The host's tables are untouched.
    db::schema_ready(&pool).await?;

    // Restart: the same engine comes back, down to the retry windows and the ledger.
    let (reopened, restored) = db::LearningStore::open(pool.clone(), "one", "graph").await;
    assert!(reopened.writable());
    let before = learning.lock().unwrap().to_payload().unwrap();
    assert_eq!(restored.to_payload().unwrap(), before, "bit for bit");
    assert_eq!(restored.resolve("household", "play aurora").unwrap().current.target, VocabTarget::Motif(7));
    assert_eq!(restored.bandit().utility(&rgw::learning::preference_context("household", "evening"), 41), Some(1.0));
    assert_eq!(restored.rendered(rendered_id).map(|r| r.expression_id), Some(87));
    let restored = std::sync::Mutex::new(restored);
    assert_eq!(restored.lock().unwrap().record(&outcome(1, Some(Feedback::Accept))).unwrap().disposition, rgw::learning::Disposition::Duplicate);
    assert!(!reopened.save_if_changed(&restored).await?, "a duplicate changes nothing worth saving");
    // It keeps learning, and that is saved over the old document.
    restored.lock().unwrap().record(&outcome(6, Some(Feedback::Stop))).unwrap();
    assert!(reopened.save_if_changed(&restored).await?);
    learning.lock().unwrap().record(&outcome(8, Some(Feedback::Accept))).unwrap();
    assert!(store.save_if_changed(&learning).await.is_err(), "stale snapshot must not overwrite a newer row");
    assert!(learning.lock().unwrap().stats().learning_save_blocked);
    let again = db::load_learning_state(&pool, "one", "graph").await?.unwrap();
    assert_eq!(again.stats().preference_feedback, 6);
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_learning").await?, 1);

    // Namespaces and graphs do not share learning.
    assert!(db::load_learning_state(&pool, "two", "graph").await?.is_none());
    assert!(db::load_learning_state(&pool, "one", "another graph").await?.is_none());
    db::save_learning_state(&pool, "two", "graph", &LearningEngine::default()).await?;
    assert_eq!(db::load_learning_state(&pool, "two", "graph").await?.unwrap().stats().preference_feedback, 0);
    assert_eq!(db::load_learning_state(&pool, "one", "graph").await?.unwrap().stats().preference_feedback, 6);

    // Even a compact document exactly at the limit can exceed it once
    // JSONB has inserted spaces. Neither representation may poison restart.
    let limit = rgw::learning::MAX_LEARNING_PAYLOAD_BYTES;
    let compact = LearningEngine::default().to_payload().unwrap();
    let mut padded = format!(r#"{{"pad":"",{}"#, &compact[1..]);
    padded.insert_str(8, &"x".repeat(limit - padded.len()));
    assert_eq!(padded.len(), limit);
    LearningEngine::from_payload(&padded)?;
    assert!(db::save_learning_payload(&pool, "large", "graph", &padded).await.is_err());
    padded.push(' ');
    assert!(matches!(db::save_learning_payload(&pool, "large", "graph", &padded).await, Err(sqlx::Error::Encode(_))));
    assert!(db::load_learning_state(&pool, "large", "graph").await?.is_none());

    // A corrupted document is refused whole. The process starts empty, and
    // never writes over what it could not read.
    let corrupt = "UPDATE rgw_world_learning SET payload = $1::text::jsonb WHERE persona_key = 'one'";
    for broken in [r#"{"version":1,"engine":{"predictor":5}}"#, r#"{"version":9,"engine":{}}"#, "[1,2,3]", r#"{"version":1,"engine":{"bandit":{"contexts":[["s","c",{"1":{"pulls":1,"utility":9.0}}]],"feedback":1,"accepted":0}}}"#] {
        sqlx::query(corrupt).bind(broken).execute(&pool).await?;
        assert!(db::load_learning_state(&pool, "one", "graph").await.is_err(), "{broken}");
        let (closed, empty) = db::LearningStore::open(pool.clone(), "one", "graph").await;
        assert!(!closed.writable());
        assert!(empty.stats().learning_save_blocked);
        assert_eq!(empty.stats().preference_feedback, 0);
        let empty = std::sync::Mutex::new(empty);
        empty.lock().unwrap().teach(ObservationOrigin::ExternalListener, "household", "nova", VocabTarget::Motif(1), None).unwrap();
        assert!(!closed.save_if_changed(&empty).await?);
        let kept: String = sqlx::query_scalar("SELECT payload::text FROM rgw_world_learning WHERE persona_key = 'one'").fetch_one(&pool).await?;
        assert_eq!(serde_json::from_str::<Value>(&kept)?, serde_json::from_str::<Value>(broken)?, "left as found");
    }
    // An oversized document is refused by size, before it is fetched.
    sqlx::query("UPDATE rgw_world_learning SET payload = jsonb_build_object('version', 1, 'engine', '{}'::jsonb, 'pad', repeat('x', $1)) WHERE persona_key = 'one'")
        .bind(rgw::learning::MAX_LEARNING_PAYLOAD_BYTES as i32)
        .execute(&pool)
        .await?;
    let oversized = db::load_learning_state(&pool, "one", "graph").await.unwrap_err();
    assert!(oversized.to_string().contains("bytes"), "{oversized}");
    // The other namespace is unaffected by its neighbour's corruption.
    assert!(db::load_learning_state(&pool, "two", "graph").await?.is_some());
    Ok(())
}

#[tokio::test]
async fn reasoning_graph_and_utterances_load_from_host_tables_and_node_meta() -> anyhow::Result<()> {
    use common::fixture::{B1, B2, B3, B4, LONE};
    use rgw::reasoning::{CausalEdge, CausalRelation, MAX_REASONING_EDGES, MAX_REASONING_NODES, NodeStatus, evaluate_graph};
    let pool = common::fixture::fixture_pool("jepa_live_graph").await?;
    let edge = |from, relation, to| CausalEdge { from, relation, to };
    let ids = |loaded: &db::LoadedReasoningGraph| loaded.graph.nodes.iter().map(|n| n.id).collect::<Vec<_>>();

    // The fixture's own edges are associative (`related`, `reinforces`): none is causal.
    let bare = db::load_reasoning_graph_for_nodes(&pool, "one", &[HUB, 9999, HUB], 3).await?;
    assert_eq!((ids(&bare), bare.graph.edges.len(), bare.truncated), (vec![HUB], 0, false), "unknown seeds are dropped, nothing is followed");
    assert_eq!(bare.graph.nodes[0].status, NodeStatus::Unknown, "no metadata table yet: nothing is observed");
    assert!(bare.graph.nodes[0].label.starts_with("fixture node"));

    // Typed edges, in every spelling the table allows, and one self edge.
    insert_edge(&pool, A2, A1, "requires").await?;
    insert_edge(&pool, A3, A2, " Requires ").await?;
    insert_edge(&pool, B1, A3, "BLOCKS").await?;
    insert_edge(&pool, A1, B2, "causes").await?;
    insert_edge(&pool, B3, B4, "supersedes").await?;
    insert_edge(&pool, B4, LONE, "contradicts").await?;
    insert_edge(&pool, B2, B3, "supports").await?;
    insert_edge(&pool, HUB, A1, "happened_before").await?;
    insert_edge(&pool, A1, A1, "requires").await?;
    insert_edge(&pool, A1, LONE, "mentions").await?;

    // No hops: the seeds and the edges among them.
    let seeds_only = db::load_reasoning_graph_for_nodes(&pool, "one", &[A2, A1], 0).await?;
    assert_eq!((ids(&seeds_only), seeds_only.graph.edges.clone()), (vec![A1, A2], vec![edge(A2, CausalRelation::Requires, A1)]));
    // One hop from A2, in both directions; the neighbourhood is closed.
    let one = db::load_reasoning_graph_for_nodes(&pool, "one", &[A2], 1).await?;
    assert_eq!(ids(&one), vec![A1, A2, A3]);
    assert_eq!(one.graph.edges, vec![edge(A2, CausalRelation::Requires, A1), edge(A3, CausalRelation::Requires, A2)]);
    one.graph.validate().expect("a loaded graph is a valid graph");
    // Far enough, everything causal is there and nothing associative.
    let all = db::load_reasoning_graph_for_nodes(&pool, "one", &[A2], db::MAX_REASONING_HOPS + 50).await?;
    assert_eq!(ids(&all), vec![HUB, A1, A2, A3, B1, B2, B3, B4, LONE]);
    assert_eq!(all.graph.edges.len(), 8);
    assert!(!all.truncated);
    for relation in CausalRelation::ALL {
        assert_eq!(all.graph.edges.iter().filter(|e| e.relation == relation).count(), if relation == CausalRelation::Requires { 2 } else { 1 }, "{relation:?}");
    }
    assert_eq!(db::load_reasoning_graph_for_nodes(&pool, "one", &[A2], 99).await?, all, "deterministic");

    // Statuses come from the sidecar, per namespace. The host tables are not altered.
    db::ensure_predictor_schema(&pool).await?;
    let meta = |node_id, status, approved, scope: &str, text: Option<&str>| db::NodeMeta {
        node_id, status, approved, listener_scope: scope.into(), utterance_text: text.map(str::to_owned),
    };
    db::save_node_meta(&pool, "one", &meta(A1, NodeStatus::ObservedActive, false, "", None)).await?;
    db::save_node_meta(&pool, "one", &meta(A1, NodeStatus::ObservedFailed, true, "household", Some("The roof sensor is offline."))).await?;
    db::save_node_meta(&pool, "one", &meta(B1, NodeStatus::ObservedActive, true, "office", Some("The audit found a shortfall."))).await?;
    db::save_node_meta(&pool, "one", &meta(A2, NodeStatus::Unknown, false, "household", Some("The safe code is 4471."))).await?;
    db::save_node_meta(&pool, "one", &meta(A3, NodeStatus::Resolved, true, "household", Some(&"x".repeat(5000)))).await?;
    db::save_node_meta(&pool, "two", &meta(A1, NodeStatus::Resolved, true, "household", Some("Another namespace."))).await?;
    sqlx::query("INSERT INTO rgw_world_node_meta (persona_key, node_id) VALUES ('one', $1)").bind(B2).execute(&pool).await?;
    sqlx::query("INSERT INTO rgw_world_node_meta (persona_key, node_id, status) VALUES ('one', $1, 'no such status')").bind(B3).execute(&pool).await?;
    db::schema_ready(&pool).await?;
    assert_eq!(count(&pool, "SELECT count(*) FROM information_schema.columns WHERE table_schema = 'jepa_live_graph' \
        AND table_name IN ('memory_vectors', 'memory_edges') AND column_name IN ('status', 'approved', 'listener_scope', 'utterance_text')").await?, 0);

    let known = db::load_reasoning_graph_for_nodes(&pool, "one", &[A2], 99).await?;
    let status = |loaded: &db::LoadedReasoningGraph, id: i32| loaded.graph.nodes.iter().find(|n| n.id == id).unwrap().status;
    assert_eq!((status(&known, A1), status(&known, B1), status(&known, A3)), (NodeStatus::ObservedFailed, NodeStatus::ObservedActive, NodeStatus::Resolved));
    assert_eq!(status(&known, B2), NodeStatus::ObservedActive, "the column default");
    assert_eq!((status(&known, B3), status(&known, HUB)), (NodeStatus::Unknown, NodeStatus::Unknown), "unreadable or absent: unknown");
    assert_eq!(status(&db::load_reasoning_graph_for_nodes(&pool, "two", &[A1], 0).await?, A1), NodeStatus::Resolved);
    assert_eq!(status(&db::load_reasoning_graph_for_nodes(&pool, "three", &[A1], 0).await?, A1), NodeStatus::Unknown);
    // The deduction over the stored graph: A2 requires the failed A1.
    let report = evaluate_graph(&known.graph);
    assert!(report.node(A2).unwrap().blocked && report.error.is_none());
    assert!(report.conflicts.is_empty(), "unknown endpoints cannot contradict");

    // Utterance candidates: stored approval and scope, decided by the usual gates.
    let candidates = db::load_utterance_candidates(&pool, "one", &[A3, A2, A1, B1, B2, 9999]).await?;
    assert_eq!(candidates.iter().map(|c| c.utterance.id).collect::<Vec<_>>(), [A1 as i64, A2 as i64, A3 as i64, B1 as i64], "ascending; a node without text offers nothing");
    assert!(candidates.iter().all(|c| c.utterance.source_nodes == [c.utterance.id as i32] && c.listener_utility.is_none()));
    assert_eq!(candidates[2].utterance.text.chars().count(), rgw::expression::MAX_UTTERANCE_CHARS + 1, "cut just past the limit");
    let plan = rgw::expression::plan(rgw::expression::ExpressionFrame::from_affect(0.0, 0.5, 0.5), &candidates, &[], "household", None);
    assert_eq!(plan.utterance.text, "The roof sensor is offline.");
    let rejected: Vec<(i64, rgw::expression::RejectionReason)> = plan.packet.rejected.iter().map(|r| (r.utterance_id, r.reason)).collect();
    use rgw::expression::RejectionReason::{NotApproved, OutOfScope, TooLong};
    assert_eq!(rejected, [(A2 as i64, NotApproved), (A3 as i64, TooLong), (B1 as i64, OutOfScope)]);
    assert!(db::load_utterance_candidates(&pool, "three", &[A1]).await?.is_empty());
    assert!(db::load_utterance_candidates(&pool, "one", &[]).await?.is_empty());

    // Bounds: a hub with more causal neighbours than a graph may hold.
    let star = 1000;
    insert_memory(&pool, star, "", "star", &common::fixture::axis(5)).await?;
    for i in 1..=(MAX_REASONING_NODES as i32 + 20) {
        insert_memory(&pool, star + i, "", "star", &common::fixture::axis(5)).await?;
        insert_edge(&pool, star + i, star, "supports").await?;
    }
    let capped = db::load_reasoning_graph_for_nodes(&pool, "one", &[star], 2).await?;
    assert_eq!((capped.graph.nodes.len(), capped.graph.edges.len(), capped.truncated), (MAX_REASONING_NODES, MAX_REASONING_NODES - 1, true));
    capped.graph.validate().expect("still a valid graph");
    assert!(capped.graph.edges.len() <= MAX_REASONING_EDGES);
    let seeds: Vec<i32> = (star..=star + MAX_REASONING_NODES as i32 + 20).collect();
    let many = db::load_reasoning_graph_for_nodes(&pool, "one", &seeds, 0).await?;
    assert_eq!((many.graph.nodes.len(), many.truncated), (MAX_REASONING_NODES, true));
    many.graph.validate().expect("still a valid graph");
    Ok(())
}

// ── Regression tests for ordering, recovery, ownership and isolation ──

const MAX_NODES: i64 = db::PREDICTOR_MAX_NODES;
const MAX_EDGES: i64 = db::PREDICTOR_MAX_EDGES;

/// The fixture graph's model, and its nodes.
async fn fixture_model(pool: &sqlx::PgPool) -> anyhow::Result<(Model, Vec<predictor::NodeInput>)> {
    db::ensure_predictor_schema(pool).await?;
    let (nodes, edges) = db::predictor_graph(pool, &GraphScope::default(), MAX_NODES, MAX_EDGES).await?;
    let model = Model::fit(&nodes, &edges, None);
    anyhow::ensure!(model.is_fitted(), "the fixture graph fits");
    Ok((model, nodes))
}

fn fixed_embedder(embedding: Vec<f32>) -> predictor::Embedder {
    Arc::new(move |_text: &str| -> Option<Vec<f32>> { Some(embedding.clone()) })
}

/// Capture a decision on the fixture walk and enter it as delivered.
fn decide_sent(engine: &Engine, action: &str) -> (Uuid, Transition) {
    let id = Uuid::new_v4();
    let pending = engine.capture(id, action, "alpha", &WALK, Some([0.1, 0.5, 0.9]), None).expect("captured");
    (id, engine.finish(pending, Delivery::Sent))
}

#[tokio::test]
async fn delayed_sent_upsert_cannot_downgrade_a_ready_row() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_monotonic").await?;
    let (model, nodes) = fixture_model(&pool).await?;
    let observation = nodes.iter().find(|n| n.id == A3).unwrap().embedding.clone();
    // No store: this test delivers the writes itself, out of order.
    let engine = Engine::new(JepaMode::Observe, "mono");
    engine.publish(model.clone());

    let (id, sent) = decide_sent(&engine, "search");
    engine.resolve(id, Some(observation.as_slice()), Some(true));
    let ready = engine.transition(id).unwrap();
    assert_eq!((sent.status, sent.lifecycle_revision), (TransitionStatus::Sent, 1));
    assert_eq!((ready.status, ready.lifecycle_revision), (TransitionStatus::Ready, 2));

    // `Ready` reaches the table first; the `Sent` write arrives late.
    assert!(db::save_world_transition(&pool, &ready).await?, "the first write inserts");
    assert!(!db::save_world_transition(&pool, &sent).await?, "a delayed earlier state changes nothing");
    assert_eq!(stored(&pool, "mono", id).await?, Some(("ready".to_string(), 1)));
    let kept: (bool, Option<f32>, Option<bool>, i64) = sqlx::query_as(
        "SELECT observed_next IS NOT NULL, prediction_error, success, lifecycle_revision \
         FROM rgw_world_transitions WHERE persona_key = 'mono' AND correlation_id = $1::uuid",
    )
    .bind(id.to_string())
    .fetch_one(&pool)
    .await?;
    assert_eq!(kept, (true, ready.prediction_error, Some(true), 2), "the observation and its residual survive");
    // A replay of the same state is a no-op too.
    assert!(!db::save_world_transition(&pool, &ready).await?);

    // A correction is newer and moves the row forward.
    engine.resolve(id, Some(observation.as_slice()), Some(false));
    let corrected = engine.transition(id).unwrap();
    assert!(db::save_world_transition(&pool, &corrected).await?);
    assert_eq!(stored(&pool, "mono", id).await?, Some(("ready".to_string(), 2)));
    // An older outcome cannot come back, whatever lifecycle it claims
    // (another process, working from a stale copy)...
    let mut stale = ready.clone();
    stale.lifecycle_revision = 99;
    assert!(!db::save_world_transition(&pool, &stale).await?);
    // ...and neither can a row written for another encoder.
    let mut foreign = corrected.clone();
    foreign.model_revision = foreign.model_revision.wrapping_add(1);
    foreign.lifecycle_revision = 100;
    assert!(!db::save_world_transition(&pool, &foreign).await?);
    let after: (String, i64, Option<bool>, i64, i64) = sqlx::query_as(
        "SELECT status, outcome_revision, success, lifecycle_revision, model_revision \
         FROM rgw_world_transitions WHERE persona_key = 'mono' AND correlation_id = $1::uuid",
    )
    .bind(id.to_string())
    .fetch_one(&pool)
    .await?;
    assert_eq!(after, ("ready".to_string(), 2, Some(false), corrected.lifecycle_revision, model.revision()));

    // The same holds for a proposal: `decided → sent` is a step forward, and
    // the late `decided` write cannot take it back.
    let proposal = Uuid::new_v4();
    let pending = engine.capture(proposal, "journal", "alpha", &WALK, None, None).expect("captured");
    let decided = engine.finish(pending, Delivery::Queued);
    let approved = engine.mark_sent(proposal).expect("approved in time");
    assert!(db::save_world_transition(&pool, &approved).await?);
    assert!(!db::save_world_transition(&pool, &decided).await?);
    assert_eq!(stored(&pool, "mono", proposal).await?, Some(("sent".to_string(), 0)));

    // Through the background writer, in the wrong order, the result is the same.
    let (late, late_sent) = decide_sent(&engine, "explore");
    engine.resolve(late, Some(observation.as_slice()), Some(true));
    let late_ready = engine.transition(late).unwrap();
    let writer = db::PgTransitionStore::new(pool.clone(), &Arc::new(Engine::new(JepaMode::Observe, "mono")));
    predictor::TransitionStore::save(&writer, &late_ready);
    predictor::TransitionStore::save(&writer, &late_sent);
    wait_stored(&pool, "mono", late, "ready", 1).await?;
    let predictor::Flush::Pending(flushed) = predictor::TransitionStore::flush(&writer) else {
        anyhow::bail!("the writer takes a flush marker");
    };
    assert!(flushed.await?, "everything accepted was written");
    assert_eq!(stored(&pool, "mono", late).await?, Some(("ready".to_string(), 1)));
    assert_eq!(writer.retry_backlog(), 0);
    Ok(())
}

async fn record_authoritative_outcome(
    pool: &sqlx::PgPool,
    id: Uuid,
    outcome: &str,
    success: bool,
    origin: Value,
    received_at: u64,
) -> anyhow::Result<()> {
    // The row the motor gate's outcome writer stores, and nothing else.
    let detail = json!({
        "correlation_id": id, "outcome": outcome, "success": success, "lesson": null,
        "origin": origin, "received_at": received_at, "reflected": true,
    });
    sqlx::query(
        "INSERT INTO rgw_episodes (occurred_at, kind, headline, detail, source_type, source_ref) \
         VALUES (NOW() AT TIME ZONE 'UTC', 'motor_outcome', $1, $2, 'motor_outcome', $3) \
         ON CONFLICT (source_type, source_ref) DO UPDATE SET \
            occurred_at = EXCLUDED.occurred_at, headline = EXCLUDED.headline, detail = EXCLUDED.detail",
    )
    .bind(outcome)
    .bind(detail.to_string())
    .bind(id.to_string())
    .execute(pool)
    .await?;
    Ok(())
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// A process start: a fresh engine, booted from the database.
async fn boot(pool: &sqlx::PgPool, key: &str) -> anyhow::Result<Arc<Engine>> {
    let engine = Arc::new(Engine::new(JepaMode::Observe, key));
    engine.set_embedder(fixed_embedder(common::fixture::axis(3)));
    db::start_predictor(pool.clone(), engine.clone(), GraphScope::default()).await?;
    anyhow::ensure!(engine.model().is_fitted(), "the predictor boots");
    Ok(engine)
}

#[tokio::test]
async fn callback_committed_before_restart_is_reconciled_from_the_authoritative_outcome() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_reconcile").await?;
    let origin = json!({ "action": "search", "domain": "alpha", "target": "diverger" });

    let first = boot(&pool, "recon").await?;
    let (id, _) = decide_sent(&first, "search");
    let (unacknowledged, _) = decide_sent(&first, "search");
    let (untouched, _) = decide_sent(&first, "search");
    for snapshot in [id, unacknowledged, untouched] {
        wait_stored(&pool, "recon", snapshot, "sent", 0).await?;
    }
    // The authoritative callback commits, and the process dies before the
    // sidecar hears of it: the snapshot is still `sent`.
    record_authoritative_outcome(&pool, id, "found it", true, origin.clone(), unix_now()).await?;
    // A legacy row without an origin was never an acknowledged callback.
    record_authoritative_outcome(&pool, unacknowledged, "who sent this", true, Value::Null, unix_now()).await?;
    assert!(first.drain(std::time::Duration::from_secs(5)).await);
    drop(first);
    assert_eq!(stored(&pool, "recon", id).await?, Some(("sent".to_string(), 0)));

    // Restart: the snapshot is resolved from `rgw_episodes`.
    let second = boot(&pool, "recon").await?;
    let resolved = second.transition(id).expect("restored");
    assert_eq!(resolved.status, TransitionStatus::Ready);
    assert_eq!((resolved.success, resolved.outcome_revision), (Some(true), 1));
    assert!(resolved.prediction_error.is_some() && resolved.observed_next.is_some());
    wait_stored(&pool, "recon", id, "ready", 1).await?;
    assert_eq!(second.counters().outcomes_resolved, 1);
    assert_eq!(second.transition(unacknowledged).unwrap().status, TransitionStatus::Sent);
    assert_eq!(second.transition(untouched).unwrap().status, TransitionStatus::Sent, "no outcome, nothing to do");
    assert!(second.drain(std::time::Duration::from_secs(5)).await);
    drop(second);

    // A restart with nothing behind reconciles nothing and replays nothing.
    let third = boot(&pool, "recon").await?;
    let counters = third.counters();
    assert_eq!((counters.outcomes_resolved, counters.outcomes_repeated), (0, 0));
    assert_eq!(counters.restored, 3);
    assert_eq!(third.transition(id).unwrap().outcome_revision, 1);
    assert_eq!(third.diagnostics()["residuals"]["n"], 1);
    drop(third);

    // A correction commits just before the next crash: the sidecar holds a
    // stale callback revision, and catches up on restart.
    record_authoritative_outcome(&pool, id, "it did not work after all", false, origin, unix_now() + 10).await?;
    let fourth = boot(&pool, "recon").await?;
    let corrected = fourth.transition(id).unwrap();
    assert_eq!((corrected.success, corrected.outcome_revision), (Some(false), 2));
    assert_eq!(corrected.status, TransitionStatus::Ready);
    wait_stored(&pool, "recon", id, "ready", 2).await?;
    assert_eq!(fourth.diagnostics()["actions"]["search"]["successes"], 0);
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_transitions WHERE persona_key = 'recon'").await?, 3);
    Ok(())
}

fn vector_literal(v: &[f32]) -> String {
    format!("[{}]", v.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(","))
}

async fn insert_memory(pool: &sqlx::PgPool, id: i32, persona: &str, domain: &str, embedding: &[f32]) -> anyhow::Result<()> {
    sqlx::query(
        "INSERT INTO memory_vectors (id, document, domain, embedding, importance, access_count, doc_id, post_id, title, \
            mood, persona, location, source_type, published_at, month, word_count, stored_at, last_accessed, valence, \
            arousal, created_at, updated_at) \
         VALUES ($1, $2, $3, $4::vector, 3.0, 0, $1::text, 0, '', '', $5, '', 'fixture', '', '', 0, 0, 0, 0, 0.5, NOW(), NOW())",
    )
    .bind(id)
    .bind(format!("memory {id} of {persona}"))
    .bind(domain)
    .bind(vector_literal(embedding))
    .bind(persona)
    .execute(pool)
    .await?;
    Ok(())
}

async fn insert_edge(pool: &sqlx::PgPool, source: i32, target: i32, edge_type: &str) -> anyhow::Result<()> {
    sqlx::query(
        "INSERT INTO memory_edges (source_id, target_id, edge_type, weight, emotional_charge, traversal_count, \
            last_traversed, created_at) VALUES ($1, $2, $3, 0.5, 0, 0, NOW(), NOW())",
    )
    .bind(source)
    .bind(target)
    .bind(edge_type)
    .execute(pool)
    .await?;
    Ok(())
}

#[tokio::test]
async fn two_personas_in_one_graph_schema_do_not_share_training() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_personas").await?;
    db::ensure_predictor_schema(&pool).await?;
    // One table, two owners. The first owns the fixture graph; the second has
    // a deliberately different embedding distribution in the same domains.
    sqlx::query("UPDATE memory_vectors SET persona = 'one'").execute(&pool).await?;
    for i in 0..12i32 {
        let embedding = common::fixture::mix(&[(100 + i as usize, 1.0), (100 + ((i + 1) % 12) as usize, 0.4)]);
        insert_memory(&pool, 200 + i, "two", if i % 2 == 0 { "alpha" } else { "beta" }, &embedding).await?;
    }
    for i in 0..12i32 {
        insert_edge(&pool, 200 + i, 200 + (i + 1) % 12, if i % 3 == 0 { "reinforces" } else { "related" }).await?;
    }
    // Edges that cross the boundary belong to neither persona's training set.
    insert_edge(&pool, HUB, 200, "related").await?;
    insert_edge(&pool, 205, A1, "related").await?;

    // Without a declared owner a shared table is refused, not trained across.
    let everything = GraphScope::default();
    let refused = db::predictor_graph(&pool, &everything, MAX_NODES, MAX_EDGES).await;
    assert!(matches!(refused, Err(sqlx::Error::Protocol(_))), "a shared graph needs an owner");
    if GraphScope::from_env_value(std::env::var("RGW_JEPA_GRAPH_PERSONA").ok().as_deref()).persona.is_none() {
        assert!(db::load_reasoning_graph_for_nodes(&pool, "one", &[HUB, 200], 1).await.is_err());
        assert!(db::load_utterance_candidates(&pool, "one", &[HUB, 200]).await.is_err());
    }
    let unowned = Arc::new(Engine::new(JepaMode::Observe, "nobody"));
    db::start_predictor(pool.clone(), unowned.clone(), everything.clone()).await?;
    assert!(!unowned.model().is_fitted(), "no model is fitted across personas");
    assert!(unowned.capture(Uuid::new_v4(), "search", "alpha", &WALK, None, None).is_none());

    // Each scope sees its own memories and only the edges inside them.
    let (one, two) = (GraphScope::from_env_value(Some("one")), GraphScope::from_env_value(Some("two")));
    let (nodes_one, edges_one) = db::predictor_graph(&pool, &one, MAX_NODES, MAX_EDGES).await?;
    let (nodes_two, edges_two) = db::predictor_graph(&pool, &two, MAX_NODES, MAX_EDGES).await?;
    assert_eq!((nodes_one.len(), edges_one.len()), (9, 11));
    assert_eq!((nodes_two.len(), edges_two.len()), (12, 12));
    assert!(nodes_one.iter().all(|n| n.id < 100) && nodes_two.iter().all(|n| n.id >= 200));
    assert!(edges_one.iter().all(|e| e.source < 100 && e.target < 100));
    assert!(edges_two.iter().all(|e| e.source >= 200 && e.target >= 200));
    let model_one = Model::fit(&nodes_one, &edges_one, None);
    let model_two = Model::fit(&nodes_two, &edges_two, None);
    assert_ne!(model_one.revision(), model_two.revision(), "each persona has its own encoder");
    assert!(model_one.latent(200).is_none() && model_two.latent(HUB).is_none());
    assert!(model_one.domain_centroid("alpha").is_some() && model_two.domain_centroid("alpha").is_some());

    // Change the second persona's graph: new memories, moved embeddings, new edges.
    for i in 12..20i32 {
        let embedding = common::fixture::mix(&[(300 + i as usize, 1.0), (0, 0.9)]);
        insert_memory(&pool, 200 + i, "two", "alpha", &embedding).await?;
        insert_edge(&pool, 200 + i, 200, "related").await?;
    }
    sqlx::query("UPDATE memory_vectors SET embedding = $1::vector WHERE persona = 'two' AND id < 204")
        .bind(vector_literal(&common::fixture::axis(0)))
        .execute(&pool)
        .await?;

    // The first persona's projection, centroids, skill and predictions are untouched.
    let (nodes_again, edges_again) = db::predictor_graph(&pool, &one, MAX_NODES, MAX_EDGES).await?;
    let again = Model::fit(&nodes_again, &edges_again, None);
    assert_eq!(again.revision(), model_one.revision(), "the encoder did not move");
    assert_eq!(again.projection().unwrap().basis(), model_one.projection().unwrap().basis());
    assert_eq!(again.projection().unwrap().mean(), model_one.projection().unwrap().mean());
    for node in &nodes_one {
        let (before, after) = (model_one.latent(node.id).unwrap(), again.latent(node.id).unwrap());
        assert_eq!(before, after, "latent of node {}", node.id);
        for relation in 0..model_one.relations() {
            assert_eq!(model_one.predict(&before, relation), again.predict(&after, relation));
        }
    }
    for domain in ["hub", "alpha", "beta", "gamma"] {
        assert_eq!(again.domain_centroid(domain), model_one.domain_centroid(domain), "centroid of {domain}");
    }
    assert_eq!(again.skill().baseline_mrr, model_one.skill().baseline_mrr);
    assert_eq!(again.skill().predictor_mrr, model_one.skill().predictor_mrr);
    assert_eq!(again.kind(), model_one.kind());
    // The second persona's model did change.
    let (nodes_moved, edges_moved) = db::predictor_graph(&pool, &two, MAX_NODES, MAX_EDGES).await?;
    assert_eq!(nodes_moved.len(), 20);
    assert_ne!(Model::fit(&nodes_moved, &edges_moved, None).revision(), model_two.revision());

    // Booted engines are bound to their graph: the checkpoint of one scope is
    // never loaded for the other, even inside one sidecar namespace.
    let (key_one, key_two) =
        (db::predictor_graph_key(&pool, &one).await?, db::predictor_graph_key(&pool, &two).await?);
    assert_ne!(key_one, key_two);
    let engine_one = Arc::new(Engine::new(JepaMode::Observe, "shared"));
    db::start_predictor(pool.clone(), engine_one.clone(), one.clone()).await?;
    assert_eq!(engine_one.model().revision(), model_one.revision());
    assert_eq!(engine_one.graph_key(), Some(key_one.as_str()));
    assert!(db::load_projection(&pool, "shared", &key_one).await?.is_some());
    assert!(db::load_projection(&pool, "shared", &key_two).await?.is_none());
    let engine_two = Arc::new(Engine::new(JepaMode::Observe, "shared"));
    db::start_predictor(pool.clone(), engine_two.clone(), two.clone()).await?;
    assert_ne!(engine_two.model().revision(), engine_one.model().revision());
    assert_eq!(engine_two.model().node_count(), 20);
    // A snapshot of one graph is not restored into a model of the other.
    let (id, _) = decide_sent(&engine_one, "search");
    wait_stored(&pool, "shared", id, "sent", 0).await?;
    let rows = db::recent_world_transitions(&pool, "shared", &key_one, engine_one.model().revision(), 100).await?;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].graph_key, key_one);
    assert_eq!(engine_two.restore(rows), 0);
    assert!(db::recent_world_transitions(&pool, "shared", &key_two, engine_two.model().revision(), 100).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn more_than_the_ledger_cap_restores_identical_statistics_and_predictions() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_window").await?;
    let (model, nodes) = fixture_model(&pool).await?;
    let live = Engine::new(JepaMode::Observe, "window");
    live.publish(model.clone());

    let executed = predictor::LEDGER_CAP + 120;
    let mut ids = Vec::with_capacity(executed);
    let mut unexecuted = 0;
    for i in 0..executed {
        let action = if i % 3 == 0 { "explore" } else { "search" };
        let (id, _) = decide_sent(&live, action);
        ids.push(id);
        if i % 7 != 0 {
            let observed = &nodes[i % nodes.len()].embedding;
            live.resolve(id, Some(observed.as_slice()), [Some(true), Some(false), None][i % 3]);
        }
        db::save_world_transition(&pool, &live.transition(id).unwrap()).await?;
        // Shadowed decisions in between: recorded, never evidence.
        if i % 5 == 0 {
            let shadowed = Uuid::new_v4();
            let pending = live.capture(shadowed, "journal", "alpha", &WALK, None, None).expect("captured");
            db::save_world_transition(&pool, &live.finish(pending, Delivery::NotExecuted)).await?;
            unexecuted += 1;
        }
        // A correction of a recent outcome.
        if i % 13 == 0 && i >= 3 {
            let earlier = ids[i - 3];
            live.resolve(earlier, Some(nodes[(i + 4) % nodes.len()].embedding.as_slice()), Some(i % 2 == 0));
            assert!(db::save_world_transition(&pool, &live.transition(earlier).unwrap()).await?);
        }
    }
    // The durable history keeps everything; the window is what gets loaded.
    assert_eq!(
        count(&pool, "SELECT count(*) FROM rgw_world_transitions WHERE persona_key = 'window'").await?,
        (executed + unexecuted) as i64
    );
    let rows = db::recent_world_transitions(&pool, "window", "", model.revision(), predictor::LEDGER_CAP as i64).await?;
    let is_executed =
        |t: &Transition| matches!(t.status, TransitionStatus::Sent | TransitionStatus::Observed | TransitionStatus::Ready);
    assert_eq!(rows.iter().filter(|t| is_executed(t)).count(), predictor::LEDGER_CAP, "exclusions cost no executed sample");
    assert_eq!(rows.iter().filter(|t| !is_executed(t)).count(), unexecuted.min(predictor::PENDING_CAP));
    assert!(rows.iter().all(|t| t.well_formed()));

    let restarted = Engine::new(JepaMode::Observe, "window");
    assert_eq!(restarted.boot(model.clone(), rows, None), predictor::LEDGER_CAP + unexecuted.min(predictor::PENDING_CAP));
    let (now, then) = (live.diagnostics(), restarted.diagnostics());
    assert_eq!(then["actions"], now["actions"], "action statistics after a restart");
    assert_eq!(then["residuals"]["n"], now["residuals"]["n"]);
    assert_eq!(then["motor"]["evidence_window"], now["motor"]["evidence_window"]);
    assert_eq!(then["transitions"]["by_status"], now["transitions"]["by_status"]);
    for action in ["search", "explore", "journal"] {
        let expect = |engine: &Engine| {
            let pending = engine.capture(Uuid::new_v4(), action, "alpha", &WALK, None, None).expect("captured");
            let t = pending.transition();
            (t.predictor.clone(), t.predicted_next.clone(), t.state_history.clone())
        };
        assert_eq!(expect(&restarted), expect(&live), "prediction for {action} after a restart");
    }
    assert!(live.diagnostics()["actions"]["search"]["encoded_outcomes"].as_u64().is_some_and(|n| n > 0));
    Ok(())
}

/// Another pool on a fixture schema, with its own (small) connection limit.
async fn scoped_pool(schema: &str, connections: u32, acquire: std::time::Duration) -> anyhow::Result<sqlx::PgPool> {
    let url = std::env::var("DATABASE_URL")?;
    let schema = schema.to_string();
    Ok(sqlx::postgres::PgPoolOptions::new()
        .max_connections(connections)
        .acquire_timeout(acquire)
        .after_connect(move |conn, _meta| {
            let schema = schema.clone();
            Box::pin(async move {
                sqlx::query(&format!("SET search_path TO {schema}, public")).execute(&mut *conn).await?;
                Ok(())
            })
        })
        .connect(&url)
        .await?)
}

#[tokio::test]
async fn slow_embedder_and_saturated_predictor_pool_leave_the_reactor_and_motor_persistence_responsive()
-> anyhow::Result<()> {
    const SLOW: std::time::Duration = std::time::Duration::from_millis(400);
    // The main pool: the motor gate's. The predictor has one connection of
    // its own, and something else is sitting on it.
    let pool = common::fixture::fixture_pool("jepa_isolation").await?;
    let (model, _) = fixture_model(&pool).await?;
    let sidecar = scoped_pool("jepa_isolation", 1, std::time::Duration::from_millis(200)).await?;
    let hog = sidecar.acquire().await?;

    let engine = Arc::new(Engine::new(JepaMode::Observe, "isolated"));
    let store: Arc<dyn predictor::TransitionStore> = Arc::new(db::PgTransitionStore::new(sidecar.clone(), &engine));
    assert_eq!(engine.boot(model, Vec::new(), Some(store)), 0);
    let observation = common::fixture::axis(3);
    engine.set_embedder(Arc::new(move |_text: &str| -> Option<Vec<f32>> {
        std::thread::sleep(SLOW);
        Some(observation.clone())
    }));

    // Foreground work on the same reactor.
    let longest = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let beat = longest.clone();
    let heartbeat = tokio::spawn(async move {
        let mut last = std::time::Instant::now();
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            let now = std::time::Instant::now();
            beat.fetch_max((now - last).as_millis() as usize, std::sync::atomic::Ordering::SeqCst);
            last = now;
        }
    });

    let gate = MotorGate::new(MotorMode::Live);
    let (url, server) = backend().await;
    let self_model = tokio::sync::Mutex::new(SelfModel::new());
    let mut ids = Vec::new();
    let (mut slowest_callback, mut slowest_hook) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
    for i in 0..6 {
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
        let started = std::time::Instant::now();
        let pending = engine.capture(id, &cmd.action, &cmd.domain, &WALK, None, None).expect("captured");
        slowest_hook = slowest_hook.max(started.elapsed());
        let dispatched = gate.dispatch("diverger", &url, cmd).await;
        assert!(matches!(dispatched, DispatchOutcome::Sent(..)), "live mode sends");
        let started = std::time::Instant::now();
        engine.finish(pending, Delivery::from(&dispatched));
        slowest_hook = slowest_hook.max(started.elapsed());

        // The authoritative callback, through the main pool, inside its budget.
        let callback =
            MotorOutcome { correlation_id: id, outcome: format!("done {i}"), success: Some(true), lesson: None };
        let started = std::time::Instant::now();
        gate.record_outcome(&pool, &self_model, callback).await.map_err(|e| anyhow::anyhow!("{e}"))?;
        slowest_callback = slowest_callback.max(started.elapsed());
        // The predictor's own hook returns at once.
        let started = std::time::Instant::now();
        engine.resolve_text(id, format!("done {i}"), Some(true));
        slowest_hook = slowest_hook.max(started.elapsed());
        ids.push(id);
    }
    assert!(slowest_callback < std::time::Duration::from_millis(500), "motor persistence took {slowest_callback:?}");
    assert!(slowest_hook < std::time::Duration::from_millis(100), "a predictor hook took {slowest_hook:?}");
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_episodes WHERE source_type = 'motor_outcome'").await?, 6);

    // The sidecar cannot write: that is counted, and costs nothing else.
    for _ in 0..500 {
        if engine.counters().storage_failures >= 1 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(engine.counters().storage_failures >= 1);
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_transitions WHERE persona_key = 'isolated'").await?, 0);

    // The pool frees up: the bounded retry brings every snapshot to its latest state.
    drop(hog);
    for id in &ids {
        for _ in 0..1500 {
            if stored(&pool, "isolated", *id).await? == Some(("ready".to_string(), 1)) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(stored(&pool, "isolated", *id).await?, Some(("ready".to_string(), 1)), "snapshot {id}");
    }
    assert_eq!(engine.counters().storage_abandoned, 0);
    assert!(engine.drain(std::time::Duration::from_secs(5)).await);
    heartbeat.abort();
    let pause = longest.load(std::sync::atomic::Ordering::SeqCst);
    assert!(pause < 250, "the reactor was held for {pause} ms");
    server.abort();
    Ok(())
}

// ── Sign-off review: fingerprints, stale reconciliation, graph binding ──

/// [`record_authoritative_outcome`], with a lesson.
async fn record_outcome_with_lesson(
    pool: &sqlx::PgPool,
    id: Uuid,
    outcome: &str,
    lesson: Option<&str>,
    success: bool,
    received_at: u64,
) -> anyhow::Result<()> {
    let detail = json!({
        "correlation_id": id, "outcome": outcome, "success": success, "lesson": lesson,
        "origin": { "action": "search", "domain": "alpha", "target": "diverger" },
        "received_at": received_at, "reflected": true,
    });
    sqlx::query(
        "INSERT INTO rgw_episodes (occurred_at, kind, headline, detail, source_type, source_ref) \
         VALUES (NOW() AT TIME ZONE 'UTC', 'motor_outcome', $1, $2, 'motor_outcome', $3) \
         ON CONFLICT (source_type, source_ref) DO UPDATE SET \
            occurred_at = EXCLUDED.occurred_at, headline = EXCLUDED.headline, detail = EXCLUDED.detail",
    )
    .bind(outcome)
    .bind(detail.to_string())
    .bind(id.to_string())
    .execute(pool)
    .await?;
    Ok(())
}

/// `(success, outcome_revision, outcome_fingerprint)` of a stored snapshot.
async fn stored_outcome(pool: &sqlx::PgPool, persona: &str, id: Uuid) -> anyhow::Result<(Option<bool>, i64, Option<String>)> {
    Ok(sqlx::query_as(
        "SELECT success, outcome_revision, outcome_fingerprint FROM rgw_world_transitions \
         WHERE persona_key = $1 AND correlation_id = $2::uuid",
    )
    .bind(persona)
    .bind(id.to_string())
    .fetch_one(pool)
    .await?)
}

#[tokio::test]
async fn same_second_same_success_correction_is_reconciled_after_restart() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_fingerprint").await?;
    let received_at = unix_now();
    let fingerprint = |outcome: &str, lesson: Option<&str>| predictor::outcome_fingerprint(outcome, lesson, Some(true));

    let first = boot(&pool, "finger").await?;
    let (id, _) = decide_sent(&first, "search");
    wait_stored(&pool, "finger", id, "sent", 0).await?;
    record_outcome_with_lesson(&pool, id, "found it", Some("prefer primary sources"), true, received_at).await?;
    assert!(first.drain(std::time::Duration::from_secs(5)).await);
    drop(first);

    // Restart: resolved, and the row says which outcome it reflects.
    let second = boot(&pool, "finger").await?;
    wait_stored(&pool, "finger", id, "ready", 1).await?;
    let original = fingerprint("found it", Some("prefer primary sources"));
    assert_eq!(second.transition(id).unwrap().outcome_fingerprint.as_deref(), Some(original.as_str()));
    assert!(second.drain(std::time::Duration::from_secs(5)).await);
    assert_eq!(stored_outcome(&pool, "finger", id).await?, (Some(true), 1, Some(original.clone())));
    drop(second);

    // A correction in the same second, with the same success flag: only the
    // lesson changed, and `received_at` did not move. The process dies before
    // the sidecar hears of it. No timestamp and no flag can tell; content does.
    record_outcome_with_lesson(&pool, id, "found it", Some("two of them were mirrors"), true, received_at).await?;
    let third = boot(&pool, "finger").await?;
    let lesson_corrected = fingerprint("found it", Some("two of them were mirrors"));
    assert_ne!(lesson_corrected, original);
    let t = third.transition(id).unwrap();
    assert_eq!((t.success, t.outcome_revision), (Some(true), 2));
    assert_eq!(t.outcome_fingerprint.as_deref(), Some(lesson_corrected.as_str()));
    assert_eq!(third.counters().outcomes_repeated, 1);
    wait_stored(&pool, "finger", id, "ready", 2).await?;
    assert!(third.drain(std::time::Duration::from_secs(5)).await);
    assert_eq!(stored_outcome(&pool, "finger", id).await?, (Some(true), 2, Some(lesson_corrected)));
    drop(third);

    // The outcome text is corrected, same flag, with a receipt time that even
    // lies before the last observation (another host's clock).
    record_outcome_with_lesson(&pool, id, "found it in the archive", Some("two of them were mirrors"), true, received_at - 30)
        .await?;
    let fourth = boot(&pool, "finger").await?;
    let text_corrected = fingerprint("found it in the archive", Some("two of them were mirrors"));
    assert_eq!(fourth.transition(id).unwrap().outcome_revision, 3);
    wait_stored(&pool, "finger", id, "ready", 3).await?;
    assert!(fourth.drain(std::time::Duration::from_secs(5)).await);
    assert_eq!(stored_outcome(&pool, "finger", id).await?, (Some(true), 3, Some(text_corrected.clone())));
    drop(fourth);

    // Nothing is behind any more: a restart replays nothing.
    let fifth = boot(&pool, "finger").await?;
    let counters = fifth.counters();
    assert_eq!((counters.outcomes_resolved, counters.outcomes_repeated, counters.restored), (0, 0, 1));
    assert_eq!(stored_outcome(&pool, "finger", id).await?, (Some(true), 3, Some(text_corrected)));
    assert_eq!(fifth.diagnostics()["residuals"]["n"], 1);
    Ok(())
}

#[tokio::test]
async fn stale_reconciliation_read_cannot_overwrite_a_live_correction() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_stale_replay").await?;
    let engine = boot(&pool, "race").await?;
    let (id, _) = decide_sent(&engine, "search");
    wait_stored(&pool, "race", id, "sent", 0).await?;
    record_outcome_with_lesson(&pool, id, "it worked", None, true, unix_now()).await?;

    // Reconciliation takes its tickets and reads the record: a success.
    let tickets = engine.reconcile_tickets();
    let read = db::predictor_outcomes_behind(&pool, &tickets).await?;
    assert_eq!(read.len(), 1);
    assert_eq!(read[0].1.success, Some(true));

    // While it is busy elsewhere, the correction commits and reaches the
    // predictor through the motor gate.
    record_outcome_with_lesson(&pool, id, "it did not work after all", None, false, unix_now()).await?;
    let correction = predictor::VerifiedOutcome::new("it did not work after all", None, Some(false));
    engine.resolve_outcome(id, correction.clone());
    wait_stored(&pool, "race", id, "ready", 1).await?;

    // Now the replay of what was read before: stale, and it changes nothing.
    for (ticket, outcome) in read {
        assert_eq!(engine.resolve_reconciled(&ticket, outcome).await, Resolution::Superseded);
    }
    let t = engine.transition(id).unwrap();
    assert_eq!((t.success, t.outcome_revision), (Some(false), 1));
    assert_eq!(t.outcome_fingerprint.as_deref(), Some(correction.fingerprint.as_str()));
    assert_eq!(engine.counters().reconciliations_superseded, 1);
    assert!(engine.drain(std::time::Duration::from_secs(5)).await);
    assert_eq!(stored_outcome(&pool, "race", id).await?, (Some(false), 1, Some(correction.fingerprint.clone())));
    assert_eq!(engine.diagnostics()["actions"]["search"]["successes"], 0);

    // A full pass now finds the sidecar in line with the record.
    assert_eq!(db::reconcile_predictor(&pool, &engine).await?, 0);
    assert_eq!(stored_outcome(&pool, "race", id).await?, (Some(false), 1, Some(correction.fingerprint)));
    Ok(())
}

/// A process start for one persona of a shared graph table.
async fn boot_scoped(pool: &sqlx::PgPool, key: &str, scope: &GraphScope) -> anyhow::Result<Arc<Engine>> {
    let engine = Arc::new(Engine::new(JepaMode::Observe, key));
    engine.set_embedder(fixed_embedder(common::fixture::axis(3)));
    db::start_predictor(pool.clone(), engine.clone(), scope.clone()).await?;
    anyhow::ensure!(engine.model().is_fitted(), "the predictor boots");
    Ok(engine)
}

#[tokio::test]
async fn identical_embedding_distributions_under_one_namespace_do_not_share_history() -> anyhow::Result<()> {
    const TWIN: i32 = 1000;
    let pool = common::fixture::fixture_pool("jepa_twins").await?;
    db::ensure_predictor_schema(&pool).await?;
    // The second persona is an exact copy of the first: the same embeddings,
    // domains and edges under other ids. Their encoders cannot be told apart.
    sqlx::query("UPDATE memory_vectors SET persona = 'one'").execute(&pool).await?;
    let (one, two) = (GraphScope::from_env_value(Some("one")), GraphScope::from_env_value(Some("two")));
    let (nodes_one, edges_one) = db::predictor_graph(&pool, &one, MAX_NODES, MAX_EDGES).await?;
    for node in &nodes_one {
        insert_memory(&pool, node.id + TWIN, "two", &node.domain, &node.embedding).await?;
    }
    for edge in &edges_one {
        insert_edge(&pool, edge.source + TWIN, edge.target + TWIN, &edge.edge_type).await?;
    }
    let (nodes_two, edges_two) = db::predictor_graph(&pool, &two, MAX_NODES, MAX_EDGES).await?;
    assert_eq!((nodes_two.len(), edges_two.len()), (nodes_one.len(), edges_one.len()));
    let revision = Model::fit(&nodes_one, &edges_one, None).revision();
    assert_eq!(Model::fit(&nodes_two, &edges_two, None).revision(), revision, "identical distributions, one revision");
    let (key_one, key_two) =
        (db::predictor_graph_key(&pool, &one).await?, db::predictor_graph_key(&pool, &two).await?);
    assert_ne!(key_one, key_two);

    // Both run under one `RGW_JEPA_PERSONA_KEY`. The first records history.
    let engine_one = boot_scoped(&pool, "shared", &one).await?;
    let (id_one, _) = decide_sent(&engine_one, "search");
    engine_one.resolve(id_one, Some(common::fixture::axis(3).as_slice()), Some(true));
    wait_stored(&pool, "shared", id_one, "ready", 1).await?;
    assert!(engine_one.drain(std::time::Duration::from_secs(5)).await);

    // The second boots with the same revision. Its identical encoder is not
    // a conflict, and none of the first persona's history is restored.
    let engine_two = boot_scoped(&pool, "shared", &two).await?;
    assert_eq!(engine_two.model().revision(), revision);
    assert_eq!(engine_two.graph_key(), Some(key_two.as_str()));
    assert!(!engine_two.is_degraded(), "an identical encoder of another graph is not a failed checkpoint");
    assert_eq!(engine_two.diagnostics()["durability"], "durable");
    assert_eq!(engine_two.counters().restored, 0);
    assert_eq!(engine_two.ledger_len(), 0);
    assert!(engine_two.transition(id_one).is_none());
    assert_eq!(engine_two.diagnostics()["residuals"]["n"], 0);
    assert_eq!(db::reconcile_predictor(&pool, &engine_two).await?, 0);
    assert!(db::recent_world_transitions(&pool, "shared", &key_two, revision, 100).await?.is_empty());
    let theirs = db::recent_world_transitions(&pool, "shared", &key_one, revision, 100).await?;
    assert_eq!(theirs.len(), 1);
    assert_eq!(engine_two.restore(theirs), 0, "handed over by mistake, they are still refused");

    // The second persona's own history is stored under its own graph.
    let id_two = Uuid::new_v4();
    let walk_two = WALK.map(|node| node + TWIN);
    let pending = engine_two.capture(id_two, "search", "alpha", &walk_two, None, None).expect("captured");
    engine_two.finish(pending, Delivery::Sent);
    wait_stored(&pool, "shared", id_two, "sent", 0).await?;
    assert!(engine_two.drain(std::time::Duration::from_secs(5)).await);
    assert_eq!(
        count(&pool, "SELECT count(DISTINCT graph_key) FROM rgw_world_transitions WHERE persona_key = 'shared'").await?,
        2
    );
    drop((engine_one, engine_two));

    // Restarts: each persona gets back exactly its own snapshot.
    let again_one = boot_scoped(&pool, "shared", &one).await?;
    assert_eq!(again_one.counters().restored, 1);
    assert!(again_one.transition(id_one).is_some() && again_one.transition(id_two).is_none());
    assert_eq!(again_one.diagnostics()["residuals"]["n"], 1);
    let again_two = boot_scoped(&pool, "shared", &two).await?;
    assert_eq!(again_two.counters().restored, 1);
    assert!(again_two.transition(id_two).is_some() && again_two.transition(id_one).is_none());
    assert_eq!(again_two.diagnostics()["residuals"]["n"], 0);
    Ok(())
}

/// Columns of the checkpoint table's primary key, in key order.
async fn checkpoint_key(pool: &sqlx::PgPool) -> anyhow::Result<Vec<String>> {
    Ok(sqlx::query_scalar(
        "SELECT a.attname::text FROM pg_constraint c \
         CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY AS k(attnum, ord) \
         JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.attnum \
         WHERE c.conrelid = to_regclass('rgw_world_models') AND c.contype = 'p' ORDER BY k.ord",
    )
    .fetch_all(pool)
    .await?)
}

#[tokio::test]
async fn checkpoint_key_of_an_existing_table_is_migrated_to_per_graph() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_checkpoint_key").await?;
    let per_graph = ["persona_key", "graph_key", "revision"].map(String::from).to_vec();

    // A fresh table is created with the per-graph key.
    db::ensure_predictor_schema(&pool).await?;
    assert_eq!(checkpoint_key(&pool).await?, per_graph);

    // A table from before: keyed by (persona_key, revision), holding a row.
    sqlx::raw_sql(
        "DROP TABLE rgw_world_models; \
         CREATE TABLE rgw_world_models ( \
             persona_key TEXT NOT NULL, revision BIGINT NOT NULL, encoder_version INTEGER NOT NULL, \
             created_at TIMESTAMPTZ NOT NULL DEFAULT now(), embedding_dim INTEGER NOT NULL, \
             latent_rank INTEGER NOT NULL, fitted_nodes INTEGER NOT NULL, mean REAL[] NOT NULL, \
             basis REAL[] NOT NULL, graph_key TEXT NOT NULL DEFAULT '', \
             CONSTRAINT legacy_models_key PRIMARY KEY (persona_key, revision)); \
         INSERT INTO rgw_world_models (persona_key, revision, encoder_version, embedding_dim, latent_rank, \
             fitted_nodes, mean, basis, graph_key) \
         VALUES ('legacy', 7, 1, 1, 1, 2, ARRAY[0]::real[], ARRAY[1]::real[], 'graph-a');",
    )
    .execute(&pool)
    .await?;
    assert_eq!(checkpoint_key(&pool).await?, ["persona_key", "revision"].map(String::from).to_vec());

    // The key is replaced in place, the row stays, and running again changes nothing.
    db::ensure_predictor_schema(&pool).await?;
    assert_eq!(checkpoint_key(&pool).await?, per_graph);
    db::ensure_predictor_schema(&pool).await?;
    assert_eq!(checkpoint_key(&pool).await?, per_graph);
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_models WHERE persona_key = 'legacy'").await?, 1);
    assert_eq!(
        count(&pool, "SELECT count(*) FROM pg_constraint WHERE conrelid = to_regclass('rgw_world_models') AND contype = 'p'")
            .await?,
        1
    );

    // Under the migrated key a second graph stores the same revision beside it.
    sqlx::query(
        "INSERT INTO rgw_world_models (persona_key, revision, encoder_version, embedding_dim, latent_rank, \
            fitted_nodes, mean, basis, graph_key) \
         VALUES ('legacy', 7, 1, 1, 1, 2, ARRAY[0]::real[], ARRAY[1]::real[], 'graph-b')",
    )
    .execute(&pool)
    .await?;
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_models WHERE persona_key = 'legacy'").await?, 2);
    Ok(())
}

#[tokio::test]
async fn identical_encoders_each_keep_a_loadable_checkpoint_through_a_small_graph_change() -> anyhow::Result<()> {
    const TWIN: i32 = 1000;
    let pool = common::fixture::fixture_pool("jepa_twin_checkpoints").await?;
    db::ensure_predictor_schema(&pool).await?;
    // Graph B is an exact copy of graph A under other ids: one encoder,
    // value for value, hence one revision R.
    sqlx::query("UPDATE memory_vectors SET persona = 'one'").execute(&pool).await?;
    let (one, two) = (GraphScope::from_env_value(Some("one")), GraphScope::from_env_value(Some("two")));
    let (nodes_one, edges_one) = db::predictor_graph(&pool, &one, MAX_NODES, MAX_EDGES).await?;
    for node in &nodes_one {
        insert_memory(&pool, node.id + TWIN, "two", &node.domain, &node.embedding).await?;
    }
    for edge in &edges_one {
        insert_edge(&pool, edge.source + TWIN, edge.target + TWIN, &edge.edge_type).await?;
    }
    let revision = Model::fit(&nodes_one, &edges_one, None).revision();
    let (key_one, key_two) =
        (db::predictor_graph_key(&pool, &one).await?, db::predictor_graph_key(&pool, &two).await?);
    assert_ne!(key_one, key_two);
    let checkpoints = "SELECT count(*) FROM rgw_world_models WHERE persona_key = 'shared'";

    // A boots first and stores R. B fits the identical R and stores its own.
    let engine_one = boot_scoped(&pool, "shared", &one).await?;
    assert_eq!(engine_one.model().revision(), revision);
    assert_eq!(count(&pool, checkpoints).await?, 1);
    let engine_two = boot_scoped(&pool, "shared", &two).await?;
    assert_eq!(engine_two.model().revision(), revision);
    assert!(!engine_two.is_degraded());
    assert_eq!(count(&pool, checkpoints).await?, 2, "each graph has its own checkpoint row");
    for key in [&key_one, &key_two] {
        let own = db::load_projection(&pool, "shared", key).await?.expect("each graph loads its own checkpoint");
        assert_eq!(own.revision(), revision);
    }

    // B records history under R.
    let id_two = Uuid::new_v4();
    let walk_two = WALK.map(|node| node + TWIN);
    let pending = engine_two.capture(id_two, "search", "alpha", &walk_two, None, None).expect("captured");
    engine_two.finish(pending, Delivery::Sent);
    engine_two.resolve(id_two, Some(common::fixture::axis(3).as_slice()), Some(true));
    wait_stored(&pool, "shared", id_two, "ready", 1).await?;
    assert!(engine_two.drain(std::time::Duration::from_secs(5)).await);
    drop((engine_one, engine_two));

    // B gains one memory with an embedding of its own: far below the size at
    // which a graph is refitted, yet a fresh fit would be another encoder.
    insert_memory(&pool, TWIN + 900, "two", "alpha", &common::fixture::axis(50)).await?;
    let (nodes_two, edges_two) = db::predictor_graph(&pool, &two, MAX_NODES, MAX_EDGES).await?;
    assert_eq!(nodes_two.len(), nodes_one.len() + 1);
    assert_ne!(Model::fit(&nodes_two, &edges_two, None).revision(), revision, "without its checkpoint B would refit");

    // B restarts: it loads its own R and gets its R history back.
    let again_two = boot_scoped(&pool, "shared", &two).await?;
    assert_eq!(again_two.model().revision(), revision, "B's own checkpoint was loaded");
    assert!(!again_two.is_degraded());
    assert_eq!(again_two.counters().restored, 1);
    let restored = again_two.transition(id_two).expect("B's snapshot under R is restored");
    assert_eq!((restored.status, restored.model_revision), (TransitionStatus::Ready, revision));
    assert_eq!(again_two.diagnostics()["residuals"]["n"], 1);
    assert_eq!(count(&pool, checkpoints).await?, 2, "no refitted checkpoint was stored");

    // A is untouched by any of it.
    let again_one = boot_scoped(&pool, "shared", &one).await?;
    assert_eq!(again_one.model().revision(), revision);
    assert_eq!((again_one.counters().restored, again_one.ledger_len()), (0, 0));
    Ok(())
}

#[tokio::test]
async fn a_persona_arriving_during_graph_load_is_not_trained_on() -> anyhow::Result<()> {
    const INTRUDER: i32 = 500;
    let pool = common::fixture::fixture_pool("jepa_snapshot").await?;
    db::ensure_predictor_schema(&pool).await?;
    sqlx::query("UPDATE memory_vectors SET persona = 'one'").execute(&pool).await?;
    let unscoped = GraphScope::default();
    let (expected_nodes, expected_edges) = db::predictor_graph(&pool, &unscoped, MAX_NODES, MAX_EDGES).await?;

    // The loader's snapshot, with the ownership check passed inside it: one
    // persona, no declared owner needed.
    let mut snapshot = db::predictor_graph_snapshot(&pool).await?;
    db::predictor_graph_owned(&mut snapshot, &unscoped).await?;

    // A second persona commits before the first page is read. All its nodes
    // first: an edge needs both of its ends (immediate foreign keys).
    for i in 0..6i32 {
        insert_memory(&pool, INTRUDER + i, "two", "alpha", &common::fixture::axis(100 + i as usize)).await?;
    }
    for i in 0..6i32 {
        insert_edge(&pool, INTRUDER + i, INTRUDER + (i + 1) % 6, "related").await?;
    }
    insert_edge(&pool, HUB, INTRUDER, "related").await?;
    assert_eq!(count(&pool, "SELECT count(DISTINCT persona) FROM memory_vectors").await?, 2);

    // The pages are read from the snapshot the check was made in.
    let (nodes, edges) = db::predictor_graph_within(&mut snapshot, &unscoped, MAX_NODES, MAX_EDGES).await?;
    snapshot.rollback().await?;
    assert_eq!((nodes.len(), edges.len()), (expected_nodes.len(), expected_edges.len()));
    assert!(nodes.iter().all(|n| n.id < INTRUDER), "no memory of the persona that arrived mid-load");
    assert!(edges.iter().all(|e| e.source < INTRUDER && e.target < INTRUDER));
    assert_eq!(Model::fit(&nodes, &edges, None).revision(), Model::fit(&expected_nodes, &expected_edges, None).revision());

    // A load that starts now sees both personas, and refuses.
    let refused = db::predictor_graph(&pool, &unscoped, MAX_NODES, MAX_EDGES).await;
    assert!(matches!(refused, Err(sqlx::Error::Protocol(_))), "a shared graph needs an owner");
    Ok(())
}

// ── The world sandbox: staged speculation, never the memory tables ──

const SANDBOX_TABLES: &str = "SELECT count(*) FROM pg_tables WHERE schemaname = current_schema() AND tablename IN ('rgw_world_sandbox_nodes', 'rgw_world_sandbox_edges')";

async fn memory_rows(pool: &sqlx::PgPool) -> anyhow::Result<(String, String)> {
    // Compare every column in one snapshot, including timestamps and exact weights.
    Ok(sqlx::query_as(
        "SELECT (SELECT coalesce(jsonb_agg(to_jsonb(v) ORDER BY v.id)::text, '[]') FROM memory_vectors v),
                (SELECT coalesce(jsonb_agg(to_jsonb(e) ORDER BY e.id)::text, '[]') FROM memory_edges e)",
    ).fetch_one(pool).await?)
}

fn staged_edge(origin: SandboxOrigin, source_node: i32, relation: &str, target_node: i32, ttl_secs: Option<f64>) -> EdgeCandidate {
    EdgeCandidate { origin, source_node, target_node, relation: relation.to_owned(), coherence: 0.9, prediction_error: Some(0.1), ttl_secs }
}

// The lived graph of the fixture's hub cluster: two of its facts contradict.
fn lived_graph() -> ReasoningGraph {
    ReasoningGraph {
        nodes: [HUB, A1, A2, A3].into_iter().map(|id| FactNode::new(id, format!("fact {id}"), NodeStatus::ObservedActive)).collect(),
        edges: vec![CausalEdge { from: A1, relation: CausalRelation::Contradicts, to: A2 }],
    }
}

#[tokio::test]
async fn sandbox_tables_are_created_lazily_and_isolated_by_persona_and_graph() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_sandbox_staging").await?;
    let memory = memory_rows(&pool).await?;
    let dream = || staged_edge(SandboxOrigin::Dream, HUB, DREAM_SHORTCUT_RELATION, A3, None);

    // Reading a sandbox that was never written creates nothing.
    assert!(db::load_sandbox(&pool, "one", "g1").await?.is_empty());
    assert_eq!(count(&pool, SANDBOX_TABLES).await?, 0);

    // The first write creates the two tables, and only those.
    let id = db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.stage_edge(dream(), 1_000.0)).await?.map_err(anyhow::Error::new)?;
    assert_eq!(count(&pool, SANDBOX_TABLES).await?, 2);
    let what_if = NodeCandidate {
        origin: SandboxOrigin::Counterfactual,
        node: A1,
        label: "what if it had failed".into(),
        assumed_status: NodeStatus::ObservedFailed,
        coherence: 0.75,
        prediction_error: None,
        ttl_secs: Some(60.0),
    };
    let node = db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.stage_node(what_if, 1_000.0)).await?.map_err(anyhow::Error::new)?;

    // What was staged is read back exactly, as a hypothesis.
    let stored = db::load_sandbox(&pool, "one", "g1").await?;
    assert_eq!((stored.edges().len(), stored.nodes().len()), (1, 1));
    let edge = &stored.edges()[0];
    assert_eq!((edge.id, edge.source_node, edge.target_node, edge.relation.as_str()), (id, HUB, A3, DREAM_SHORTCUT_RELATION));
    assert_eq!((edge.origin, edge.epoch, edge.status), (SandboxOrigin::Dream, TemporalEpoch::Hypothetical, SandboxStatus::Staged));
    assert_eq!((edge.created_at_secs, edge.expires_at_secs, edge.prediction_error), (1_000.0, 1_000.0 + DEFAULT_SANDBOX_TTL_SECS, Some(0.1)));
    let counterfactual = &stored.nodes()[0];
    assert_eq!((counterfactual.id, counterfactual.node, counterfactual.assumed_status, counterfactual.expires_at_secs), (node, A1, NodeStatus::ObservedFailed, 1_060.0));
    assert_eq!((counterfactual.epoch, counterfactual.status, counterfactual.prediction_error), (TemporalEpoch::Hypothetical, SandboxStatus::Staged, None));

    // The same dream again is the same entry, and an unchanged sandbox rewrites nothing.
    let again = db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.stage_edge(dream(), 1_000.0)).await?.map_err(anyhow::Error::new)?;
    assert_eq!(again, id);
    assert_eq!(db::load_sandbox(&pool, "one", "g1").await?, stored);

    // A refused candidate leaves the stored sandbox as it was.
    let self_edge = staged_edge(SandboxOrigin::Dream, HUB, DREAM_SHORTCUT_RELATION, HUB, None);
    let refused = db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.stage_edge(self_edge, 1_000.0)).await?;
    assert_eq!(refused, Err(SandboxError::SelfEdge));
    assert_eq!(db::load_sandbox(&pool, "one", "g1").await?, stored);

    // Another persona, and another graph of the same persona, see nothing of
    // it and keep their own entries.
    for (persona, graph_key) in [("two", "g1"), ("one", "g2")] {
        assert!(db::load_sandbox(&pool, persona, graph_key).await?.is_empty(), "{persona}/{graph_key}");
        let hypothesis = staged_edge(SandboxOrigin::Hypothesis, A2, "causes", A3, None);
        db::update_sandbox(&pool, persona, graph_key, |sandbox| sandbox.stage_edge(hypothesis, 1_000.0)).await?.map_err(anyhow::Error::new)?;
        let other = db::load_sandbox(&pool, persona, graph_key).await?;
        assert_eq!(other.edges().iter().map(|e| (e.source_node, e.target_node)).collect::<Vec<_>>(), [(A2, A3)]);
        assert!(other.nodes().is_empty());
    }
    assert_eq!(db::load_sandbox(&pool, "one", "g1").await?, stored);
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_sandbox_edges").await?, 3);
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_sandbox_edges WHERE epoch <> 'hypothetical' OR status <> 'staged'").await?, 0);

    // A direct writer cannot step outside the bounded slot range.
    for (table, limit) in [("rgw_world_sandbox_nodes", 512), ("rgw_world_sandbox_edges", 1024)] {
        let error = sqlx::query(&format!("UPDATE {table} SET slot = $1 WHERE persona_key = 'one' AND graph_key = 'g1'"))
            .bind(limit + 1).execute(&pool).await.unwrap_err();
        assert_eq!(error.as_database_error().unwrap().code().as_deref(), Some("23514"));
    }
    assert_eq!(db::load_sandbox(&pool, "one", "g1").await?, stored);

    // Staging wrote the sidecar and nothing else.
    assert_eq!(memory_rows(&pool).await?, memory);
    Ok(())
}

#[tokio::test]
async fn sandbox_entries_expire_by_ttl_without_reaching_memory() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_sandbox_ttl").await?;
    let memory = memory_rows(&pool).await?;
    let dream = |target: i32, ttl: Option<f64>| staged_edge(SandboxOrigin::Dream, HUB, DREAM_SHORTCUT_RELATION, target, ttl);
    let staged = db::update_sandbox(&pool, "one", "g1", |sandbox| {
        [dream(A1, Some(10.0)), dream(A2, Some(100.0)), dream(A3, None)].into_iter().filter_map(|candidate| sandbox.stage_edge(candidate, 1_000.0).ok()).count()
    })
    .await?;
    assert_eq!(staged, 3);
    // A time to live outside the bounds is refused at staging.
    for ttl in [0.0, -5.0, f64::NAN, MAX_SANDBOX_TTL_SECS * 2.0] {
        let candidate = staged_edge(SandboxOrigin::Dream, A1, DREAM_SHORTCUT_RELATION, A3, Some(ttl));
        let refused = db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.stage_edge(candidate, 1_000.0)).await?;
        assert_eq!(refused, Err(SandboxError::InvalidTtl), "{ttl}");
    }

    // Before the first deadline nothing goes; at it, exactly the first entry does.
    assert_eq!(db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.prune_expired(1_009.0)).await?, 0);
    assert_eq!(db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.prune_expired(1_010.0)).await?, 1);
    let left = db::load_sandbox(&pool, "one", "g1").await?;
    assert_eq!(left.edges().iter().map(|e| e.target_node).collect::<Vec<_>>(), [A2, A3]);

    // An entry that ran out before waking life looked at it is never promoted.
    let graph = lived_graph();
    let report = reasoning::deduce(&graph);
    let batch = db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.validate_and_promote(&graph, &report, None, &PromotionGate::default(), 1_200.0)).await?;
    assert_eq!((batch.expired, batch.host_writes), (1, 0));
    assert_eq!(batch.edges.iter().map(|e| e.target_node).collect::<Vec<_>>(), [A3]);
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_sandbox_edges WHERE status = 'promoted'").await?, 1);

    // Everything is gone once the longest deadline passed; the tables stay.
    let dropped = db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.prune_expired(1_000.0 + DEFAULT_SANDBOX_TTL_SECS)).await?;
    assert!(dropped >= 1);
    assert!(db::load_sandbox(&pool, "one", "g1").await?.is_empty());
    assert_eq!(count(&pool, "SELECT count(*) FROM rgw_world_sandbox_edges").await?, 0);
    assert_eq!(count(&pool, SANDBOX_TABLES).await?, 2);
    assert_eq!(memory_rows(&pool).await?, memory);
    Ok(())
}

#[tokio::test]
async fn wake_validation_promotes_into_a_batch_and_never_into_the_memory_tables() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_sandbox_promotion").await?;
    let memory = memory_rows(&pool).await?;
    let graph = lived_graph();
    let report = reasoning::deduce(&graph);
    assert_eq!(report.conflicts.len(), 1, "the lived contradiction");
    let gate = PromotionGate::default();

    // One dream holds; one associates two contradicting facts; a hypothesis
    // and a counterfactual between them would close a temporal cycle.
    // Another persona stages the contradictory dream too.
    let ids = db::update_sandbox(&pool, "one", "g1", |sandbox| {
        [
            staged_edge(SandboxOrigin::Dream, HUB, DREAM_SHORTCUT_RELATION, A3, None),
            staged_edge(SandboxOrigin::Dream, A1, DREAM_SHORTCUT_RELATION, A2, None),
            staged_edge(SandboxOrigin::Hypothesis, HUB, "happened_before", A3, None),
            staged_edge(SandboxOrigin::Counterfactual, A3, "happened_before", HUB, None),
        ]
        .into_iter()
        .filter_map(|candidate| sandbox.stage_edge(candidate, 1_000.0).ok())
        .collect::<Vec<i64>>()
    })
    .await?;
    assert_eq!(ids.len(), 4);
    let (valid, contradictory, earlier, cycle) = (ids[0], ids[1], ids[2], ids[3]);
    let twin = staged_edge(SandboxOrigin::Dream, A1, DREAM_SHORTCUT_RELATION, A2, None);
    db::update_sandbox(&pool, "two", "g1", |sandbox| sandbox.stage_edge(twin, 1_000.0)).await?.map_err(anyhow::Error::new)?;

    // Waking life has only observed the hub and A3 so far: the rest waits.
    let observed = [HUB, A3];
    let first = db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.validate_and_promote(&graph, &report, Some(&observed), &gate, 1_100.0)).await?;
    assert_eq!(first.edges.iter().map(|e| e.id).collect::<Vec<_>>(), [valid, earlier]);
    assert!(first.edges.iter().all(|e| e.status == SandboxStatus::Promoted && e.epoch == TemporalEpoch::Present));
    assert_eq!(first.deferred, 1, "the dream about A1 and A2 was not observed yet");
    assert_eq!(first.rejected.len(), 1, "{:?}", first.rejected);
    assert_eq!(first.rejected[0].id, cycle);
    assert!(matches!(first.rejected[0].reason, RejectionReason::IntroducesConflict { conflict: ConflictKind::TemporalCycle, .. }), "{:?}", first.rejected);
    assert_eq!((first.host_writes, first.llm_calls, first.refused), (0, 0, false));

    // Everything observed: the contradictory dream is rejected.
    let second = db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.validate_and_promote(&graph, &report, None, &gate, 1_200.0)).await?;
    assert!(second.edges.is_empty());
    assert_eq!(second.rejected.iter().map(|r| (r.id, r.reason.clone())).collect::<Vec<_>>(), [(contradictory, RejectionReason::ContradictoryEndpoints)]);

    // The verdicts are stored, the rejected dream stays a hypothesis, and a
    // third pass has nothing left to judge.
    let stored = db::load_sandbox(&pool, "one", "g1").await?;
    let verdict = |id: i64| stored.edges().iter().find(|e| e.id == id).map(|e| (e.status, e.epoch));
    assert_eq!(verdict(valid), Some((SandboxStatus::Promoted, TemporalEpoch::Present)));
    assert_eq!(verdict(contradictory), Some((SandboxStatus::Rejected, TemporalEpoch::Hypothetical)));
    assert_eq!(verdict(cycle), Some((SandboxStatus::Rejected, TemporalEpoch::Hypothetical)));
    assert_eq!(stored.counts().staged, 0);
    let third = db::update_sandbox(&pool, "one", "g1", |sandbox| sandbox.validate_and_promote(&graph, &report, None, &gate, 1_300.0)).await?;
    assert!(third.edges.is_empty() && third.rejected.is_empty());

    // A truncated deduction judges nothing, and the other persona's copy of
    // the dream was never touched by the first one's validation.
    let mut cut_short = report.clone();
    cut_short.truncated = true;
    let refused = db::update_sandbox(&pool, "two", "g1", |sandbox| sandbox.validate_and_promote(&graph, &cut_short, None, &gate, 1_300.0)).await?;
    assert!(refused.refused && refused.edges.is_empty() && refused.rejected.is_empty());
    let other = db::load_sandbox(&pool, "two", "g1").await?;
    assert_eq!(other.edges().iter().map(|e| e.status).collect::<Vec<_>>(), [SandboxStatus::Staged]);

    // Promotion is a returned batch. No memory row appeared, vanished or
    // changed, and no dreamt edge exists in the permanent graph.
    assert_eq!(memory_rows(&pool).await?, memory);
    assert_eq!(count(&pool, "SELECT count(*) FROM memory_edges WHERE edge_type = 'dream_insight'").await?, 0);
    Ok(())
}

#[tokio::test]
async fn stale_rows_decay_without_deleting_lived_memory() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_soft_decay").await?;
    let edges = count(&pool, "SELECT count(*) FROM memory_edges").await?;
    let nodes = count(&pool, "SELECT count(*) FROM memory_vectors").await?;
    sqlx::query("UPDATE memory_edges SET weight=0.08, last_traversed=NOW()-INTERVAL '2 days'").execute(&pool).await?;
    sqlx::query("UPDATE memory_vectors SET importance=0.8, updated_at=NOW()-INTERVAL '8 days'").execute(&pool).await?;
    assert!(edges > 0 && nodes > 0);
    let model = Arc::new(tokio::sync::Mutex::new(SelfModel::new()));
    let gate = MotorGate::new(MotorMode::Off);
    let config = || rgw::dream::DreamConfig { n_walks: 0, ..Default::default() };
    model.lock().await.mode = rgw::core::CognitiveMode::Compliant;
    let before = memory_rows(&pool).await?;
    let frozen = rgw::dream::dream(&pool, &model, &gate, config()).await;
    assert_eq!((frozen.weights_downscaled, frozen.swr_replay_candidates), (0, 0));
    assert_eq!(memory_rows(&pool).await?, before);
    model.lock().await.mode = rgw::core::CognitiveMode::Autonomous;
    let sandboxed = rgw::dream::dream_with_sandbox(&pool, &model, &gate, config(), true).await;
    assert_eq!(sandboxed.weights_downscaled, 0);
    assert_eq!(memory_rows(&pool).await?, before);
    let report = rgw::dream::dream_with_sandbox(&pool, &model, &gate, config(), false).await;
    assert_eq!(report.weights_downscaled, edges);
    assert_eq!(count(&pool, "SELECT count(*) FROM memory_edges WHERE abs(weight-0.076)<0.00001").await?, edges);
    assert_eq!(db::prune_edges(&pool, 0.5, 0.01).await?, (edges, 0));
    assert_eq!(db::prune_edges(&pool, 0.5, 0.01).await?, (0, 0));
    assert_eq!(db::prune_nodes(&pool, 0.1, 7).await?, nodes);
    assert_eq!(count(&pool, "SELECT count(*) FROM memory_edges WHERE abs(weight-0.05)<0.00001").await?, edges);
    assert_eq!(count(&pool, "SELECT count(*) FROM memory_vectors WHERE abs(importance-0.76)<0.00001").await?, nodes);
    Ok(())
}

#[tokio::test]
async fn wake_commit_rechecks_the_graph_and_serializes_retries() -> anyhow::Result<()> {
    let pool = common::fixture::fixture_pool("jepa_wake_retry").await?;
    let key = db::predictor_graph_key(&pool, &GraphScope::default()).await?;
    let gate = PromotionGate::default();
    db::update_sandbox(&pool, "default", &key, |sandbox| {
        for (relation, target) in [("happened_before", A2), ("supersedes", A3), ("association", A3), ("missing", 99999)] {
            sandbox.stage_edge(staged_edge(SandboxOrigin::Hypothesis, A1, relation, target, None), rgw::core::now())?;
        }
        Ok::<_, SandboxError>(())
    }).await??;
    let (preview, _) = db::wake_edges(&pool, "default", &key, None, &gate, false).await?;
    assert_eq!((preview.edges.len(), preview.host_writes), (3, 0));
    insert_edge(&pool, A2, A1, "happened_before").await?;
    insert_edge(&pool, A3, A1, "supersedes").await?;
    let commit = || db::wake_edges(&pool, "default", &key, None, &gate, true);
    // Fail the verdict write after the host insert. Both must roll back.
    sqlx::query("ALTER TABLE rgw_world_sandbox_edges ADD CONSTRAINT refuse_promoted CHECK (status <> 'promoted')")
        .execute(&pool).await?;
    assert!(commit().await.is_err());
    assert_eq!(count(&pool, "SELECT count(*) FROM memory_edges WHERE edge_type='association'").await?, 0);
    assert_eq!(db::load_sandbox(&pool, "default", &key).await?.counts().staged, 4);
    sqlx::query("ALTER TABLE rgw_world_sandbox_edges DROP CONSTRAINT refuse_promoted").execute(&pool).await?;
    let ((first, _), (second, _)) = tokio::try_join!(commit(), commit())?;
    assert_eq!(first.host_writes + second.host_writes, 1);
    let counts = db::load_sandbox(&pool, "default", &key).await?.counts();
    assert_eq!((counts.promoted, counts.rejected), (1, 3));
    assert_eq!(count(&pool, "SELECT count(*) FROM memory_edges WHERE edge_type='association'").await?, 1);
    assert_eq!(count(&pool, "SELECT count(*) FROM memory_edges WHERE edge_type IN ('supersedes','happened_before')").await?, 2);
    Ok(())
}
