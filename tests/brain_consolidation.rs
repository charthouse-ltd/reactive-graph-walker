mod common;

use std::sync::Arc;

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use common::fixture::{A1, A2, A3, B1, HUB, LONE, fixture_pool};
use rgw::{
    api::AppState,
    core::{CognitiveMode, SelfModel},
    diverger::Diverger,
    dream,
    motor::{MotorGate, MotorMode},
};
use serde_json::{Value, json};
use sqlx::PgPool;
use tower::ServiceExt;

async fn post(app: &Router, path: &str, body: Value) -> (StatusCode, Value) {
    let response = app
        .clone()
        .oneshot(
            Request::post(path)
                .header("X-RGW-Key", "test-brain-key")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 128 * 1024).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

async fn insert_edge(pool: &PgPool, from: i32, to: i32, kind: &str, weight: f64, age: i32) -> i32 {
    sqlx::query_scalar("INSERT INTO memory_edges
        (source_id,target_id,edge_type,weight,emotional_charge,traversal_count,last_traversed,created_at)
        VALUES ($1,$2,$3,$4,0,0,NOW() - make_interval(days => $5),NOW()) RETURNING id")
        .bind(from).bind(to).bind(kind).bind(weight).bind(age).fetch_one(pool).await.unwrap()
}

async fn weight(pool: &PgPool, id: i32) -> Option<f64> {
    sqlx::query_scalar("SELECT weight FROM memory_edges WHERE id = $1")
        .bind(id)
        .fetch_optional(pool)
        .await
        .unwrap()
}

fn close_to(actual: Option<f64>, expected: f64) {
    assert!(
        (actual.unwrap() - expected).abs() < 1e-6,
        "{actual:?} != {expected}"
    );
}

#[tokio::test]
async fn scoped_wake_feedback_and_sleep_consolidation() -> anyhow::Result<()> {
    // This integration binary contains one test and uses a dedicated PostgreSQL schema.
    unsafe {
        std::env::set_var("RGW_API_KEY", "test-brain-key");
        std::env::set_var("RGW_PERSONA_ID", "fixture");
        std::env::set_var("RGW_ALLOWED_PERSONAS", "fixture");
        std::env::set_var("RGW_NARRATIVE_EXCLUDE_SOURCE_TYPES", "fixture_hidden");
        std::env::remove_var("RGW_DETERMINISTIC");
    }
    let pool = fixture_pool("brain_consolidation").await?;
    sqlx::query("DELETE FROM memory_edges")
        .execute(&pool)
        .await?;
    sqlx::query(
        "UPDATE memory_vectors SET persona = 'fixture', source_type = 'rgw_episode',
                published_at = ((now() AT TIME ZONE 'UTC')::date - 4)::text,
                location = 'Fixture Place' WHERE id = ANY($1)",
    )
    .bind([HUB, A1])
    .execute(&pool)
    .await?;
    sqlx::query(
        "UPDATE memory_vectors SET persona = 'fixture', source_type = 'fixture_hidden',
                importance = 100 WHERE id = $1",
    )
    .bind(A2)
    .execute(&pool)
    .await?;
    sqlx::query("UPDATE memory_vectors SET importance = 100 WHERE id = $1")
        .bind(A3)
        .execute(&pool)
        .await?;

    let bridge = insert_edge(&pool, HUB, A1, "related", 0.50, 0).await;
    let hidden = insert_edge(&pool, HUB, A2, "similar", 0.99, 10).await;
    let foreign = insert_edge(&pool, HUB, A3, "similar", 0.99, 10).await;
    assert_eq!(rgw::db::seed_nodes(&pool, 20).await?.len(), 2);
    assert_eq!(rgw::db::edges_from(&pool, HUB).await?.len(), 1);
    assert_eq!(rgw::db::node_degrees(&pool, &[HUB, A2, A3]).await?[&HUB], 1);

    let mut model = SelfModel::new();
    model.mode = CognitiveMode::Autonomous;
    let model = Arc::new(tokio::sync::Mutex::new(model));
    let motor_gate = Arc::new(MotorGate::new(MotorMode::Off));
    let app = rgw::api::app_router(Arc::new(AppState {
        admission: Arc::new(rgw::admission::Admission::new(Default::default())),
        pool: pool.clone(),
        diverger: Diverger::new(pool.clone(), model.clone(), ""),
        self_model: model.clone(),
        ollama_url: String::new(),
        expression_model: String::new(),
        julian_url: String::new(),
        provider: None,
        motor_gate: motor_gate.clone(),
    }));

    let (status, walk) = post(&app, "/walk", json!({"steps":6})).await;
    assert_eq!(status, StatusCode::OK, "{walk}");
    assert!(
        (5..=12).contains(&walk["walker_count"].as_u64().unwrap()),
        "{walk}"
    );
    assert!(walk["total_hops"].as_u64().unwrap() <= 48);
    assert!(
        walk["walker_context"]
            .as_str()
            .unwrap()
            .contains("[EPISODE · 4d ago · Fixture Place · LIVED PAST]")
    );
    close_to(weight(&pool, bridge).await, 0.515);

    let failure = json!({"trace_id": walk["eligibility_trace_id"], "success": false,
        "error_kind": "temporal_place_bleed", "offending_node_ids": [A1]});
    for endpoint in ["/outcomes", "/diverger/outcome"] {
        let (status, response) = post(&app, endpoint, failure.clone()).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{response}");
    }
    close_to(weight(&pool, bridge).await, 0.455);
    let lessons = rgw::db::active_mistake_lessons(&pool).await?;
    assert_eq!(lessons.len(), 1);
    assert!(
        rgw::db::recall_window(&pool, "-infinity", "infinity", None, 25)
            .await?
            .is_empty()
    );
    assert_eq!(lessons[0].node_ids, vec![A1]);
    assert!(lessons[0].expires_at > rgw::core::now() + 71.9 * 3600.0);
    assert!(model.lock().await.mistake_lessons.len() == 1);

    // Remove the rehearsal blocker from the in-memory model before a new, successful walk.
    model.lock().await.mistake_lessons.clear();
    unsafe {
        std::env::set_var("RGW_DETERMINISTIC", "1");
    }
    let request = json!({"n_walkers": 4, "steps": 6});
    let (_, scripted) = post(&app, "/walk", request.clone()).await;
    let (_, repeated) = post(&app, "/walk", request.clone()).await;
    for field in [
        "consensus_nodes",
        "divergent_nodes",
        "blind_spots",
        "walker_count",
        "total_hops",
    ] {
        assert_eq!(scripted[field], repeated[field]);
    }
    close_to(weight(&pool, bridge).await, 0.455);
    let (status, response) = post(
        &app,
        "/outcomes",
        json!({"correlation_id": scripted["eligibility_trace_id"],
        "success": true, "outcome": "published:fixture"}),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{response}");
    close_to(weight(&pool, bridge).await, 0.505);
    let verified: Option<f64> =
        sqlx::query_scalar("SELECT weight FROM memory_edges WHERE edge_type = 'verified_bridge'")
            .fetch_optional(&pool)
            .await?;
    close_to(verified, 0.35);

    model.lock().await.mode = CognitiveMode::Compliant;
    let (_, compliant) = post(&app, "/walk", request).await;
    assert_eq!(compliant["walker_count"], 4);
    let (status, response) = post(
        &app,
        "/outcomes",
        json!({"trace_id": compliant["eligibility_trace_id"], "success": true}),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{response}");
    let outcome = dream::dream(&pool, &model, &motor_gate, Default::default()).await;
    assert_eq!(outcome.walks_completed, 0);
    close_to(weight(&pool, bridge).await, 0.505);

    // Swap in a second grounded candidate and one near-orthogonal, contradictory candidate.
    sqlx::query("DELETE FROM memory_edges WHERE edge_type = 'verified_bridge'")
        .execute(&pool)
        .await?;
    sqlx::query(
        "UPDATE memory_vectors SET persona = 'fixture', source_type = 'knowledge_vector'
                 WHERE id = ANY($1)",
    )
    .bind([B1, LONE])
    .execute(&pool)
    .await?;
    let old = insert_edge(&pool, HUB, A1, "reminds_of", 0.40, 10).await;
    let prune = insert_edge(&pool, HUB, A1, "similar", 0.0505, 10).await;
    let protected = insert_edge(&pool, A1, HUB, "happened_before", 0.15, 10).await;
    insert_edge(&pool, HUB, B1, "related", 0.25, 0).await;
    insert_edge(&pool, HUB, B1, "contradicts", 0.25, 0).await;
    insert_edge(&pool, HUB, LONE, "related", 0.20, 0).await;
    {
        let mut sm = model.lock().await;
        sm.mode = CognitiveMode::Autonomous;
        sm.arousal = 0.6;
        sm.wounds.insert("alpha".into(), 0.4);
    }
    let sleep = dream::dream(&pool, &model, &motor_gate, Default::default()).await;
    assert!((24..=128).contains(&sleep.walks_completed), "{sleep:?}");
    assert_eq!(sleep.edges_created, 1, "{sleep:?}");
    assert!(sleep.connections_found > sleep.connections_kept);
    let analogy: Option<f64> =
        sqlx::query_scalar("SELECT weight FROM memory_edges WHERE edge_type = 'analogous_to'")
            .fetch_optional(&pool)
            .await?;
    close_to(analogy, 0.22);
    close_to(weight(&pool, old).await, 0.394);
    assert_eq!(weight(&pool, prune).await, None);
    close_to(weight(&pool, protected).await, 0.25);
    close_to(weight(&pool, hidden).await, 0.99);
    close_to(weight(&pool, foreign).await, 0.99);

    let sm = model.lock().await.clone();
    assert!((sm.arousal - 0.48).abs() < 1e-6);
    assert!((sm.wounds["alpha"] - 0.38).abs() < 1e-6);
    assert!((1..=2).contains(&sm.dream_residues.len()));
    assert!(
        sm.dream_residues
            .iter()
            .all(|r| r.expires_at > rgw::core::now() + 23.9 * 3600.0)
    );
    rgw::db::save_self_model(&pool, &sm).await?;
    let restored = rgw::db::restore_self_model(&pool).await?;
    assert_eq!(restored.model.dream_residues.len(), sm.dream_residues.len());
    unsafe {
        std::env::set_var("RGW_PERSONA_ID", "other_fixture");
    }
    let restored = rgw::db::restore_self_model(&pool).await?;
    assert!(restored.model.dream_residues.is_empty());
    assert!(rgw::db::active_mistake_lessons(&pool).await?.is_empty());

    let mut legacy = SelfModel::new();
    legacy.total_signals_processed = 7;
    sqlx::query(
        "INSERT INTO runtime_settings (key, value, description, category, updated_at)
                 VALUES ('rgw_self_model', $1, 'Legacy fixture', 'rgw', NOW())",
    )
    .bind(serde_json::to_string(&legacy)?)
    .execute(&pool)
    .await?;
    let mut bootstrapped = rgw::db::restore_self_model(&pool).await?.model;
    assert_eq!(bootstrapped.total_signals_processed, 7);
    bootstrapped.total_signals_processed = 8;
    rgw::db::save_self_model(&pool, &bootstrapped).await?;
    assert_eq!(
        rgw::db::restore_self_model(&pool)
            .await?
            .model
            .total_signals_processed,
        8
    );
    Ok(())
}
