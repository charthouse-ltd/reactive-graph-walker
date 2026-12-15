mod common;

use std::{sync::Arc, time::Duration};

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
use sqlx::{PgPool, postgres::PgPoolOptions};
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
        std::env::set_var("RGW_ALLOWED_PERSONAS", "fixture,retired_fixture");
        std::env::set_var("RGW_EXCLUDED_PERSONAS", " retired_fixture ");
        std::env::set_var("RGW_NARRATIVE_EXCLUDE_SOURCE_TYPES", "fixture_hidden");
        std::env::remove_var("RGW_DETERMINISTIC");
        std::env::remove_var("RGW_MIGRATE_LEGACY_SELF_MODEL");
    }
    let pool = fixture_pool("brain_consolidation").await?;
    sqlx::query("DELETE FROM memory_edges")
        .execute(&pool)
        .await?;
    sqlx::query(
        "UPDATE memory_vectors SET persona = 'retired_fixture'",
    )
    .execute(&pool)
    .await?;
    sqlx::query(
        "UPDATE memory_vectors SET persona = CASE WHEN id = $2 THEN ' ' ELSE 'fixture' END,
                source_type = 'travel',
                published_at = ((now() AT TIME ZONE 'UTC')::date - 4)::text,
                location = 'Fixture Place' WHERE id = ANY($1)",
    )
    .bind([HUB, A1])
    .bind(A1)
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

    // A tenant selector cannot override quarantine or source exclusions.
    unsafe { std::env::set_var("RGW_JEPA_GRAPH_PERSONA", "retired_fixture") };
    let retired = rgw::db::load_reasoning_graph_for_nodes(&pool, "fixture", &[A3], 1).await?;
    assert!(retired.graph.nodes.is_empty());
    unsafe { std::env::set_var("RGW_JEPA_GRAPH_PERSONA", "fixture") };
    let filtered = rgw::db::load_reasoning_graph_for_nodes(&pool, "fixture", &[HUB, A1, A2, A3], 1).await?;
    assert_eq!(filtered.graph.nodes.iter().map(|n| n.id).collect::<Vec<_>>(), vec![HUB]);
    unsafe { std::env::remove_var("RGW_JEPA_GRAPH_PERSONA") };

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
        motor_url: String::new(),
        provider: None,
        motor_gate: motor_gate.clone(),
        learning: Default::default(),
        brain: Default::default(),
    }));

    let edges_snapshot = || sqlx::query_scalar::<_, String>(
        "SELECT to_jsonb(e)::text FROM memory_edges e ORDER BY id",
    ).fetch_all(&pool);
    let edges_before = edges_snapshot().await?;
    let model_before = serde_json::to_value(&*model.lock().await)?;
    for (mode, seed) in [("autonomous", None), ("autonomous", Some(u64::MAX)), ("compliant", Some(u64::MAX))] {
        let (status, walk) = post(&app, "/walk", json!({
            "steps": 6, "dry_run": true, "rgw_mode": mode, "seed": seed,
        })).await;
        assert_eq!(status, StatusCode::OK, "{walk}");
        assert!(walk["total_hops"].as_u64().unwrap() > 0, "{walk}");
        assert_eq!(edges_snapshot().await?, edges_before, "{mode}");
        assert_eq!(serde_json::to_value(&*model.lock().await)?, model_before, "{mode}");
        let (status, _) = post(&app, "/outcomes", json!({
            "trace_id": walk["eligibility_trace_id"], "success": true,
        })).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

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
    let mut blocker = pool.begin().await?;
    sqlx::query("LOCK TABLE memory_edges IN SHARE MODE").execute(&mut *blocker).await?;
    let feedback = tokio::spawn({
        let (app, failure) = (app.clone(), failure.clone());
        async move { post(&app, "/outcomes", failure).await }
    });
    wait_for_edge_writer(&pool).await?;
    let guard = tokio::time::timeout(Duration::from_millis(250), model.lock()).await?;
    blocker.rollback().await?;
    let (status, response) = feedback.await?;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{response}");
    close_to(weight(&pool, bridge).await, 0.455);
    assert!(guard.mistake_lessons.is_empty());
    drop(guard);
    for endpoint in ["/outcomes", "/diverger/outcome"] {
        let (status, response) = post(&app, endpoint, failure.clone()).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{response}");
    }
    close_to(weight(&pool, bridge).await, 0.455);
    for (source_ref, detail) in [("malformed-fixture", "{"), ("null-fixture", r#"{"persona":"fixture","lesson":null}"#)] {
        sqlx::query(
            "INSERT INTO rgw_episodes (occurred_at,kind,headline,detail,source_type,source_ref)
             VALUES (timezone('UTC', now()),'mistake_lesson','Fixture',$1,'walk_outcome',$2)",
        )
        .bind(detail)
        .bind(source_ref)
        .execute(&pool)
        .await?;
    }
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
    let offset_pool = PgPoolOptions::new()
        .max_connections(2)
        .after_connect(|conn, _| Box::pin(async move {
            sqlx::query("SET search_path TO brain_consolidation, public")
                .execute(&mut *conn).await?;
            sqlx::query("SET TimeZone TO 'Pacific/Honolulu'")
                .execute(&mut *conn).await?;
            sqlx::query("SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                .execute(&mut *conn).await?;
            Ok(())
        }))
        .connect_with(pool.connect_options().as_ref().clone()).await?;
    for (source_ref, place, occurred_at) in [
        ("literal-fixture", r"Shelf\_25%", "2026-01-03T08:30:00"),
        ("other-fixture", "Shelfx25-extra", "2026-01-03T08:30:00"),
        ("later-fixture", r"Shelf\_25%", "2026-01-03T08:30:01"),
    ] {
        sqlx::query(
            "INSERT INTO rgw_episodes (occurred_at,kind,location,headline,source_type,source_ref)
             VALUES ($1::text::timestamp,'location',$2,'Fixture','fixture',$3)",
        )
        .bind(occurred_at)
        .bind(place)
        .bind(source_ref)
        .execute(&offset_pool)
        .await?;
    }
    let to = "2026-01-03T09:30:00+01:00";
    let episodes = rgw::db::recall_window(&offset_pool, "-infinity", to, Some(r"Shelf\_25%"), 25).await?;
    assert_eq!(episodes.len(), 1);
    assert_eq!(episodes[0].occurred_at, "2026-01-03T08:30:00Z");
    let last = rgw::db::location_as_of(&offset_pool, to).await?.unwrap();
    assert_eq!(last.occurred_at, "2026-01-03T08:30:00Z");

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

    // Include a high-similarity pair with reversed chronology and a low-similarity pair.
    sqlx::query("DELETE FROM memory_edges WHERE edge_type = 'verified_bridge'")
        .execute(&pool)
        .await?;
    sqlx::query(
        "UPDATE memory_vectors SET persona = 'fixture', source_type = 'library',
                published_at = ((now() AT TIME ZONE 'UTC')::date - 1)::text
                 WHERE id = ANY($1)",
    )
    .bind([B1, LONE])
    .execute(&pool)
    .await?;
    let old = insert_edge(&pool, HUB, A1, "reminds_of", 0.40, 10).await;
    let prune = insert_edge(&pool, HUB, A1, "similar", 0.0505, 10).await;
    let protected = insert_edge(&pool, A1, HUB, "happened_before", 0.15, 10).await;
    insert_edge(&pool, HUB, B1, "related", 0.25, 0).await;
    insert_edge(&pool, B1, HUB, "happened_before", 0.25, 0).await;
    insert_edge(&pool, HUB, LONE, "related", 0.20, 0).await;
    {
        let mut sm = model.lock().await;
        sm.mode = CognitiveMode::Autonomous;
        sm.arousal = 0.6;
        sm.last_affect_update_at = 0.0;
        sm.wounds.insert("alpha".into(), 0.4);
    }
    let mut blocker = pool.begin().await?;
    sqlx::query("LOCK TABLE memory_edges IN SHARE MODE").execute(&mut *blocker).await?;
    let sleep = tokio::spawn({
        let (pool, model, motor_gate) = (pool.clone(), model.clone(), motor_gate.clone());
        async move { dream::dream(&pool, &model, &motor_gate, Default::default()).await }
    });
    wait_for_edge_writer(&pool).await?;
    let guard = tokio::time::timeout(Duration::from_millis(250), model.lock()).await?;
    drop(guard);
    blocker.rollback().await?;
    let sleep = sleep.await?;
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
    assert_eq!(sm.dream_residues.len(), 1);
    assert_eq!(sm.dream_residues[0].node_ids, vec![HUB, A1]);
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
    assert_eq!(rgw::db::restore_self_model(&pool).await?.model.total_signals_processed, 0);
    unsafe { std::env::set_var("RGW_PERSONA_ID", "default") };
    assert_eq!(rgw::db::restore_self_model(&pool).await?.model.total_signals_processed, 7);
    unsafe {
        std::env::set_var("RGW_PERSONA_ID", "other_fixture");
        std::env::set_var("RGW_MIGRATE_LEGACY_SELF_MODEL", "1");
    }
    let mut bootstrapped = rgw::db::restore_self_model(&pool).await?.model;
    assert_eq!(bootstrapped.total_signals_processed, 7);
    bootstrapped.total_signals_processed = 8;
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::try_join!(
            rgw::db::save_self_model(&offset_pool, &bootstrapped),
            rgw::db::save_self_model(&offset_pool, &bootstrapped)
        )
    }).await??;
    bootstrapped.arousal = f32::NAN;
    assert!(rgw::db::save_self_model(&pool, &bootstrapped).await.is_err());
    assert_eq!(
        rgw::db::restore_self_model(&pool)
            .await?
            .model
            .total_signals_processed,
        8
    );
    Ok(())
}

async fn wait_for_edge_writer(pool: &PgPool) -> anyhow::Result<()> {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let waiting: bool = sqlx::query_scalar(
                "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE relation = 'memory_edges'::regclass
                                AND mode = 'RowExclusiveLock' AND NOT granted)",
            )
            .fetch_one(pool)
            .await?;
            if waiting {
                return Ok::<(), sqlx::Error>(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }).await??;
    Ok(())
}
