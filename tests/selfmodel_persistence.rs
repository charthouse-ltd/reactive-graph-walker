mod common;

use common::fixture::fixture_pool;
use rgw::api::SelfModelPersistence;
use rgw::core::{Belief, CognitiveMode, Noticing, SelfModel, now};
use rgw::db::{self, RestoreStatus};
use rgw::graph::LearnedBias;
use sqlx::PgPool;

async fn snapshot(pool: &PgPool, key: &str) -> Result<Option<(String, String)>, sqlx::Error> {
    sqlx::query_as("SELECT value, updated_at::text FROM runtime_settings WHERE key = $1")
        .bind(key)
        .fetch_optional(pool)
        .await
}

#[tokio::test]
async fn restart_preserves_the_model_and_applies_server_defaults() -> anyhow::Result<()> {
    let pool = fixture_pool("selfmodel_restart").await?;
    let mut model = SelfModel::new();
    model.started_at = 1.0;
    model.uptime = 500.0;
    model.valence = 0.4;
    model.arousal = 0.6;
    model.energy = 0.8;
    model.total_signals_processed = 200;
    model.total_noticings = 1;
    model.beliefs.push(Belief {
        first_formed: 1.0,
        last_reinforced: 2.0,
        ..Belief::new("evidence matters", "science")
    });
    model.noticings.push(Noticing {
        kind: "pattern".into(),
        observation: "similar results".into(),
        domain: "science".into(),
        significance: 0.5,
        valence: 0.4,
        timestamp: 10.0,
    });
    model.learned_biases.push(LearnedBias {
        sessions_learned: 4,
        ..Default::default()
    });
    let mut expected = serde_json::to_value(&model)?;
    db::save_self_model(&pool, &model).await?;
    drop(model);

    let before_boot = now();
    let restored = db::restore_self_model(&pool).await?;
    assert_eq!(restored.status, RestoreStatus::Restored);
    let (_, saved_at) = snapshot(&pool, "rgw_self_model:default").await?.unwrap();
    assert_eq!(restored.updated_at.as_deref(), Some(saved_at.as_str()));
    assert!((before_boot..=now()).contains(&restored.model.started_at));
    assert_eq!(restored.model.uptime, 0.0);
    assert_eq!(restored.model.mode, CognitiveMode::Autonomous);
    expected["started_at"] = serde_json::json!(restored.model.started_at);
    expected["uptime"] = serde_json::json!(0.0);
    expected["mode"] = serde_json::to_value(CognitiveMode::Compliant)?;
    let (active, _) = SelfModelPersistence::start(restored, None)?;
    assert_eq!(serde_json::to_value(&*active.lock().await)?, expected);
    Ok(())
}

#[tokio::test]
async fn empty_start_and_scheduled_saves_keep_the_previous_snapshot() -> anyhow::Result<()> {
    let pool = fixture_pool("selfmodel_scheduled_saves").await?;
    let restored = db::restore_self_model(&pool).await?;
    assert_eq!(restored.status, RestoreStatus::FreshEmpty);
    assert!(restored.updated_at.is_none());
    let mut default = SelfModel::new();
    default.started_at = restored.model.started_at;
    assert_eq!(
        serde_json::to_value(&restored.model)?,
        serde_json::to_value(default)?
    );
    let (active, persistence) = SelfModelPersistence::start(restored, None)?;
    assert_eq!(persistence.save(&pool, &active, true).await?, None);
    assert!(snapshot(&pool, "rgw_self_model:default").await?.is_none());
    assert_eq!(persistence.save(&pool, &active, false).await?, Some(0));
    let first = snapshot(&pool, "rgw_self_model:default").await?.unwrap();
    assert!(snapshot(&pool, "rgw_self_model:default:prev").await?.is_none());

    drop(active);
    drop(persistence);
    let restored = db::restore_self_model(&pool).await?;
    assert_eq!(restored.status, RestoreStatus::Restored);
    let (active, persistence) = SelfModelPersistence::start(restored, None)?;
    active.lock().await.total_signals_processed = 200;
    assert_eq!(persistence.save(&pool, &active, true).await?, Some(200));
    let periodic = snapshot(&pool, "rgw_self_model:default").await?.unwrap();
    assert_eq!(snapshot(&pool, "rgw_self_model:default:prev").await?, Some(first));
    {
        let mut model = active.lock().await;
        model.total_signals_processed += 1;
        model.current_focus = "last change before shutdown".into();
    }
    assert_eq!(persistence.save(&pool, &active, false).await?, Some(201));
    drop(active);
    drop(persistence);
    let restored = db::restore_self_model(&pool).await?;
    assert_eq!(restored.model.total_signals_processed, 201);
    assert_eq!(restored.model.current_focus, "last change before shutdown");
    assert_eq!(
        snapshot(&pool, "rgw_self_model:default:prev").await?,
        Some(periodic)
    );
    Ok(())
}

#[tokio::test]
async fn save_rejects_counts_below_boot_or_latest_snapshot() -> anyhow::Result<()> {
    let pool = fixture_pool("selfmodel_regression").await?;
    let mut model = SelfModel::new();
    model.total_signals_processed = 500;
    db::save_self_model(&pool, &model).await?;
    let restored = db::restore_self_model(&pool).await?;
    let (active, persistence) = SelfModelPersistence::start(restored, None)?;
    let initial = snapshot(&pool, "rgw_self_model:default").await?;
    active.lock().await.total_signals_processed = 3;
    assert!(matches!(
        persistence.save(&pool, &active, false).await,
        Err(sqlx::Error::Protocol(_))
    ));
    assert_eq!(snapshot(&pool, "rgw_self_model:default").await?, initial);
    assert!(snapshot(&pool, "rgw_self_model:default:prev").await?.is_none());

    active.lock().await.total_signals_processed = 600;
    assert_eq!(persistence.save(&pool, &active, false).await?, Some(600));
    let latest = snapshot(&pool, "rgw_self_model:default").await?;
    assert!(matches!(
        db::save_self_model(&pool, &model).await,
        Err(sqlx::Error::Protocol(_))
    ));
    assert_eq!(snapshot(&pool, "rgw_self_model:default").await?, latest);
    assert_eq!(snapshot(&pool, "rgw_self_model:default:prev").await?, initial);
    Ok(())
}

#[tokio::test]
async fn failed_overwrite_rolls_back_the_previous_snapshot_write() -> anyhow::Result<()> {
    let pool = fixture_pool("selfmodel_atomic").await?;
    let mut model = SelfModel::new();
    db::save_self_model(&pool, &model).await?;
    model.total_signals_processed = 1;
    db::save_self_model(&pool, &model).await?;
    let current = snapshot(&pool, "rgw_self_model:default").await?;
    let previous = snapshot(&pool, "rgw_self_model:default:prev").await?;

    sqlx::query(
        "ALTER TABLE runtime_settings ADD CONSTRAINT reject_snapshot_update
         CHECK (key <> 'rgw_self_model:default' OR (value::json ->> 'total_signals_processed') <> '2')",
    )
    .execute(&pool)
    .await?;
    model.total_signals_processed = 2;
    assert!(matches!(
        db::save_self_model(&pool, &model).await,
        Err(sqlx::Error::Database(_))
    ));
    assert_eq!(snapshot(&pool, "rgw_self_model:default").await?, current);
    assert_eq!(snapshot(&pool, "rgw_self_model:default:prev").await?, previous);
    Ok(())
}

#[tokio::test]
async fn concurrent_first_saves_cannot_overwrite_a_higher_count() -> anyhow::Result<()> {
    let pool = fixture_pool("selfmodel_concurrent_first_save").await?;
    let mut lower = SelfModel::new();
    lower.total_signals_processed = 3;
    let mut higher = SelfModel::new();
    higher.total_signals_processed = 500;

    let (low_result, high_result) = tokio::join!(
        db::save_self_model(&pool, &lower),
        db::save_self_model(&pool, &higher),
    );
    high_result?;
    let current = db::restore_self_model(&pool).await?;
    assert_eq!(current.model.total_signals_processed, 500);
    let previous = snapshot(&pool, "rgw_self_model:default:prev").await?;
    match low_result {
        Ok(()) => {
            let previous: SelfModel = serde_json::from_str(&previous.unwrap().0)?;
            assert_eq!(previous.total_signals_processed, 3);
        }
        Err(sqlx::Error::Protocol(_)) => assert!(previous.is_none()),
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

async fn graph_rows(pool: &PgPool) -> Result<Vec<String>, sqlx::Error> {
    sqlx::query_scalar(
        "SELECT row_data FROM (
             SELECT 1 AS relation, id, row_to_json(v)::text AS row_data FROM memory_vectors v
             UNION ALL
             SELECT 2, id, row_to_json(e)::text || encode(float8send(weight), 'hex') FROM memory_edges e
             UNION ALL
             SELECT 3, id, row_to_json(ep)::text FROM rgw_episodes ep
         ) AS graph_rows ORDER BY relation, id",
    )
    .fetch_all(pool)
    .await
}

#[tokio::test]
async fn save_restore_and_corruption_leave_graph_untouched() -> anyhow::Result<()> {
    let pool = fixture_pool("selfmodel_graph").await?;
    sqlx::query(
        "INSERT INTO rgw_episodes (occurred_at, kind, headline, source_type, source_ref)
         VALUES (NOW(), 'observation', 'Fixture episode', 'fixture', 'episode-1')",
    )
    .execute(&pool)
    .await?;
    let graph_before = graph_rows(&pool).await?;
    let mut model = SelfModel::new();
    db::save_self_model(&pool, &model).await?;
    model.total_signals_processed = 500;
    db::save_self_model(&pool, &model).await?;
    assert_eq!(
        db::restore_self_model(&pool).await?.status,
        RestoreStatus::Restored
    );
    let previous = snapshot(&pool, "rgw_self_model:default:prev").await?;

    let mut wrong_type = serde_json::to_value(&model)?;
    wrong_type["valence"] = serde_json::json!("unreadable");
    for bad_value in ["invalid json".to_owned(), wrong_type.to_string()] {
        sqlx::query("UPDATE runtime_settings SET value = $1 WHERE key = 'rgw_self_model:default'")
            .bind(&bad_value)
            .execute(&pool)
            .await?;
        let corrupt = snapshot(&pool, "rgw_self_model:default").await?.unwrap();
        assert!(matches!(
            db::restore_self_model(&pool).await,
            Err(sqlx::Error::Decode(_))
        ));
        assert!(matches!(
            db::save_self_model(&pool, &model).await,
            Err(sqlx::Error::Decode(_))
        ));
        assert_eq!(corrupt.0, bad_value);
        assert_eq!(snapshot(&pool, "rgw_self_model:default").await?, Some(corrupt));
        assert_eq!(snapshot(&pool, "rgw_self_model:default:prev").await?, previous);
    }
    assert_eq!(graph_rows(&pool).await?, graph_before);
    Ok(())
}
