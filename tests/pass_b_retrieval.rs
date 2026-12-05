mod common;

use common::fixture::{A1, A2, A3, HUB, axis, fixture_pool};
use rgw::db;

#[tokio::test]
async fn retrieval_scope_and_associative_slots() -> anyhow::Result<()> {
    // This test is the only one in this integration binary.
    unsafe {
        std::env::set_var("RGW_NARRATIVE_EXCLUDE_SOURCE_TYPES", " Trade ");
    }
    let pool = fixture_pool("pass_b_retrieval").await?;
    sqlx::query("UPDATE memory_vectors SET source_type = 'trade_log' WHERE id = $1")
        .bind(A1)
        .execute(&pool)
        .await?;
    sqlx::query("UPDATE memory_vectors SET source_type = 'mistake_lesson' WHERE id = $1")
        .bind(A2)
        .execute(&pool)
        .await?;

    let cue = axis(0);
    let unfiltered = db::find_similar_documents(&pool, &cue, 20, 0.8, &[]).await?;
    assert!(unfiltered.iter().any(|(id, _, _)| *id == A1));
    assert!(unfiltered.iter().any(|(id, _, _)| *id == A3));
    assert!(!unfiltered.iter().any(|(id, _, _)| *id == A2));
    let filtered = db::find_similar_nodes(&pool, &cue, 20, 0.8).await?;
    assert!(filtered.iter().any(|(id, _, _)| *id == A3));
    assert!(!filtered.iter().any(|(id, _, _)| [A1, A2].contains(id)));

    sqlx::query("DELETE FROM memory_edges").execute(&pool).await?;
    sqlx::query(
        "INSERT INTO memory_edges
            (source_id, target_id, edge_type, weight, emotional_charge, traversal_count,
             last_traversed, created_at)
         SELECT $1::integer, $2::integer, 'fixture_' || i, 0.95, 0, 0, now(), now()
         FROM generate_series(1, 24) AS fixture(i)
         UNION ALL
         SELECT $2, $1, 'analogous_to', 0.22, 0, 0, now(), now()",
    )
    .bind(HUB)
    .bind(A3)
    .execute(&pool)
    .await?;

    let edges = db::edges_from(&pool, HUB).await?;
    assert_eq!(edges.len(), 20);
    let analogy = edges.iter().find(|edge| edge.edge_type == "analogous_to").unwrap();
    assert_eq!((analogy.source_id, analogy.target_id), (A3, HUB));
    assert!((analogy.weight - 0.22).abs() < 1e-6);
    Ok(())
}
