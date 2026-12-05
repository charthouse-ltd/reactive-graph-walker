//! Walk a pre-populated graph and print its self-model state.
//!
//! Set DATABASE_URL to a disposable database initialized with tests/schema.sql
//! and populated through the host application's memory ingestion pipeline.
//! Run with `cargo run --example digester`.

use std::sync::Arc;

use sqlx::PgPool;
use tokio::sync::Mutex;

// ── Walking ─────────────────────────────────────────────────────

async fn run_walks(pool: &PgPool) -> anyhow::Result<()> {
    use rgw::core::SelfModel;
    use rgw::graph::EmotionalState;
    use rgw::walker;

    let self_model = Arc::new(Mutex::new(SelfModel::new()));

    // ── Session 1: Curiosity-dominant ──
    println!("╔══════════════════════════════════════════════╗");
    println!("║   SESSION 1 — Initial Exploration             ║");
    println!("╚══════════════════════════════════════════════╝\n");

    let (output, _) = walker::walk_parallel(pool, &EmotionalState::default(), 4, 6, &self_model).await;
    print_walk_summary(&output);

    // ── Session 2: Higher arousal (simulating engagement) ──
    println!("\n╔══════════════════════════════════════════════╗");
    println!("║   SESSION 2 — Engaged Re-walk                 ║");
    println!("╚══════════════════════════════════════════════╝\n");

    let excited = EmotionalState { valence: 0.3, arousal: 0.7, energy: 0.8 };
    let (output2, _) = walker::walk_parallel(pool, &excited, 6, 5, &self_model).await;
    print_walk_summary(&output2);

    // ── Self-model state ──
    let sm = self_model.lock().await;
    println!("\n╔══════════════════════════════════════════════╗");
    println!("║   SELF-MODEL STATE                            ║");
    println!("╚══════════════════════════════════════════════╝\n");

    println!("  Cognitive mode:    {:?}", sm.mode);
    println!("  Valence:           {:+.3}  (emotional valence)", sm.valence);
    println!("  Arousal:           {:.3}   (activation level)", sm.arousal);
    println!("  Energy:            {:.3}   (capacity)", sm.energy);
    println!("  Plasticity gate:   {:.3}   (learning rate)", sm.plasticity_gate);
    println!("  Focus:             {} (intensity={:.2})", sm.current_focus, sm.focus_intensity);
    println!("  Signals processed: {}", sm.total_signals_processed);
    println!("  Noticings:         {}", sm.total_noticings);
    println!("  Surprise count:    {}", sm.surprise_count);

    // ── Beliefs ──
    println!("\n  ── Beliefs ({}) ──", sm.beliefs.len());
    for b in &sm.beliefs {
        println!("  [{}] {} (conf={:.2}, ev={})",
            b.domain, rgw::core::safe_truncate(&b.statement, 55), b.confidence, b.evidence_count);
    }

    // ── Working Memory ──
    println!("\n  ── Working Memory ({}) ──", sm.working_memory.len());
    for wm in &sm.working_memory {
        println!("  [{}] {} (act={:.0}%)",
            wm.domain, rgw::core::safe_truncate(&wm.content, 50), wm.activation * 100.0);
    }

    // ── Structural Noticings ──
    println!("\n  ── Structural Noticings ──");
    let structural_kinds = ["dead_end_cluster", "surprise_density", "cognitive_loop",
        "signal_poverty", "belief_stagnation", "prediction_error"];
    let mut found = false;
    for n in &sm.noticings {
        if structural_kinds.contains(&n.kind.as_str()) {
            println!("  🔍 [{}] {} (sig={:.2})", n.kind, n.observation, n.significance);
            found = true;
        }
    }
    if !found { println!("  (none — graph is healthy)"); }

    // ── Attention Patterns ──
    println!("\n  ── Attention Distribution ──");
    let mut patterns: Vec<_> = sm.attention_patterns.iter().collect();
    patterns.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (domain, count) in patterns.iter().take(8) {
        let bar = "█".repeat((*count * 10.0).min(30.0) as usize);
        println!("  {:15} {:.2}  {}", domain, count, bar);
    }

    // ── Signals by source ──
    println!("\n  ── Module Activity ──");
    for (source, count) in &sm.signals_by_source {
        println!("  {:15} {} signals", source, count);
    }

    // ── Open Questions ──
    if !sm.open_questions.is_empty() {
        println!("\n  ── Open Questions ──");
        for q in &sm.open_questions {
            println!("  ? {}", rgw::core::safe_truncate(q, 80));
        }
    }

    println!("\n╔══════════════════════════════════════════════╗");
    println!("║   DIGESTION COMPLETE                          ║");
    println!("╚══════════════════════════════════════════════╝\n");

    Ok(())
}

fn print_walk_summary(output: &rgw::graph::WalkOutput) {
    println!("  Walkers: {}  |  Hops: {}  |  Time: {:.0}ms  |  Rate: {:.0} hops/s",
        output.walker_count, output.total_hops, output.walk_ms, output.hops_per_sec);
    println!("  Agreement: {:.2}  |  Novelty: {:.2}  |  Resonance: {:.2}",
        output.agreement_score, output.novelty_score, output.emotional_resonance);
    println!("  Domain: {}  |  Action: {}",
        output.primary_domain, output.recommended_action);
    println!("  Consensus: {:?}  |  Divergent: {:?}",
        &output.consensus_nodes[..output.consensus_nodes.len().min(4)],
        &output.divergent_nodes[..output.divergent_nodes.len().min(4)]);
}

// ── Main ────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,rgw=debug"))
        )
        .init();

    // Initialize embedder (downloads model on first run)
    println!("Loading embedding model...");
    rgw::embed::init()?;

    let db_url = std::env::var("DATABASE_URL")?;
    let pool = rgw::db::connect(&db_url).await?;
    rgw::db::schema_ready(&pool).await?;
    let stats = rgw::db::graph_stats(&pool).await?;
    anyhow::ensure!(stats.nodes > 0, "Populate the graph before running the example");
    println!("Database has {} nodes and {} edges.\n", stats.nodes, stats.edges);

    // Walk
    run_walks(&pool).await?;

    Ok(())
}
