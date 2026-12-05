//! RGW — Reactive Graph Walker.
//!
//! Self-propagating cognitive engine. The graph drives its own computation
//! through cascading edge activation. No loops. No timers. No ticks.
//! Parallel walkers with emotional biasing. Convergence = confidence.
//! Divergence = novelty. The walk changes the graph. The graph IS the mind.

// The binary recompiles library modules and intentionally uses only part of their public API.
#![allow(dead_code)]

mod core;
mod embed;
mod db;
mod edge_cache;
mod branching;
mod finite_json;
mod consolidation;
mod graph;
mod walker;
mod diverger;
mod llm;
mod metrics;
mod budget;
mod provider;
mod openai;
mod motor;
mod dream;
mod metacog;
mod episodic;
mod friction;
mod music;
mod tools;
mod speech;
mod api;
mod admission;
mod tension;
mod seeding;

use clap::Parser;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(name = "rgw", about = "RGW — Reactive Graph Walker")]
struct Args {
    /// PostgreSQL connection string
    #[arg(long, env = "DATABASE_URL")]
    db_url: String,

    /// HTTP server port
    #[arg(long, default_value = "11435", env = "WALKER_PORT")]
    port: u16,

    /// HTTP server host
    #[arg(long, default_value = "127.0.0.1", env = "WALKER_HOST")]
    host: String,

    /// Number of walker threads (0 = auto-detect cores)
    #[arg(long, default_value = "0", env = "WALKER_THREADS")]
    threads: usize,

    /// Ollama URL for text expression (Qwen)
    #[arg(long, default_value = "http://localhost:11434", env = "OLLAMA_URL")]
    ollama_url: String,

    /// Model name for text expression
    #[arg(long, default_value = "qwen3:14b", env = "EXPRESSION_MODEL")]
    expression_model: String,

    /// Backend URL for motor commands
    #[arg(long, alias = "julian-url", env = "RGW_MOTOR_URL")]
    motor_url: Option<String>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,rgw=debug")),
        )
        .init();

    let args = Args::parse();

    // Fail closed: refuse to start without RGW_API_KEY (before embeddings / DB).
    if let Err(msg) = api::validate_api_key(std::env::var("RGW_API_KEY").ok().as_deref()) {
        tracing::error!("[rgw] {}", msg);
        anyhow::bail!(msg);
    }

    // Configure rayon thread pool
    let threads = if args.threads == 0 {
        rayon::current_num_threads()
    } else {
        args.threads
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();

    tracing::info!(
        "RGW starting — {} threads, port {}",
        threads,
        args.port
    );

    // Initialize embedding model (runs on CPU, ~45MB download first time)
    match embed::init() {
        Ok(_) => tracing::info!("Embedding model ready"),
        Err(e) => tracing::warn!("Embedding init failed (non-fatal): {}. Seed selection will use random.", e),
    }

    // Connect to database
    let pool = db::connect(&args.db_url).await?;
    tracing::info!("Database connected");

    // Verify graph exists
    let stats = db::graph_stats(&pool).await?;
    tracing::info!(
        "Graph: {} nodes, {} edges ({:.1} edges/node)",
        stats.nodes,
        stats.edges,
        stats.edges as f64 / stats.nodes.max(1) as f64
    );

    // Fail closed before starting writers if restoration is uncertain.
    let persona = core::persona_id();
    anyhow::ensure!(persona.chars().count() <= 80 && !persona.contains(':'),
        "RGW_PERSONA_ID must be at most 80 characters and cannot contain a colon");
    let mut self_model = db::restore_self_model(&pool).await?;
    self_model.model.mistake_lessons = db::active_mistake_lessons(&pool).await?;

    tracing::info!(
        persona = %persona,
        restore_status = self_model.status.as_str(),
        total_signals_processed = self_model.model.total_signals_processed,
        snapshot_updated_at = self_model.updated_at.as_deref(),
        "Self-model startup state"
    );

    // Start HTTP server
    let addr = format!("{}:{}", args.host, args.port);
    tracing::info!("Listening on {}", addr);
    tracing::info!("Expression: {} via {}", args.expression_model, args.ollama_url);
    let motor_url = args.motor_url.filter(|value| !value.trim().is_empty())
        .or_else(|| std::env::var("JULIAN_URL").ok().filter(|value| !value.trim().is_empty()))
        .unwrap_or_else(|| "http://localhost:8000".into());
    api::serve(pool, self_model, &addr, &args.ollama_url, &args.expression_model, &motor_url).await?;

    Ok(())
}
