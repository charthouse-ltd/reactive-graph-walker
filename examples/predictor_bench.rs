//! Latent predictor microbenchmark: boot-time fit, 1-step prediction and
//! 3-step beam rollout, on synthetic graphs of three sizes. Pure Rust, no
//! database, no embedding model.
//!
//! What is timed is the structural predictor (translation and ridge over
//! graph edges). It is not an action-conditioned model, and this benchmark
//! says nothing about reactor or database isolation: those are covered by
//! tests (`slow_embedder_never_stalls_the_reactor_or_the_callers`,
//! `concurrent_dispatch_hooks_stay_bounded_and_lose_nothing`, and the
//! saturated-pool test in `tests/predictor_sidecar.rs`).
//!
//! Run:
//!   cargo run --release --example predictor_bench
//!
//! Targets: 1-step p95 < 50 µs; 3-step rollout p50 < 0.5 ms, p95 < 1 ms,
//! p99 < 2 ms. The figures apply to the cached kernel only: database round
//! trips and text embedding are outside it.

use rgw::predictor::{Latent, Model, ModelKind, ROLLOUT_BEAM, ROLLOUT_HORIZON, synthetic_graph};
use std::hint::black_box;
use std::time::Instant;

const WARMUP: usize = 10_000;
const RUNS: usize = 100_000;
const EMBEDDING_DIM: usize = 768;

fn percentile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Per-call latencies in microseconds: p50, p95, p99, max.
fn measure(mut call: impl FnMut(usize)) -> [f64; 4] {
    for i in 0..WARMUP {
        call(i);
    }
    let mut micros = Vec::with_capacity(RUNS);
    for i in 0..RUNS {
        let started = Instant::now();
        call(i);
        micros.push(started.elapsed().as_nanos() as f64 / 1000.0);
    }
    micros.sort_by(|x, y| x.partial_cmp(y).unwrap());
    [percentile(&micros, 0.50), percentile(&micros, 0.95), percentile(&micros, 0.99), micros[micros.len() - 1]]
}

fn main() {
    println!("latent predictor microbenchmark ({WARMUP} warm-up, {RUNS} measured calls, {EMBEDDING_DIM}-d embeddings)");
    for chains in [9usize, 20, 334] {
        let (nodes, edges) = synthetic_graph(7, chains, EMBEDDING_DIM);
        let started = Instant::now();
        let model = Model::fit(&nodes, &edges, None);
        let fit_ms = started.elapsed().as_secs_f64() * 1000.0;
        let skill = model.skill();
        println!(
            "\n{} nodes, {} edges: fit {:.1} ms | controls: raw cosine {:.3}, latent cosine {:.3}, latent L2 persistence {:.3} | \
             structural predictor MRR {:.3} ({:?}) on {} held-out edges x {} candidates, skilled: {} ({})",
            skill.nodes, skill.edges, fit_ms, skill.baseline_mrr_raw_cosine, skill.baseline_mrr_latent_cosine,
            skill.baseline_mrr_latent_l2, skill.predictor_mrr, skill.candidate, skill.evaluated_edges,
            skill.ranked_candidates, skill.skilled, skill.reason,
        );

        let starts: Vec<Latent> = (0..chains).filter_map(|k| model.latent((k * 3) as i32 + 1)).collect();
        let Some(goal) = model.domain_centroid("gamma") else { continue };
        let relations = model.relations().max(1);
        for kind in [ModelKind::Translation, ModelKind::Ridge, ModelKind::ResidualMlp] {
            let Some(variant) = model.as_kind(kind) else {
                println!("  {kind:?}: not available (model gated)");
                continue;
            };
            let one = measure(|i| {
                black_box(variant.predict(black_box(&starts[i % starts.len()]), i % relations));
            });
            let three = measure(|i| {
                black_box(variant.rollout(black_box(&starts[i % starts.len()]), &goal, ROLLOUT_HORIZON, ROLLOUT_BEAM));
            });
            let evaluations = variant
                .rollout(&starts[0], &goal, ROLLOUT_HORIZON, ROLLOUT_BEAM)
                .map(|r| r.evaluations)
                .unwrap_or(0);
            println!(
                "  {kind:?}: 1-step p50 {:.3} µs, p95 {:.3} µs, p99 {:.3} µs, max {:.3} µs",
                one[0], one[1], one[2], one[3]
            );
            println!(
                "  {kind:?}: 3-step beam {ROLLOUT_BEAM} ({evaluations} evaluations) p50 {:.3} µs, p95 {:.3} µs, p99 {:.3} µs, max {:.3} µs",
                three[0], three[1], three[2], three[3]
            );
        }
    }
}
