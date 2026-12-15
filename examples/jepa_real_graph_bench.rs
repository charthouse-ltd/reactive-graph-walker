//! cargo run --release --example jepa_real_graph_bench -- --snapshot graph.jsonl
use clap::Parser;
use rgw::predictor::{DynamicsConfig, EdgeInput, Model, ModelKind, NodeInput, ROLLOUT_BEAM};
use serde::Deserialize;
use std::{fs::File, hint::black_box, io::BufReader, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    snapshot: PathBuf,
    /// Run only the augmented chrono_next suite.
    #[arg(long)]
    chrono_pairs: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Record {
    Graph {
        nodes: Vec<NodeInput>,
        edges: Vec<EdgeInput>,
    },
    Nodes {
        nodes: Vec<NodeInput>,
    },
    Edges {
        edges: Vec<EdgeInput>,
    },
    Node(NodeInput),
    Edge(EdgeInput),
}

fn p95(mut call: impl FnMut()) -> f64 {
    for _ in 0..50 {
        call();
    }
    let mut samples: Vec<_> = (0..1000)
        .map(|_| {
            let now = Instant::now();
            call();
            now.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[949]
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let reader = BufReader::new(File::open(args.snapshot)?);
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    for record in serde_json::Deserializer::from_reader(reader).into_iter::<Record>() {
        match record? {
            Record::Graph { nodes: n, edges: e } => {
                nodes.extend(n);
                edges.extend(e);
            }
            Record::Nodes { nodes: n } => nodes.extend(n),
            Record::Edges { edges: e } => edges.extend(e),
            Record::Node(n) => nodes.push(n),
            Record::Edge(e) => edges.push(e),
        }
    }
    anyhow::ensure!(!nodes.is_empty() && !edges.is_empty(), "snapshot needs nodes and edges");
    for set in ["all_edges", "dynamics_only", "dynamics+chrono_next"] {
        if args.chrono_pairs && set != "dynamics+chrono_next" { continue; }
        let width = nodes
            .iter()
            .find(|n| !n.embedding.is_empty())
            .map_or(0, |n| n.embedding.len());
        for (dynamics_dim, full) in [(32, false), (64, false), (128, false), (64, true)] {
            let label = if full {
                format!("full_{width}")
            } else {
                format!("d={dynamics_dim}")
            };
            let mlp = if full {
                format!("full_{width}_mlp")
            } else {
                format!("pca_{dynamics_dim}_mlp")
            };
            let mut cfg = DynamicsConfig {
                dynamics_dim,
                full_space: Some(full),
                retain_mlp: true,
                chrono_pairs: set == "dynamics+chrono_next",
                ..Default::default()
            };
            if set == "all_edges" {
                cfg.excluded_edge_types.clear();
            }
            let start = Instant::now();
            let model = Model::fit_with_config(&nodes, &edges, None, &cfg);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let s = model.skill();
            let z = |v: Option<f32>| v.map_or_else(|| "n/a".into(), |x| format!("{x:.3}"));
            println!(
                "{set} {label} split={:?} queries={} excluded={} fit_ms={ms:.2} gate={:?} ({}) candidate={:?} MRR={:.8} raw_{width}={:.4} cosine={:.4} l2={:.4} translation={:.4} ridge={:.4} {mlp}={:.4} candidate_Hits@1={:.4} candidate_Hits@5={:.4} effective_rank={:.3} steps={} paired_z_vs_raw={}",
                s.split_mode,
                s.queries,
                s.excluded_edges,
                model.kind(),
                s.reason,
                s.candidate,
                s.predictor_mrr,
                s.baseline_mrr_raw_cosine,
                s.baseline_mrr_latent_cosine,
                s.baseline_mrr_latent_l2,
                s.translation_mrr,
                s.ridge_mrr,
                s.mlp_mrr,
                s.hits_at_1,
                s.hits_at_5,
                s.mlp_effective_rank,
                s.mlp_steps,
                z(s.mlp_z_vs_raw)
            );
            for r in &s.per_relation {
                print!(
                    "  {} n={} paired_z_mlp_vs_raw={}",
                    r.relation,
                    r.queries,
                    z(r.mlp_z_vs_raw)
                );
                for ((name, mrr), [h1, h5]) in [
                    (format!("raw_{width}"), r.raw_mrr),
                    (format!("translation_d{dynamics_dim}"), r.translation_mrr),
                    (format!("ridge_d{dynamics_dim}"), r.ridge_mrr),
                    (mlp.clone(), r.mlp_mrr),
                ]
                .into_iter()
                .zip(r.model_hits)
                {
                    print!(" {name} MRR={mrr:.4} Hits@1={h1:.4} Hits@5={h5:.4}");
                }
                println!();
            }
            // Measure the MLP independently of deployment selection. An identity
            // checkpoint skips the projected kernel. The full kernel always runs.
            let kind = if full {
                ModelKind::FullSpaceResidualMlp
            } else {
                ModelKind::ResidualMlp
            };
            if !full && s.mlp_steps == 0 {
                println!("  {mlp} 1-step_p95_us=n/a 3-step_rollout_p95_us=n/a (no trained updates)");
                continue;
            }
            let Some(net) = model.as_kind(kind) else { continue };
            if let Some((from, to, r)) = edges
                .iter()
                .find_map(|e| Some((e.source, e.target, net.relation_of(e.source, e.target)?)))
            {
                if full && s.skilled {
                    use rgw::reasoning::{FactNode, NodeStatus, ReasoningGraph};
                    let graph = ReasoningGraph {
                        nodes: model.plan_seeds(from, to).into_iter()
                            .map(|id| FactNode::new(id, "benchmark", NodeStatus::Unknown)).collect(),
                        edges: vec![],
                    };
                    for (h, b) in [(3, 3), (5, 5)] {
                        let plan = || model.plan_trajectory(from, to, h, b, None, &graph);
                        assert_eq!(plan()[0].hops.len(), h);
                        let us = p95(|| { black_box(plan()); });
                        println!("  plan_trajectory horizon={h} beam={b} p95_us={us:.3}");
                    }
                }
                let latent = net.latent(from).unwrap();
                let one = p95(|| {
                    if full {
                        black_box(net.predict_from_node(black_box(from), r).unwrap());
                    } else {
                        black_box(net.predict(black_box(&latent), r));
                    }
                });
                let three = p95(|| {
                    black_box(net.rollout_from_node(black_box(from), to, 3, ROLLOUT_BEAM).unwrap());
                });
                println!("  {mlp} 1-step_p95_us={one:.3} 3-step_rollout_p95_us={three:.3} beam={ROLLOUT_BEAM}");
            }
        }
    }
    Ok(())
}
