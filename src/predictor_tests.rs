//! Tests for the latent predictor. Pure: no database, no model download.

use super::*;
use std::sync::Mutex as StdMutex;
use uuid::Uuid;

const DIM: usize = 64;
const CHAINS: usize = 20;

/// Node ids of chain `k` in [`synthetic_graph`].
fn a(k: usize) -> i32 { (k * 3) as i32 + 1 }
fn b(k: usize) -> i32 { (k * 3) as i32 + 2 }
fn c(k: usize) -> i32 { (k * 3) as i32 + 3 }

fn gauss(rng: &mut SplitMix) -> f32 {
    (rng.next_f32() + rng.next_f32() + rng.next_f32() + rng.next_f32()) * 0.866
}

fn random_embedding(rng: &mut SplitMix) -> Vec<f32> {
    (0..DIM).map(|_| gauss(rng) / (DIM as f32).sqrt()).collect()
}

/// Random embeddings joined by random edges: nothing to learn.
fn noise_graph(seed: u64, nodes: usize, edges: usize) -> (Vec<NodeInput>, Vec<EdgeInput>) {
    let mut rng = SplitMix(seed);
    let node_list: Vec<NodeInput> = (0..nodes)
        .map(|i| NodeInput { created_at: None, id: i as i32 + 1, domain: "noise".into(), embedding: random_embedding(&mut rng) })
        .collect();
    let types = ["related", "caused", "similar"];
    let mut edge_list = Vec::new();
    // Each pair of nodes is joined at most once, so a held-out edge has no twin left in training.
    let mut joined: HashSet<(i32, i32)> = HashSet::new();
    while edge_list.len() < edges {
        let source = (rng.next_u64() % nodes as u64) as i32 + 1;
        let target = (rng.next_u64() % nodes as u64) as i32 + 1;
        if source != target && joined.insert((source.min(target), source.max(target))) {
            let edge_type = types[(rng.next_u64() % 3) as usize].to_string();
            edge_list.push(EdgeInput { weight: None, created_at: None, source, target, edge_type });
        }
    }
    (node_list, edge_list)
}

/// Pairs of near-duplicate nodes joined by an edge: cosine nearest neighbour
/// already ranks every target first, so no predictor can beat it.
fn similarity_graph(seed: u64, pairs: usize) -> (Vec<NodeInput>, Vec<EdgeInput>) {
    let mut rng = SplitMix(seed);
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    for k in 0..pairs {
        let first = random_embedding(&mut rng);
        let second: Vec<f32> = first.iter().map(|x| x + gauss(&mut rng) * 0.0005).collect();
        let id = (k * 2) as i32 + 1;
        nodes.push(NodeInput { created_at: None, id, domain: "pairs".into(), embedding: first });
        nodes.push(NodeInput { created_at: None, id: id + 1, domain: "pairs".into(), embedding: second });
        edges.push(EdgeInput { weight: None, created_at: None, source: id, target: id + 1, edge_type: "similar".into() });
    }
    (nodes, edges)
}

fn structured() -> (Model, Vec<NodeInput>) {
    let (nodes, edges) = synthetic_graph(7, CHAINS, DIM);
    (Model::fit(&nodes, &edges, None), nodes)
}

fn observing(key: &str, model: &Model) -> Engine {
    let engine = Engine::new(JepaMode::Observe, key);
    engine.publish(model.clone());
    engine
}

/// Capture a decision on chain `k` and enter it with `delivery`.
fn decide(engine: &Engine, k: usize, action: &str, delivery: Delivery) -> Uuid {
    let id = Uuid::new_v4();
    let pending = engine.capture(id, action, "alpha", &[a(k)], Some([0.1, 0.5, 0.9]), None).expect("captured");
    engine.finish(pending, delivery);
    id
}

struct Recording(StdMutex<Vec<Transition>>);

impl TransitionStore for Recording {
    fn save(&self, transition: &Transition) {
        self.0.lock().unwrap().push(transition.clone());
    }
}

struct Exploding;

impl TransitionStore for Exploding {
    fn save(&self, _transition: &Transition) {
        panic!("storage is down");
    }
}

// ── Mode and plain data ──

#[test]
fn pr8_mode_defaults_to_off_and_requires_explicit_opt_in() {
    assert_eq!(JepaMode::from_env_value(None), JepaMode::Off);
    assert_eq!(JepaMode::from_env_value(Some("")), JepaMode::Off);
    assert_eq!(JepaMode::from_env_value(Some("off")), JepaMode::Off);
    assert_eq!(JepaMode::from_env_value(Some(" Observe ")), JepaMode::Observe);
    assert_eq!(JepaMode::from_env_value(Some(" Plan ")), JepaMode::Plan);
    assert_eq!(JepaMode::from_env_value(Some("live")), JepaMode::Off);
    assert_eq!(JepaMode::from_env_value(Some("assist")), JepaMode::Off);
    assert_eq!(JepaMode::Observe.as_str(), "observe");
}

#[test]
fn transition_status_round_trips() {
    for status in [
        TransitionStatus::Decided,
        TransitionStatus::Sent,
        TransitionStatus::Observed,
        TransitionStatus::Ready,
        TransitionStatus::Excluded,
    ] {
        assert_eq!(TransitionStatus::parse(status.as_str()), Some(status));
    }
    assert_eq!(TransitionStatus::parse("published"), None);
}

// ── Projection ──

#[test]
fn projection_is_centred_deterministic_and_keeps_distances() {
    let (nodes, _) = synthetic_graph(3, CHAINS, DIM);
    let refs: Vec<&[f32]> = nodes.iter().map(|n| n.embedding.as_slice()).collect();
    let p = Projection::fit(&refs, 1).expect("fits");
    assert_eq!(p.dim(), DIM);
    assert!(p.rank() >= 20 && p.rank() <= LATENT_DIM, "rank {}", p.rank());

    let latents: Vec<Latent> = refs.iter().map(|e| p.project(e).unwrap()).collect();
    for d in 0..LATENT_DIM {
        let mean: f32 = latents.iter().map(|z| z[d]).sum::<f32>() / latents.len() as f32;
        assert!(mean.abs() < 1e-3, "dimension {d} is not centred: {mean}");
    }
    // The data has about 21 strong directions, so 32 keep pairwise distances.
    for (i, j) in [(0usize, 1usize), (0, 2), (1, 5), (7, 40), (13, 59)] {
        let raw = l2(refs[i], refs[j]);
        let latent = l2(&latents[i], &latents[j]);
        assert!((raw - latent).abs() <= 0.05 * raw, "distance {i}-{j}: raw {raw} latent {latent}");
    }

    let again = Projection::fit(&refs, 1).unwrap();
    assert_eq!(p.basis(), again.basis(), "the fit is deterministic");
}

#[test]
fn projection_rejects_malformed_input_and_respects_rank() {
    let good = vec![0.5f32; DIM];
    assert!(Projection::fit(&[good.as_slice()], 1).is_none(), "one embedding is not enough");
    let short = vec![0.5f32; DIM - 1];
    assert!(Projection::fit(&[good.as_slice(), short.as_slice()], 1).is_none(), "mixed widths");
    let mut poisoned = good.clone();
    poisoned[3] = f32::NAN;
    assert!(Projection::fit(&[good.as_slice(), poisoned.as_slice()], 1).is_none(), "non-finite value");

    // Three nodes span at most two centred directions.
    let (nodes, _) = synthetic_graph(5, 1, DIM);
    let refs: Vec<&[f32]> = nodes.iter().map(|n| n.embedding.as_slice()).collect();
    let p = Projection::fit(&refs, 1).unwrap();
    assert!(p.rank() <= 2, "rank {}", p.rank());
    assert!(p.project(&short).is_none());
    assert!(p.project(&poisoned).is_none());
}

#[test]
fn corrupt_stored_projection_is_refused_and_a_mismatched_one_is_refitted() {
    let (nodes, edges) = synthetic_graph(7, CHAINS, DIM);
    let refs: Vec<&[f32]> = nodes.iter().map(|n| n.embedding.as_slice()).collect();
    let p = Projection::fit(&refs, 42).unwrap();

    let rebuilt = Projection::from_parts(p.dim(), p.rank(), 42, p.fitted_nodes(), p.mean().to_vec(), p.basis().to_vec());
    assert_eq!(rebuilt.expect("valid parts").revision(), 42);
    let mut bad_basis = p.basis().to_vec();
    bad_basis[10] = f32::INFINITY;
    assert!(Projection::from_parts(p.dim(), p.rank(), 42, 60, p.mean().to_vec(), bad_basis).is_none());
    assert!(Projection::from_parts(p.dim(), p.rank(), 42, 60, p.mean()[1..].to_vec(), p.basis().to_vec()).is_none());
    assert!(Projection::from_parts(p.dim(), LATENT_DIM + 1, 42, 60, p.mean().to_vec(), p.basis().to_vec()).is_none());

    // A stored projection is reused as is...
    let reused = Model::fit(&nodes, &edges, Some(p.clone()));
    assert_eq!(reused.revision(), 42);
    // ...unless it was fitted for another embedding width.
    let narrow: Vec<Vec<f32>> = nodes.iter().map(|n| n.embedding[..DIM / 2].to_vec()).collect();
    let narrow_refs: Vec<&[f32]> = narrow.iter().map(|e| e.as_slice()).collect();
    let other = Projection::fit(&narrow_refs, 9).unwrap();
    let refitted = Model::fit(&nodes, &edges, Some(other));
    assert_eq!(refitted.projection().unwrap().dim(), DIM);
    assert!(refitted.is_fitted());
}

// ── Self-gate ──

#[test]
fn structured_graph_shows_skill_over_the_cosine_baseline() {
    let (model, _) = structured();
    let skill = model.skill();
    assert!(skill.skilled, "expected skill, got {skill:?}");
    assert_eq!(skill.reason, "beats_all_baselines");
    assert_eq!(skill.nodes, CHAINS * 3);
    assert_eq!(skill.edges, CHAINS * 3);
    assert_eq!(skill.split_mode, SplitMode::CanonicalHoldout);
    // Only contrasts contributes an inverse query for a held-out pair.
    let inverse = skill.per_relation.iter().find(|r| r.relation == "contrasts~").unwrap();
    assert_eq!(skill.queries, skill.evaluated_edges + inverse.queries);
    assert_eq!(skill.evaluated_edges, GATE_MIN_QUERIES);
    assert_eq!(skill.ranked_candidates, CHAINS * 3);
    assert!(skill.predictor_mrr >= skill.baseline_mrr * GATE_RELATIVE_MARGIN);
    // The strongest control is the one reported, and the matched-metric
    // control (L2 persistence) is among those beaten.
    assert!(skill.baseline_mrr >= skill.baseline_mrr_latent_l2);
    assert!(skill.baseline_mrr >= skill.baseline_mrr_raw_cosine);
    assert!(skill.baseline_mrr >= skill.baseline_mrr_latent_cosine);
    assert!(skill.predictor_mrr >= skill.baseline_mrr_latent_l2 * GATE_RELATIVE_MARGIN);
    assert!(skill.predictor_mrr > 0.8, "predictor MRR {}", skill.predictor_mrr);
    assert!(skill.baseline_mrr < 0.7, "baseline MRR {}", skill.baseline_mrr);
    assert!(skill.mean_rr_gain >= GATE_Z * skill.gain_stderr);
    assert_ne!(model.kind(), ModelKind::Copy);
    assert_eq!(model.relations(), 6);

    // An active model moves the prediction towards the real target.
    let relation = model.relation_of(a(0), b(0)).expect("edge known");
    assert_eq!(model.relation_name(relation), "leads_to");
    assert_eq!(model.relation_name(model.relation_of(b(0), a(0)).unwrap()), "leads_to~");
    let (from, to) = (model.latent(a(0)).unwrap(), model.latent(b(0)).unwrap());
    let predicted = model.predict(&from, relation);
    assert!(l2(&predicted, &to) < 0.5 * l2(&from, &to), "prediction should land near the target");

    // Per-hop surprise along real edges is lower than the cosine control.
    let walk = model.walk_surprise(&[a(0), b(0), c(0)]).unwrap();
    assert_eq!(walk.hops, 2);
    assert!(walk.predicted.unwrap() < walk.control, "{walk:?}");
}

#[test]
fn tiny_graph_is_gated_for_lack_of_evidence() {
    // Nine nodes and nine edges: structured, but too few queries to claim anything.
    let (nodes, edges) = synthetic_graph(7, 3, DIM);
    let model = Model::fit(&nodes, &edges, None);
    assert!(model.is_fitted());
    assert!(!model.skill().skilled);
    assert_eq!(model.skill().reason, "insufficient_data");
    assert_eq!(model.kind(), ModelKind::Copy);

    // No embeddings at all: unfitted, and still safe to call.
    let empty = Model::fit(&[], &[], None);
    assert!(!empty.is_fitted());
    assert_eq!(empty.skill().reason, "insufficient_data");
    assert!(empty.encode_path(&[1, 2, 3]).is_none());
    assert!(empty.walk_surprise(&[1, 2, 3]).is_none());
}

#[test]
fn cosine_baseline_wins_on_a_similarity_graph_and_the_model_becomes_a_no_op() {
    let (nodes, edges) = similarity_graph(11, 30);
    let model = Model::fit(&nodes, &edges, None);
    let skill = model.skill();
    assert!(skill.queries >= GATE_MIN_QUERIES);
    assert!(skill.baseline_mrr > 0.95, "cosine should rank the twin first: {skill:?}");
    assert!(!skill.skilled);
    assert_eq!(skill.reason, "no_skill_over_baselines");
    assert_eq!(model.kind(), ModelKind::Copy);

    // Gated means inert: the prediction is the input, nothing is rolled out,
    // and only the cosine control is reported for a walk.
    let z = model.latent(1).unwrap();
    for relation in 0..model.relations() {
        assert_eq!(model.predict(&z, relation), z);
    }
    assert!(model.rollout(&z, &model.latent(2).unwrap(), ROLLOUT_HORIZON, ROLLOUT_BEAM).is_none());
    let walk = model.walk_surprise(&[1, 2]).unwrap();
    assert!(walk.predicted.is_none());
    assert!(model.as_kind(ModelKind::Ridge).is_none());
    assert!(model.as_kind(ModelKind::Translation).is_none());
}

#[test]
fn noisy_graphs_do_not_pass_the_gate() {
    let mut passed = 0;
    for seed in 0..10u64 {
        let (nodes, edges) = noise_graph(100 + seed, 40, 80);
        let model = Model::fit(&nodes, &edges, None);
        let skill = model.skill();
        assert!(skill.queries >= GATE_MIN_QUERIES, "seed {seed}: {skill:?}");
        // Held-out targets must not leak into the fit: on noise both rungs stay near chance.
        assert!(skill.translation_mrr < 0.5, "seed {seed}: translation leaks, {skill:?}");
        assert!(skill.ridge_mrr < 0.5, "seed {seed}: ridge leaks, {skill:?}");
        if skill.skilled {
            passed += 1;
        } else {
            assert_eq!(model.kind(), ModelKind::Copy);
        }
    }
    assert!(passed <= 1, "{passed} of 10 noise graphs passed the gate");
}

/// The review's counterexample. Twenty one-dimensional embeddings in ten
/// pairs `(10, 11), (20, 21), … (100, 101)`, each pair joined by one edge of
/// its own type. Holding an edge out removes every observation of its
/// relation, so translation predicts a displacement of exactly zero. Ranked
/// by L2 it still finds the partner first (MRR 1.0) while both cosine
/// rankings sit near chance: against cosine controls alone, a predictor that
/// learned nothing would pass. Against persistence under its own metric it
/// gains nothing, and the gate stays closed.
#[test]
fn zero_displacement_predictor_cannot_pass_the_gate() {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    for pair in 0..10 {
        let id = (pair * 2) as i32 + 1;
        let value = (pair as f32 + 1.0) * 10.0;
        nodes.push(NodeInput { created_at: None, id, domain: "line".into(), embedding: vec![value] });
        nodes.push(NodeInput { created_at: None, id: id + 1, domain: "line".into(), embedding: vec![value + 1.0] });
        edges.push(EdgeInput { weight: None, created_at: None, source: id, target: id + 1, edge_type: format!("pair_{pair}") });
    }
    let model = Model::fit(&nodes, &edges, None);
    let skill = model.skill();
    assert!(model.is_fitted());
    assert_eq!((skill.nodes, skill.edges, skill.relations), (20, 10, 20));
    assert_eq!(skill.queries, 20, "{skill:?}");
    assert!(skill.nodes >= GATE_MIN_NODES && skill.queries >= GATE_MIN_QUERIES, "enough evidence to be judged");

    // The numbers of the counterexample.
    assert!((skill.baseline_mrr_raw_cosine - 0.10).abs() < 1e-6, "{skill:?}");
    assert!((skill.baseline_mrr_latent_cosine - 0.20).abs() < 0.02, "{skill:?}");
    assert_eq!(skill.translation_mrr, 1.0, "{skill:?}");
    // The old gate saw only the cosine controls, and would have opened:
    // a large margin with no variance at all.
    let cosine_only = skill.baseline_mrr_raw_cosine.max(skill.baseline_mrr_latent_cosine);
    assert!(skill.translation_mrr >= cosine_only * GATE_RELATIVE_MARGIN * 4.0);

    // The matched-metric control scores exactly what the zero-displacement
    // predictor scores, so there is no gain to claim.
    assert_eq!(skill.baseline_mrr_latent_l2, 1.0, "{skill:?}");
    assert_eq!(skill.baseline_mrr, 1.0);
    assert!(skill.mean_rr_gain <= 0.0, "{skill:?}");
    assert!(!skill.skilled, "a predictor that learned nothing must not be declared skilled: {skill:?}");
    assert_eq!(skill.reason, "no_skill_over_baselines");
    assert_eq!(model.kind(), ModelKind::Copy);
    let z = model.latent(1).unwrap();
    assert_eq!(model.predict(&z, 0), z, "gated: the prediction is the input");
}

#[test]
fn fit_is_deterministic_and_ignores_unusable_rows() {
    let (mut nodes, mut edges) = synthetic_graph(7, CHAINS, DIM);
    let reference = Model::fit(&nodes, &edges, None);

    // Malformed nodes, duplicate ids, self-loops and dangling edges are skipped.
    nodes.push(NodeInput { created_at: None, id: 9001, domain: "bad".into(), embedding: vec![f32::NAN; DIM] });
    nodes.push(NodeInput { created_at: None, id: 9002, domain: "bad".into(), embedding: vec![0.1; DIM + 3] });
    nodes.push(NodeInput { created_at: None, id: a(0), domain: "dup".into(), embedding: vec![0.3; DIM] });
    edges.push(EdgeInput { weight: None, created_at: None, source: a(0), target: a(0), edge_type: "leads_to".into() });
    edges.push(EdgeInput { weight: None, created_at: None, source: a(0), target: 9001, edge_type: "leads_to".into() });
    edges.push(EdgeInput { weight: None, created_at: None, source: a(0), target: b(0), edge_type: "leads_to".into() });
    let model = Model::fit(&nodes, &edges, None);

    assert_eq!(model.node_count(), reference.node_count());
    assert_eq!(model.skill().edges, reference.skill().edges);
    assert!((model.skill().predictor_mrr - reference.skill().predictor_mrr).abs() < 1e-4);
    assert!((model.skill().baseline_mrr - reference.skill().baseline_mrr).abs() < 1e-6);
    assert_eq!(model.skill().skilled, reference.skill().skilled);
    assert!(model.latent(9001).is_none());
}

#[test]
fn edge_types_beyond_the_cap_share_one_relation() {
    let (nodes, mut edges) = synthetic_graph(7, CHAINS, DIM);
    for (i, e) in edges.iter_mut().enumerate() {
        e.edge_type = format!("type_{}", i % (MAX_EDGE_TYPES + 6));
    }
    let model = Model::fit(&nodes, &edges, None);
    assert_eq!(model.relations(), MAX_RELATIONS);
    assert!(model.relations() + LATENT_DIM + 1 <= FEATURES_MAX);
}

// ── Rollout ──

#[test]
fn rollout_is_bounded_deterministic_and_shadow_only() {
    let (model, _) = structured();
    let start = model.latent(a(0)).unwrap();
    let goal = model.domain_centroid("gamma").unwrap();
    let relations = model.relations() as u32;

    let one = model.rollout(&start, &goal, 1, ROLLOUT_BEAM).unwrap();
    assert_eq!(one.evaluations, relations);
    let three = model.rollout(&start, &goal, ROLLOUT_HORIZON, ROLLOUT_BEAM).unwrap();
    assert_eq!(three.evaluations, relations + 2 * ROLLOUT_BEAM as u32 * relations);
    assert!(three.first_relation < model.relations());
    assert!(three.score.is_finite() && three.end.iter().all(|v| v.is_finite()));

    let again = model.rollout(&start, &goal, ROLLOUT_HORIZON, ROLLOUT_BEAM).unwrap();
    assert_eq!(three.first_relation, again.first_relation);
    assert_eq!(three.score, again.score);

    // With a horizon of one the rollout is an exhaustive search over relations.
    let mut best = (0usize, f32::NEG_INFINITY);
    for relation in 0..model.relations() {
        let alignment = cosine(&model.predict(&start, relation), &goal);
        if alignment > best.1 {
            best = (relation, alignment);
        }
    }
    assert_eq!(one.first_relation, best.0);
    assert!((one.score - best.1).abs() < 1e-6);

    // Out-of-range bounds are clamped, not trusted.
    let clamped = model.rollout(&start, &goal, 1000, 1000).unwrap();
    assert!(clamped.evaluations <= relations + (MAX_HORIZON as u32 - 1) * MAX_BEAM as u32 * relations);
}

// ── Disabled parity ──

#[test]
fn off_engine_does_nothing_at_all() {
    let (model, nodes) = structured();
    let engine = Engine::new(JepaMode::Off, "alpha");
    let store = Arc::new(Recording(StdMutex::new(Vec::new())));
    engine.attach_store(store.clone());
    engine.publish(model);
    assert!(!engine.model().is_fitted(), "off never holds a model");

    let id = Uuid::new_v4();
    assert!(engine.observe_walk(&[a(0), b(0)]).is_none());
    assert!(engine.capture(id, "search", "alpha", &[a(0)], None, None).is_none());
    assert!(engine.mark_sent(id).is_none());
    assert!(engine.mark_excluded(id).is_none());
    assert_eq!(engine.resolve(id, Some(nodes[1].embedding.as_slice()), Some(true)), Resolution::Disabled);
    assert_eq!(engine.restore(Vec::new()), 0);

    assert_eq!(engine.ledger_len(), 0);
    assert!(store.0.lock().unwrap().is_empty(), "off writes nothing");
    let counters = serde_json::to_value(engine.counters()).unwrap();
    assert!(counters.as_object().unwrap().values().all(|v| v.as_u64() == Some(0)), "{counters}");
    assert_eq!(engine.diagnostics()["mode"], "off");
}

#[test]
fn process_wide_hooks_are_no_ops_until_installed() {
    // Unit tests never install the process-wide engine.
    assert!(engine().is_none());
    assert_eq!(diagnostics(), serde_json::json!({ "mode": "off" }));
    on_walk(&[1, 2, 3]);
    on_sent(Uuid::new_v4());
    on_rejected(Uuid::new_v4());
    on_dispatch(None, &crate::motor::DispatchOutcome::Shadowed);
    on_outcome(&crate::motor::MotorOutcome {
        correlation_id: Uuid::new_v4(),
        outcome: "done".into(),
        success: Some(true),
        lesson: None,
    });
    let cmd = crate::motor::test_support::cmd("search");
    assert!(capture(&cmd, &[1, 2, 3], [0.0, 0.5, 1.0], None).is_none());
}

// ── Decision snapshots and outcomes ──

#[test]
fn snapshot_records_state_prediction_and_shadow_rollout() {
    let (model, _) = structured();
    let engine = observing("alpha", &model);
    let id = Uuid::new_v4();
    let pending = engine
        .capture(id, "search", "alpha", &[c(4), b(4), a(4)], Some([0.2, 0.6, 0.8]), Some("gamma"))
        .expect("captured");
    let t = pending.transition().clone();

    assert!(t.well_formed());
    assert_eq!(t.status, TransitionStatus::Decided);
    assert_eq!(t.persona_key, "alpha");
    assert_eq!(t.model_revision, model.revision());
    assert_eq!(t.encoder_version, ENCODER_VERSION);
    assert_eq!(t.affect, Some(vec![0.2, 0.6, 0.8]));
    assert_eq!(t.goal_vector, Some(model.domain_centroid("gamma").unwrap().to_vec()));
    // The state is the recency-weighted centroid of the walk, last node heaviest.
    let expected = model.encode_path(&[c(4), b(4), a(4)]).unwrap();
    assert_eq!(t.state(), &expected[..]);
    let nearest_last = l2(t.state(), &model.latent(a(4)).unwrap());
    let nearest_first = l2(t.state(), &model.latent(c(4)).unwrap());
    assert!(nearest_last < nearest_first);
    // Cold start: no outcome has been seen, so the expectation is persistence.
    assert_eq!(t.predictor, "persistence");
    assert_eq!(t.predicted_next, t.state());
    // First decision: the history repeats the only state there is.
    assert_eq!(t.history_len, 1);
    assert_eq!(&t.state_history[..LATENT_DIM], t.state());
    assert!(t.walk_control.is_some() && t.walk_surprise.is_some());
    let shadow = t.shadow.as_ref().expect("an active model with a goal rolls out");
    assert_eq!(shadow["horizon"], ROLLOUT_HORIZON);
    assert_eq!(shadow["evaluations"], 6 + 2 * 3 * 6);

    // The snapshot is registered before dispatch, so a callback can never
    // arrive ahead of it; until the command is delivered it is not executed.
    assert_eq!(engine.ledger_len(), 1);
    assert_eq!(engine.transition(id).unwrap().status, TransitionStatus::Decided);
    assert!(!engine.awaiting(id));
    engine.finish(pending, Delivery::Sent);
    assert_eq!(engine.transition(id).unwrap().status, TransitionStatus::Sent);

    // The next snapshots carry the earlier states, oldest first.
    let second = decide(&engine, 5, "search", Delivery::Sent);
    let third = decide(&engine, 6, "search", Delivery::Sent);
    let second = engine.transition(second).unwrap();
    let third = engine.transition(third).unwrap();
    assert_eq!(second.history_len, 2);
    assert_eq!(third.history_len, 3);
    assert_eq!(&third.state_history[..LATENT_DIM], t.state());
    assert_eq!(&third.state_history[LATENT_DIM..2 * LATENT_DIM], second.state());

    // A walk through nodes the model has never seen cannot be encoded.
    assert!(engine.capture(Uuid::new_v4(), "search", "alpha", &[70_001, 70_002], None, None).is_none());
    assert_eq!(engine.counters().decisions_unencodable, 1);
}

#[test]
fn outcome_produces_a_residual_against_the_persistence_baseline() {
    let (model, nodes) = structured();
    let engine = observing("alpha", &model);
    let id = decide(&engine, 0, "explore", Delivery::Sent);

    // The outcome reads like node b(0); the decision state was a(0).
    let resolution = engine.resolve(id, Some(nodes[1].embedding.as_slice()), Some(true));
    let expected = l2(&model.latent(a(0)).unwrap(), &model.latent(b(0)).unwrap());
    match resolution {
        Resolution::Resolved { revision, prediction_error, baseline_error } => {
            assert_eq!(revision, 1);
            assert!((prediction_error.unwrap() - expected).abs() < 1e-5);
            // Under persistence the prediction is the state, so both residuals agree.
            assert_eq!(prediction_error, baseline_error);
        }
        other => panic!("unexpected {other:?}"),
    }
    let t = engine.transition(id).unwrap();
    assert_eq!(t.status, TransitionStatus::Ready);
    assert_eq!(t.observed_next, Some(model.latent(b(0)).unwrap().to_vec()));
    assert!(t.observed_at.is_some() && t.sent_at.is_some());
    assert!(t.surprise.is_none(), "no calibration history yet");

    let diagnostics = engine.diagnostics();
    assert_eq!(diagnostics["residuals"]["n"], 1);
    assert_eq!(diagnostics["residuals"]["recent"][0]["correlation_id"], id.to_string());
    assert_eq!(diagnostics["actions"]["explore"]["encoded_outcomes"], 1);
    assert_eq!(diagnostics["actions"]["explore"]["successes"], 1);
    assert_eq!(diagnostics["transitions"]["by_status"]["ready"], 1);
}

#[test]
fn duplicate_and_corrected_outcomes_replace_evidence() {
    let (model, nodes) = structured();
    let engine = observing("alpha", &model);
    let id = decide(&engine, 0, "search", Delivery::Sent);

    let first = engine.resolve(id, Some(nodes[1].embedding.as_slice()), Some(true));
    let duplicate = engine.resolve(id, Some(nodes[1].embedding.as_slice()), Some(true));
    let (Resolution::Resolved { prediction_error: e1, .. }, Resolution::Resolved { revision, prediction_error: e2, .. }) =
        (first, duplicate)
    else {
        panic!("both callbacks resolve");
    };
    assert_eq!(revision, 2);
    assert_eq!(e1, e2, "a duplicate changes nothing");
    let diagnostics = engine.diagnostics();
    assert_eq!(diagnostics["residuals"]["n"], 1, "a duplicate is not a second sample");
    assert_eq!(diagnostics["actions"]["search"]["encoded_outcomes"], 1);
    assert_eq!(diagnostics["actions"]["search"]["scored"], 1);
    assert_eq!(diagnostics["actions"]["search"]["successes"], 1);
    let counters = engine.counters();
    assert_eq!((counters.outcomes_resolved, counters.outcomes_repeated), (1, 1));

    // A correction replaces the target and the success flag.
    let corrected = engine.resolve(id, Some(nodes[2].embedding.as_slice()), Some(false));
    let Resolution::Resolved { revision, prediction_error: e3, .. } = corrected else { panic!("resolves") };
    assert_eq!(revision, 3);
    assert_ne!(e3, e1);
    let t = engine.transition(id).unwrap();
    assert_eq!(t.observed_next, Some(model.latent(c(0)).unwrap().to_vec()));
    assert_eq!(t.success, Some(false));
    let diagnostics = engine.diagnostics();
    assert_eq!(diagnostics["residuals"]["n"], 1);
    assert_eq!(diagnostics["actions"]["search"]["encoded_outcomes"], 1);
    assert_eq!(diagnostics["actions"]["search"]["scored"], 1);
    assert_eq!(diagnostics["actions"]["search"]["successes"], 0);

    // `success: None` is unscored, never a failure.
    engine.resolve(id, Some(nodes[2].embedding.as_slice()), None);
    let diagnostics = engine.diagnostics();
    assert_eq!(diagnostics["actions"]["search"]["scored"], 0);
    assert_eq!(diagnostics["actions"]["search"]["encoded_outcomes"], 1);
}

#[test]
fn missing_unmatched_and_unusable_outcomes_are_handled() {
    let (model, nodes) = structured();
    let engine = observing("alpha", &model);

    // An id no snapshot carries resolves nothing.
    assert_eq!(engine.resolve(Uuid::new_v4(), Some(nodes[1].embedding.as_slice()), Some(true)), Resolution::Unmatched);
    assert_eq!(engine.counters().outcomes_unmatched, 1);

    // An outcome without an observation is recorded without a residual.
    let id = decide(&engine, 0, "journal", Delivery::Sent);
    let no_embedding = engine.resolve(id, None, Some(true));
    assert_eq!(no_embedding, Resolution::Resolved { revision: 1, prediction_error: None, baseline_error: None });
    let t = engine.transition(id).unwrap();
    assert_eq!(t.status, TransitionStatus::Observed);
    assert!(t.observed_next.is_none());

    // So are embeddings of the wrong width or with non-finite values.
    let wrong_width = vec![0.1f32; DIM + 1];
    let mut poisoned = nodes[1].embedding.clone();
    poisoned[0] = f32::NAN;
    for bad in [&wrong_width, &poisoned] {
        let r = engine.resolve(id, Some(bad.as_slice()), Some(true));
        assert!(matches!(r, Resolution::Resolved { prediction_error: None, .. }), "{r:?}");
    }
    assert_eq!(engine.counters().observations_missing, 3);
    assert_eq!(engine.diagnostics()["residuals"]["n"], 0);
    // The success flag is still counted; the missing observation is not a state change.
    assert_eq!(engine.diagnostics()["actions"]["journal"]["scored"], 1);
    assert_eq!(engine.diagnostics()["actions"]["journal"]["encoded_outcomes"], 0);

    // A later usable observation replaces the empty one.
    engine.resolve(id, Some(nodes[1].embedding.as_slice()), Some(true));
    assert_eq!(engine.transition(id).unwrap().status, TransitionStatus::Ready);
    assert_eq!(engine.diagnostics()["residuals"]["n"], 1);

    // An outcome the gate never sent a command for is ignored.
    let never_sent = Uuid::new_v4();
    assert!(engine.mark_sent(never_sent).is_none());
    assert!(!engine.awaiting(never_sent));
}

#[test]
fn only_executed_commands_become_learning_samples() {
    let (model, nodes) = structured();
    let engine = observing("alpha", &model);
    let observation = Some(nodes[1].embedding.as_slice());

    // Dropped, shadowed or failed: excluded, and an outcome cannot resolve it.
    let shadowed = decide(&engine, 0, "search", Delivery::NotExecuted);
    assert_eq!(engine.transition(shadowed).unwrap().status, TransitionStatus::Excluded);
    assert_eq!(engine.resolve(shadowed, observation, Some(true)), Resolution::NotSent);

    // Proposed: nothing until a human decides.
    let rejected = decide(&engine, 1, "search", Delivery::Queued);
    assert_eq!(engine.transition(rejected).unwrap().status, TransitionStatus::Decided);
    assert_eq!(engine.resolve(rejected, observation, Some(true)), Resolution::NotSent);
    assert_eq!(engine.mark_excluded(rejected).unwrap().status, TransitionStatus::Excluded);
    assert_eq!(engine.resolve(rejected, observation, Some(true)), Resolution::NotSent);
    assert!(engine.mark_sent(rejected).is_none(), "a rejected proposal cannot be sent");

    // Approved in time: executed, then resolvable.
    let approved = decide(&engine, 2, "search", Delivery::Queued);
    assert_eq!(engine.mark_sent(approved).unwrap().status, TransitionStatus::Sent);
    assert!(matches!(engine.resolve(approved, observation, Some(true)), Resolution::Resolved { revision: 1, .. }));

    // Approved long after the snapshot: the state it describes is gone.
    let stale = Uuid::new_v4();
    let pending = engine.capture(stale, "search", "alpha", &[a(3)], None, None).unwrap();
    engine.finish(pending, Delivery::Queued);
    {
        // Age the registered snapshot: the ledger's copy is the one that counts.
        let mut st = engine.lock();
        let mut aged = st.take(stale).unwrap();
        aged.decision_at -= STALE_SECS + 60.0;
        st.insert(aged);
    }
    assert_eq!(engine.mark_sent(stale).unwrap().status, TransitionStatus::Excluded);
    assert_eq!(engine.resolve(stale, observation, Some(true)), Resolution::NotSent);

    let counters = engine.counters();
    assert_eq!(counters.stale_excluded, 1);
    assert_eq!(counters.outcomes_not_sent, 4);
    assert_eq!(engine.diagnostics()["residuals"]["n"], 1, "one executed command, one sample");
}

#[test]
fn action_mean_is_learned_from_earlier_outcomes_only() {
    let (model, nodes) = structured();
    let engine = observing("alpha", &model);

    // "explore" from a(k) always ends at b(k): the same latent change every time.
    let mut last = Resolution::Unmatched;
    for i in 0..30 {
        let k = i % CHAINS;
        let id = decide(&engine, k, "explore", Delivery::Sent);
        let t = engine.transition(id).unwrap();
        // Below the evidence threshold the expectation stays at persistence.
        let expected = if i < ACTION_MIN_TRANSITIONS as usize { "persistence" } else { "action_mean" };
        assert_eq!(t.predictor, expected, "decision {i}");
        last = engine.resolve(id, Some(nodes[k * 3 + 1].embedding.as_slice()), Some(true));
    }
    let Resolution::Resolved { prediction_error: Some(model_error), baseline_error: Some(baseline_error), .. } = last
    else {
        panic!("resolved with a residual");
    };
    assert!(model_error < 0.7 * baseline_error, "model {model_error} baseline {baseline_error}");

    let diagnostics = engine.diagnostics();
    assert_eq!(diagnostics["residuals"]["n"], 30);
    assert!(diagnostics["residuals"]["skill_vs_persistence"].as_f64().unwrap() > 0.0);
    assert!(
        diagnostics["residuals"]["mean_prediction_error"].as_f64().unwrap()
            < diagnostics["residuals"]["mean_baseline_error"].as_f64().unwrap()
    );
    // Calibrated surprise exists once there is history, and stays in range.
    let surprise = diagnostics["residuals"]["recent"][0]["surprise"].as_f64().expect("calibrated");
    assert!((0.0..=1.0).contains(&surprise));

    // Another action has no evidence of its own and stays at persistence.
    let other = decide(&engine, 0, "journal", Delivery::Sent);
    assert_eq!(engine.transition(other).unwrap().predictor, "persistence");
}

// ── Isolation ──

#[test]
fn trajectory_observation_is_read_only_and_bound_to_one_projection() {
    let (model, nodes) = structured();
    let off = Engine::new(JepaMode::Off, "alpha");
    off.publish(model.clone());
    assert_eq!(off.trajectory_observation(), None);
    let engine = observing("alpha", &model);
    assert_eq!(engine.trajectory_observation(), None, "no decision yet");

    let first = decide(&engine, 0, "explore", Delivery::Sent);
    let one = engine.trajectory_observation().unwrap();
    assert_eq!((one.revision, one.states.len(), one.known_regions.len()), (model.revision(), 1, 0));
    // Persistence stands in for missing evidence; it is not a prediction.
    assert_eq!((one.predicted_next, one.resolved_surprise), (None, None));

    decide(&engine, 1, "explore", Delivery::Sent);
    decide(&engine, 2, "explore", Delivery::Queued);
    let three = engine.trajectory_observation().unwrap();
    let state = |k: usize| model.encode_path(&[a(k)]).unwrap();
    assert_eq!(three.states, [state(0), state(1), state(2)], "oldest first, current last");
    assert_eq!(three.known_regions, [state(1), state(0)], "earlier decisions, newest first");

    // A resolved outcome is an earlier prediction checked against an observation.
    engine.resolve(first, Some(nodes[1].embedding.as_slice()), Some(true));
    assert_eq!(engine.trajectory_observation().unwrap().resolved_surprise, engine.transition(first).unwrap().surprise);

    // Asking changes nothing.
    let (counters, ledger) = (engine.diagnostics(), engine.ledger_len());
    engine.trajectory_observation();
    assert_eq!((engine.diagnostics(), engine.ledger_len()), (counters, ledger));

    // A refit publishes another projection: the old trajectory is not comparable.
    let (other_nodes, other_edges) = synthetic_graph(8, CHAINS, DIM);
    let refit = Model::fit(&other_nodes, &other_edges, None);
    assert_ne!(refit.revision(), model.revision());
    engine.publish(refit);
    assert_eq!(engine.trajectory_observation(), None);
}

#[test]
fn refit_never_mixes_projection_revisions_into_trajectory_or_evidence() {
    let (model, nodes) = structured();
    let engine = observing("alpha", &model);

    // Revision 1: enough resolved outcomes for a learned action mean and a
    // calibrated surprise, then two more decisions (A and B).
    for i in 0..30 {
        let k = i % CHAINS;
        let id = decide(&engine, k, "explore", Delivery::Sent);
        engine.resolve(id, Some(nodes[k * 3 + 1].embedding.as_slice()), Some(true));
    }
    let first = decide(&engine, 0, "explore", Delivery::Sent);
    let second = decide(&engine, 1, "explore", Delivery::Sent);
    assert_eq!(engine.transition(second).unwrap().predictor, "action_mean");
    let before = engine.trajectory_observation().unwrap();
    assert_eq!(before.revision, model.revision());
    assert!(before.predicted_next.is_some() && before.resolved_surprise.is_some(), "revision 1 had evidence");

    // Revision 2 is published over a ledger that still holds revision 1.
    let (other_nodes, other_edges) = synthetic_graph(8, CHAINS, DIM);
    let refit = Model::fit(&other_nodes, &other_edges, None);
    assert_ne!(refit.revision(), model.revision());
    engine.publish(refit.clone());
    assert_eq!(engine.trajectory_observation(), None);
    assert_eq!(engine.diagnostics()["residuals"]["n"], 0, "revision 1 residuals calibrate nothing now");
    assert!(engine.diagnostics()["actions"].as_object().unwrap().is_empty(), "revision 1 action evidence is left behind");

    // C, D and E: each of the first three captures sees revision 2 only.
    let new = |k: usize| refit.encode_path(&[a(k)]).unwrap();
    let old: Vec<Latent> = (0..CHAINS).map(|k| model.encode_path(&[a(k)]).unwrap()).collect();
    let mut captured = Vec::new();
    for (n, k) in [2usize, 3, 4].into_iter().enumerate() {
        let id = decide(&engine, k, "explore", Delivery::Sent);
        captured.push(id);
        let t = engine.transition(id).unwrap();
        assert_eq!(t.model_revision, refit.revision());
        assert_eq!(t.predictor, "persistence", "capture {n}: no revision 1 action mean");
        assert_eq!(t.predicted_next.as_slice(), t.state(), "capture {n}: nothing was added to the state");
        assert_eq!(t.history_len as usize, n + 1, "capture {n}: only revision 2 predecessors count");
        let expected: Vec<Latent> = (2..=k).map(new).collect();
        for block in t.state_history.chunks_exact(LATENT_DIM) {
            assert!(expected.iter().any(|z| z.as_slice() == block), "capture {n}: stored history is revision 2");
        }

        let observation = engine.trajectory_observation().unwrap();
        assert_eq!(observation.revision, refit.revision());
        assert_eq!(observation.states, expected, "capture {n}");
        let regions: Vec<Latent> = (2..k).rev().map(new).collect();
        assert_eq!(observation.known_regions, regions, "capture {n}");
        for z in observation.states.iter().chain(&observation.known_regions) {
            assert!(!old.contains(z), "capture {n}: a revision 1 latent leaked");
        }
        assert_eq!((observation.predicted_next, observation.resolved_surprise), (None, None), "capture {n}");
    }

    // A late outcome for a revision 1 decision is recorded without a latent
    // and adds no evidence; a revision 2 outcome starts the evidence afresh.
    engine.resolve(first, Some(other_nodes[1].embedding.as_slice()), Some(true));
    assert_eq!(engine.transition(first).unwrap().status, TransitionStatus::Observed);
    assert_eq!(engine.diagnostics()["residuals"]["n"], 0);
    engine.resolve(captured[0], Some(other_nodes[2 * 3 + 1].embedding.as_slice()), Some(true));
    assert_eq!(engine.diagnostics()["residuals"]["n"], 1);
    assert_eq!(engine.transition(captured[0]).unwrap().surprise, None, "thirty revision 1 residuals do not calibrate it");
    assert_eq!(engine.trajectory_observation().unwrap().resolved_surprise, None);
}

#[test]
fn trajectory_reports_a_calibrated_surprise_and_breaks_ties_by_correlation_id() {
    let (model, nodes) = structured();
    let engine = observing("alpha", &model);

    // Eight ordinary outcomes ("explore" from a(k) ends at b(k)): residuals,
    // but nothing to calibrate against yet.
    for k in 0..CALIBRATION_MIN {
        let id = decide(&engine, k, "explore", Delivery::Sent);
        engine.resolve(id, Some(nodes[k * 3 + 1].embedding.as_slice()), Some(true));
        assert_eq!(engine.transition(id).unwrap().surprise, None, "outcome {k}");
        assert_eq!(engine.trajectory_observation().unwrap().resolved_surprise, None, "outcome {k}");
    }
    // The ninth ends somewhere else entirely: calibrated against eight
    // residuals of the same revision, and clearly not zero.
    let odd = decide(&engine, CALIBRATION_MIN, "explore", Delivery::Sent);
    let far: Vec<f32> = nodes[CALIBRATION_MIN * 3 + 1].embedding.iter().map(|x| -6.0 * x).collect();
    engine.resolve(odd, Some(far.as_slice()), Some(true));
    let resolved = engine.transition(odd).unwrap();
    let surprise = resolved.surprise.expect("calibrated");
    assert!(surprise > 0.0 && surprise <= 1.0, "{surprise} for error {:?}", resolved.prediction_error);
    assert_eq!(engine.trajectory_observation().unwrap().resolved_surprise, Some(surprise));

    // Two outcomes observed at the same instant: the higher correlation id is
    // the later one, whatever order the map yields them in.
    let ordinary = decide(&engine, 0, "explore", Delivery::Sent);
    engine.resolve(ordinary, Some(nodes[1].embedding.as_slice()), Some(true));
    let (low, high) = (odd.min(ordinary), odd.max(ordinary));
    for (low_surprise, high_surprise) in [(0.25, 0.75), (0.75, 0.25)] {
        {
            let mut st = engine.lock();
            for (id, value) in [(low, low_surprise), (high, high_surprise)] {
                let mut t = st.take(id).unwrap();
                t.observed_at = Some(4_000_000_000.0);
                t.surprise = Some(value);
                st.insert(t);
            }
        }
        for _ in 0..8 {
            assert_eq!(engine.trajectory_observation().unwrap().resolved_surprise, Some(high_surprise));
        }
    }
}

#[test]
fn personas_and_graphs_stay_isolated() {
    let (first_nodes, first_edges) = synthetic_graph(7, CHAINS, DIM);
    let (second_nodes, second_edges) = synthetic_graph(8, CHAINS, DIM);
    let first_model = Model::fit(&first_nodes, &first_edges, None);
    let second_model = Model::fit(&second_nodes, &second_edges, None);
    assert_ne!(first_model.latent(a(0)), second_model.latent(a(0)), "each graph has its own encoder");

    let first = observing("first", &first_model);
    let second = observing("second", &second_model);
    let first_store = Arc::new(Recording(StdMutex::new(Vec::new())));
    first.attach_store(first_store.clone());

    // The same correlation id in both namespaces is two independent snapshots.
    let id = Uuid::new_v4();
    for engine in [&first, &second] {
        let pending = engine.capture(id, "search", "alpha", &[a(0)], None, None).unwrap();
        engine.finish(pending, Delivery::Sent);
    }
    assert!(matches!(
        first.resolve(id, Some(first_nodes[1].embedding.as_slice()), Some(true)),
        Resolution::Resolved { revision: 1, .. }
    ));

    assert_eq!(first.transition(id).unwrap().status, TransitionStatus::Ready);
    let untouched = second.transition(id).unwrap();
    assert_eq!(untouched.status, TransitionStatus::Sent);
    assert_eq!(untouched.persona_key, "second");
    assert_eq!(untouched.outcome_revision, 0);
    assert_eq!(second.diagnostics()["residuals"]["n"], 0);
    assert!(second.diagnostics()["actions"].as_object().unwrap().is_empty());
    assert_eq!(second.counters().outcomes_resolved, 0);

    // One namespace's stored history cannot be loaded into another.
    let rows = first_store.0.lock().unwrap().clone();
    assert!(rows.iter().all(|t| t.persona_key == "first"));
    let empty = Engine::new(JepaMode::Observe, "second");
    empty.publish(second_model.clone());
    assert_eq!(empty.restore(rows), 0);
    assert_eq!(empty.ledger_len(), 0);
}

// ── Storage ──

#[test]
fn every_lifecycle_step_is_persisted_and_restore_does_not_replay() {
    let (model, nodes) = structured();
    let engine = observing("alpha", &model);
    let store = Arc::new(Recording(StdMutex::new(Vec::new())));
    engine.attach_store(store.clone());

    let ready = decide(&engine, 0, "search", Delivery::Sent);
    engine.resolve(ready, Some(nodes[1].embedding.as_slice()), Some(true));
    let pending = decide(&engine, 1, "search", Delivery::Sent);
    let proposed = decide(&engine, 2, "journal", Delivery::Queued);
    engine.mark_sent(proposed);
    let excluded = decide(&engine, 3, "explore", Delivery::NotExecuted);

    let saved = store.0.lock().unwrap().clone();
    let statuses: Vec<(Uuid, TransitionStatus)> = saved.iter().map(|t| (t.correlation_id, t.status)).collect();
    assert_eq!(
        statuses,
        vec![
            (ready, TransitionStatus::Sent),
            (ready, TransitionStatus::Ready),
            (pending, TransitionStatus::Sent),
            (proposed, TransitionStatus::Decided),
            (proposed, TransitionStatus::Sent),
            (excluded, TransitionStatus::Excluded),
        ]
    );
    assert!(saved.iter().all(|t| t.well_formed()));

    // A restart: the latest row of each snapshot, oldest first.
    let mut latest: Vec<Transition> = Vec::new();
    for t in saved {
        latest.retain(|x| x.correlation_id != t.correlation_id);
        latest.push(t);
    }
    let restarted = observing("alpha", &model);
    assert_eq!(restarted.restore(latest.clone()), 4);
    assert_eq!(restarted.restore(latest), 0, "restoring twice adds nothing");
    assert_eq!(restarted.ledger_len(), 4);
    assert_eq!(restarted.diagnostics()["residuals"]["n"], 1);
    let counters = restarted.counters();
    assert_eq!(counters.restored, 4);
    assert_eq!(counters.outcomes_resolved, 0, "restored outcomes are not replayed");
    assert_eq!(counters.decisions_captured, 0);

    // A snapshot sent before the restart still resolves after it.
    assert!(restarted.awaiting(pending));
    assert!(matches!(
        restarted.resolve(pending, Some(nodes[4].embedding.as_slice()), Some(true)),
        Resolution::Resolved { revision: 1, .. }
    ));
    assert_eq!(restarted.diagnostics()["residuals"]["n"], 2);

    // Rows of another encoder revision are not comparable and are left out.
    let (other_nodes, other_edges) = synthetic_graph(9, CHAINS, DIM);
    let refs: Vec<&[f32]> = other_nodes.iter().map(|n| n.embedding.as_slice()).collect();
    let other_projection = Projection::fit(&refs, model.revision() + 1).unwrap();
    let other_model = Model::fit(&other_nodes, &other_edges, Some(other_projection));
    let other = observing("alpha", &other_model);
    assert_eq!(other.restore(store.0.lock().unwrap().clone()), 0);
}

#[test]
fn storage_failure_changes_nothing_but_a_counter() {
    let (model, nodes) = structured();
    let healthy = observing("alpha", &model);
    let failing = observing("alpha", &model);
    failing.attach_store(Arc::new(Exploding));

    let mut outcomes = Vec::new();
    for engine in [&healthy, &failing] {
        let id = Uuid::new_v4();
        let pending = engine.capture(id, "search", "alpha", &[a(0)], None, None).unwrap();
        let sent = engine.finish(pending, Delivery::Sent);
        let resolution = engine.resolve(id, Some(nodes[1].embedding.as_slice()), Some(true));
        outcomes.push((sent.status, sent.predicted_next, resolution, engine.transition(id).unwrap().status));
    }
    assert_eq!(outcomes[0], outcomes[1], "a broken store must not change any result");
    assert_eq!(healthy.counters().storage_failures, 0);
    assert_eq!(failing.counters().storage_failures, 2);
    assert_eq!(failing.diagnostics()["residuals"]["n"], 1);
}

// ── Asynchronous outcome resolution ──

async fn until(mut done: impl FnMut() -> bool) {
    for _ in 0..400 {
        if done() {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    panic!("condition not reached in time");
}

#[tokio::test]
async fn outcome_text_is_embedded_off_the_callers_path() {
    let (model, nodes) = structured();
    let engine = Arc::new(observing("alpha", &model));
    let observation = nodes[1].embedding.clone();
    let seen = Arc::new(StdMutex::new(Vec::<String>::new()));
    let seen_by_embedder = seen.clone();
    engine.set_embedder(Arc::new(move |text: &str| {
        seen_by_embedder.lock().unwrap().push(text.to_string());
        Some(observation.clone())
    }));

    let id = decide(&engine, 0, "search", Delivery::Sent);
    engine.resolve_text(id, "found three sources\nprefer primary ones".into(), Some(true));
    until(|| engine.transition(id).unwrap().status == TransitionStatus::Ready).await;
    assert_eq!(*seen.lock().unwrap(), vec!["found three sources\nprefer primary ones".to_string()]);

    // A blank outcome has nothing to embed: recorded at once, without a residual.
    let blank = decide(&engine, 1, "search", Delivery::Sent);
    engine.resolve_text(blank, "   ".into(), None);
    assert_eq!(engine.transition(blank).unwrap().status, TransitionStatus::Observed);

    // No snapshot: counted, and the embedder is never asked.
    engine.resolve_text(Uuid::new_v4(), "orphan".into(), Some(true));
    assert_eq!(engine.counters().outcomes_unmatched, 1);
    assert_eq!(seen.lock().unwrap().len(), 1);

    // An embedder that fails degrades to "no observation".
    engine.set_embedder(Arc::new(|_text: &str| -> Option<Vec<f32>> { None }));
    let failed = decide(&engine, 2, "search", Delivery::Sent);
    engine.resolve_text(failed, "unreadable".into(), Some(false));
    until(|| engine.transition(failed).unwrap().status == TransitionStatus::Observed).await;
    assert_eq!(engine.transition(failed).unwrap().success, Some(false));
}

// ── Callback ordering ──

/// An embedder whose calls block until the test opens the gate (by sending,
/// or by dropping the sender). Reports how many calls have entered.
fn gated_embedder(
    answers: Vec<(&'static str, Vec<f32>)>,
) -> (Embedder, std::sync::mpsc::Sender<()>, Arc<AtomicUsize>) {
    let (open, gate) = std::sync::mpsc::channel::<()>();
    let gate = StdMutex::new(gate);
    let entered = Arc::new(AtomicUsize::new(0));
    let counter = entered.clone();
    let embedder: Embedder = Arc::new(move |text: &str| {
        counter.fetch_add(1, Ordering::SeqCst);
        if text.starts_with("original") {
            // Blocks until the gate opens; a dropped sender opens it for good.
            let _ = gate.lock().unwrap().recv();
        }
        answers.iter().find(|(prefix, _)| text.starts_with(prefix)).map(|(_, e)| e.clone())
    });
    (embedder, open, entered)
}

async fn eventually(what: &str, mut done: impl FnMut() -> bool) {
    for _ in 0..2000 {
        if done() {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    panic!("not reached in time: {what}");
}

#[tokio::test]
async fn slow_original_embedding_cannot_overwrite_a_later_correction() {
    let (model, nodes) = structured();
    let engine = Arc::new(observing("alpha", &model));
    let (embedder, open, entered) =
        gated_embedder(vec![("original", nodes[1].embedding.clone()), ("corrected", nodes[2].embedding.clone())]);
    engine.set_embedder(embedder);
    let id = decide(&engine, 0, "search", Delivery::Sent);

    // The original callback reports success; its embedding is slow.
    engine.resolve_text(id, "original: it worked".into(), Some(true));
    eventually("the original embedding is running", || entered.load(Ordering::SeqCst) == 1).await;
    // A correction arrives while it is still running.
    engine.resolve_text(id, "corrected: it did not".into(), Some(false));
    assert_eq!(engine.transition(id).unwrap().status, TransitionStatus::Sent, "nothing is applied yet");

    // The slow one finishes first; it is stale and must change nothing.
    open.send(()).unwrap();
    eventually("the correction is applied", || engine.transition(id).unwrap().outcome_revision == 2).await;
    eventually("the stale callback is dropped", || engine.counters().outcomes_superseded == 1).await;

    let t = engine.transition(id).unwrap();
    assert_eq!(t.success, Some(false), "the latest authoritative callback wins");
    assert_eq!(t.status, TransitionStatus::Ready);
    assert_eq!(t.observed_next, Some(model.latent(c(0)).unwrap().to_vec()));
    assert_eq!(t.outcome_revision, 2);
    let diagnostics = engine.diagnostics();
    assert_eq!(diagnostics["actions"]["search"]["successes"], 0, "JEPA must not learn the reversed outcome");
    assert_eq!(diagnostics["actions"]["search"]["scored"], 1);
    assert_eq!(diagnostics["residuals"]["n"], 1);
    let counters = engine.counters();
    assert_eq!((counters.outcomes_resolved, counters.outcomes_repeated), (1, 0));
}

#[tokio::test]
async fn correction_at_saturation_is_not_overwritten_by_older_embeddings() {
    let (model, nodes) = structured();
    let engine = Arc::new(observing("alpha", &model));
    let (embedder, open, entered) = gated_embedder(vec![("original", nodes[1].embedding.clone())]);
    engine.set_embedder(embedder);
    // Fill every in-flight slot: the original callback of one snapshot is
    // being embedded (slowly), the callbacks of seven others wait behind it.
    let ids: Vec<Uuid> = (0..MAX_IN_FLIGHT).map(|k| decide(&engine, k, "search", Delivery::Sent)).collect();
    let id = ids[0];
    for (i, other) in ids.iter().enumerate() {
        engine.resolve_text(*other, format!("original {i}"), Some(true));
    }
    eventually("the original embedding is running", || entered.load(Ordering::SeqCst) == 1).await;
    assert!(ids.iter().all(|i| engine.transition(*i).unwrap().status == TransitionStatus::Sent));

    // Saturated: the correction is recorded at once, without an observation,
    // under the next revision. It does not bypass the ordering.
    engine.resolve_text(id, "corrected: it failed".into(), Some(false));
    let corrected = engine.transition(id).unwrap();
    assert_eq!(corrected.status, TransitionStatus::Observed);
    assert_eq!(corrected.success, Some(false));
    assert_eq!(corrected.outcome_revision, 2);
    assert_eq!(entered.load(Ordering::SeqCst), 1, "the correction was not embedded");

    // The original embedding now completes, after the correction.
    drop(open);
    eventually("the stale original is dropped", || engine.counters().outcomes_superseded == 1).await;
    eventually("the other snapshots resolve", || {
        ids[1..].iter().all(|i| engine.transition(*i).unwrap().status == TransitionStatus::Ready)
    })
    .await;
    let t = engine.transition(id).unwrap();
    assert_eq!(t.success, Some(false), "an older embedding overwrote the correction");
    assert_eq!(t.status, TransitionStatus::Observed);
    assert_eq!(t.outcome_revision, 2, "a stale callback must not take a higher revision");
    assert_eq!(t.lifecycle_revision, corrected.lifecycle_revision, "the stale callback changed nothing");
    let diagnostics = engine.diagnostics();
    assert_eq!(diagnostics["actions"]["search"]["successes"], MAX_IN_FLIGHT as u64 - 1);
    assert_eq!(diagnostics["actions"]["search"]["scored"], MAX_IN_FLIGHT as u64);
    assert_eq!(diagnostics["residuals"]["n"], MAX_IN_FLIGHT as u64 - 1);

    // The slots are free again and a later callback resolves normally.
    engine.set_embedder(Arc::new({
        let observation = nodes[2].embedding.clone();
        move |_text: &str| Some(observation.clone())
    }));
    engine.resolve_text(id, "final".into(), Some(true));
    eventually("a later callback still resolves", || engine.transition(id).unwrap().status == TransitionStatus::Ready).await;
    assert_eq!(engine.transition(id).unwrap().outcome_revision, 3);
}

#[test]
fn lifecycle_revisions_only_grow_and_stale_tickets_are_refused() {
    let (model, nodes) = structured();
    let engine = observing("alpha", &model);
    let store = Arc::new(Recording(StdMutex::new(Vec::new())));
    engine.attach_store(store.clone());

    let direct = decide(&engine, 0, "search", Delivery::Sent);
    engine.resolve(direct, Some(nodes[1].embedding.as_slice()), Some(true));
    engine.resolve(direct, Some(nodes[2].embedding.as_slice()), Some(false));
    let proposed = decide(&engine, 1, "journal", Delivery::Queued);
    engine.mark_sent(proposed);
    let rejected = decide(&engine, 2, "explore", Delivery::Queued);
    engine.mark_excluded(rejected);

    // Every change of a snapshot is one step forward, including decided → sent.
    let saved = store.0.lock().unwrap().clone();
    let steps = |id: Uuid| -> Vec<(TransitionStatus, i64)> {
        saved.iter().filter(|t| t.correlation_id == id).map(|t| (t.status, t.lifecycle_revision)).collect()
    };
    assert_eq!(
        steps(direct),
        vec![(TransitionStatus::Sent, 1), (TransitionStatus::Ready, 2), (TransitionStatus::Ready, 3)]
    );
    assert_eq!(steps(proposed), vec![(TransitionStatus::Decided, 1), (TransitionStatus::Sent, 2)]);
    assert_eq!(steps(rejected), vec![(TransitionStatus::Decided, 1), (TransitionStatus::Excluded, 2)]);
    assert!(saved.iter().all(|t| t.well_formed()));

    // Two callbacks issued in order; the older one is applied last and refused.
    let older = engine.issue(direct, None).unwrap();
    let newer = engine.issue(direct, None).unwrap();
    assert_eq!((older, newer), (3, 4));
    assert!(matches!(
        engine.apply(direct, newer, Some(nodes[1].embedding.as_slice()), Some(true), None),
        Resolution::Resolved { revision: 4, .. }
    ));
    assert_eq!(engine.apply(direct, older, Some(nodes[2].embedding.as_slice()), Some(false), None), Resolution::Superseded);
    let t = engine.transition(direct).unwrap();
    assert_eq!((t.outcome_revision, t.success), (4, Some(true)));
    assert_eq!(t.observed_next, Some(model.latent(b(0)).unwrap().to_vec()));
    assert_eq!(store.0.lock().unwrap().len(), saved.len() + 1, "a refused callback writes nothing");
}

// ── Boot, restore and the evidence window ──

#[test]
fn decisions_during_boot_are_neither_lost_silently_nor_reordered() {
    let (model, nodes) = structured();

    // An earlier process left three snapshots behind.
    let earlier = observing("alpha", &model);
    let earlier_store = Arc::new(Recording(StdMutex::new(Vec::new())));
    earlier.attach_store(earlier_store.clone());
    let old: Vec<Uuid> = (0..3).map(|k| decide(&earlier, k, "search", Delivery::Sent)).collect();
    earlier.resolve(old[0], Some(nodes[1].embedding.as_slice()), Some(true));
    let rows: Vec<Transition> = old.iter().map(|id| earlier.transition(*id).unwrap()).collect();

    // This process is still fitting and restoring: the model is not published.
    let engine = Engine::new(JepaMode::Observe, "alpha");
    let store = Arc::new(Recording(StdMutex::new(Vec::new())));
    assert!(engine.capture(Uuid::new_v4(), "search", "alpha", &[a(5)], None, None).is_none());
    assert!(engine.observe_walk(&[a(0), b(0)]).is_none());
    assert_eq!(engine.counters().decisions_before_ready, 1, "a decision that cannot be recorded is counted");
    assert_eq!(engine.counters().decisions_captured, 0);
    assert_eq!(engine.ledger_len(), 0);
    assert_eq!(engine.diagnostics()["durability"], "memory");

    // Boot: history first, then storage, then the model.
    assert_eq!(engine.boot(model.clone(), rows.clone(), Some(store.clone())), 3);
    assert!(engine.model().is_fitted());
    assert_eq!(engine.diagnostics()["durability"], "durable");
    assert!(store.0.lock().unwrap().is_empty(), "restoring writes nothing");

    // The first decision after boot is persisted, and sees the restored
    // snapshots as its past, in their own order.
    let live = decide(&engine, 5, "search", Delivery::Sent);
    let live = engine.transition(live).unwrap();
    assert_eq!(store.0.lock().unwrap().len(), 1, "no decision is captured without being persisted");
    assert_eq!(live.history_len, 3);
    assert_eq!(&live.state_history[..LATENT_DIM], rows[1].state());
    assert_eq!(&live.state_history[LATENT_DIM..2 * LATENT_DIM], rows[2].state());
    assert!(rows.iter().all(|r| r.decision_at < live.decision_at));

    // Rows restored late (older than what is already there) take their place
    // in decision order; they never become "the most recent decision".
    let late = Engine::new(JepaMode::Observe, "alpha");
    late.publish(model.clone());
    let first = decide(&late, 6, "search", Delivery::Sent);
    let second = decide(&late, 7, "search", Delivery::Sent);
    // The stored rows are much older than anything this process decided.
    let mut aged = rows.clone();
    for row in aged.iter_mut() {
        row.decision_at -= 3600.0;
    }
    assert_eq!(late.restore(aged), 3);
    let next = decide(&late, 8, "search", Delivery::Sent);
    let next = late.transition(next).unwrap();
    assert_eq!(&next.state_history[..LATENT_DIM], late.transition(first).unwrap().state());
    assert_eq!(&next.state_history[LATENT_DIM..2 * LATENT_DIM], late.transition(second).unwrap().state());
    assert_eq!(late.diagnostics()["residuals"]["n"], 1, "restored evidence still counts");
}

/// What a predictor would say next, and the statistics behind it.
fn fingerprint(engine: &Engine) -> (serde_json::Value, Vec<(String, Vec<f32>)>) {
    let diagnostics = engine.diagnostics();
    let statistics = serde_json::json!({
        "actions": diagnostics["actions"],
        "residuals": diagnostics["residuals"],
        "window": diagnostics["motor"]["evidence_window"],
        "by_status": diagnostics["transitions"]["by_status"],
    });
    let mut predictions = Vec::new();
    for action in ["search", "explore", "journal"] {
        let pending = engine.capture(Uuid::new_v4(), action, "alpha", &[a(3), b(3)], None, None).unwrap();
        let t = pending.transition();
        predictions.push((t.predictor.clone(), t.predicted_next.clone()));
        predictions.push(("history".into(), t.state_history.clone()));
    }
    (statistics, predictions)
}

#[test]
fn evidence_window_is_bounded_and_reproduced_exactly_after_restart() {
    let (model, nodes) = structured();
    let engine = observing("alpha", &model);
    let store = Arc::new(Recording(StdMutex::new(Vec::new())));
    engine.attach_store(store.clone());

    // More executed decisions than the window holds, with enough exclusions
    // in between to overflow their own window too, and corrections throughout.
    let executed = LEDGER_CAP + 260;
    let mut ids = Vec::with_capacity(executed);
    let mut excluded = 0;
    for i in 0..executed {
        let k = i % CHAINS;
        let action = if i % 3 == 0 { "explore" } else { "search" };
        let id = decide(&engine, k, action, Delivery::Sent);
        ids.push(id);
        let target = if action == "explore" { k * 3 + 1 } else { k * 3 + 2 };
        let success = match i % 5 {
            0 => None,
            1 | 2 => Some(false),
            _ => Some(true),
        };
        if i % 11 != 0 {
            engine.resolve(id, Some(nodes[target].embedding.as_slice()), success);
        }
        if i % 3 != 1 {
            decide(&engine, k, "journal", if i % 2 == 0 { Delivery::NotExecuted } else { Delivery::Queued });
            excluded += 1;
        }
        // A correction of a recent outcome: another target, the flag reversed.
        if i % 17 == 0 && i >= 4 {
            let earlier = ids[i - 4];
            engine.resolve(earlier, Some(nodes[k * 3].embedding.as_slice()), Some(i % 2 == 0));
        }
    }
    assert!(excluded > PENDING_CAP, "the exclusions overflow their window: {excluded}");

    // Both windows are bounded, and exclusions cost no executed sample.
    let diagnostics = engine.diagnostics();
    assert_eq!(diagnostics["motor"]["evidence_window"]["executed"], LEDGER_CAP);
    assert_eq!(diagnostics["motor"]["evidence_window"]["pending"], PENDING_CAP);
    assert_eq!(engine.ledger_len(), LEDGER_CAP + PENDING_CAP);
    assert_eq!(engine.counters().evicted as usize, (executed - LEDGER_CAP) + (excluded - PENDING_CAP));
    // The statistics cover the window and nothing older.
    let scored_or_encoded: u64 = diagnostics["actions"]
        .as_object()
        .unwrap()
        .values()
        .map(|a| a["encoded_outcomes"].as_u64().unwrap())
        .sum();
    let in_window = ids[executed - LEDGER_CAP..]
        .iter()
        .filter(|id| engine.transition(**id).unwrap().status == TransitionStatus::Ready)
        .count() as u64;
    assert_eq!(scored_or_encoded, in_window, "evicted evidence must leave the statistics");
    // An evicted snapshot is gone: a late correction for it changes nothing.
    assert!(engine.transition(ids[0]).is_none());
    let before = engine.diagnostics()["actions"].clone();
    assert_eq!(engine.resolve(ids[0], Some(nodes[5].embedding.as_slice()), Some(true)), Resolution::Unmatched);
    assert_eq!(engine.diagnostics()["actions"], before);

    // Restart from the durable history: the latest row of every snapshot ever
    // written, in no particular order.
    let mut latest: HashMap<Uuid, Transition> = HashMap::new();
    for t in store.0.lock().unwrap().iter() {
        let newer = latest.get(&t.correlation_id).is_none_or(|old| old.lifecycle_revision < t.lifecycle_revision);
        if newer {
            latest.insert(t.correlation_id, t.clone());
        }
    }
    assert_eq!(latest.len(), executed + excluded);
    let mut rows: Vec<Transition> = latest.into_values().collect();
    rows.sort_by_key(|t| t.correlation_id);
    let restarted = Engine::new(JepaMode::Observe, "alpha");
    assert_eq!(restarted.boot(model.clone(), rows, None), executed + excluded);

    let (live_statistics, live_predictions) = fingerprint(&engine);
    let (restarted_statistics, restarted_predictions) = fingerprint(&restarted);
    assert_eq!(restarted_statistics, live_statistics, "a restart must reproduce the action statistics");
    assert_eq!(restarted_predictions, live_predictions, "a restart must reproduce the predictions");
    assert!(live_predictions.iter().any(|(rule, _)| rule == "action_mean"));
    assert_eq!(restarted.ledger_len(), engine.ledger_len());
}

// ── Isolation of the reactor ──

#[tokio::test]
async fn slow_embedder_never_stalls_the_reactor_or_the_callers() {
    const SLOW: std::time::Duration = std::time::Duration::from_millis(300);
    let (model, nodes) = structured();
    let engine = Arc::new(observing("alpha", &model));
    let observation = nodes[1].embedding.clone();
    engine.set_embedder(Arc::new(move |_text: &str| {
        std::thread::sleep(SLOW);
        Some(observation.clone())
    }));

    // A foreground task on the same (single-threaded) reactor: its longest
    // pause is how long anything kept the reactor busy.
    let longest = Arc::new(AtomicUsize::new(0));
    let beat = longest.clone();
    let heartbeat = tokio::spawn(async move {
        let mut last = std::time::Instant::now();
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            let now = std::time::Instant::now();
            beat.fetch_max((now - last).as_millis() as usize, Ordering::SeqCst);
            last = now;
        }
    });

    // More outcomes than may be in flight at once.
    let ids: Vec<Uuid> = (0..MAX_IN_FLIGHT + 4).map(|k| decide(&engine, k, "search", Delivery::Sent)).collect();
    let mut slowest_call = std::time::Duration::ZERO;
    for id in &ids {
        let started = std::time::Instant::now();
        engine.resolve_text(*id, "a long outcome".into(), Some(true));
        slowest_call = slowest_call.max(started.elapsed());
    }
    assert!(slowest_call < SLOW / 3, "the callback path waited on the embedder: {slowest_call:?}");
    // Past the bound the outcome is recorded at once, without an observation.
    let immediate = ids.iter().filter(|id| engine.transition(**id).unwrap().status == TransitionStatus::Observed).count();
    assert_eq!(immediate, 4);

    eventually("every embedded outcome resolves", || {
        ids.iter().filter(|id| engine.transition(**id).unwrap().status == TransitionStatus::Ready).count() == MAX_IN_FLIGHT
    })
    .await;
    heartbeat.abort();
    let pause = longest.load(Ordering::SeqCst);
    assert!(pause < SLOW.as_millis() as usize * 2 / 3, "the reactor was held for {pause} ms by a {SLOW:?} embedding");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_dispatch_hooks_stay_bounded_and_lose_nothing() {
    const TASKS: usize = 32;
    const DECISIONS: usize = 16;
    let (model, _) = structured();
    let engine = Arc::new(observing("alpha", &model));
    let store = Arc::new(Recording(StdMutex::new(Vec::new())));
    engine.attach_store(store.clone());

    let mut tasks = Vec::new();
    for task in 0..TASKS {
        let engine = engine.clone();
        tasks.push(tokio::spawn(async move {
            let mut slowest = std::time::Duration::ZERO;
            for i in 0..DECISIONS {
                let started = std::time::Instant::now();
                let k = (task + i) % CHAINS;
                let id = Uuid::new_v4();
                engine.observe_walk(&[a(k), b(k), c(k)]);
                let pending = engine.capture(id, "search", "alpha", &[a(k), b(k)], Some([0.0, 0.5, 1.0]), Some("gamma"));
                engine.finish(pending.expect("captured"), Delivery::Sent);
                slowest = slowest.max(started.elapsed());
                tokio::task::yield_now().await;
            }
            slowest
        }));
    }
    let mut slowest = std::time::Duration::ZERO;
    for task in tasks {
        slowest = slowest.max(task.await.unwrap());
    }
    // The hook is a bounded computation plus a non-blocking hand-off: far
    // below anything that could make a walk miss its admission slot.
    assert!(slowest < std::time::Duration::from_millis(250), "slowest dispatch hook took {slowest:?}");
    assert_eq!(engine.ledger_len(), TASKS * DECISIONS);
    assert_eq!(engine.counters().decisions_captured as usize, TASKS * DECISIONS);
    let saved = store.0.lock().unwrap();
    assert_eq!(saved.len(), TASKS * DECISIONS, "every snapshot was handed to the store exactly once");
    // Decision times are unique, so the window order is total.
    let times: HashSet<u64> = saved.iter().map(|t| micros(t.decision_at)).collect();
    assert_eq!(times.len(), TASKS * DECISIONS);
}

// ── Ownership ──

#[test]
fn graph_scope_names_what_a_model_was_trained_on() {
    assert_eq!(GraphScope::from_env_value(None), GraphScope::default());
    assert_eq!(GraphScope::from_env_value(Some("  ")), GraphScope { persona: None });
    assert_eq!(GraphScope::from_env_value(Some(" first ")).persona.as_deref(), Some("first"));
    assert_eq!(GraphScope::default().label(), "all");
    assert_ne!(
        GraphScope::from_env_value(Some("first")).label(),
        GraphScope::from_env_value(Some("second")).label()
    );

    // A model is identified by the content of its encoder, not by when it was fitted.
    let (first_nodes, first_edges) = synthetic_graph(7, CHAINS, DIM);
    let (second_nodes, second_edges) = synthetic_graph(8, CHAINS, DIM);
    let first = Model::fit(&first_nodes, &first_edges, None);
    let again = Model::fit(&first_nodes, &first_edges, None);
    let second = Model::fit(&second_nodes, &second_edges, None);
    assert!(first.revision() > 0);
    assert_eq!(first.revision(), again.revision(), "the same graph gives the same encoder identity");
    assert_ne!(first.revision(), second.revision(), "two fits made in the same second must not collide");
    assert_eq!(first.revision(), first.projection().unwrap().fingerprint());
}

// ── Numerical safety ──

#[test]
fn extreme_finite_vectors_and_zero_basis_checkpoints_fall_back_safely() {
    let (model, nodes) = structured();
    let p = model.projection().unwrap();

    // A checkpoint whose basis is all zero cannot claim a rank, and one
    // whose rows are not unit vectors is not a projection.
    let zero = vec![0.0f32; LATENT_DIM * DIM];
    assert!(Projection::from_parts(DIM, 3, 1, 60, p.mean().to_vec(), zero).is_none());
    let scaled: Vec<f32> = p.basis().iter().map(|v| v * 3.0).collect();
    assert!(Projection::from_parts(DIM, p.rank(), 1, 60, p.mean().to_vec(), scaled).is_none());
    assert!(Projection::from_parts(DIM, p.rank() - 1, 1, 60, p.mean().to_vec(), p.basis().to_vec()).is_none());
    assert!(Projection::from_parts(DIM, p.rank(), 1, 60, p.mean().to_vec(), p.basis().to_vec()).is_some());

    // The helpers do not overflow on large finite input.
    let huge = vec![f32::MAX / 2.0; DIM];
    let opposite = vec![-f32::MAX / 2.0; DIM];
    assert!(cosine(&huge, &huge).is_finite());
    assert!((cosine(&huge, &huge) - 1.0).abs() < 1e-4);
    assert!((cosine(&huge, &opposite) + 1.0).abs() < 1e-4);

    // An extreme observation either projects to something finite or not at all.
    for extreme in [&huge, &opposite] {
        if let Some(z) = model.project(extreme) {
            assert!(z.iter().all(|v| v.is_finite()));
        }
    }
    // Whatever it projects to, the outcome never carries a non-finite residual.
    let engine = observing("alpha", &model);
    let id = decide(&engine, 0, "search", Delivery::Sent);
    for extreme in [&huge, &opposite] {
        match engine.resolve(id, Some(extreme.as_slice()), Some(true)) {
            Resolution::Resolved { prediction_error, baseline_error, .. } => {
                assert!(prediction_error.is_none_or(|e| e.is_finite()));
                assert!(baseline_error.is_none_or(|e| e.is_finite()));
            }
            other => panic!("unexpected {other:?}"),
        }
        let t = engine.transition(id).unwrap();
        assert!(t.well_formed(), "{t:?}");
        assert!(engine.diagnostics()["residuals"]["mean_prediction_error"].as_f64().is_none_or(|e| e.is_finite()));
    }

    // A graph of extreme embeddings never produces a model with non-finite latents.
    let wild: Vec<NodeInput> = (0..12)
        .map(|i| NodeInput {
            created_at: None,
            id: i + 1,
            domain: "wild".into(),
            embedding: (0..DIM).map(|d| if (d + i as usize) % 2 == 0 { f32::MAX / 2.0 } else { -f32::MAX / 2.0 }).collect(),
        })
        .collect();
    let edges: Vec<EdgeInput> =
        (1..12).map(|i| EdgeInput { weight: None, created_at: None, source: i, target: i + 1, edge_type: "next".into() }).collect();
    let fitted = Model::fit(&wild, &edges, None);
    for node in &wild {
        if let Some(z) = fitted.latent(node.id) {
            assert!(z.iter().all(|v| v.is_finite()));
            assert!(fitted.predict(&z, 0).iter().all(|v| v.is_finite()));
        }
    }
    assert!(fitted.skill().baseline_mrr.is_finite() && fitted.skill().predictor_mrr.is_finite());

    // Rows that are not consistent with their status are not restored.
    let sent = decide(&engine, 1, "search", Delivery::Sent);
    let mut row = engine.transition(sent).unwrap();
    assert!(row.well_formed());
    row.prediction_error = Some(f32::NAN);
    assert!(!row.well_formed());
    row.prediction_error = None;
    row.surprise = Some(7.0);
    assert!(!row.well_formed());
    row.surprise = None;
    row.affect = Some(vec![0.0; 5]);
    assert!(!row.well_formed());
    row.affect = None;
    row.status = TransitionStatus::Ready;
    assert!(!row.well_formed(), "ready without an observation");
    let fresh = Engine::new(JepaMode::Observe, "alpha");
    assert_eq!(fresh.boot(model.clone(), vec![row], None), 0);
    let _ = nodes;
}

// ── Microbenchmark ──

fn percentile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Per-call latencies in microseconds: p50, p95, p99, max.
fn measure(warmup: usize, runs: usize, mut call: impl FnMut(usize)) -> [f64; 4] {
    for i in 0..warmup {
        call(i);
    }
    let mut micros = Vec::with_capacity(runs);
    for i in 0..runs {
        let started = std::time::Instant::now();
        call(i);
        micros.push(started.elapsed().as_nanos() as f64 / 1000.0);
    }
    micros.sort_by(|x, y| x.partial_cmp(y).unwrap());
    [percentile(&micros, 0.50), percentile(&micros, 0.95), percentile(&micros, 0.99), micros[micros.len() - 1]]
}

/// Reports 1-step and 3-step latency. Run with `--nocapture` to see it:
/// `cargo test --release --lib predictor::tests::microbench -- --nocapture`.
#[test]
fn microbench_one_step_and_three_step_latency() {
    use std::hint::black_box;

    let (model, _) = structured();
    let relations = model.relations();
    let starts: Vec<Latent> = (0..CHAINS).map(|k| model.latent(a(k)).unwrap()).collect();
    let goal = model.domain_centroid("gamma").unwrap();
    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    let (warmup, runs) = if cfg!(debug_assertions) { (2_000, 20_000) } else { (10_000, 100_000) };

    for kind in [ModelKind::Translation, ModelKind::Ridge] {
        let Some(variant) = model.as_kind(kind) else { continue };
        let one = measure(warmup, runs, |i| {
            black_box(variant.predict(black_box(&starts[i % CHAINS]), i % relations));
        });
        let three = measure(warmup, runs, |i| {
            black_box(variant.rollout(black_box(&starts[i % CHAINS]), &goal, ROLLOUT_HORIZON, ROLLOUT_BEAM));
        });
        let evaluations = variant.rollout(&starts[0], &goal, ROLLOUT_HORIZON, ROLLOUT_BEAM).unwrap().evaluations;
        println!(
            "jepa microbench [{profile}, {kind:?}, {relations} relations] \
             1-step: p50 {:.3} µs, p95 {:.3} µs, p99 {:.3} µs, max {:.3} µs | \
             3-step beam {ROLLOUT_BEAM} ({evaluations} evaluations): p50 {:.3} µs, p95 {:.3} µs, p99 {:.3} µs, max {:.3} µs",
            one[0], one[1], one[2], one[3], three[0], three[1], three[2], three[3],
        );
        // Targets (release): 1-step p95 < 50 µs, 3-step p95 < 1 ms. The bound
        // here is loose so an unoptimised build on a busy machine still passes.
        assert!(one[1] < 5_000.0, "{kind:?} 1-step p95 {} µs", one[1]);
        assert!(three[1] < 50_000.0, "{kind:?} 3-step p95 {} µs", three[1]);
    }
}

// ── Sign-off review: reconciliation, dispatch registration, fingerprints,
//    drainage and graph binding ──

#[tokio::test]
async fn stale_reconciliation_replay_cannot_overwrite_a_newer_live_correction() {
    let (model, nodes) = structured();
    let engine = Arc::new(observing("alpha", &model));
    let (embedder, open, entered) = gated_embedder(vec![
        ("original", nodes[1].embedding.clone()),
        ("corrected", nodes[2].embedding.clone()),
        ("stale", nodes[1].embedding.clone()),
    ]);
    engine.set_embedder(embedder);
    // What reconciliation read from `rgw_episodes` before the correction was
    // committed: the old, successful outcome.
    let stale = VerifiedOutcome::new("stale: it worked", None, Some(true));
    let correction = VerifiedOutcome::new("corrected: it did not", Some("check first"), Some(false));
    let ticket_of = |id: Uuid| engine.reconcile_tickets().into_iter().find(|t| t.correlation_id == id).unwrap();
    let assert_corrected = |id: Uuid, revision: i64, fingerprint: &str| {
        let t = engine.transition(id).unwrap();
        assert_eq!((t.success, t.outcome_revision), (Some(false), revision));
        assert_eq!(t.outcome_fingerprint.as_deref(), Some(fingerprint));
    };

    // Control: with no callback since the read, the replay is applied. The
    // guard below is therefore not passing by refusing everything.
    let quiet = decide(&engine, 3, "search", Delivery::Sent);
    let ticket = ticket_of(quiet);
    assert!(matches!(engine.resolve_reconciled(&ticket, stale.clone()).await, Resolution::Resolved { revision: 1, .. }));
    assert_eq!(engine.transition(quiet).unwrap().outcome_fingerprint.as_deref(), Some(stale.fingerprint.as_str()));

    // 1. The correction is applied between the read and the replay.
    let applied = decide(&engine, 0, "search", Delivery::Sent);
    engine.resolve(applied, Some(nodes[1].embedding.as_slice()), Some(true));
    let ticket = ticket_of(applied);
    engine.resolve_outcome(applied, correction.clone());
    eventually("the live correction is applied", || engine.transition(applied).unwrap().outcome_revision == 2).await;
    assert_eq!(engine.resolve_reconciled(&ticket, stale.clone()).await, Resolution::Superseded);
    assert_corrected(applied, 2, &correction.fingerprint);

    // 2. The correction has been issued but is still being embedded when the
    //    replay arrives: nothing is applied yet, and the replay still loses.
    let embedding = decide(&engine, 1, "search", Delivery::Sent);
    let ticket = ticket_of(embedding);
    let slow_correction = VerifiedOutcome::new("original text, corrected verdict", None, Some(false));
    engine.resolve_outcome(embedding, slow_correction.clone());
    eventually("the live correction is being embedded", || entered.load(Ordering::SeqCst) == 3).await;
    assert_eq!(engine.transition(embedding).unwrap().status, TransitionStatus::Sent);
    assert_eq!(engine.resolve_reconciled(&ticket, stale.clone()).await, Resolution::Superseded);
    open.send(()).unwrap();
    eventually("the live correction is applied", || engine.transition(embedding).unwrap().outcome_revision == 1).await;
    assert_corrected(embedding, 1, &slow_correction.fingerprint);

    // 3. The replay was issued first and is being embedded when the
    //    correction arrives: whichever finishes first, the correction stays.
    let racing = decide(&engine, 2, "search", Delivery::Sent);
    let ticket = ticket_of(racing);
    let slow_stale = VerifiedOutcome::new("original: it worked", None, Some(true));
    let replay = {
        let engine = engine.clone();
        tokio::spawn(async move { engine.resolve_reconciled(&ticket, slow_stale).await })
    };
    eventually("the replay is being embedded", || entered.load(Ordering::SeqCst) == 4).await;
    engine.resolve_outcome(racing, correction.clone());
    open.send(()).unwrap();
    assert_eq!(replay.await.unwrap(), Resolution::Superseded);
    eventually("the live correction is applied", || engine.transition(racing).unwrap().outcome_revision == 2).await;
    assert_corrected(racing, 2, &correction.fingerprint);

    let counters = engine.counters();
    assert_eq!(counters.reconciliations_superseded, 2, "replays refused before they were issued a revision");
    assert_eq!(counters.outcomes_superseded, 1, "the replay overtaken while embedding");
    assert_eq!(engine.diagnostics()["actions"]["search"]["successes"], 1, "only the control succeeded");
    assert_eq!(engine.resolving(), 0);
}

#[test]
fn callback_racing_dispatch_registration_is_neither_unmatched_nor_overwritten_by_sent() {
    let (model, nodes) = structured();
    let engine = observing("alpha", &model);
    let store = Arc::new(Recording(StdMutex::new(Vec::new())));
    engine.attach_store(store.clone());

    // The diverger captures, then dispatches. From here on the snapshot is in
    // the ledger, though nothing is stored before dispatch says what happened.
    let id = Uuid::new_v4();
    let pending = engine.capture(id, "search", "alpha", &[a(0)], Some([0.1, 0.5, 0.9]), None).expect("captured");
    assert_eq!(engine.transition(id).unwrap().status, TransitionStatus::Decided);
    assert!(store.0.lock().unwrap().is_empty());

    // Inside dispatch the gate delivers the command and tells the predictor
    // (`remember_sent` → `on_sent`) before it exposes the command to callbacks.
    assert_eq!(engine.mark_sent(id).unwrap().status, TransitionStatus::Sent);

    // The backend answers at once: its callback is accepted by the gate and
    // reaches the predictor before `dispatch` has returned to the diverger.
    let early = engine.resolve(id, Some(nodes[1].embedding.as_slice()), Some(true));
    assert!(matches!(early, Resolution::Resolved { revision: 1, .. }), "{early:?}");

    // Only now does dispatch return. It must not put `sent` over the outcome.
    let finished = engine.finish(pending, Delivery::Sent);
    for t in [finished, engine.transition(id).unwrap()] {
        assert_eq!(t.status, TransitionStatus::Ready);
        assert_eq!((t.success, t.outcome_revision), (Some(true), 1));
        assert!(t.observed_next.is_some() && t.prediction_error.is_some());
        assert!(t.well_formed());
    }
    let counters = engine.counters();
    assert_eq!((counters.outcomes_unmatched, counters.outcomes_not_sent), (0, 0), "the callback was not lost");
    assert_eq!((counters.sent, counters.outcomes_resolved), (1, 1), "sent is counted once");
    let saved = store.0.lock().unwrap().clone();
    let steps: Vec<(TransitionStatus, i64)> = saved.iter().map(|t| (t.status, t.lifecycle_revision)).collect();
    assert_eq!(steps, vec![(TransitionStatus::Sent, 1), (TransitionStatus::Ready, 2)], "no late `sent` is written");

    // The other deliveries still end where they did.
    let queued = decide(&engine, 1, "journal", Delivery::Queued);
    assert_eq!(engine.transition(queued).unwrap().status, TransitionStatus::Decided);
    assert_eq!(engine.resolve(queued, None, Some(true)), Resolution::NotSent);
    let dropped = decide(&engine, 2, "explore", Delivery::NotExecuted);
    assert_eq!(engine.transition(dropped).unwrap().status, TransitionStatus::Excluded);
    assert_eq!(engine.counters().decisions_captured, 3);
}

#[tokio::test]
async fn same_success_outcome_or_lesson_correction_is_detected_by_its_fingerprint() {
    // Every part of the callback is in the fingerprint, and nothing else is.
    let base = outcome_fingerprint("found three sources", Some("prefer primary ones"), Some(true));
    assert_eq!(base, outcome_fingerprint("found three sources", Some("prefer primary ones"), Some(true)));
    assert_eq!(base.len(), 32);
    for other in [
        outcome_fingerprint("found four sources", Some("prefer primary ones"), Some(true)),
        outcome_fingerprint("found three sources", Some("prefer recent ones"), Some(true)),
        outcome_fingerprint("found three sources", None, Some(true)),
        outcome_fingerprint("found three sources", Some(""), Some(true)),
        outcome_fingerprint("found three sources", Some("prefer primary ones"), Some(false)),
        outcome_fingerprint("found three sources", Some("prefer primary ones"), None),
        outcome_fingerprint("found three sourcesprefer", Some(" primary ones"), Some(true)),
    ] {
        assert_ne!(base, other);
    }
    assert_ne!(outcome_fingerprint("ab", Some("c"), None), outcome_fingerprint("a", Some("bc"), None));
    assert_ne!(outcome_fingerprint("", None, None), outcome_fingerprint("", Some(""), None));

    let (model, nodes) = structured();
    let engine = Arc::new(observing("alpha", &model));
    let store = Arc::new(Recording(StdMutex::new(Vec::new())));
    engine.attach_store(store.clone());
    let (first, second) = (nodes[1].embedding.clone(), nodes[2].embedding.clone());
    engine.set_embedder(Arc::new(move |text: &str| Some(if text.starts_with("found three") { first.clone() } else { second.clone() })));
    let id = decide(&engine, 0, "search", Delivery::Sent);
    let original = VerifiedOutcome::new("found three sources", Some("prefer primary ones"), Some(true));
    engine.resolve_outcome(id, original.clone());
    eventually("the outcome is applied", || engine.transition(id).unwrap().outcome_revision == 1).await;
    assert!(engine.drain(std::time::Duration::from_secs(5)).await);

    // The row carries the fingerprint, and a restart gets it back.
    let stored = store.0.lock().unwrap().last().cloned().unwrap();
    assert_eq!(stored.outcome_fingerprint.as_deref(), Some(original.fingerprint.as_str()));
    let restarted = Arc::new(observing("alpha", &model));
    let embedder_second = nodes[2].embedding.clone();
    restarted.set_embedder(Arc::new(move |_: &str| Some(embedder_second.clone())));
    assert_eq!(restarted.restore(vec![stored]), 1);
    let ticket = restarted.reconcile_tickets().pop().unwrap();
    assert_eq!(ticket.outcome_fingerprint.as_deref(), Some(original.fingerprint.as_str()));

    // The record still says what the row reflects: nothing is behind.
    assert_eq!(ticket.outcome_fingerprint.as_deref(), Some(VerifiedOutcome::new("found three sources", Some("prefer primary ones"), Some(true)).fingerprint.as_str()));
    // A correction of the same second with the same success flag: only the
    // lesson moved. Neither a clock nor the flag can see it; the fingerprint does.
    let corrected = VerifiedOutcome::new("found three sources", Some("two of them were mirrors"), Some(true));
    assert_eq!(corrected.success, original.success);
    assert_ne!(ticket.outcome_fingerprint.as_deref(), Some(corrected.fingerprint.as_str()));
    let replayed = restarted.resolve_reconciled(&ticket, corrected.clone()).await;
    assert!(matches!(replayed, Resolution::Resolved { revision: 2, .. }), "{replayed:?}");
    let t = restarted.transition(id).unwrap();
    assert_eq!(t.outcome_fingerprint.as_deref(), Some(corrected.fingerprint.as_str()));
    assert_eq!(t.observed_next, Some(model.latent(c(0)).unwrap().to_vec()), "the corrected text was embedded");
    assert_eq!((t.success, restarted.counters().outcomes_repeated), (Some(true), 1));
}

/// What a fake writer answers to a flush marker.
#[derive(Clone, Copy)]
enum Writer {
    Saturated,
    Gone,
    Unresponsive,
    StillRetrying,
    Dropped,
    Written,
}

/// A store whose writer behaves as told. Counts the markers it was offered,
/// and remembers the statuses it had been handed when each one arrived.
struct Flushing {
    writer: Writer,
    saved: StdMutex<Vec<TransitionStatus>>,
    markers: StdMutex<Vec<Vec<TransitionStatus>>>,
    waiting: StdMutex<Vec<tokio::sync::oneshot::Sender<bool>>>,
}

impl Flushing {
    fn new(writer: Writer) -> Arc<Flushing> {
        Arc::new(Flushing {
            writer,
            saved: StdMutex::new(Vec::new()),
            markers: StdMutex::new(Vec::new()),
            waiting: StdMutex::new(Vec::new()),
        })
    }
}

impl TransitionStore for Flushing {
    fn save(&self, transition: &Transition) {
        self.saved.lock().unwrap().push(transition.status);
    }

    fn flush(&self) -> Flush {
        self.markers.lock().unwrap().push(self.saved.lock().unwrap().clone());
        let (done, wait) = tokio::sync::oneshot::channel();
        match self.writer {
            Writer::Saturated => return Flush::Busy,
            Writer::Gone => return Flush::Closed,
            Writer::Unresponsive => self.waiting.lock().unwrap().push(done),
            Writer::StillRetrying => done.send(false).unwrap(),
            Writer::Dropped => drop(done),
            Writer::Written => done.send(true).unwrap(),
        }
        Flush::Pending(wait)
    }
}

#[tokio::test]
async fn drain_reports_false_for_a_saturated_or_unresponsive_writer() {
    let (model, _) = structured();
    let budget = std::time::Duration::from_millis(60);
    let drained = |writer: Option<Writer>| {
        let model = model.clone();
        async move {
            let engine = observing("alpha", &model);
            let store = writer.map(Flushing::new);
            if let Some(store) = &store {
                engine.attach_store(store.clone());
            }
            decide(&engine, 0, "search", Delivery::Sent);
            let started = std::time::Instant::now();
            let drained = engine.drain(budget).await;
            let markers = store.map(|s| s.markers.lock().unwrap().len()).unwrap_or(0);
            (drained, markers, started.elapsed())
        }
    };

    // No storage at all: trivially drained, and nothing was asked.
    assert!(matches!(drained(None).await, (true, 0, _)));
    // A writer that took the marker and wrote everything.
    assert!(matches!(drained(Some(Writer::Written)).await, (true, 1, _)));

    // A full queue never took the marker. That is not success: the engine
    // keeps asking for room until its budget is spent, then says so.
    let (ok, markers, took) = drained(Some(Writer::Saturated)).await;
    assert!(!ok, "a saturated writer must not be reported as drained");
    assert!(markers > 1, "capacity is awaited within the budget ({markers} attempts)");
    assert!(took >= budget / 2 && took < budget * 20, "{took:?}");
    // A writer that took the marker and never answers.
    let (ok, markers, took) = drained(Some(Writer::Unresponsive)).await;
    assert!(!ok && markers == 1 && took >= budget / 2, "{ok} {markers} {took:?}");
    // A writer that is gone, one that dropped the marker, and one that says
    // writes are still waiting for a retry: all unsuccessful.
    for writer in [Writer::Gone, Writer::Dropped, Writer::StillRetrying] {
        let (ok, markers, _) = drained(Some(writer)).await;
        assert!(!ok && markers == 1, "{ok} {markers}");
    }
}

#[tokio::test]
async fn drain_waits_for_an_in_flight_embedding_before_it_flushes() {
    let (model, nodes) = structured();
    let engine = Arc::new(observing("alpha", &model));
    let store = Flushing::new(Writer::Written);
    engine.attach_store(store.clone());
    let (embedder, open, entered) = gated_embedder(vec![("original", nodes[1].embedding.clone())]);
    engine.set_embedder(embedder);
    let id = decide(&engine, 0, "search", Delivery::Sent);
    engine.resolve_text(id, "original: it worked".into(), Some(true));
    eventually("the embedding is running", || entered.load(Ordering::SeqCst) == 1).await;
    assert_eq!(engine.resolving(), 1);

    // The embedding does not finish within the budget: not drained, and the
    // writer was not even asked, because its answer would prove nothing yet.
    assert!(!engine.drain(std::time::Duration::from_millis(60)).await);
    assert!(store.markers.lock().unwrap().is_empty(), "no flush before the outcome is applied");
    assert_eq!(*store.saved.lock().unwrap(), vec![TransitionStatus::Sent]);

    // With budget to spare, drain waits for it, and flushes afterwards.
    let draining = {
        let engine = engine.clone();
        tokio::spawn(async move { engine.drain(std::time::Duration::from_secs(20)).await })
    };
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    assert!(!draining.is_finished(), "drain is waiting for the embedding");
    assert!(store.markers.lock().unwrap().is_empty());
    open.send(()).unwrap();
    assert!(draining.await.unwrap(), "drained once the outcome was applied and written");
    assert_eq!(engine.resolving(), 0);
    assert_eq!(engine.transition(id).unwrap().status, TransitionStatus::Ready);
    let markers = store.markers.lock().unwrap().clone();
    assert_eq!(markers, vec![vec![TransitionStatus::Sent, TransitionStatus::Ready]], "the resolved row was handed over first");
}

#[tokio::test]
async fn drain_waits_for_a_reconciliation_pass_before_it_flushes() {
    let (model, nodes) = structured();
    let engine = Arc::new(observing("alpha", &model));
    let store = Flushing::new(Writer::Written);
    engine.attach_store(store.clone());
    let observation = nodes[1].embedding.clone();
    engine.set_embedder(Arc::new(move |_: &str| Some(observation.clone())));
    let id = decide(&engine, 0, "search", Delivery::Sent);

    // Startup reconciliation has taken its tickets and is waiting for the
    // outcome record. Nothing is being embedded: only the pass itself says
    // that a row is still to come.
    let pass = engine.begin_reconciliation();
    let ticket = engine.reconcile_tickets().pop().unwrap();
    assert_eq!((engine.resolving(), engine.reconciling()), (0, 1));

    // The read does not return within the budget: not drained, and the writer
    // was not asked, because a marker taken now would be ahead of the replay.
    assert!(!engine.drain(std::time::Duration::from_millis(60)).await);
    assert!(store.markers.lock().unwrap().is_empty(), "no flush while a reconciliation pass is at work");

    // With budget to spare, drain waits for the pass and what it replays.
    let draining = {
        let engine = engine.clone();
        tokio::spawn(async move { engine.drain(std::time::Duration::from_secs(20)).await })
    };
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    assert!(!draining.is_finished(), "drain is waiting for the reconciliation pass");
    let replayed = engine.resolve_reconciled(&ticket, VerifiedOutcome::new("it worked", None, Some(true))).await;
    assert!(matches!(replayed, Resolution::Resolved { revision: 1, .. }), "{replayed:?}");
    // The replay is applied, yet the pass may have more to read.
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    assert!(!draining.is_finished(), "an applied replay does not end the pass");
    assert!(store.markers.lock().unwrap().is_empty());

    drop(pass);
    assert!(draining.await.unwrap(), "drained once the pass was over and its row written");
    assert_eq!((engine.resolving(), engine.reconciling()), (0, 0));
    assert_eq!(engine.transition(id).unwrap().status, TransitionStatus::Ready);
    let markers = store.markers.lock().unwrap().clone();
    assert_eq!(markers, vec![vec![TransitionStatus::Sent, TransitionStatus::Ready]], "the replayed row was handed over first");
}

/// A store that is handed one more snapshot while its first flush marker is
/// already on its way: that snapshot lands behind the marker.
struct Overtaken {
    late: StdMutex<Option<Arc<Engine>>>,
    events: StdMutex<Vec<&'static str>>,
}

impl TransitionStore for Overtaken {
    fn save(&self, _: &Transition) {
        self.events.lock().unwrap().push("save");
    }

    fn flush(&self) -> Flush {
        self.events.lock().unwrap().push("flush");
        if let Some(engine) = self.late.lock().unwrap().take() {
            decide(&engine, 1, "search", Delivery::Sent);
        }
        Flush::Idle
    }
}

#[tokio::test]
async fn drain_flushes_again_when_a_row_arrives_behind_its_marker() {
    let (model, _) = structured();
    let engine = Arc::new(observing("alpha", &model));
    let store = Arc::new(Overtaken { late: StdMutex::new(None), events: StdMutex::new(Vec::new()) });
    engine.attach_store(store.clone());
    decide(&engine, 0, "search", Delivery::Sent);
    *store.late.lock().unwrap() = Some(engine.clone());

    // The first marker is acknowledged, but a row was handed over after it:
    // that acknowledgement does not cover the row, so the store is asked again.
    assert!(engine.drain(std::time::Duration::from_secs(5)).await);
    assert_eq!(*store.events.lock().unwrap(), vec!["save", "flush", "save", "flush"]);
}

#[test]
fn history_of_another_graph_is_not_restored_even_under_an_identical_encoder() {
    // Two personas with the same embedding distribution: the same projection,
    // value for value, hence the same content revision.
    let (model, nodes) = structured();
    let bound = |graph: &str| {
        let engine = observing("shared", &model);
        engine.set_graph_key(graph);
        engine
    };
    let one = bound("db/schema/persona:one");
    let store = Arc::new(Recording(StdMutex::new(Vec::new())));
    one.attach_store(store.clone());
    let id = decide(&one, 0, "search", Delivery::Sent);
    one.resolve(id, Some(nodes[1].embedding.as_slice()), Some(true));
    let rows = store.0.lock().unwrap().clone();
    assert!(rows.iter().all(|t| t.graph_key == "db/schema/persona:one"));

    let two = bound("db/schema/persona:two");
    assert_eq!(two.model().revision(), one.model().revision(), "the encoders are indistinguishable");
    assert_eq!(two.persona_key(), one.persona_key());
    assert_eq!(two.restore(rows.clone()), 0, "another persona's history never enters this ledger");
    assert_eq!(two.ledger_len(), 0);
    assert_eq!(two.diagnostics()["residuals"]["n"], 0);
    // An engine that was never bound to a graph does not take them either.
    assert_eq!(observing("shared", &model).restore(rows.clone()), 0);
    // The graph they belong to does.
    let again = bound("db/schema/persona:one");
    assert_eq!(again.restore(vec![rows.last().cloned().unwrap()]), 1);
    assert_eq!(again.diagnostics()["residuals"]["n"], 1);
}

// Two clusters apply opposite quarter turns into an orthogonal six-plane.
// The cluster sign alone and the state alone are both uninformative.
fn rotations() -> (Vec<NodeInput>, Vec<EdgeInput>) {
    let mut rng = SplitMix(71);
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    for i in 0..320 {
        let sign = if i % 2 == 0 { 1. } else { -1. };
        let mut x = vec![0.; 32];
        let mut y = x.clone();
        x[0] = sign * 1.5;
        for j in 1..=6 {
            x[j] = gauss(&mut rng);
            y[j + 6] = sign * x[j];
        }
        let source = 2 * i + 1;
        nodes.push(NodeInput {
            id: source,
            embedding: x,
            ..Default::default()
        });
        nodes.push(NodeInput {
            id: source + 1,
            embedding: y,
            ..Default::default()
        });
        edges.push(EdgeInput {
            source,
            target: source + 1,
            edge_type: "causes".into(),
            ..Default::default()
        });
    }
    (nodes, edges)
}

fn rotation_model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let (nodes, edges) = rotations();
        Model::fit_with_config(
            &nodes,
            &edges,
            None,
            &DynamicsConfig {
                mlp_max_steps: 320,
                ..Default::default()
            },
        )
    })
}

#[test]
fn knn_bootstrap_excluded_restores_dynamics_skill() {
    let (nodes, mut edges) = synthetic_graph(7, 20, DIM);
    for i in 0..180 {
        edges.push(EdgeInput {
            source: i % 60 + 1,
            target: (i * 7 + 1) % 60 + 1,
            edge_type: if i % 2 == 0 { "knn_bootstrap" } else { "knn_extra" }.into(),
            ..Default::default()
        });
    }
    let model = Model::fit(&nodes, &edges, None);
    assert_eq!(model.skill().excluded_edges, 180);
    assert_eq!(model.skill().edges, 60);
    assert!(model.skill().skilled);
    assert!(model.relation_named("knn_extra").is_none());
}

#[test]
fn nonlinear_cluster_rotation_mlp_beats_ridge_and_persistence() {
    let model = rotation_model();
    let s = model.skill();
    assert_eq!(model.kind(), ModelKind::ResidualMlp, "{s:?}");
    assert!(s.mlp_mrr > 1.03 * s.ridge_mrr.max(s.translation_mrr));
    assert!(s.mlp_mrr > 1.10 * s.baseline_mrr && s.mean_rr_gain >= GATE_Z * s.gain_stderr);
}

#[test]
fn linear_graph_occam_gate_keeps_linear_model() {
    let (nodes, edges) = synthetic_graph(42, 40, DIM);
    let model = Model::fit_with_config(
        &nodes,
        &edges,
        None,
        &DynamicsConfig {
            mlp_max_steps: 30,
            ..Default::default()
        },
    );
    assert!(
        matches!(model.kind(), ModelKind::Translation | ModelKind::Ridge),
        "{:?}",
        model.skill()
    );
    assert!(model.skill().mlp_mrr > 0.);
}

#[test]
fn temporal_split_is_strictly_forward_and_pair_disjoint() {
    let mut edges: Vec<_> = (0..100)
        .map(|i| {
            Edge::new(
                i,
                i + 1,
                0,
                &EdgeInput {
                    edge_type: "happened_before".into(),
                    created_at: Some(i as f64),
                    ..Default::default()
                },
            )
        })
        .collect();
    edges.push(Edge::new(
        95,
        94,
        1,
        &EdgeInput {
            edge_type: "analogous_to".into(),
            created_at: Some(1.),
            ..Default::default()
        },
    ));
    let split = eval::split(&edges);
    assert_eq!(split.mode, SplitMode::Temporal);
    assert_eq!(split.cutoff, Some(79.));
    assert!(split.eval.iter().all(|&(s, t, r)| s >= 79 && t == s + 1 && r == 0));
    assert_eq!(split.eval.len(), 21);
    let train: HashSet<_> = split.train.iter().map(|&(s, t, _)| pair(s, t)).collect();
    assert!(split.eval.iter().all(|&(s, t, _)| !train.contains(&pair(s, t))));
}

#[test]
fn zero_step_mlp_identity_init_cannot_pass_gate() {
    let (nodes, edges) = rotations();
    let m = Model::fit_with_config(
        &nodes,
        &edges,
        None,
        &DynamicsConfig {
            mlp_max_steps: 0,
            ..Default::default()
        },
    );
    assert_eq!(m.skill().mlp_mrr, m.skill().baseline_mrr_latent_cosine);
    assert_ne!(m.kind(), ModelKind::ResidualMlp);
}

#[test]
fn vicreg_prevents_dimensional_collapse() {
    let s = rotation_model().skill();
    assert!(s.mlp_effective_rank >= 4., "{s:?}");
    assert_eq!(mlp::effective_rank(&[[1.; MAX_D]; 16], 64), 0.);
}

#[test]
fn noise_graphs_never_open_mlp_gate() {
    for seed in 1..=3 {
        let (n, e) = noise_graph(seed, 64, 100);
        let model = Model::fit_with_config(
            &n,
            &e,
            None,
            &DynamicsConfig {
                mlp_max_steps: 12,
                ..Default::default()
            },
        );
        assert!(model.skill().mlp_mrr > 0.);
        assert_ne!(model.kind(), ModelKind::ResidualMlp);
    }
}

#[test]
fn deterministic_parallel_fit() {
    let (n, e) = noise_graph(32, 64, 100);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let model = Model::fit_with_config(
                    &n,
                    &e,
                    None,
                    &DynamicsConfig {
                        mlp_max_steps: 12,
                        ..Default::default()
                    },
                );
                serde_json::to_string(model.skill()).unwrap()
            })
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn chrono_next_respects_gap_and_order() {
    let (mut n, _) = synthetic_graph(1, 2, DIM);
    for (node, t) in n.iter_mut().zip([10., 1., 86410., 200000., 200000., 200001.]) {
        node.created_at = Some(t);
    }
    let cfg = DynamicsConfig {
        chrono_pairs: true,
        ..Default::default()
    };
    let m = Model::fit_with_config(&n, &[], None, &cfg);
    assert_eq!(m.skill().edges, 3);
    assert_eq!(m.skill().queries, 3);
    assert_eq!(m.relation_of(2, 1), m.relation_named("chrono_next"));
    assert!(m.relation_of(3, 4).is_none());
    assert!(m.relation_of(4, 5).is_none());
}

#[test]
fn residual_mlp_predict_and_walk_surprise_stay_finite_and_fast() {
    let model = rotation_model().as_kind(ModelKind::ResidualMlp).unwrap();
    let z = model.latent(1).unwrap();
    let start = std::time::Instant::now();
    for _ in 0..100 {
        assert!(model.predict(std::hint::black_box(&z), 0).iter().all(|x| x.is_finite()));
        assert!(
            model
                .walk_surprise(&[1, 2, 3, 4])
                .unwrap()
                .predicted
                .unwrap()
                .is_finite()
        );
    }
    assert!(start.elapsed().as_secs_f64() < 2.);
}

#[test]
fn full_space_identity_matches_raw_768_cosine() {
    let (mut nodes, edges) = noise_graph(15, 80, 120);
    let mut rng = SplitMix(112);
    for node in &mut nodes {
        node.embedding = (0..768).map(|_| rng.next_f32()).collect();
    }
    let model = Model::fit_with_config(
        &nodes,
        &edges,
        None,
        &DynamicsConfig {
            mlp_max_steps: 0,
            retain_mlp: true,
            ..Default::default()
        },
    );
    let skill = model.skill();
    assert_eq!(skill.mlp_dim, 768);
    assert!(skill.queries > 0 && skill.baseline_mrr_raw_cosine > 0.);
    assert_eq!(skill.mlp_mrr, skill.baseline_mrr_raw_cosine);
    let net = model.as_kind(ModelKind::FullSpaceResidualMlp).unwrap();
    assert_eq!(
        net.predict_from_node(1, 0).unwrap(),
        mlp::normalize(&nodes[0].embedding)
    );
    assert_ne!(model.kind(), ModelKind::FullSpaceResidualMlp);
}

#[test]
fn full_space_nonlinear_768_beats_raw_and_ridge() {
    let (mut nodes, edges) = rotations();
    // Embed the signed rotation in a dense orthonormal Walsh basis.
    for node in &mut nodes {
        node.embedding = (0usize..768)
            .map(|i| {
                node.embedding
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| if (i & j).count_ones() % 2 == 0 { v } else { -v })
                    .sum::<f32>()
                    / 768f32.sqrt()
            })
            .collect();
    }
    let model = Model::fit_with_config(
        &nodes,
        &edges,
        None,
        &DynamicsConfig {
            mlp_max_steps: 160,
            ..Default::default()
        },
    );
    let s = model.skill();
    assert!(s.mlp_mrr > s.baseline_mrr_raw_cosine.max(s.ridge_mrr), "{s:?}");
    assert_eq!(model.kind(), ModelKind::FullSpaceResidualMlp, "{s:?}");
    let y = model.predict_from_node(1, 0).unwrap();
    assert!((norm(&y) - 1.).abs() < 1e-5);
    let walk = model.walk_surprise(&[1, 2]).unwrap();
    assert!((walk.predicted.unwrap() - (1. - cosine(&y, &nodes[1].embedding))).abs() < 1e-5);
    assert!(model.rollout_from_node(1, 2, 3, 2).unwrap().score.is_finite());
    assert!(
        model
            .predict(&model.latent(1).unwrap(), 0)
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn timestamp_ties_fall_back_to_pair_disjoint_canonical_holdout() {
    let (nodes, mut edges) = noise_graph(12, 100, 120);
    for (i, e) in edges.iter_mut().enumerate() {
        e.created_at = Some(if i < 114 { 10. } else { 11. });
        e.edge_type = "knn_bootstrap".into();
    }
    let model = Model::fit_with_config(
        &nodes,
        &edges,
        None,
        &DynamicsConfig {
            excluded_edge_types: vec![],
            mlp_max_steps: 0,
            ..Default::default()
        },
    );
    assert_eq!(model.skill().split_mode, SplitMode::CanonicalHoldout);
    assert_eq!(model.skill().eval_cutoff_ts, None);
    assert!(model.skill().queries >= 16);
    let tied: Vec<_> = edges
        .iter()
        .map(|e| {
            Edge::new(
                e.source as usize,
                e.target as usize,
                0,
                &EdgeInput {
                    created_at: Some(10.),
                    ..Default::default()
                },
            )
        })
        .collect();
    let split = eval::split(&tied);
    assert_eq!(split.mode, SplitMode::CanonicalHoldout);
    let train: HashSet<_> = split.train.iter().map(|&(s, t, _)| pair(s, t)).collect();
    assert!(!train.is_empty() && split.eval.len() >= 16);
    assert!(split.eval.iter().all(|&(s, t, _)| !train.contains(&pair(s, t))));
}

fn planning_graph() -> crate::reasoning::ReasoningGraph {
    use crate::reasoning::{FactNode, NodeStatus, ReasoningGraph};
    ReasoningGraph {
        nodes: (1..=3).map(|id| FactNode::new(id, format!("fact {id}"), NodeStatus::Unknown)).collect(),
        edges: vec![],
    }
}

#[test]
fn pr8_plan_bounds_visibility_and_symbolic_penalty() {
    let (model, _) = structured();
    let mut graph = planning_graph();
    let paths = model.plan_trajectory(1, 3, 10, 10, None, &graph);
    assert_eq!(paths.len(), 5);
    assert_eq!(paths, model.plan_trajectory(1, 3, 5, 5, None, &graph));
    assert!(paths.iter().all(|p| p.hops.len() == 5 && p.energy.total.abs() <= 1.));
    assert!(paths.windows(2).all(|p| p[0].energy.total >= p[1].energy.total));
    assert!(model.plan_trajectory(1, 3, 1, 1, Some(&[]), &graph).is_empty());
    let allowed = ["contrasts".into()];
    let preview = |g: &crate::reasoning::ReasoningGraph| model.plan_trajectory(1, 3, 1, 1, Some(&allowed), g).remove(0);
    let first = preview(&graph);
    assert_eq!(first.hops[0].relation, "contrasts");
    assert_eq!(first.hops[0].snippet, "fact 3");
    graph.nodes[1].status = crate::reasoning::NodeStatus::ObservedFailed;
    graph.edges.push(crate::reasoning::CausalEdge {
        from: 3, relation: crate::reasoning::CausalRelation::Requires, to: 2,
    });
    let failed = preview(&graph);
    assert!(failed.hops[0].contradiction);
    assert!((first.energy.total - failed.energy.total - 0.25).abs() < 1e-6);
    graph.edges.clear();
    graph.nodes.pop();
    assert!(model.plan_trajectory(1, 3, 3, 3, None, &graph).is_empty());
}

#[test]
fn pr8_replay_distills_only_consistent_paths_without_host_writes() {
    use crate::sandbox::{PromotionGate, SandboxGraph};
    let (model, _) = structured();
    let graph = planning_graph();
    let mut paths = model.plan_trajectory(1, 3, 2, 3, None, &graph);
    let mut sandbox = SandboxGraph::new();
    sandbox.stage_verified_replay(1, 3, 0.8, &paths, 100.).unwrap();
    assert!(sandbox.edges()[0].prediction_error.is_some());
    let report = crate::reasoning::evaluate_graph(&graph);
    let batch = sandbox.validate_and_promote(&graph, &report, None, &PromotionGate::default(), 101.);
    assert_eq!((batch.host_writes, batch.llm_calls), (0, 0));
    for path in &mut paths { path.energy.contradiction_penalty = 1.; }
    let mut sandbox = SandboxGraph::new();
    sandbox.stage_verified_replay(1, 3, 0.8, &paths, 100.).unwrap();
    assert_eq!(sandbox.edges()[0].prediction_error, None);
}

#[test]
fn pr8_motor_requires_verified_temporal_skill_and_plan() {
    let (model, nodes) = structured();
    let base = observing("motor", &model);
    let id = decide(&base, 0, "journal", Delivery::Sent);
    base.resolve(id, Some(&nodes[1].embedding), Some(true));
    let template = base.transition(id).unwrap();
    let mut rows: Vec<_> = (0..80).map(|i| {
        let mut t = template.clone();
        t.correlation_id = Uuid::new_v4();
        t.decision_at = 10. * i as f64 + 1.;
        t.sent_at = Some(t.decision_at + 1.);
        t.observed_at = Some(t.decision_at + 2.);
        t.outcome_fingerprint = Some(outcome_fingerprint("verified", None, Some(true)));
        let (action, domain) = if i % 2 == 0 { ("journal", "gamma") } else { ("search", "beta") };
        t.action = action.into();
        t.observed_next = Some(model.domain_centroid(domain).unwrap().to_vec());
        t
    }).collect();
    let engine = Engine::new(JepaMode::Plan, "motor");
    engine.publish(model.clone());
    let mut unverified = template;
    unverified.outcome_fingerprint = None;
    engine.restore(vec![unverified]);
    engine.restore(rows[..63].to_vec());
    let rank = |e: &Engine| e.rank_motor(&["search", "journal"], &[1], "gamma");
    assert_eq!(engine.diagnostics()["motor"]["action_mlp"]["n"], 63);
    assert_eq!(rank(&engine), None);
    engine.restore(rows[63..].to_vec());
    let status = &engine.diagnostics()["motor"]["action_mlp"];
    assert_eq!(status["holdout"], 16);
    assert_eq!(status["skilled"], true, "{status}");
    assert_eq!(rank(&engine), Some("journal"));
    base.restore(rows.clone());
    assert_eq!(base.diagnostics()["motor"]["action_mlp"]["skilled"], true);
    assert_eq!(rank(&base), None);
    let stationary = Engine::new(JepaMode::Plan, "motor");
    stationary.publish(model.clone());
    stationary.restore(rows.iter().cloned().map(|mut row| {
        row.observed_next = Some(row.state().to_vec());
        row
    }).collect());
    assert_eq!(stationary.diagnostics()["motor"]["action_mlp"]["skilled"], false);
    assert_eq!(rank(&stationary), None);
    let late = observing("motor", &model);
    for row in &mut rows { row.observed_at = Some(999.); }
    late.restore(rows);
    assert_eq!(late.diagnostics()["motor"]["action_mlp"]["train"], 0);
    assert_eq!(late.diagnostics()["motor"]["action_mlp"]["skilled"], false);
}

// ── Backend-driven walks: `POST /walk` → `POST /outcomes` ──

/// An engine that embeds every outcome as a fixed known node.
fn walk_engine(mode: JepaMode) -> (Arc<Engine>, Model) {
    let (model, nodes) = structured();
    let engine = Arc::new(Engine::new(mode, "walks"));
    engine.publish(model.clone());
    let observation = nodes[1].embedding.clone();
    engine.set_embedder(Arc::new(move |_text: &str| Some(observation.clone())));
    (engine, model)
}

fn action_mlp(engine: &Engine) -> serde_json::Value {
    engine.diagnostics()["motor"]["action_mlp"].clone()
}

fn executed(engine: &Engine) -> u64 {
    engine.diagnostics()["motor"]["evidence_window"]["executed"].as_u64().unwrap()
}

/// What `POST /walk` and the first `POST /outcomes` do for one trace.
async fn walk_and_resolve(engine: &Arc<Engine>, k: usize, action: &str, error_kind: Option<&str>) -> Uuid {
    let trace = Uuid::new_v4();
    let sent = engine.record_walk_dispatch(trace, action, "alpha", &[a(k)], Some([0.1, 0.5, 0.9])).expect("captured");
    assert_eq!(sent.status, TransitionStatus::Sent);
    assert!(engine.record_walk_resolved(trace, "engagement 0.4", error_kind, error_kind.is_none()));
    until(|| engine.transition(trace).unwrap().status == TransitionStatus::Ready).await;
    trace
}

#[test]
fn walk_actions_are_in_the_action_vocabulary() {
    for name in ["journal", "search", "blog", "rest", "explore", "express", "reply"] {
        assert!(action::ACTIONS.contains(&name), "{name}");
    }
    assert_eq!(action::ACTIONS.len(), 7);
    assert_eq!(action::MIN_RESOLVED, 64);
}

#[tokio::test]
async fn walk_outcomes_enter_the_executed_window_and_feed_the_action_head() {
    let (engine, _) = walk_engine(JepaMode::Observe);
    for (k, action) in ["explore", "express", "reply", "blog"].into_iter().enumerate() {
        let (window, n) = (executed(&engine), action_mlp(&engine)["n"].as_u64().unwrap());
        let trace = walk_and_resolve(&engine, k, action, None).await;
        let t = engine.transition(trace).unwrap();
        assert_eq!((t.action.as_str(), t.success, t.outcome_revision), (action, Some(true), 1));
        assert!(t.outcome_fingerprint.as_deref().is_some_and(|f| !f.is_empty()));
        assert_eq!(executed(&engine), window + 1, "{action}");
        assert_eq!(action_mlp(&engine)["n"].as_u64().unwrap(), n + 1, "{action}");
    }
    // An action outside the vocabulary is recorded but never a head sample.
    let n = action_mlp(&engine)["n"].clone();
    walk_and_resolve(&engine, 4, "nothing", None).await;
    assert_eq!(executed(&engine), 5);
    assert_eq!(action_mlp(&engine)["n"], n);
}

#[tokio::test]
async fn a_walk_trace_resolves_once_and_unknown_traces_fabricate_nothing() {
    let (engine, _) = walk_engine(JepaMode::Observe);
    let trace = walk_and_resolve(&engine, 0, "reply", None).await;
    let before = (engine.transition(trace).unwrap(), action_mlp(&engine), executed(&engine));
    // A duplicate, and a contradicting one: neither replaces the first.
    assert!(!engine.record_walk_resolved(trace, "engagement 0.4", None, true));
    assert!(!engine.record_walk_resolved(trace, "flat", Some("audience_flat"), false));
    let after = engine.transition(trace).unwrap();
    assert_eq!((after.outcome_revision, after.success), (1, Some(true)));
    assert_eq!(after.outcome_fingerprint, before.0.outcome_fingerprint);
    assert_eq!((action_mlp(&engine), executed(&engine)), (before.1, before.2));
    let counters = engine.counters();
    assert_eq!((counters.outcomes_resolved, counters.outcomes_repeated, counters.walk_outcomes_ignored), (1, 0, 2));

    // A duplicate while the first is still being embedded is refused too.
    let (_, nodes) = structured();
    let (embedder, gate, entered) = gated_embedder(vec![("original", nodes[1].embedding.clone())]);
    engine.set_embedder(embedder);
    let racing = Uuid::new_v4();
    engine.record_walk_dispatch(racing, "express", "alpha", &[a(1)], None).unwrap();
    assert!(engine.record_walk_resolved(racing, "original", None, true));
    eventually("embedding entered", || entered.load(Ordering::SeqCst) == 1).await;
    assert!(!engine.record_walk_resolved(racing, "second", None, false));
    drop(gate);
    until(|| engine.transition(racing).unwrap().status == TransitionStatus::Ready).await;
    assert_eq!(engine.transition(racing).unwrap().success, Some(true));

    // Unknown or expired traces, and walks that were never captured.
    let entries = engine.diagnostics()["transitions"]["ledger"].clone();
    assert!(!engine.record_walk_resolved(Uuid::new_v4(), "orphan", None, true));
    assert_eq!(engine.diagnostics()["transitions"]["ledger"], entries);
    assert!(engine.record_walk_dispatch(Uuid::new_v4(), "explore", "alpha", &[-1], None).is_none());
    let off = Arc::new(Engine::new(JepaMode::Off, "walks"));
    assert!(off.record_walk_dispatch(Uuid::new_v4(), "explore", "alpha", &[a(0)], None).is_none());
    assert!(!off.record_walk_resolved(trace, "x", None, true));
}

#[tokio::test]
async fn audience_flat_is_a_failed_sample_without_any_penalty() {
    use crate::consolidation::{ErrorKind, TraceRing};
    let (engine, _) = walk_engine(JepaMode::Observe);
    let trace = walk_and_resolve(&engine, 0, "express", Some(ErrorKind::AudienceFlat.as_str())).await;
    let t = engine.transition(trace).unwrap();
    assert_eq!((t.success, t.status), (Some(false), TransitionStatus::Ready));
    assert_eq!(t.outcome_fingerprint, Some(outcome_fingerprint("engagement 0.4", Some("error_kind: audience_flat"), Some(false))));
    assert_eq!(action_mlp(&engine)["n"], 1);
    // The same outcome on the critic side changes no edge, bias, affect or lesson.
    let mut ring = TraceRing::default();
    let session = crate::branching::Session {
        pool_generation: 0, trails: Vec::new(), collective: crate::graph::WalkerCollective::new() };
    ring.register(trace, &session, &[], &HashSet::new(), &HashSet::new());
    let feedback = ring.get(trace).unwrap().feedback(false, "flat".into(), Some(ErrorKind::AudienceFlat), &[], 100.0);
    assert!(!feedback.penalize && feedback.edge_ids.is_empty() && feedback.lesson.is_none());
    let mut model = crate::core::SelfModel::new();
    model.mode = crate::core::CognitiveMode::Autonomous;
    let before = serde_json::to_value(&model).unwrap();
    ring.get(trace).unwrap().apply(feedback, &mut model, 100.0);
    assert_eq!(serde_json::to_value(&model).unwrap(), before);
}

#[tokio::test]
async fn walk_evidence_below_min_resolved_keeps_the_motor_closed() {
    let (engine, _) = walk_engine(JepaMode::Plan);
    let actions = ["explore", "express", "reply", "blog"];
    for i in 0..63 {
        walk_and_resolve(&engine, i % CHAINS, actions[i % actions.len()], None).await;
    }
    let status = action_mlp(&engine);
    assert_eq!(status["n"], 63);
    assert_eq!((status["skilled"].clone(), status["train"].clone(), status["holdout"].clone()),
        (serde_json::json!(false), serde_json::json!(0), serde_json::json!(0)), "{status}");
    assert_eq!(engine.diagnostics()["motor"]["effective_mode"], "observe");
    assert_eq!(engine.rank_motor(&["explore", "reply"], &[a(0)], "gamma"), None);
}
