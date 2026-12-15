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
        .map(|i| NodeInput { id: i as i32 + 1, domain: "noise".into(), embedding: random_embedding(&mut rng) })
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
            edge_list.push(EdgeInput { source, target, edge_type });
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
        nodes.push(NodeInput { id, domain: "pairs".into(), embedding: first });
        nodes.push(NodeInput { id: id + 1, domain: "pairs".into(), embedding: second });
        edges.push(EdgeInput { source: id, target: id + 1, edge_type: "similar".into() });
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
fn mode_defaults_to_off_and_only_observe_opts_in() {
    assert_eq!(JepaMode::from_env_value(None), JepaMode::Off);
    assert_eq!(JepaMode::from_env_value(Some("")), JepaMode::Off);
    assert_eq!(JepaMode::from_env_value(Some("off")), JepaMode::Off);
    assert_eq!(JepaMode::from_env_value(Some(" Observe ")), JepaMode::Observe);
    // Modes that would act are not part of this build: they must not enable anything.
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
    assert_eq!(skill.reason, "beats_cosine_baseline");
    assert_eq!(skill.nodes, CHAINS * 3);
    assert_eq!(skill.edges, CHAINS * 3);
    assert_eq!(skill.queries, CHAINS * 3 * 2);
    assert!(skill.predictor_mrr >= skill.baseline_mrr * GATE_RELATIVE_MARGIN);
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
    assert_eq!(skill.reason, "no_skill_over_cosine_baseline");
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

#[test]
fn fit_is_deterministic_and_ignores_unusable_rows() {
    let (mut nodes, mut edges) = synthetic_graph(7, CHAINS, DIM);
    let reference = Model::fit(&nodes, &edges, None);

    // Malformed nodes, duplicate ids, self-loops and dangling edges are skipped.
    nodes.push(NodeInput { id: 9001, domain: "bad".into(), embedding: vec![f32::NAN; DIM] });
    nodes.push(NodeInput { id: 9002, domain: "bad".into(), embedding: vec![0.1; DIM + 3] });
    nodes.push(NodeInput { id: a(0), domain: "dup".into(), embedding: vec![0.3; DIM] });
    edges.push(EdgeInput { source: a(0), target: a(0), edge_type: "leads_to".into() });
    edges.push(EdgeInput { source: a(0), target: 9001, edge_type: "leads_to".into() });
    edges.push(EdgeInput { source: a(0), target: b(0), edge_type: "leads_to".into() });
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

    // Nothing is in the ledger until dispatch has returned.
    assert_eq!(engine.ledger_len(), 0);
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
    let mut pending = engine.capture(stale, "search", "alpha", &[a(3)], None, None).unwrap();
    pending.0.decision_at -= STALE_SECS + 60.0;
    engine.finish(pending, Delivery::Queued);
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
