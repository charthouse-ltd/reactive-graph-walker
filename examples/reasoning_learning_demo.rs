//! Zero-LLM reasoning and learning demo. Pure Rust, offline: no database, no
//! embedding model, no network, no language model.
//!
//!   Part A  deduction over a typed graph, with proof chains, and a goal
//!           plan that prunes what the deduction rules out
//!   Part B  vocabulary taught by a listener, and proof that the system's
//!           own output changes nothing it learned from outside
//!   Part C  the four-arm prequential experiment A / B / C / D
//!   Part D  the live loop: a rendering recorded by the server, feedback
//!           attributed from that record, the next choice changed by it, a
//!           taught cue applied, the learned state restored after a restart,
//!           and a plan that reads the same preferences
//!   Part E  the autonomous brain loop: intrinsic goals from a live blocker
//!           and a contradiction, a habit held back in favour of a
//!           deliberate plan, two-level backward-chained unblocking, and a
//!           dream staged in the sandbox whose valid shortcut is promoted
//!           at wake-validation while its contradictory one is rejected
//!
//! Part C runs against a synthetic listener defined in this file. Its taste
//! has a component that depends on the latent state within a context (a
//! planted state-by-action interaction), which is exactly what an
//! action-conditioned predictor can use and a per-context preference cannot.
//! The numbers therefore show that the machinery works and that evaluation
//! is leak-free; they are not evidence about any real listener.
//!
//! Run:
//!   cargo run --release --locked --example reasoning_learning_demo

use rgw::dream::stage_dream_candidates;
use rgw::expression::{Candidate, ExpressionFrame, Intent, ProsodyControls, Utterance};
use rgw::goals::{
    ArbitrationDecision, Drive, EscalationReason, GateSignals, GateThresholds, GoalArbiter, GoalConfig, GoalKind, LearningProgress,
    MAX_ACTIVE_GOALS, Observation, arbitrate, habit_candidate, unblocking_chains,
};
use rgw::learning::{
    ActionContext, Disposition, ExpressionOutcome, ExternalEvidence, Feedback, LearningEngine, MAX_LEARNING_PAYLOAD_BYTES, Objective,
    ObservationOrigin, PreferenceBandit, RenderedExpression, VocabTarget, preference_context,
};
use rgw::predictor::{LATENT_DIM, Latent};
use rgw::reasoning::{
    CausalEdge, CausalRelation, DerivedFact, FactNode, MAX_LATENT_ABS, NodeStatus, PlanAction, PlanConfig, ProofStep, PruneReason,
    ReasoningGraph, SubGoal, SubGoalKind, TemporalEpoch, deduce, evaluate_graph, plan_subgoals, plan_toward_goal, plan_with_model,
};
use rgw::sandbox::{DREAM_SHORTCUT_RELATION, EdgeCandidate, PromotionGate, RejectionReason, SandboxGraph, SandboxOrigin, SandboxStatus};
use std::time::Instant;
use uuid::Uuid;

const LISTENER: &str = "household";

// ── Part A ─────────────────────────────────────────────────────────────────

fn evening_graph() -> ReasoningGraph {
    use CausalRelation::*;
    use NodeStatus::*;
    let nodes = [
        (1, "the speaker amplifier is powered", ObservedFailed),
        (2, "audio can reach the room speakers", Unknown),
        (3, "the evening piece can be played in the room", Unknown),
        (4, "the listener asked for quiet", ObservedActive),
        (5, "a spoken reminder", Unknown),
        (6, "headphones are connected", ObservedActive),
        (7, "the listener is winding down", ObservedActive),
        (8, "the listener wants calmer music", Unknown),
        (20, "note from last week: the amplifier works", ObservedActive),
        (21, "today's check: the amplifier is dead", ObservedActive),
        (30, "soundcheck", Unknown),
        (31, "doors open", Unknown),
        (32, "rehearsal", Unknown),
        (41, "The rehearsal is on Friday", ObservedActive),
        (87, "The rehearsal is on Monday", ObservedActive),
    ];
    let edges = [
        (2, Requires, 1),
        (3, Requires, 2),
        (4, Blocks, 5),
        (7, Causes, 8),
        (21, Supersedes, 20),
        (21, Supports, 1),
        (20, Contradicts, 21),
        (87, Contradicts, 41),
        (30, HappenedBefore, 31),
        (31, HappenedBefore, 32),
        (32, HappenedBefore, 30),
    ];
    ReasoningGraph {
        nodes: nodes.into_iter().map(|(id, label, status)| FactNode::new(id, label, status)).collect(),
        edges: edges.into_iter().map(|(from, relation, to)| CausalEdge { from, relation, to }).collect(),
    }
}

fn show_proof(graph: &ReasoningGraph, proof: &[ProofStep]) {
    let label = |id: i32| graph.nodes.iter().find(|n| n.id == id).map_or("?", |n| n.label.as_str());
    for step in proof {
        match *step {
            ProofStep::Node { node, status } => println!("        node {node:>2} {status:?}: {}", label(node)),
            ProofStep::Edge { edge, from, relation, to } => println!("        edge #{edge}: {from} {relation:?} {to}"),
            ProofStep::Derived { node, fact } => println!("        so   {node:>2} is {fact:?}: {}", label(node)),
        }
    }
}

fn toward(dims: &[(usize, f32)]) -> Latent {
    let mut z = [0.0; LATENT_DIM];
    dims.iter().for_each(|(i, x)| z[*i] = *x);
    z
}

fn part_a() {
    println!("══ Part A: typed deduction and constrained goal planning ══\n");
    let graph = evening_graph();
    let started = Instant::now();
    let report = evaluate_graph(&graph);
    let deduction_us = started.elapsed().as_micros();
    assert!(report.error.is_none() && !report.truncated);

    println!("  graph: {} nodes, {} edges; deduced in {deduction_us} µs\n", graph.nodes.len(), graph.edges.len());
    for deduction in &report.deductions {
        let node = graph.nodes.iter().find(|n| n.id == deduction.node).expect("deduced nodes are graph nodes");
        let kind = match deduction.fact {
            DerivedFact::Blocked => "BLOCKED",
            DerivedFact::Superseded => "SUPERSEDED",
            DerivedFact::ExpectedHypothesis => "EXPECTED (hypothesis, not observed)",
        };
        println!("  {kind}: {} [{}]", node.label, node.id);
        show_proof(&graph, &deduction.proof);
    }
    println!();
    for conflict in &report.conflicts {
        println!("  CONFLICT {:?} among {:?} -> intent {:?}", conflict.kind, conflict.nodes, conflict.intent);
        show_proof(&graph, &conflict.proof);
        println!("      ask: {}", conflict.question);
        assert_eq!(conflict.intent, Intent::Clarify);
    }
    let settled = graph.edges.iter().any(|e| e.relation == CausalRelation::Contradicts && e.from == 20);
    assert!(settled && report.conflicts.iter().all(|c| !c.nodes.contains(&20)));
    println!("\n  (the old amplifier note contradicts today's check, but is superseded: no question asked)\n");

    // Goal: a calm, settled listener. The loud options would get there
    // fastest; they are not legal tonight.
    let (state, goal) = (toward(&[]), toward(&[(0, 4.0), (1, 2.0)]));
    let action = |id: &str, delta: Latent, requires: &[i32], forbidden: &[i32], approved: bool, utility: Option<f32>| PlanAction {
        action_id: id.into(),
        delta,
        requires: requires.to_vec(),
        forbidden: forbidden.to_vec(),
        approved,
        utility,
        expression_id: None,
        relation: None,
    };
    let actions = [
        action("play_on_room_speakers", toward(&[(0, 4.0), (1, 2.0)]), &[3], &[], true, Some(0.9)),
        action("speak_reminder", toward(&[(0, 1.0), (1, 2.0)]), &[5], &[], true, None),
        action("announce_loudly", toward(&[(0, 4.0)]), &[], &[4], true, None),
        action("improvise_new_claim", toward(&[(0, 4.0), (1, 2.0)]), &[], &[], false, None),
        action("route_to_headphones", toward(&[(0, 1.5)]), &[6], &[], true, None),
        action("play_calm_motif", toward(&[(0, 2.0), (1, 1.0)]), &[6, 8], &[], true, Some(0.6)),
        action("ask_which_day", toward(&[(1, 1.0)]), &[], &[], true, Some(0.2)),
        action("play_fast_motif", toward(&[(0, -1.0), (1, -1.0)]), &[6], &[], true, Some(-0.4)),
    ];
    let outcome = plan_toward_goal(&state, &goal, &actions, &report, PlanConfig::default()).expect("valid plan request");
    println!("  plan toward the goal (distance {:.3}), {} candidate actions:", outcome.initial_distance, actions.len());
    for pruned in &outcome.pruned {
        println!("    PRUNED {}: {:?}", pruned.action_id, pruned.reason);
        show_proof(&graph, &pruned.proof);
    }
    let best = outcome.best.as_ref().expect("a legal plan exists");
    println!("    BEST   score {:.3}, distance {:.3} -> {:.3}", best.score, outcome.initial_distance, best.final_distance);
    for (i, step) in best.steps.iter().enumerate() {
        println!("      {}. {} (distance after {:.3}, preference {:+.2})", i + 1, step.action_id, step.distance_after, step.utility);
    }
    println!("      relies on unverified: {:?} (expected, not observed)", best.assumptions);
    println!("    plan resources: {} µs, llm_calls {}\n", outcome.resources.compute_us, outcome.resources.llm_calls);

    let pruned: Vec<&str> = outcome.pruned.iter().map(|p| p.action_id.as_str()).collect();
    assert_eq!(pruned, ["announce_loudly", "improvise_new_claim", "play_on_room_speakers", "speak_reminder"]);
    assert_eq!(outcome.pruned[2].reason, PruneReason::PrerequisiteBlocked { node: 3 });
    assert!(best.steps.iter().all(|s| !pruned.contains(&s.action_id.as_str())));
    assert!(best.steps.iter().any(|s| s.action_id == "route_to_headphones") && best.assumptions == [8]);
    assert_eq!(outcome.resources.llm_calls, 0);
}

// ── Shared: deterministic noise ────────────────────────────────────────────

/// splitmix64: the same sequence on every machine.
struct Noise(u64);

impl Noise {
    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..1`.
    fn unit(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `-1..1`.
    fn signed(&mut self) -> f32 {
        2.0 * self.unit() - 1.0
    }

    fn latent(&mut self, scale: f32) -> Latent {
        let mut z = [0.0; LATENT_DIM];
        z.iter_mut().for_each(|x| *x = scale * self.signed());
        z
    }
}

fn dot(a: &Latent, b: &Latent) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn dist(a: &Latent, b: &Latent) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt()
}

// ── Part B ─────────────────────────────────────────────────────────────────

fn listener_outcome(id: u128, origin: ObservationOrigin, noise: &mut Noise, feedback: Option<Feedback>) -> ExpressionOutcome {
    let state = noise.latent(1.0);
    let mut heard = state;
    heard[0] += 1.0;
    ExpressionOutcome {
        correlation_id: Uuid::from_u128(id),
        projection_revision: 1,
        expression_id: 7,
        action_features: vec![1.0, 0.0, 0.4],
        source_nodes: vec![41, 87],
        origin,
        observed_embedding: Some(heard.to_vec()),
        feedback,
        objective: Objective::ListenerResponse,
        state: Some(state.to_vec()),
        previous_state: None,
        affect: [0.3, 0.4, 0.5],
        listener_scope: LISTENER.into(),
        context: "evening".into(),
    }
}

/// What external learning can read back: metrics, a probe prediction, a utility.
fn external_snapshot(engine: &LearningEngine, probe: &ActionContext) -> String {
    let stats = engine.stats();
    let prediction = engine.predictor().predict(Objective::ListenerResponse, probe).expect("valid probe");
    format!(
        "{:?}|{:?}|{:?}|{:?}|{:?}|{}|{}|{:?}",
        stats.listener_response,
        prediction,
        engine.bandit().utility(&preference_context(LISTENER, "evening"), 7),
        stats.preference_acceptance_rate,
        stats.projection_revision,
        stats.preference_feedback,
        stats.vocabulary_entries,
        engine.resolve(LISTENER, "aurora").map(|e| e.current),
    )
}

fn part_b() {
    println!("══ Part B: taught vocabulary and the anti-collapse invariant ══\n");
    let mut engine = LearningEngine::default();
    let mut noise = Noise(2026);

    // RGW played motif M7; the listener named it. Then they taught a manner.
    let named = Uuid::from_u128(0xA07);
    let (status, entry) = engine.teach(ObservationOrigin::ExternalListener, LISTENER, "Aurora", VocabTarget::Motif(7), Some(named)).expect("a listener may teach");
    println!("  listener: \"Let's call that one Aurora.\"  -> {status:?}: {:?} = motif M7 (rev {}, {})", entry.label, entry.current.revision, entry.current.origin.as_str());
    let calmer = VocabTarget::ProsodyAdjust { delta_tempo: -20.0, delta_velocity: -0.2 };
    let (status, entry) = engine.teach(ObservationOrigin::ExternalListener, LISTENER, "calmer", calmer, None).expect("a listener may teach");
    println!("  listener: \"Calmer means slower and softer.\" -> {status:?}: {:?} = {:?}", entry.label, entry.current.target);

    for phrase in ["Play aurora", "Play AURORA, please!", "a bit calmer"] {
        let entry = engine.resolve(LISTENER, phrase).expect("taught in this scope");
        println!("  resolve {phrase:?} -> {:?} (label {:?}, taught by {}, rev {})", entry.current.target, entry.label, entry.current.origin.as_str(), entry.current.revision);
    }
    assert_eq!(engine.resolve(LISTENER, "Play aurora").map(|e| e.current.target), Some(VocabTarget::Motif(7)));
    assert_eq!(engine.resolve(LISTENER, "Play aurora").and_then(|e| e.current.correlation_id), Some(named));
    assert_eq!(engine.resolve(LISTENER, "a bit calmer").map(|e| e.current.target), Some(calmer));
    assert!(engine.resolve("office", "Play aurora").is_none());
    println!("  resolve \"Play aurora\" for scope \"office\" -> nothing (another listener's word)\n");

    // Forty external interactions, then a snapshot of everything they taught.
    for i in 0..40u128 {
        let feedback = if i % 4 == 3 { Feedback::Slower } else { Feedback::Accept };
        let receipt = engine.record(&listener_outcome(1 + i, ObservationOrigin::ExternalListener, &mut noise, Some(feedback))).expect("valid outcome");
        assert_eq!(receipt.disposition, Disposition::Applied);
    }
    let probe = ActionContext { state: noise.latent(1.0), previous_state: None, affect: [0.3, 0.4, 0.5], expression_id: 7, action_features: vec![1.0, 0.0, 0.4] };
    let before = external_snapshot(&engine, &probe);
    let stats = engine.stats();
    println!("  after 40 external outcomes: prequential L2 {:.4} vs persistence {:.4}; acceptance {:.2}; utility {:+.3}",
        stats.listener_response.mean_error.unwrap_or(f32::NAN), stats.listener_response.mean_persistence_error.unwrap_or(f32::NAN),
        stats.preference_acceptance_rate.unwrap_or(f32::NAN), engine.bandit().utility(&preference_context(LISTENER, "evening"), 7).unwrap_or(f32::NAN));

    // The system hears itself 3000 times, "rejecting" everything, claiming a
    // newer projection, and trying to rename and to coin words.
    let mut quarantined = 0;
    for i in 0..3000u128 {
        let origin = [ObservationOrigin::SelfHeard, ObservationOrigin::SelfRendered, ObservationOrigin::InternalReplay][(i % 3) as usize];
        let mut own = listener_outcome(10_000 + i, origin, &mut noise, Some(Feedback::Reject));
        own.projection_revision = if i % 5 == 0 { 9 } else { 1 };
        let receipt = engine.record(&own).expect("valid outcome");
        quarantined += (receipt.disposition == Disposition::Quarantined && !receipt.prediction_update_applied && !receipt.preference_update_applied) as u32;
        assert!(engine.teach(origin, LISTENER, "aurora", VocabTarget::Motif(666), None).is_err());
        assert!(engine.teach(origin, LISTENER, "nova", VocabTarget::Motif(1), None).is_err());
    }
    let after = external_snapshot(&engine, &probe);
    let stats = engine.stats();
    println!("  then 3000 self-heard / self-rendered / replayed outcomes (all \"reject\") and 6000 self-teaching attempts:");
    println!("    quarantined outcomes {quarantined}, refused teachings {}, self diagnostics scored {}", stats.quarantined_teachings, stats.self_diagnostics.scored);
    println!("    external observations {} (unchanged), external snapshot identical: {}", stats.external_observations, before == after);
    assert_eq!(before, after, "self-generated observations must not change external learning");
    assert_eq!((quarantined, stats.quarantined_observations, stats.external_observations, stats.quarantined_teachings), (3000, 3000, 40, 6000));
    assert!(engine.resolve(LISTENER, "nova").is_none());
    println!("    \"aurora\" still means {:?}; \"nova\" was never learned\n", engine.resolve(LISTENER, "aurora").map(|e| e.current.target));
}

// ── Part C: the synthetic listener ─────────────────────────────────────────

const CONTEXTS: [&str; 4] = ["morning", "work", "evening", "night"];
const ACTIONS: [&str; 6] = ["slow_soft", "fast_bright", "familiar_motif", "tense_variation", "ask_clarify", "stay_silent"];
const SLOW: usize = 0;
const FAST: usize = 1;
const FAMILIAR: usize = 2;
const TENSE: usize = 3;
const STEPS: usize = 6000;
/// Scores are reported for the last third: learned on nothing after it starts
/// except, prequentially, each example after it has been scored.
const HELD_OUT_FROM: usize = 4000;
const WORLD_SEED: u64 = 7;

/// One recorded moment: what the system can observe, and (hidden from it)
/// the draws that decide how the listener would react to each action.
struct Moment {
    context: usize,
    state: Latent,
    previous: Latent,
    affect: [f32; 3],
    agitated: bool,
    familiar: bool,
    /// Hidden: the listener's mood, a function of the state within a context.
    mood: f32,
    /// Hidden: common random numbers, so every arm faces the same listener.
    accept_draw: f32,
    gives_feedback: bool,
    reply_noise: Latent,
}

struct World {
    moments: Vec<Moment>,
    reply_accept: Latent,
    reply_reject: Latent,
}

/// Base taste per context and action (logits).
const TASTE: [[f32; 6]; 4] = [
    [-0.5, 1.0, 0.2, 0.2, -0.5, -1.5],
    [-0.2, -0.8, 0.3, 0.3, 0.2, 0.6],
    [0.8, -0.8, 0.4, 0.4, -0.5, -0.3],
    [0.3, -2.0, 0.2, 0.2, -1.0, 1.0],
];

impl World {
    fn record(seed: u64) -> World {
        let mut noise = Noise(seed);
        let centroids: Vec<Latent> = (0..CONTEXTS.len()).map(|_| noise.latent(0.6)).collect();
        let mut mood_axis = noise.latent(1.0);
        let norm = dot(&mood_axis, &mood_axis).sqrt();
        mood_axis.iter_mut().for_each(|x| *x /= norm);
        let (reply_accept, reply_reject) = (noise.latent(1.0), noise.latent(1.0));

        let mut moments = Vec::with_capacity(STEPS);
        let (mut context, mut wander) = (0usize, [0.0f32; LATENT_DIM]);
        let mut previous = centroids[0];
        for step in 0..STEPS {
            if step % 25 == 0 {
                context = (noise.bits() % CONTEXTS.len() as u64) as usize;
            }
            // Mostly a slow drift around the context; now and then a jolt.
            let jolt = if noise.unit() < 0.2 { 0.9 } else { 0.25 };
            wander.iter_mut().for_each(|w| *w = 0.8 * *w + jolt * noise.signed());
            let mut state = centroids[context];
            state.iter_mut().zip(&wander).for_each(|(z, w)| *z += w);
            let speed = dist(&state, &previous);
            let arousal_bias = [0.25, 0.05, -0.05, -0.25][context];
            let arousal = (0.5 + arousal_bias + 0.15 * noise.signed()).clamp(0.0, 1.0);
            moments.push(Moment {
                context,
                state,
                previous,
                affect: [0.5 + 0.2 * noise.signed(), arousal, 0.5 + 0.2 * noise.signed()],
                agitated: speed > 3.2,
                familiar: dist(&state, &centroids[context]) < 2.0,
                mood: (2.0 * dot(&wander, &mood_axis)).tanh(),
                accept_draw: noise.unit(),
                gives_feedback: noise.unit() < 0.85,
                reply_noise: noise.latent(0.15),
            });
            previous = state;
        }
        World { moments, reply_accept, reply_reject }
    }

    fn accepts(&self, moment: &Moment, action: usize) -> bool {
        let mut logit = TASTE[moment.context][action];
        if moment.agitated {
            logit += [1.5, -1.5, 0.0, -1.0, 0.0, 0.0][action];
        }
        if moment.familiar && action == FAMILIAR {
            logit += 1.0;
        }
        // The planted interaction: the same two actions, opposite effect of mood.
        logit += [0.0, 0.0, 1.8, -1.8, 0.0, 0.0][action] * moment.mood;
        moment.accept_draw < 1.0 / (1.0 + (-logit).exp())
    }

    /// Embedding of the reply: it carries the verdict and a trace of the state.
    fn reply(&self, moment: &Moment, accepted: bool) -> Latent {
        let base = if accepted { &self.reply_accept } else { &self.reply_reject };
        let mut reply = *base;
        for (r, (z, n)) in reply.iter_mut().zip(moment.state.iter().zip(&moment.reply_noise)) {
            *r += 0.5 * z + n;
        }
        reply
    }
}

fn action_features(action: usize) -> Vec<f32> {
    let mut features = vec![0.0; 8];
    features[action] = 1.0;
    features[6] = [0.2, 0.9, 0.5, 0.6, 0.4, 0.0][action]; // tempo
    features[7] = [0.3, 0.8, 0.5, 0.7, 0.4, 0.0][action]; // intensity
    features
}

// ── Part C: the four arms ──────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    /// Affect only: arousal picks a fixed delivery.
    A,
    /// A plus hand-written latent trajectory controls.
    B,
    /// B plus learned listener preference.
    C,
    /// C plus the action-conditioned predictor's expectation of the reply.
    D,
}

fn affect_rule(moment: &Moment) -> usize {
    if moment.affect[1] > 0.5 { FAST } else { SLOW }
}

fn trajectory_rule(moment: &Moment) -> usize {
    if moment.agitated {
        SLOW
    } else if moment.familiar {
        FAMILIAR
    } else {
        affect_rule(moment)
    }
}

/// Where accepted and rejected replies sit in latent space, learned from
/// labelled external replies only. Turns a predicted reply into "how likely
/// is this to be accepted".
#[derive(Default)]
struct ReplyReadout {
    sums: [[f64; LATENT_DIM]; 2],
    seen: [u32; 2],
}

impl ReplyReadout {
    fn learn(&mut self, reply: &Latent, accepted: bool) {
        self.seen[accepted as usize] += 1;
        self.sums[accepted as usize].iter_mut().zip(reply).for_each(|(s, r)| *s += *r as f64);
    }

    /// Position of `reply` between the rejected (0) and accepted (1) means.
    fn acceptance(&self, reply: &Latent) -> Option<f32> {
        if self.seen.iter().any(|n| *n < 50) {
            return None;
        }
        let mean = |k: usize, i: usize| self.sums[k][i] / self.seen[k] as f64;
        let (mut along, mut span) = (0.0, 0.0);
        for (i, r) in reply.iter().enumerate() {
            let axis = mean(1, i) - mean(0, i);
            along += (*r as f64 - mean(0, i)) * axis;
            span += axis * axis;
        }
        (span > 0.0).then(|| (along / span) as f32)
    }
}

#[derive(Default)]
struct ArmResult {
    actions: Vec<usize>,
    /// Per moment: `Some(accepted)` when the listener gave feedback.
    verdicts: Vec<Option<bool>>,
    /// Prequential predictor scores on the held-out part: (model, persistence, mean-action).
    errors: Vec<(f32, f32, f32)>,
    quarantined: u64,
    elapsed_us: u128,
    stats: Option<rgw::learning::LearningStats>,
}

impl ArmResult {
    fn acceptance(&self, from: usize) -> (f32, usize) {
        let given: Vec<bool> = self.verdicts[from..].iter().flatten().copied().collect();
        (given.iter().filter(|a| **a).count() as f32 / given.len().max(1) as f32, given.len())
    }
}

/// Run one arm over the recorded moments. Strictly prequential: the action
/// is chosen from what was learned before this moment; only afterwards is
/// the listener's reaction revealed, scored and learned from.
fn run_arm(world: &World, arm: Arm, echo_self: bool) -> ArmResult {
    let started = Instant::now();
    let mut engine = LearningEngine::default();
    let mut readout = ReplyReadout::default();
    let mut result = ArmResult::default();
    let approved: Vec<i64> = (0..ACTIONS.len() as i64).collect();

    for (step, moment) in world.moments.iter().enumerate() {
        let situation = format!("{}/{}", CONTEXTS[moment.context], if moment.agitated { "agitated" } else { "steady" });
        let key = preference_context(LISTENER, &situation);
        let context_of = |action: usize| ActionContext {
            state: moment.state,
            previous_state: Some(moment.previous),
            affect: moment.affect,
            expression_id: action as i64,
            action_features: action_features(action),
        };

        // 1. Decide, from the past only.
        let action = match arm {
            Arm::A => affect_rule(moment),
            Arm::B => trajectory_rule(moment),
            // The hand-written rule is the prior until feedback says otherwise.
            Arm::C => engine
                .bandit()
                .select_with(&key, &approved, &|a| if a as usize == trajectory_rule(moment) { 0.1 } else { 0.0 })
                .expect("there are approved actions") as usize,
            Arm::D => {
                let trained = engine.stats().listener_response.scored >= 300;
                let expected: Vec<f32> = approved
                    .iter()
                    .map(|a| {
                        let reply = engine.predictor().predict(Objective::ListenerResponse, &context_of(*a as usize)).expect("valid context");
                        readout.acceptance(&reply).filter(|_| trained).map_or(0.0, |p| 1.2 * (2.0 * p - 1.0))
                    })
                    .collect();
                engine
                    .bandit()
                    .select_with(&key, &approved, &|a| expected[a as usize] + if a as usize == trajectory_rule(moment) { 0.1 } else { 0.0 })
                    .expect("there are approved actions") as usize
            }
        };

        // 2. Only now does the listener react.
        let accepted = world.accepts(moment, action);
        let reply = world.reply(moment, accepted);
        let feedback = moment.gives_feedback.then(|| match (accepted, moment.agitated && (action == FAST || action == TENSE)) {
            (true, _) => Feedback::Accept,
            (false, true) => Feedback::Calmer,
            (false, false) => Feedback::Reject,
        });
        result.actions.push(action);
        result.verdicts.push(moment.gives_feedback.then_some(accepted));

        // 3. Learn. Arms A and B have nothing to learn with.
        if matches!(arm, Arm::C | Arm::D) {
            let mut outcome = ExpressionOutcome {
                correlation_id: Uuid::from_u128(step as u128 + 1),
                projection_revision: 1,
                expression_id: action as i64,
                action_features: action_features(action),
                source_nodes: Vec::new(),
                origin: ObservationOrigin::ExternalListener,
                observed_embedding: Some(reply.to_vec()),
                feedback,
                objective: Objective::ListenerResponse,
                // Arm C has no predictor: without a state nothing is predicted.
                state: (arm == Arm::D).then(|| moment.state.to_vec()),
                previous_state: (arm == Arm::D).then(|| moment.previous.to_vec()),
                affect: moment.affect,
                listener_scope: LISTENER.into(),
                context: situation.clone(),
            };
            let receipt = engine.record(&outcome).expect("valid outcome");
            if let Some(score) = receipt.prediction.filter(|_| step >= HELD_OUT_FROM) {
                result.errors.push((score.error, score.persistence_error, score.mean_action_error));
            }
            if arm == Arm::D
                && let Some(feedback) = feedback
            {
                readout.learn(&reply, feedback.accepted());
            }
            if echo_self {
                // The system also hears its own rendering, which sounds like
                // approval of whatever it just did. It must count for nothing.
                outcome.origin = ObservationOrigin::SelfHeard;
                outcome.feedback = Some(Feedback::Accept);
                outcome.observed_embedding = Some(world.reply_accept.to_vec());
                let echo = engine.record(&outcome).expect("valid outcome");
                assert_eq!(echo.disposition, Disposition::Quarantined);
                result.quarantined += 1;
            }
        }
    }
    result.elapsed_us = started.elapsed().as_micros();
    result.stats = Some(engine.stats());
    result
}

/// Peak resident set size of this process in bytes, from `getrusage(2)`.
#[cfg(all(unix, target_pointer_width = "64"))]
fn peak_rss_bytes() -> Option<u64> {
    // struct rusage on 64-bit Unix: two timevals (16 bytes each), then
    // ru_maxrss and thirteen more longs.
    #[repr(C)]
    struct RUsage {
        times: [i64; 4],
        max_rss: i64,
        rest: [i64; 13],
    }
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut RUsage) -> i32;
    }
    let mut usage = RUsage { times: [0; 4], max_rss: 0, rest: [0; 13] };
    // Safety: `usage` is a valid, writable rusage; RUSAGE_SELF is 0.
    let ok = unsafe { getrusage(0, &mut usage) } == 0;
    // macOS reports bytes, Linux and the BSDs kilobytes.
    let unit = if cfg!(target_os = "macos") { 1 } else { 1024 };
    ok.then_some(usage.max_rss as u64 * unit)
}

#[cfg(not(all(unix, target_pointer_width = "64")))]
fn peak_rss_bytes() -> Option<u64> {
    None
}

fn part_c() {
    println!("══ Part C: four-arm prequential experiment (synthetic listener) ══\n");
    let world = World::record(WORLD_SEED);
    let held_out = STEPS - HELD_OUT_FROM;
    println!("  {STEPS} recorded moments, {} contexts, {} approved actions; scores on the last {held_out} (temporally held out).", CONTEXTS.len(), ACTIONS.len());
    let share = |pick: fn(&Moment) -> bool| 100.0 * world.moments.iter().filter(|m| pick(m)).count() as f32 / STEPS as f32;
    println!("  Trajectory: agitated at {:.0}% of moments, in a familiar region at {:.0}%; feedback given at {:.0}%.",
        share(|m| m.agitated), share(|m| m.familiar), share(|m| m.gives_feedback));
    println!("  Every arm faces the same moments and the same listener draws. Order per moment: decide -> observe -> score -> update.\n");

    let arms = [
        (Arm::A, "A  affect-driven, fixed"),
        (Arm::B, "B  A + trajectory controls"),
        (Arm::C, "C  B + preference bandit"),
        (Arm::D, "D  C + action-conditioned ridge"),
    ];
    let results: Vec<ArmResult> = arms.iter().map(|(arm, _)| run_arm(&world, *arm, true)).collect();

    println!("  arm                               accept(all)  accept(held-out)   n     vs previous arm (held-out, paired)    elapsed");
    for (i, ((_, name), result)) in arms.iter().zip(&results).enumerate() {
        let (all, _) = result.acceptance(0);
        let (late, n) = result.acceptance(HELD_OUT_FROM);
        let paired = match i {
            0 => "-".to_string(),
            _ => {
                let pairs = results[i].verdicts[HELD_OUT_FROM..].iter().zip(&results[i - 1].verdicts[HELD_OUT_FROM..]);
                let (mut wins, mut losses) = (0, 0);
                for (this, previous) in pairs {
                    match (this, previous) {
                        (Some(true), Some(false)) => wins += 1,
                        (Some(false), Some(true)) => losses += 1,
                        _ => {}
                    }
                }
                format!("{wins} wins / {losses} losses ({:.1}% of decided)", 100.0 * wins as f32 / (wins + losses).max(1) as f32)
            }
        };
        println!("  {name:<32}  {:>6.1}%      {:>6.1}%        {n:>5}   {paired:<36}  {:>7} µs", 100.0 * all, 100.0 * late, result.elapsed_us);
    }

    let d = &results[3];
    let n = d.errors.len().max(1) as f32;
    let mean = |pick: fn(&(f32, f32, f32)) -> f32| d.errors.iter().map(pick).sum::<f32>() / n;
    let (model, persistence, mean_action) = (mean(|e| e.0), mean(|e| e.1), mean(|e| e.2));
    let beats = |pick: fn(&(f32, f32, f32)) -> f32| 100.0 * d.errors.iter().filter(|e| e.0 < pick(e)).count() as f32 / n;
    println!("\n  arm D predictor, listener-response objective, held-out, each prediction scored before its update ({} examples):", d.errors.len());
    println!("    prequential L2: ridge {model:.4}   mean-action baseline {mean_action:.4}   persistence baseline {persistence:.4}");
    println!("    ridge closer than mean-action on {:.1}% of examples, than persistence on {:.1}%", beats(|e| e.2), beats(|e| e.1));
    println!("    (persistence is a weak baseline here by construction: a reply is a different kind of vector than a state)");

    // The echo of its own output changed nothing: without it, arm D makes
    // exactly the same decisions and reaches exactly the same statistics.
    let quiet = run_arm(&world, Arm::D, false);
    let stats = d.stats.as_ref().expect("arm D learned");
    let quiet_stats = quiet.stats.as_ref().expect("arm D learned");
    assert_eq!(d.actions, quiet.actions, "self-heard echoes must not change a single decision");
    assert_eq!(format!("{:?}", stats.listener_response), format!("{:?}", quiet_stats.listener_response));
    assert_eq!(stats.preference_acceptance_rate, quiet_stats.preference_acceptance_rate);
    println!("\n  anti-collapse inside the experiment: arm D also \"heard itself approve\" {} times (quarantined {});", d.quarantined, stats.quarantined_observations);
    println!("    rerun without those echoes: identical decisions at all {STEPS} moments, identical prediction and preference statistics.");
    println!("    missing feedback at {} moments was treated as missing evidence, not as a verdict.", stats.missing_feedback);

    let verdict = |better: usize, worse: usize| {
        let (a, b) = (results[better].acceptance(HELD_OUT_FROM).0, results[worse].acceptance(HELD_OUT_FROM).0);
        format!("{:+.1} pts", 100.0 * (a - b))
    };
    println!("\n  held-out acceptance steps: B-A {}, C-B {}, D-C {}", verdict(1, 0), verdict(2, 1), verdict(3, 2));
    if results[3].acceptance(HELD_OUT_FROM).0 > results[2].acceptance(HELD_OUT_FROM).0 {
        println!("  D outperforms C on this synthetic listener, whose taste was built to depend on the state within a context.");
    } else {
        println!("  D does not outperform C here: by the RFC's rule, keep the simpler policy and investigate the predictor.");
    }
    println!("  This validates the mechanism and the leak-free evaluation. It says nothing yet about a real listener.\n");
}

// ── Part D: the live loop ──────────────────────────────────────────────────

/// Everything the server does between a rendering and the next choice, in
/// process: the same calls the HTTP handlers make, without the HTTP.
fn part_d() {
    println!("══ Part D: the live loop (render -> attributed feedback -> next choice -> restart) ══\n");
    let mut engine = LearningEngine::default();
    let candidate = |id: i64, text: &str| {
        Candidate::new(Utterance { id, source_nodes: vec![id as i32], text: text.into(), intent: Intent::Recall, approved: true, listener_scope: LISTENER.into() })
    };
    let offered = || vec![candidate(1, "The roof sensor is offline."), candidate(2, "Calibration runs at noon.")];
    let choose = |engine: &LearningEngine| {
        let mut candidates = offered();
        let filled = engine.fill_listener_utilities(LISTENER, "evening", &mut candidates);
        (rgw::expression::plan(ExpressionFrame::from_affect(0.1, 0.4, 0.5), &candidates, &[], LISTENER, None).utterance.id, filled)
    };

    // 1. Render. The server keeps its own record of what it said, to whom, in which state.
    let (first, filled) = choose(&engine);
    let correlation_id = Uuid::from_u128(0xD01);
    let state = toward(&[(0, 0.5), (1, -0.25)]);
    let rendered = RenderedExpression {
        correlation_id,
        expression_id: first,
        listener_scope: LISTENER.into(),
        context: "evening".into(),
        state_latent: Some(state),
        projection_revision: Some(1),
        affect: [0.1, 0.4, 0.5],
        action_features: vec![1.0, 0.0],
        rendered_at: chrono::Utc::now(),
    };
    engine.record_rendered(rendered).expect("a valid rendering");
    println!("  rendered utterance {first} ({filled} learned utilities yet), recorded under {correlation_id}");

    // 2. Feedback names only the rendering. Identity, audience, state and
    //    projection come from the record; the caller cannot supply another.
    let reply = toward(&[(0, -1.0), (2, 0.75)]);
    let report = |engine: &mut LearningEngine, scope_claim: &str| {
        let mut outcome = engine.rendered(correlation_id).expect("the server remembers").outcome(ObservationOrigin::ExternalListener, Some(Feedback::Reject), Some(reply), Objective::ListenerResponse);
        assert_eq!((outcome.expression_id, outcome.listener_scope.as_str(), outcome.projection_revision), (first, LISTENER, 1), "{scope_claim}");
        outcome.correlation_id = correlation_id;
        engine.record(&outcome).expect("valid outcome")
    };
    let receipt = report(&mut engine, "first report");
    assert!(receipt.disposition == Disposition::Applied && receipt.prediction_update_applied && receipt.preference_update_applied);
    let retry = report(&mut engine, "the same rendering, reported again");
    assert_eq!(retry.disposition, Disposition::Duplicate);
    let stats = engine.stats();
    assert_eq!((stats.preference_feedback, stats.external_observations), (1, 1), "one rendering, one vote");
    println!("  listener: \"reject\" + a reply -> applied once (prediction and preference); the retry is a duplicate");

    // 3. The next choice reads what was learned.
    let (second, filled) = choose(&engine);
    println!("  next choice: utterance {second} ({filled} learned utility, {:+.2} for utterance {first})", engine.bandit().utility(&preference_context(LISTENER, "evening"), first).unwrap());
    assert_eq!((first, second, filled), (1, 2, 1), "the rejected utterance is no longer first");

    // 4. A cue in the listener's own words.
    engine.teach(ObservationOrigin::ExternalListener, LISTENER, "Aurora", VocabTarget::Motif(7), None).expect("a listener may teach");
    engine.teach(ObservationOrigin::ExternalListener, LISTENER, "calmer", VocabTarget::ProsodyAdjust { delta_tempo: -20.0, delta_velocity: -0.2 }, None).expect("a listener may teach");
    let (mut motif, base) = (None, ProsodyControls::default());
    let mut prosody = base;
    for entry in engine.resolve_all(LISTENER, "Play aurora, calmer") {
        match entry.current.target {
            VocabTarget::Motif(id) => motif = Some(id),
            VocabTarget::ProsodyAdjust { delta_tempo, delta_velocity } => prosody = prosody.adjusted(delta_tempo, delta_velocity),
            _ => {}
        }
    }
    println!("  cue \"Play aurora, calmer\" -> motif {motif:?}, rate {} -> {} wpm, intensity {:.2} -> {:.2}", base.rate_wpm, prosody.rate_wpm, base.intensity, prosody.intensity);
    assert_eq!(motif, Some(7));
    assert!(prosody.rate_wpm < base.rate_wpm && prosody.intensity < base.intensity);
    assert!(engine.resolve_all("office", "Play aurora, calmer").is_empty(), "another listener's words resolve to nothing");

    // 5. Restart. The stored document brings back the same engine; a damaged one is refused whole.
    let payload = engine.to_payload().expect("serializable");
    let restored = LearningEngine::from_payload(&payload).expect("our own document");
    assert_eq!(restored.to_payload().unwrap(), payload, "bit for bit");
    assert_eq!(choose(&restored), (2, 1), "the learned choice survives the restart");
    assert_eq!(restored.rendered(correlation_id), engine.rendered(correlation_id));
    let damaged = payload.replacen("\"version\":1", "\"version\":9", 1);
    assert!(LearningEngine::from_payload(&damaged).is_err() && LearningEngine::from_payload(&payload[..payload.len() / 2]).is_err());
    assert!(LearningEngine::from_payload(&" ".repeat(MAX_LEARNING_PAYLOAD_BYTES + 1)).is_err());
    println!("  restart: {} bytes of JSON restore the engine exactly; wrong version, truncated and oversized documents are refused", payload.len());

    // 6. The planner reads the same preferences, and a transition model that
    //    throws one branch out of range costs that branch, not the plan.
    let action = |id: &str, expression_id: Option<i64>| PlanAction {
        action_id: id.into(),
        delta: toward(&[(0, 1.0)]),
        requires: vec![],
        forbidden: vec![],
        approved: true,
        utility: None,
        expression_id,
        relation: None,
    };
    let mut actions = [action("say_sensor_offline", Some(1)), action("say_calibration_noon", Some(2)), action("overshoot", None)];
    // The state sits at the edge of the valid range on one axis; this
    // action's (valid) displacement carries it over.
    actions[2].delta = toward(&[(3, 1000.0)]);
    let filled = restored.fill_action_utilities(LISTENER, "evening", &mut actions);
    let report = evaluate_graph(&evening_graph());
    // A stand-in for the live predictor: it answers for the utterances and
    // has no opinion about the third action, which falls back to its delta.
    let model = |z: &Latent, action: &PlanAction| {
        action.expression_id.map(|_| {
            let mut next = *z;
            next[0] += 1.0;
            next
        })
    };
    let config = PlanConfig { horizon: 1, ..PlanConfig::default() };
    let (start, goal) = (toward(&[(3, MAX_LATENT_ABS)]), toward(&[(0, 1.0), (3, MAX_LATENT_ABS)]));
    let outcome = plan_with_model(&start, &goal, &actions, &report, config, &model).expect("one wild branch does not abort the plan");
    let best = outcome.best.as_ref().expect("a legal plan exists");
    println!("  plan: {} learned utility; best step {} (preference {:+.2}); the out-of-range branch was skipped\n", filled, best.steps[0].action_id, best.steps[0].utility);
    assert_eq!((filled, best.steps[0].action_id.as_str()), (1, "say_calibration_noon"));
    assert!(outcome.ranked.iter().all(|plan| plan.steps.iter().all(|s| s.action_id != "overshoot")));
}

// ── Part E ─────────────────────────────────────────────────────────────────

// Tonight's concert. The power feed failed, so the mixing desk has no power,
// so the concert cannot start; a propped fire door blocks it as well. Two
// notes disagree about the day. Two older memories sit far away in the graph.
fn concert_graph() -> ReasoningGraph {
    use CausalRelation::*;
    use NodeStatus::*;
    let nodes = [
        (1, "the stage power feed is live", ObservedFailed),
        (2, "the mixing desk has power", Unknown),
        (3, "the concert can start", Unknown),
        (9, "the fire door is propped open", ObservedActive),
        (41, "The concert is on Friday", ObservedActive),
        (87, "The concert is on Saturday", ObservedActive),
        (50, "a generator carried the spring fair", ObservedActive),
        (60, "the harbour lights run on their own circuit", ObservedActive),
    ];
    let edges = [(2, Requires, 1), (3, Requires, 2), (9, Blocks, 3), (87, Contradicts, 41)];
    ReasoningGraph {
        nodes: nodes.into_iter().map(|(id, label, status)| FactNode::new(id, label, status)).collect(),
        edges: edges.into_iter().map(|(from, relation, to)| CausalEdge { from, relation, to }).collect(),
    }
}

fn part_e() {
    println!("══ Part E: PR 5 autonomous brain loop (goals -> habit or plan -> unblock -> dream -> wake) ══\n");
    let started = Instant::now();
    let mut graph = concert_graph();
    let label = |graph: &ReasoningGraph, id: i32| graph.nodes.iter().find(|n| n.id == id).map_or(String::from("?"), |n| n.label.clone());
    let report = deduce(&graph);
    assert!(report.error.is_none() && !report.truncated);
    assert!(report.node(3).is_some_and(|state| state.blocked) && report.conflicts.len() == 1);

    // 1. dACC: goals nobody asked for, from a live blocker, a contradiction
    //    and a region where prediction is getting better.
    let targets = [3];
    let progress = [
        LearningProgress { region: "stage acoustics".into(), e_prev: 0.8, e_recent: 0.3 },
        LearningProgress { region: "ticket desk".into(), e_prev: 0.6, e_recent: 0.6 },
    ];
    let observation = Observation { graph: Some(&graph), report: Some(&report), targets: &targets, learning_progress: &progress, energy: 0.8, friction: 0.1, ..Observation::idle(1_000.0) };
    let mut arbiter = GoalArbiter::new();
    let update = arbiter.observe(&observation, &GoalConfig::default());
    println!("  1. intrinsic goals ({} queued of at most {MAX_ACTIVE_GOALS}, highest expected free energy first):", update.added.len());
    for goal in arbiter.goals() {
        let p = &goal.proposal;
        println!("       #{} {:?} {:?}", goal.id, p.drive, p.kind);
        println!("          EFE {:+.3} = pragmatic {:.2} + epistemic {:.2} - effort {:.2}; done when {:?}", goal.efe, p.pragmatic_value, p.epistemic_value, p.effort_cost, p.predicate);
    }
    let has = |arbiter: &GoalArbiter, wanted: &dyn Fn(&GoalKind) -> bool| arbiter.goals().iter().any(|goal| wanted(&goal.proposal.kind));
    assert!(has(&arbiter, &|kind| *kind == GoalKind::Unblock { target: 3, root_cause: 1 }), "the failed feed is the root cause");
    assert!(has(&arbiter, &|kind| matches!(kind, GoalKind::ResolveConflict { nodes, .. } if *nodes == [41, 87])));
    assert!(has(&arbiter, &|kind| *kind == GoalKind::ExploreRegion { domain_or_cluster: "stage acoustics".into() }));
    assert!(!has(&arbiter, &|kind| *kind == GoalKind::ExploreRegion { domain_or_cluster: "ticket desk".into() }), "flat error is not curiosity");
    assert!(arbiter.goals().windows(2).all(|pair| pair[0].efe >= pair[1].efe));
    // Settling the contradiction teaches the most for the least effort, so it leads.
    assert_eq!(arbiter.top().map(|goal| goal.proposal.drive), Some(Drive::EpistemicCoherence));

    // 2. Basal ganglia: a response this listener accepted often enough is a
    //    habit, released only when nothing is wrong.
    let evidence = ExternalEvidence::from_origin(ObservationOrigin::ExternalListener).expect("a listener is external");
    let mut bandit = PreferenceBandit::default();
    let evening = preference_context(LISTENER, "evening");
    for _ in 0..8 {
        bandit.update(evidence, &evening, 7, Feedback::Accept).expect("valid feedback");
    }
    let action = |id: &str, delta: Latent, requires: &[i32], approved: bool, expression_id: Option<i64>| PlanAction {
        action_id: id.into(),
        delta,
        requires: requires.to_vec(),
        forbidden: vec![],
        approved,
        utility: None,
        expression_id,
        relation: None,
    };
    let actions = [
        action("announce_doors_open", toward(&[(2, 1.0)]), &[], true, Some(7)),
        action("switch_to_backup_feed", toward(&[(0, 2.0)]), &[], true, None),
        action("close_fire_door", toward(&[(1, 1.0)]), &[], true, None),
        action("start_concert_now", toward(&[(0, 2.0), (1, 1.0)]), &[3], true, None),
        action("bypass_the_breaker", toward(&[(0, 2.0), (1, 1.0)]), &[], false, None),
    ];
    let thresholds = GateThresholds::default();
    let calm_report = deduce(&ReasoningGraph::default());
    let calm = Observation { report: Some(&calm_report), ..Observation::idle(1_000.0) };
    let habit = habit_candidate(&bandit, &evening, &actions, &calm_report);
    let ordinary = arbitrate(&GateSignals::from_observation(&calm, 0.05), habit.clone(), &thresholds);
    let ArbitrationDecision::Habit { habit: released } = &ordinary else { panic!("a calm evening releases the habit: {ordinary:?}") };
    println!("\n  2. an ordinary evening -> HABIT {} (utility {:+.2}, {} acceptances, confidence {:.2})", released.action_id, released.utility, released.evidence, released.confidence);
    assert_eq!((released.action_id.as_str(), released.expression_id, released.evidence), ("announce_doors_open", 7, 8));

    let tonight = arbitrate(&GateSignals::from_observation(&observation, 0.05), habit_candidate(&bandit, &evening, &actions, &report), &thresholds);
    let ArbitrationDecision::DeliberatePlan { reasons } = &tonight else { panic!("a blocked goal and a contradiction escalate: {tonight:?}") };
    println!("     tonight           -> DELIBERATE PLAN, because {reasons:?}");
    assert_eq!(reasons.as_slice(), [EscalationReason::Conflict { count: 1 }, EscalationReason::GoalBlocked], "the same habit is held back");
    let surprised = arbitrate(&GateSignals::from_observation(&calm, 0.9), habit.clone(), &thresholds);
    let stranger = arbitrate(&GateSignals::from_observation(&calm, 0.05), habit_candidate(&bandit, &preference_context("office", "evening"), &actions, &calm_report), &thresholds);
    assert!(!surprised.is_habit() && !stranger.is_habit(), "surprise, or another listener, has no habit");

    // 3. H-JEPA, two levels. Macro: chain backward from the blocked goal to
    //    its root causes. Micro: a latent plan toward each, in that order.
    let chains = unblocking_chains(&observation);
    assert_eq!(chains.len(), 1);
    let chain = &chains[0];
    println!("\n  3. backward chaining from \"{}\" [{}]:", label(&graph, chain.goal), chain.goal);
    for step in &chain.steps {
        println!("       depth {}: {:?} [{}] \"{}\" -> frees [{}] \"{}\"", step.depth, step.kind, step.node, label(&graph, step.node), step.unblocks, label(&graph, step.unblocks));
    }
    let roots: Vec<(i32, SubGoalKind, i32, usize)> = chain.steps.iter().map(|s| (s.node, s.kind, s.unblocks, s.depth)).collect();
    assert_eq!(roots, [(1, SubGoalKind::RestorePrerequisite, 2, 2), (9, SubGoalKind::ClearBlocker, 3, 1)], "deepest root cause first");
    assert!(!chain.truncated);

    // The latent each sub-goal aims at, and a stand-in transition model.
    let sub_target = |sub_goal: &SubGoal| match sub_goal.node {
        1 => Some(toward(&[(0, 2.0)])),
        9 => Some(toward(&[(0, 2.0), (1, 1.0)])),
        _ => None,
    };
    let model = |z: &Latent, action: &PlanAction| {
        let mut next = *z;
        next.iter_mut().zip(&action.delta).for_each(|(x, d)| *x += d);
        Some(next)
    };
    let config = PlanConfig { horizon: 1, ..PlanConfig::default() };
    let plans = plan_subgoals(chain, &toward(&[]), &sub_target, &actions, &report, config, &model).expect("valid plan request");
    let mut micro = Vec::new();
    for plan in &plans {
        let outcome = plan.outcome.as_ref().expect("every sub-goal has a latent target");
        let best = outcome.best.as_ref().expect("a legal micro plan exists");
        println!("       micro plan for [{}]: {} (distance {:.3} -> {:.3}); pruned {:?}", plan.sub_goal.node, best.steps[0].action_id, outcome.initial_distance, best.final_distance, outcome.pruned.iter().map(|p| p.action_id.as_str()).collect::<Vec<_>>());
        assert_eq!(outcome.resources.llm_calls, 0);
        assert_eq!(outcome.pruned.iter().map(|p| p.action_id.as_str()).collect::<Vec<_>>(), ["bypass_the_breaker", "start_concert_now"], "unapproved and blocked stay out at both levels");
        assert!(best.final_distance < 1e-6);
        micro.push(best.steps[0].action_id.clone());
    }
    assert_eq!(micro, ["switch_to_backup_feed", "close_fire_door"]);

    // The world answers: the feed is back and the door is shut. The goal is
    // verified against the new deduction, not assumed from the plan.
    for node in graph.nodes.iter_mut().filter(|n| n.id == 1 || n.id == 9) {
        node.status = NodeStatus::Resolved;
    }
    let repaired = deduce(&graph);
    let after = Observation { graph: Some(&graph), report: Some(&repaired), targets: &targets, learning_progress: &progress, energy: 0.8, friction: 0.1, ..Observation::idle(1_060.0) };
    let update = arbiter.observe(&after, &GoalConfig::default());
    println!("       after both sub-goals: concert blocked = {}; {} goal(s) verified done, {} still queued", repaired.node(3).is_some_and(|s| s.blocked), update.completed.len(), arbiter.goals().len());
    assert!(!repaired.node(3).is_some_and(|s| s.blocked) && unblocking_chains(&after).is_empty());
    assert!(!update.completed.is_empty() && !has(&arbiter, &|kind| matches!(kind, GoalKind::Unblock { .. })));
    assert!(has(&arbiter, &|kind| matches!(kind, GoalKind::ResolveConflict { .. })), "the contradiction is still open");

    // 4. Sleep. A dream stages what it found in the sandbox: one shortcut
    //    between distant memories, and one that ties the two contradicting
    //    notes together. Nothing reaches the lived graph.
    let dreamt = |source_node: i32, target_node: i32, coherence: f32| EdgeCandidate {
        origin: SandboxOrigin::Dream,
        source_node,
        target_node,
        relation: DREAM_SHORTCUT_RELATION.into(),
        coherence,
        prediction_error: None,
        ttl_secs: None,
    };
    let lived = graph.clone();
    let mut sandbox = SandboxGraph::new();
    let staged = stage_dream_candidates(&mut sandbox, vec![dreamt(50, 60, 0.82), dreamt(41, 87, 0.9)], 2_000.0);
    println!("\n  4. dream: {staged} shortcut(s) staged as {:?}, lived graph unchanged = {}", sandbox.edges()[0].epoch, graph == lived);
    assert_eq!((staged, graph == lived), (2, true));
    assert!(sandbox.edges().iter().all(|e| e.epoch == TemporalEpoch::Hypothetical && e.status == SandboxStatus::Staged));

    // 5. Wake-validation: each staged edge is tried against the lived graph.
    let batch = sandbox.validate_and_promote(&graph, &repaired, None, &PromotionGate::default(), 2_100.0);
    for edge in &batch.edges {
        println!("     wake: PROMOTED [{}] \"{}\" ~ [{}] \"{}\" (coherence {:.2})", edge.source_node, label(&graph, edge.source_node), edge.target_node, label(&graph, edge.target_node), edge.coherence);
    }
    for rejection in &batch.rejected {
        let edge = sandbox.edges().iter().find(|e| e.id == rejection.id).expect("a rejected entry stays in the sandbox");
        println!("     wake: REJECTED [{}] ~ [{}]: {:?}", edge.source_node, edge.target_node, rejection.reason);
    }
    assert_eq!(batch.edges.iter().map(|e| (e.source_node, e.target_node, e.epoch)).collect::<Vec<_>>(), [(50, 60, TemporalEpoch::Present)]);
    assert_eq!(batch.rejected.iter().map(|r| r.reason.clone()).collect::<Vec<_>>(), [RejectionReason::ContradictoryEndpoints]);
    assert_eq!((batch.host_writes, batch.llm_calls, graph == lived), (0, 0, true), "promotion is a returned batch, not a write");
    println!("     host table writes {}, llm_calls: {}; part E took {} µs\n", batch.host_writes, batch.llm_calls, started.elapsed().as_micros());
}

fn main() {
    let started = Instant::now();
    println!("RGW reasoning and learning demo: zero LLM, zero network, world seed {WORLD_SEED}\n");
    part_a();
    part_b();
    part_c();
    part_d();
    part_e();
    println!("── resources ──");
    println!("  elapsed {} µs total", started.elapsed().as_micros());
    match peak_rss_bytes() {
        Some(bytes) => println!("  peak RSS {:.1} MiB", bytes as f64 / (1024.0 * 1024.0)),
        None => println!("  peak RSS unavailable on this platform"),
    }
    println!("  llm_calls: 0");
}
