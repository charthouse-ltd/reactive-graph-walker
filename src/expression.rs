//! Deterministic grounded expression (RGW-JEPA, PR 2). No language model.
//!
//! Two things are kept apart on purpose:
//!
//!   * the [`ExpressionFrame`]: affect plus a lossy summary of the latent
//!     trajectory. It decides *how* something is expressed (tempo, tension,
//!     speaking rate), never *what* is said.
//!   * the [`FactPacket`]: approved utterances that survived the scope gate,
//!     carried as exact text. Facts never pass through a vector.
//!
//! The frame is basis-invariant. A refitted PCA projection may flip or rotate
//! its axes, so only distances and angles between latent states are read,
//! never a coordinate.
//!
//! Everything here is pure: no database, no learning, no affect mutation.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::core::SelfModel;
use crate::music::MusicParams;
use crate::predictor::{Latent, TrajectoryObservation};

/// Upper bound of a reported latent distance.
pub const MAX_LATENT_DISTANCE: f32 = 4.0;
/// Distance at which a known latent region counts as 1/e familiar.
const FAMILIAR_RADIUS: f64 = 0.25;
/// Familiarity reported when nothing is known either way.
const NEUTRAL_FAMILIARITY: f32 = 0.5;

/// Longest approved utterance accepted into a packet, in characters.
pub const MAX_UTTERANCE_CHARS: usize = 500;
/// Facts kept in a packet after ranking.
pub const MAX_FACTS: usize = 8;
/// Candidates considered per packet.
pub const MAX_CANDIDATES: usize = 64;
/// Relations considered per packet.
pub const MAX_RELATIONS: usize = 64;
/// Provenance ids one utterance may carry.
pub const MAX_SOURCE_NODES_PER_UTTERANCE: usize = 32;
/// Provenance ids across all candidates of one request.
pub const MAX_TOTAL_SOURCE_NODES: usize = 512;

// Ranking weights. The predicted-proximity term is deliberately the smallest:
// a prediction may nudge the order, never carry it.
const W_CONSENSUS: f32 = 0.35;
const W_RELEVANCE: f32 = 0.30;
const W_PREDICTED_PROXIMITY: f32 = 0.15;
const W_LISTENER_UTILITY: f32 = 0.20;
const W_REPETITION: f32 = 0.40;

// ── Expression frame ───────────────────────────────────────────────────────

/// How the current cognitive state should sound.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExpressionFrame {
    /// -1..1.
    pub valence: f32,
    /// 0..1.
    pub arousal: f32,
    /// 0..1.
    pub energy: f32,
    /// L2 distance between the last two latent states.
    #[serde(default)]
    pub latent_speed: f32,
    /// Angle in radians (0..π) between the last two latent displacements.
    #[serde(default)]
    pub trajectory_turn: f32,
    /// Predicted L2 displacement from the current state. `None` without
    /// predictor evidence, which is not the same as a predicted standstill.
    #[serde(default)]
    pub predicted_motion: Option<f32>,
    /// Calibrated 0..1 error of an *earlier* prediction against what was then
    /// observed. `None` when nothing has been resolved, which is not the same
    /// as a measured zero.
    #[serde(default)]
    pub resolved_surprise: Option<f32>,
    /// 0..1: how close the current state is to an earlier one.
    #[serde(default = "neutral_familiarity")]
    pub familiarity: f32,
}

fn neutral_familiarity() -> f32 {
    NEUTRAL_FAMILIARITY
}

fn bounded(value: f32, low: f32, high: f32, fallback: f32) -> f32 {
    if value.is_finite() { value.clamp(low, high) } else { fallback }
}

/// Sub-rounding noise of a refitted basis must not change what is played.
///
/// Trajectory quantities are rounded to 0.001. That is a tolerance, not a
/// guarantee: geometrically the frame is basis-invariant, but two bases whose
/// floating-point results straddle a rounding boundary (…0.3395 → 0.339 or
/// 0.340) can still differ by one step of 0.001, and a step that crosses a
/// composer threshold changes what is played.
fn quantized(value: f64, high: f32) -> Option<f32> {
    value.is_finite().then(|| ((value * 1000.0).round() / 1000.0) as f32).map(|v| v.clamp(0.0, high))
}

impl ExpressionFrame {
    /// Affect only: the fallback when the predictor is off or has no evidence.
    pub fn from_affect(valence: f32, arousal: f32, energy: f32) -> ExpressionFrame {
        ExpressionFrame {
            valence: bounded(valence, -1.0, 1.0, 0.0),
            arousal: bounded(arousal, 0.0, 1.0, 0.5),
            energy: bounded(energy, 0.0, 1.0, 0.5),
            latent_speed: 0.0,
            trajectory_turn: 0.0,
            predicted_motion: None,
            resolved_surprise: None,
            familiarity: NEUTRAL_FAMILIARITY,
        }
    }

    /// Every field finite and inside its range, whatever came in.
    pub fn sanitized(self) -> ExpressionFrame {
        ExpressionFrame {
            latent_speed: bounded(self.latent_speed, 0.0, MAX_LATENT_DISTANCE, 0.0),
            trajectory_turn: bounded(self.trajectory_turn, 0.0, std::f32::consts::PI, 0.0),
            predicted_motion: self.predicted_motion.filter(|m| m.is_finite()).map(|m| m.clamp(0.0, MAX_LATENT_DISTANCE)),
            resolved_surprise: self.resolved_surprise.filter(|s| s.is_finite()).map(|s| s.clamp(0.0, 1.0)),
            familiarity: bounded(self.familiarity, 0.0, 1.0, NEUTRAL_FAMILIARITY),
            ..ExpressionFrame::from_affect(self.valence, self.arousal, self.energy)
        }
    }
}

fn distance(a: &Latent, b: &Latent) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>().sqrt()
}

/// Angle between the displacements `a → b` and `b → c`; 0 when either is still.
fn turn(a: &Latent, b: &Latent, c: &Latent) -> f64 {
    let (mut dot, mut first, mut second) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        let (u, v) = (b[i] as f64 - a[i] as f64, c[i] as f64 - b[i] as f64);
        dot += u * v;
        first += u * u;
        second += v * v;
    }
    let scale = (first * second).sqrt();
    if scale <= 1e-12 || !scale.is_finite() { 0.0 } else { (dot / scale).clamp(-1.0, 1.0).acos() }
}

/// Build the frame from affect and, when there is one, a predictor
/// observation. Reads both; changes neither.
pub fn expression_frame(sm: &SelfModel, observation: Option<&TrajectoryObservation>) -> ExpressionFrame {
    let mut frame = ExpressionFrame::from_affect(sm.valence, sm.arousal, sm.energy);
    let Some(observation) = observation else { return frame };
    let finite = |z: &Latent| z.iter().all(|x| x.is_finite());
    let states = &observation.states;
    let Some(current) = states.last().filter(|_| states.iter().all(finite)) else { return frame };

    if let [.., previous, _] = states.as_slice() {
        frame.latent_speed = quantized(distance(previous, current), MAX_LATENT_DISTANCE).unwrap_or(0.0);
    }
    if let [.., first, second, _] = states.as_slice() {
        frame.trajectory_turn = quantized(turn(first, second, current), std::f32::consts::PI).unwrap_or(0.0);
    }
    frame.predicted_motion = observation
        .predicted_next
        .as_ref()
        .filter(|p| finite(p))
        .and_then(|p| quantized(distance(current, p), MAX_LATENT_DISTANCE));
    frame.resolved_surprise = observation.resolved_surprise.and_then(|s| quantized(s as f64, 1.0));
    let nearest = observation.known_regions.iter().filter(|z| finite(z)).map(|z| distance(current, z)).reduce(f64::min);
    if let Some(familiarity) = nearest.and_then(|d| quantized((-d / FAMILIAR_RADIUS).exp(), 1.0)) {
        frame.familiarity = familiarity;
    }
    frame
}

/// The frame of the running instance. Affect only while `RGW_JEPA_MODE=off`
/// (the default) or before the predictor has evidence.
pub fn current_frame(sm: &SelfModel) -> ExpressionFrame {
    let observation = crate::predictor::engine().and_then(|engine| engine.trajectory_observation());
    expression_frame(sm, observation.as_ref())
}

// ── Grounded speech ────────────────────────────────────────────────────────

/// What an utterance is for. Deliberately a short closed list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Intent {
    #[default]
    Recall,
    Ask,
    Confirm,
    Uncertainty,
    Conflict,
    AcknowledgeCorrection,
    Clarify,
    Silence,
}

/// Something that may be said, to one audience, once approved. Being stored
/// in the graph does not make a memory speakable: `approved` and
/// `listener_scope` are separate decisions and both default to closed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Utterance {
    pub id: i64,
    #[serde(default)]
    pub source_nodes: Vec<i32>,
    pub text: String,
    #[serde(default)]
    pub intent: Intent,
    #[serde(default)]
    pub approved: bool,
    #[serde(default)]
    pub listener_scope: String,
}

/// Whether the content was observed or is only a predicted neighbour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactStatus {
    #[default]
    Observed,
    Predicted,
}

/// An utterance offered for selection, with its ranking features (each 0..1,
/// except `listener_utility`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    #[serde(flatten)]
    pub utterance: Utterance,
    #[serde(default)]
    pub status: FactStatus,
    #[serde(default)]
    pub consensus: f32,
    #[serde(default)]
    pub relevance: f32,
    #[serde(default)]
    pub predicted_proximity: f32,
    /// How this listener values the utterance, in `-1..=1`: liked above
    /// zero, disliked below. `None` is no evidence and ranks as zero. When
    /// the caller leaves it out, the routes fill it from learned preference.
    #[serde(default)]
    pub listener_utility: Option<f32>,
    #[serde(default)]
    pub repetition: f32,
}

impl Candidate {
    pub fn new(utterance: Utterance) -> Candidate {
        Candidate {
            utterance,
            status: FactStatus::Observed,
            consensus: 0.0,
            relevance: 0.0,
            predicted_proximity: 0.0,
            listener_utility: None,
            repetition: 0.0,
        }
    }
}

/// How two utterances relate, by utterance id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Relation {
    /// `newer` replaces `older`.
    Supersedes { newer: i64, older: i64 },
    /// The two disagree and neither is known to take precedence.
    Conflicts { a: i64, b: i64 },
}

impl Relation {
    fn ids(&self) -> (i64, i64) {
        match *self {
            Relation::Supersedes { newer, older } => (newer, older),
            Relation::Conflicts { a, b } => (a, b),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectionReason {
    NotApproved,
    OutOfScope,
    Ungrounded,
    Empty,
    TooLong,
    Duplicate,
    OverLimit,
    /// More than [`MAX_SOURCE_NODES_PER_UTTERANCE`] provenance ids.
    TooManySources,
    /// Not among the candidates at all.
    Unknown,
}

/// A request larger than the composer will look at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Oversized {
    Candidates,
    Relations,
    SourceNodes,
    TotalSourceNodes,
}

/// Size limits of one request, checked before anything is composed: at most
/// [`MAX_CANDIDATES`] candidates and [`MAX_RELATIONS`] relations, at most
/// [`MAX_SOURCE_NODES_PER_UTTERANCE`] provenance ids on any candidate and
/// [`MAX_TOTAL_SOURCE_NODES`] over all of them. Reads lengths only.
pub fn check_bounds(candidates: &[Candidate], relations: &[Relation]) -> Result<(), Oversized> {
    if candidates.len() > MAX_CANDIDATES {
        return Err(Oversized::Candidates);
    }
    if relations.len() > MAX_RELATIONS {
        return Err(Oversized::Relations);
    }
    let mut total = 0usize;
    for candidate in candidates {
        let nodes = candidate.utterance.source_nodes.len();
        if nodes > MAX_SOURCE_NODES_PER_UTTERANCE {
            return Err(Oversized::SourceNodes);
        }
        total += nodes;
    }
    if total > MAX_TOTAL_SOURCE_NODES { Err(Oversized::TotalSourceNodes) } else { Ok(()) }
}

/// A candidate that was kept out, by id and reason. Its text is not carried.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rejection {
    pub utterance_id: i64,
    pub reason: RejectionReason,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GroundedFact {
    pub utterance: Utterance,
    pub status: FactStatus,
    pub score: f32,
}

/// Everything speech may draw on: approved, in scope, grounded, ranked.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FactPacket {
    pub listener_scope: String,
    /// Best first.
    pub facts: Vec<GroundedFact>,
    /// Only relations whose two ends are both in `facts`.
    pub relations: Vec<Relation>,
    pub rejected: Vec<Rejection>,
}

impl FactPacket {
    fn fact(&self, id: i64) -> Option<&GroundedFact> {
        self.facts.iter().find(|f| f.utterance.id == id)
    }

    /// Move one fact to the front so it is the one spoken about. `false`
    /// when the packet does not hold it (it was never admitted).
    pub fn promote(&mut self, utterance_id: i64) -> bool {
        match self.facts.iter().position(|f| f.utterance.id == utterance_id) {
            Some(index) => {
                self.facts[..=index].rotate_right(1);
                true
            }
            None => false,
        }
    }
}

/// Bounded ranking score. Only ever applied to candidates that already
/// passed approval and scope.
pub fn rank_score(candidate: &Candidate) -> f32 {
    let unit = |x: f32| bounded(x, 0.0, 1.0, 0.0);
    W_CONSENSUS * unit(candidate.consensus)
        + W_RELEVANCE * unit(candidate.relevance)
        + W_PREDICTED_PROXIMITY * unit(candidate.predicted_proximity)
        + W_LISTENER_UTILITY * bounded(candidate.listener_utility.unwrap_or(0.0), -1.0, 1.0, 0.0)
        - W_REPETITION * unit(candidate.repetition)
}

fn admission(candidate: &Candidate, listener_scope: &str) -> Result<(), RejectionReason> {
    let utterance = &candidate.utterance;
    if !utterance.approved {
        Err(RejectionReason::NotApproved)
    } else if listener_scope.is_empty() || utterance.listener_scope != listener_scope {
        Err(RejectionReason::OutOfScope)
    } else if utterance.source_nodes.is_empty() {
        Err(RejectionReason::Ungrounded)
    } else if utterance.source_nodes.len() > MAX_SOURCE_NODES_PER_UTTERANCE {
        Err(RejectionReason::TooManySources)
    } else if utterance.text.trim().is_empty() {
        Err(RejectionReason::Empty)
    } else if utterance.text.chars().count() > MAX_UTTERANCE_CHARS {
        Err(RejectionReason::TooLong)
    } else {
        Ok(())
    }
}

/// Gate first, rank second: an unapproved or out-of-scope candidate is
/// dropped before any score is computed, so no score can bring it back.
pub fn build_fact_packet(candidates: &[Candidate], relations: &[Relation], listener_scope: &str) -> FactPacket {
    let mut rejected = Vec::new();
    let mut seen = HashSet::new();
    let mut facts = Vec::new();
    for (index, candidate) in candidates.iter().enumerate() {
        let id = candidate.utterance.id;
        let verdict = if index >= MAX_CANDIDATES {
            Err(RejectionReason::OverLimit)
        } else {
            admission(candidate, listener_scope)
                .and_then(|()| if seen.insert(id) { Ok(()) } else { Err(RejectionReason::Duplicate) })
        };
        match verdict {
            Ok(()) => facts.push(GroundedFact {
                utterance: candidate.utterance.clone(),
                status: candidate.status,
                score: rank_score(candidate),
            }),
            Err(reason) => rejected.push(Rejection { utterance_id: id, reason }),
        }
    }
    facts.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.utterance.id.cmp(&b.utterance.id)));
    for dropped in facts.drain(MAX_FACTS.min(facts.len())..) {
        rejected.push(Rejection { utterance_id: dropped.utterance.id, reason: RejectionReason::OverLimit });
    }
    let kept: HashSet<i64> = facts.iter().map(|f| f.utterance.id).collect();
    let relations = relations
        .iter()
        .take(MAX_RELATIONS)
        .filter(|r| {
            let (x, y) = r.ids();
            x != y && kept.contains(&x) && kept.contains(&y)
        })
        .copied()
        .collect();
    FactPacket { listener_scope: listener_scope.to_string(), facts, relations, rejected }
}

/// The approved text, verbatim, closed as a sentence.
fn sentence(text: &str) -> String {
    let text = text.trim();
    if text.ends_with(['.', '!', '?']) { text.to_string() } else { format!("{text}.") }
}

fn silence(listener_scope: &str) -> Utterance {
    Utterance {
        id: 0,
        source_nodes: Vec::new(),
        text: String::new(),
        intent: Intent::Silence,
        approved: true,
        listener_scope: listener_scope.to_string(),
    }
}

/// Compose one bounded utterance from a packet. Approved text is embedded
/// verbatim, so names, numbers and negations survive exactly.
///
///   * nothing admitted → silence
///   * the leading fact is marked [`Intent::Silence`] → silence, whatever
///     relates to it
///   * the leading fact is superseded (or supersedes) → both, newest last
///   * the leading fact conflicts with another, no precedence → a question
///   * the leading fact is only predicted → framed as an expectation
///   * otherwise → the approved text with its own intent
///
/// A silent utterance is never spoken, as either end of a relation: a
/// relation that touches one is ignored. Provenance is the union of the
/// sources used, first occurrence first, at most
/// [`MAX_SOURCE_NODES_PER_UTTERANCE`] per source.
pub fn compose_grounded_speech(packet: &FactPacket) -> Utterance {
    let Some(top) = packet.facts.first() else { return silence(&packet.listener_scope) };
    if top.utterance.intent == Intent::Silence {
        return silence(&packet.listener_scope);
    }
    let composed = |anchor: &GroundedFact, intent: Intent, text: String, sources: &[&GroundedFact]| {
        let mut seen = HashSet::new();
        let source_nodes = sources
            .iter()
            .flat_map(|f| f.utterance.source_nodes.iter().take(MAX_SOURCE_NODES_PER_UTTERANCE))
            .copied()
            .filter(|node| seen.insert(*node))
            .collect();
        Utterance {
            id: anchor.utterance.id,
            source_nodes,
            text,
            intent,
            approved: true,
            listener_scope: packet.listener_scope.clone(),
        }
    };
    // A prediction is a hypothesis: it can neither replace nor contradict
    // something observed. Text marked silent is not quoted by anything.
    let observed = |id: i64| {
        packet.fact(id).filter(|f| f.status == FactStatus::Observed && f.utterance.intent != Intent::Silence)
    };
    let about_top = |r: &&Relation| {
        let (x, y) = r.ids();
        x == top.utterance.id || y == top.utterance.id
    };
    for relation in packet.relations.iter().filter(about_top) {
        if let Relation::Supersedes { newer, older } = *relation
            && let (Some(newer), Some(older)) = (observed(newer), observed(older))
        {
            let text = format!(
                "I remember: {} The newer information says: {}",
                sentence(&older.utterance.text),
                sentence(&newer.utterance.text)
            );
            return composed(newer, Intent::Recall, text, &[older, newer]);
        }
    }
    for relation in packet.relations.iter().filter(about_top) {
        if let Relation::Conflicts { a, b } = *relation
            && let (Some(a), Some(b)) = (observed(a), observed(b))
        {
            let text = format!(
                "I found two different accounts. One says: {} The other says: {} Which one is correct?",
                sentence(&a.utterance.text),
                sentence(&b.utterance.text)
            );
            return composed(top, Intent::Clarify, text, &[a, b]);
        }
    }
    match (top.status, top.utterance.intent) {
        (_, Intent::Silence) => silence(&packet.listener_scope),
        (FactStatus::Predicted, _) => {
            let text = format!("I have not observed this, but I expect: {}", sentence(&top.utterance.text));
            composed(top, Intent::Uncertainty, text, &[top])
        }
        (FactStatus::Observed, intent) => composed(top, intent, sentence(&top.utterance.text), &[top]),
    }
}

/// The last gate before any renderer: approved, for this listener, and
/// something to say.
pub fn speakable(utterance: &Utterance, listener_scope: &str) -> bool {
    utterance.approved
        && !listener_scope.is_empty()
        && utterance.listener_scope == listener_scope
        && utterance.intent != Intent::Silence
        && !utterance.text.trim().is_empty()
}

// ── Prosody ────────────────────────────────────────────────────────────────

pub const MIN_RATE_WPM: u16 = 90;
pub const MAX_RATE_WPM: u16 = 260;
pub const MAX_PITCH_SHIFT: f32 = 6.0;
pub const MAX_PAUSE_MS: u16 = 1200;

/// How an utterance is delivered. Derived from the frame, never from facts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProsodyControls {
    /// Words per minute.
    pub rate_wpm: u16,
    /// Semitones around the voice's own register.
    pub pitch_shift: f32,
    /// Pause at a sentence boundary.
    pub pause_ms: u16,
    /// 0..1.
    pub intensity: f32,
}

impl Default for ProsodyControls {
    fn default() -> Self {
        ProsodyControls { rate_wpm: 170, pitch_shift: 0.0, pause_ms: 150, intensity: 0.6 }
    }
}

impl ProsodyControls {
    /// Arousal and latent speed set the pace, valence the register, energy
    /// the intensity; resolved surprise slows down and lengthens the pause.
    /// Missing surprise evidence contributes nothing (neutral delivery).
    pub fn from_frame(frame: &ExpressionFrame) -> ProsodyControls {
        let f = frame.sanitized();
        let surprise = f.resolved_surprise.unwrap_or(0.0);
        let turn = f.trajectory_turn / std::f32::consts::PI;
        ProsodyControls {
            rate_wpm: (170.0 + 80.0 * (f.arousal - 0.5) + 25.0 * f.latent_speed.min(1.0) - 35.0 * surprise).round() as u16,
            pitch_shift: 3.0 * f.valence + 1.5 * turn,
            pause_ms: (150.0 + 500.0 * surprise + 150.0 * (1.0 - f.familiarity)).round() as u16,
            intensity: 0.3 + 0.5 * f.energy + 0.2 * f.arousal,
        }
        .clamped()
    }

    /// A taught delivery adjustment ("calmer"): `delta_tempo` moves the
    /// speaking rate, `delta_velocity` the intensity. Bounded like any other
    /// delivery; an adjustment that is not finite changes nothing.
    pub fn adjusted(self, delta_tempo: f32, delta_velocity: f32) -> ProsodyControls {
        if !(delta_tempo.is_finite() && delta_velocity.is_finite()) {
            return self.clamped();
        }
        ProsodyControls {
            rate_wpm: (self.rate_wpm as f32 + delta_tempo).round().clamp(0.0, u16::MAX as f32) as u16,
            intensity: self.intensity + delta_velocity,
            ..self
        }
        .clamped()
    }

    pub fn clamped(self) -> ProsodyControls {
        ProsodyControls {
            rate_wpm: self.rate_wpm.clamp(MIN_RATE_WPM, MAX_RATE_WPM),
            pitch_shift: bounded(self.pitch_shift, -MAX_PITCH_SHIFT, MAX_PITCH_SHIFT, 0.0),
            pause_ms: self.pause_ms.min(MAX_PAUSE_MS),
            intensity: bounded(self.intensity, 0.0, 1.0, 0.6),
        }
    }
}

// ── Plan and footprint ─────────────────────────────────────────────────────

/// Whether a plan has something that may be said.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpressionStatus {
    /// `utterance` passed every gate.
    Approved,
    /// Nothing admissible to say. Not an error.
    Silence,
    /// A specific utterance was asked for and is not admissible.
    Refused,
}

/// One expression, decided but not rendered. Building it has no side effects.
#[derive(Debug, Clone, Serialize)]
pub struct ExpressionPlan {
    pub status: ExpressionStatus,
    /// Why the requested utterance was refused.
    pub refusal: Option<RejectionReason>,
    pub frame: ExpressionFrame,
    pub packet: FactPacket,
    pub utterance: Utterance,
    pub prosody: ProsodyControls,
    pub music: MusicParams,
}

/// Features of an expression as an action, for outcome learning.
pub const PLAN_ACTION_FEATURES: usize = 8;

impl ExpressionPlan {
    /// What kind of act this expression is and how it is delivered, as
    /// numbers in `-1..=1`: asking, asserting, hedging, staying silent; then
    /// pace, register, intensity and pause. Derived from the plan alone, so
    /// the server can attribute an outcome without asking the reporter.
    pub fn action_features(&self) -> [f32; PLAN_ACTION_FEATURES] {
        let intent = self.utterance.intent;
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let p = self.prosody.clamped();
        [
            flag(matches!(intent, Intent::Ask | Intent::Clarify)),
            flag(matches!(intent, Intent::Recall | Intent::Confirm | Intent::AcknowledgeCorrection)),
            flag(matches!(intent, Intent::Uncertainty | Intent::Conflict)),
            flag(intent == Intent::Silence),
            (p.rate_wpm as f32 - 170.0) / 90.0,
            p.pitch_shift / MAX_PITCH_SHIFT,
            p.intensity,
            p.pause_ms as f32 / MAX_PAUSE_MS as f32,
        ]
    }

    /// Valence, arousal, energy of the frame this plan was made from.
    pub fn affect(&self) -> [f32; 3] {
        [self.frame.valence, self.frame.arousal, self.frame.energy]
    }
}

/// Decide what to express. With `utterance_id` the caller asks for one
/// utterance in particular: it is spoken about only if it was admitted, and
/// refused otherwise, never replaced by something else.
pub fn plan(
    frame: ExpressionFrame,
    candidates: &[Candidate],
    relations: &[Relation],
    listener_scope: &str,
    utterance_id: Option<i64>,
) -> ExpressionPlan {
    let frame = frame.sanitized();
    let mut packet = build_fact_packet(candidates, relations, listener_scope);
    let refusal = utterance_id.filter(|id| !packet.promote(*id)).map(|id| {
        let rejected = packet.rejected.iter().find(|r| r.utterance_id == id);
        rejected.map_or(RejectionReason::Unknown, |r| r.reason)
    });
    let utterance = if refusal.is_some() { silence(listener_scope) } else { compose_grounded_speech(&packet) };
    let status = match refusal {
        Some(_) => ExpressionStatus::Refused,
        None if speakable(&utterance, listener_scope) => ExpressionStatus::Approved,
        None => ExpressionStatus::Silence,
    };
    ExpressionPlan {
        status,
        refusal,
        utterance,
        prosody: ProsodyControls::from_frame(&frame),
        music: crate::music::affect_to_music(frame.valence, frame.arousal, frame.energy),
        frame,
        packet,
    }
}

/// What one expression cost. There is no language model on this path, so
/// `llm_calls` is always 0.
///
/// `compute_us` is wall-clock microseconds elapsed in the handler, from its
/// start to the point the response body is assembled. It includes waiting
/// (locks, the blocking pool, a TTS backend) and excludes serializing the
/// response; it is not CPU time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ResourceMetrics {
    pub compute_us: u64,
    pub midi_bytes: usize,
    pub wav_bytes: usize,
    pub llm_calls: u32,
}

impl ResourceMetrics {
    pub fn since(started: std::time::Instant, midi_bytes: usize, wav_bytes: usize) -> ResourceMetrics {
        ResourceMetrics { compute_us: started.elapsed().as_micros() as u64, midi_bytes, wav_bytes, llm_calls: 0 }
    }
}

/// Standard base64, for audio carried inside a JSON response.
pub fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().fold(0u32, |n, b| (n << 8) | *b as u32) << (8 * (3 - chunk.len()));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * i)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predictor::LATENT_DIM;

    fn latent(seed: u32) -> Latent {
        let mut z = [0.0f32; LATENT_DIM];
        let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        for v in z.iter_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = (x >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
        }
        z
    }

    fn scaled(z: &Latent, by: f32) -> Latent {
        z.map(|v| v * by)
    }

    fn observation() -> TrajectoryObservation {
        TrajectoryObservation {
            revision: 3,
            states: vec![scaled(&latent(1), 0.3), scaled(&latent(2), 0.3), scaled(&latent(3), 0.3)],
            predicted_next: Some(scaled(&latent(4), 0.3)),
            resolved_surprise: Some(0.8),
            known_regions: vec![scaled(&latent(5), 0.3), scaled(&latent(3), 0.31)],
        }
    }

    /// An orthogonal change of basis: a permutation, sign flips and a chain
    /// of plane rotations. What a refitted PCA may do to its axes.
    fn rebased(z: &Latent) -> Latent {
        let mut out = [0.0f32; LATENT_DIM];
        for (i, v) in z.iter().enumerate() {
            out[(i * 7 + 3) % LATENT_DIM] = if i % 3 == 0 { -*v } else { *v };
        }
        for i in 0..LATENT_DIM - 1 {
            let (sin, cos) = (0.37f32 + i as f32).sin_cos();
            let (x, y) = (out[i], out[i + 1]);
            out[i] = cos * x - sin * y;
            out[i + 1] = sin * x + cos * y;
        }
        out
    }

    fn model(valence: f32, arousal: f32, energy: f32) -> SelfModel {
        let mut sm = SelfModel::new();
        (sm.valence, sm.arousal, sm.energy) = (valence, arousal, energy);
        sm
    }

    #[test]
    fn frame_and_music_do_not_depend_on_the_latent_basis() {
        let sm = model(0.4, 0.6, 0.7);
        let original = observation();
        let rotated = TrajectoryObservation {
            revision: original.revision,
            states: original.states.iter().map(rebased).collect(),
            predicted_next: original.predicted_next.as_ref().map(rebased),
            resolved_surprise: original.resolved_surprise,
            known_regions: original.known_regions.iter().map(rebased).collect(),
        };
        assert_ne!(original.states, rotated.states);

        let frame = expression_frame(&sm, Some(&original));
        assert!(frame.latent_speed > 0.0 && frame.trajectory_turn > 0.0);
        assert!(frame.predicted_motion.unwrap() > 0.0);
        assert_eq!(frame.resolved_surprise, Some(0.8));
        assert!(frame.familiarity > 0.5, "the current state is next to a known region");
        assert_eq!(frame, expression_frame(&sm, Some(&rotated)));

        let render = |observation: &TrajectoryObservation| {
            let mut state = crate::music::ComposerState::new(11);
            let composition = crate::music::compose_from_frame(&mut state, &expression_frame(&sm, Some(observation)), 8);
            (composition.to_midi(), crate::music::render_wav(&composition, 8_000), state)
        };
        assert_eq!(render(&original), render(&rotated));
        assert_eq!(ProsodyControls::from_frame(&frame), ProsodyControls::from_frame(&expression_frame(&sm, Some(&rotated))));
    }

    #[test]
    fn missing_evidence_is_a_neutral_fallback_and_stays_distinct_from_zero() {
        let sm = model(-0.3, 0.2, 0.9);
        let affect_only = expression_frame(&sm, None);
        assert_eq!(affect_only, ExpressionFrame::from_affect(-0.3, 0.2, 0.9));
        assert_eq!((affect_only.predicted_motion, affect_only.resolved_surprise), (None, None));
        assert_eq!(affect_only.familiarity, NEUTRAL_FAMILIARITY);
        // No engine is installed in this process: the default is off.
        assert_eq!(current_frame(&sm), affect_only);
        assert_eq!((sm.valence, sm.arousal, sm.energy), (-0.3, 0.2, 0.9));

        // One state, nothing predicted or resolved: still no claim of zero.
        let still = TrajectoryObservation {
            revision: 1,
            states: vec![latent(1)],
            predicted_next: None,
            resolved_surprise: None,
            known_regions: vec![],
        };
        assert_eq!(expression_frame(&sm, Some(&still)), affect_only);
        // A measured standstill and a measured zero error are reported as such.
        let measured = TrajectoryObservation {
            states: vec![latent(1), latent(1), latent(1)],
            predicted_next: Some(latent(1)),
            resolved_surprise: Some(0.0),
            known_regions: vec![latent(1)],
            ..still
        };
        let frame = expression_frame(&sm, Some(&measured));
        assert_eq!((frame.latent_speed, frame.trajectory_turn), (0.0, 0.0));
        assert_eq!((frame.predicted_motion, frame.resolved_surprise), (Some(0.0), Some(0.0)));
        assert_eq!(frame.familiarity, 1.0);
        assert_ne!(frame, affect_only);
    }

    #[test]
    fn frames_are_finite_and_clamped_whatever_comes_in() {
        let mut broken = observation();
        broken.states[1][4] = f32::NAN;
        let sm = model(f32::NAN, 7.0, f32::NEG_INFINITY);
        let frame = expression_frame(&sm, Some(&broken));
        assert_eq!(frame, ExpressionFrame::from_affect(0.0, 1.0, 0.5), "a non-finite latent falls back to affect");

        let mut far = observation();
        far.states[2] = scaled(&latent(9), 1e30);
        far.resolved_surprise = Some(f32::INFINITY);
        let frame = expression_frame(&model(0.0, 0.5, 0.5), Some(&far));
        assert_eq!(frame.latent_speed, MAX_LATENT_DISTANCE);
        assert_eq!(frame.resolved_surprise, None);
        assert!(frame.trajectory_turn.is_finite() && frame.familiarity == 0.0);

        let wild = ExpressionFrame {
            latent_speed: f32::NAN,
            trajectory_turn: 99.0,
            predicted_motion: Some(f32::INFINITY),
            resolved_surprise: Some(3.0),
            familiarity: -1.0,
            ..ExpressionFrame::from_affect(0.0, 0.5, 0.5)
        }
        .sanitized();
        assert_eq!((wild.latent_speed, wild.trajectory_turn), (0.0, std::f32::consts::PI));
        assert_eq!((wild.predicted_motion, wild.resolved_surprise, wild.familiarity), (None, Some(1.0), 0.0));
    }

    fn utterance(id: i64, text: &str) -> Utterance {
        Utterance {
            id,
            source_nodes: vec![id as i32],
            text: text.into(),
            intent: Intent::Recall,
            approved: true,
            listener_scope: "household".into(),
        }
    }

    fn candidate(id: i64, text: &str, relevance: f32) -> Candidate {
        Candidate { relevance, ..Candidate::new(utterance(id, text)) }
    }

    #[test]
    fn unapproved_and_out_of_scope_utterances_are_dropped_before_ranking() {
        let best = |mut c: Candidate| {
            (c.consensus, c.relevance, c.predicted_proximity, c.listener_utility) = (1.0, 1.0, 1.0, Some(1.0));
            c
        };
        let mut private = best(candidate(1, "The safe code is 4471.", 1.0));
        private.utterance.approved = false;
        let mut elsewhere = best(candidate(2, "The audit found a shortfall.", 1.0));
        elsewhere.utterance.listener_scope = "board".into();
        let mut ungrounded = best(candidate(3, "Trust me.", 1.0));
        ungrounded.utterance.source_nodes.clear();
        let long = best(candidate(4, &"x".repeat(MAX_UTTERANCE_CHARS + 1), 1.0));
        let modest = candidate(5, "The kettle is descaled.", 0.1);
        let all = [private, elsewhere, ungrounded, long, modest.clone(), modest];

        let packet = build_fact_packet(&all, &[Relation::Conflicts { a: 1, b: 5 }], "household");
        assert_eq!(packet.facts.iter().map(|f| f.utterance.id).collect::<Vec<_>>(), [5]);
        assert!(packet.relations.is_empty(), "a relation to a rejected utterance is not carried");
        let reasons: Vec<_> = packet.rejected.iter().map(|r| (r.utterance_id, r.reason)).collect();
        assert_eq!(reasons, [
            (1, RejectionReason::NotApproved),
            (2, RejectionReason::OutOfScope),
            (3, RejectionReason::Ungrounded),
            (4, RejectionReason::TooLong),
            (5, RejectionReason::Duplicate),
        ]);
        let serialized = serde_json::to_string(&packet).unwrap();
        assert!(!serialized.contains("4471") && !serialized.contains("shortfall"));
        let spoken = compose_grounded_speech(&packet);
        assert_eq!(spoken.text, "The kettle is descaled.");
        assert!(speakable(&spoken, "household") && !speakable(&spoken, "board") && !speakable(&spoken, ""));

        // Nothing admitted: silence, and silence is never spoken.
        for scope in ["board-room", ""] {
            let packet = build_fact_packet(&all, &[], scope);
            let spoken = compose_grounded_speech(&packet);
            assert!(packet.facts.is_empty());
            assert_eq!((spoken.intent, spoken.text.as_str()), (Intent::Silence, ""));
            assert!(!speakable(&spoken, scope));
        }
        // Approval and scope default to closed when a caller leaves them out.
        let bare: Candidate = serde_json::from_str(r#"{"id":9,"text":"hello","source_nodes":[1]}"#).unwrap();
        assert!(!bare.utterance.approved && bare.utterance.listener_scope.is_empty());
        assert!(!speakable(&Utterance { approved: false, ..utterance(1, "hi") }, "household"));
    }

    #[test]
    fn ranking_is_bounded_and_deterministic() {
        let mut heard = candidate(1, "Heard too often.", 1.0);
        heard.repetition = 1.0;
        let mut predicted = candidate(2, "Only close in prediction.", 0.0);
        predicted.predicted_proximity = f32::INFINITY;
        let fresh = candidate(3, "Fresh and relevant.", 0.9);
        let tie = candidate(4, "Fresh and relevant too.", 0.9);
        assert!(rank_score(&predicted) == 0.0, "a non-finite feature counts as nothing");
        predicted.predicted_proximity = 5.0;
        assert_eq!(rank_score(&predicted), W_PREDICTED_PROXIMITY, "prediction alone is capped");
        let packet = build_fact_packet(&[heard, predicted, tie, fresh], &[], "household");
        assert_eq!(packet.facts.iter().map(|f| f.utterance.id).collect::<Vec<_>>(), [3, 4, 2, 1]);

        let many: Vec<Candidate> = (0..MAX_CANDIDATES as i64 + 3).map(|i| candidate(i, "A fact.", 0.5)).collect();
        let packet = build_fact_packet(&many, &[], "household");
        assert_eq!(packet.facts.len(), MAX_FACTS);
        assert_eq!(packet.rejected.len(), many.len() - MAX_FACTS);
        assert!(packet.rejected.iter().all(|r| r.reason == RejectionReason::OverLimit));
    }

    #[test]
    fn supersedes_reports_the_update_and_unranked_conflict_asks() {
        let friday = candidate(41, "The meeting with Dr. Okafor is on Friday at 09:30, not in room 12", 0.9);
        let monday = candidate(87, "The meeting with Dr. Okafor was moved to Monday at 14:00.", 0.6);
        let facts = [friday, monday];

        let packet = build_fact_packet(&facts, &[Relation::Supersedes { newer: 87, older: 41 }], "household");
        let update = compose_grounded_speech(&packet);
        assert_eq!(update.intent, Intent::Recall);
        assert_eq!(
            update.text,
            "I remember: The meeting with Dr. Okafor is on Friday at 09:30, not in room 12. \
             The newer information says: The meeting with Dr. Okafor was moved to Monday at 14:00."
        );
        assert_eq!((update.id, update.source_nodes.as_slice()), (87, [41, 87].as_slice()));
        assert!(speakable(&update, "household"));

        let packet = build_fact_packet(&facts, &[Relation::Conflicts { a: 41, b: 87 }], "household");
        let question = compose_grounded_speech(&packet);
        assert_eq!(question.intent, Intent::Clarify);
        assert!(question.text.ends_with("Which one is correct?"));
        assert!(question.text.contains("Friday at 09:30, not in room 12") && question.text.contains("Monday at 14:00"));
        assert_eq!(question.source_nodes, [41, 87]);

        // Known precedence settles a conflict between the same two.
        let both = [Relation::Conflicts { a: 41, b: 87 }, Relation::Supersedes { newer: 87, older: 41 }];
        assert_eq!(compose_grounded_speech(&build_fact_packet(&facts, &both, "household")), update);

        // With the newer memory out of scope there is no update to report.
        let mut hidden = facts.clone();
        hidden[1].utterance.listener_scope = "board".into();
        let packet = build_fact_packet(&hidden, &both, "household");
        let alone = compose_grounded_speech(&packet);
        assert!(!alone.text.contains("Monday") && alone.source_nodes == [41]);
    }

    #[test]
    fn a_silent_utterance_stays_silent_whatever_relates_to_it() {
        let frame = ExpressionFrame::from_affect(0.2, 0.5, 0.5);
        let secret = "The surprise party is on Saturday.";
        let hushed = |relevance: f32| {
            let mut c = candidate(1, secret, relevance);
            c.utterance.intent = Intent::Silence;
            c
        };
        let relations = [
            Relation::Supersedes { newer: 1, older: 2 },
            Relation::Supersedes { newer: 2, older: 1 },
            Relation::Conflicts { a: 1, b: 2 },
            Relation::Conflicts { a: 2, b: 1 },
        ];
        for relation in relations {
            // Highest ranked: nothing is said, by ranking or when asked for by id.
            let leading = [hushed(0.9), candidate(2, "Saturday is free.", 0.1)];
            for utterance_id in [None, Some(1)] {
                let quiet = plan(frame, &leading, &[relation], "household", utterance_id);
                assert_eq!((quiet.status, quiet.refusal), (ExpressionStatus::Silence, None), "{relation:?} {utterance_id:?}");
                assert_eq!((quiet.utterance.intent, quiet.utterance.text.as_str()), (Intent::Silence, ""));
                assert!(quiet.utterance.source_nodes.is_empty() && !speakable(&quiet.utterance, "household"));
            }
            assert_eq!(compose_grounded_speech(&build_fact_packet(&leading, &[relation], "household")).intent, Intent::Silence);

            // The other end of the relation, behind a spoken fact (ranked
            // first or asked for): that fact is said alone, the silent text
            // is not quoted and its provenance is not cited.
            let trailing = [hushed(0.1), candidate(2, "Saturday is free.", 0.9)];
            for utterance_id in [None, Some(2)] {
                let spoken = plan(frame, &trailing, &[relation], "household", utterance_id);
                assert_eq!(spoken.status, ExpressionStatus::Approved, "{relation:?} {utterance_id:?}");
                assert_eq!((spoken.utterance.id, spoken.utterance.text.as_str()), (2, "Saturday is free."));
                assert_eq!((spoken.utterance.intent, spoken.utterance.source_nodes.as_slice()), (Intent::Recall, [2].as_slice()));
            }
            // Asked for by id from behind, it is still silence, not the other fact.
            let asked = plan(frame, &trailing, &[relation], "household", Some(1));
            assert_eq!((asked.status, asked.utterance.text.as_str()), (ExpressionStatus::Silence, ""));
        }
        // Without any relation, too.
        assert_eq!(plan(frame, &[hushed(0.9)], &[], "household", Some(1)).status, ExpressionStatus::Silence);
    }

    #[test]
    fn provenance_is_bounded_and_deduplicated_in_first_seen_order() {
        let mut older = candidate(41, "The meeting is on Friday.", 0.9);
        older.utterance.source_nodes = vec![9, 3, 9, 7, 3];
        let mut newer = candidate(87, "The meeting was moved to Monday.", 0.6);
        newer.utterance.source_nodes = vec![7, 1, 9, 2, 1];
        let facts = [older, newer];
        for _ in 0..4 {
            let packet = build_fact_packet(&facts, &[Relation::Supersedes { newer: 87, older: 41 }], "household");
            assert_eq!(compose_grounded_speech(&packet).source_nodes, [9, 3, 7, 1, 2], "older first, first occurrence kept");
            let packet = build_fact_packet(&facts, &[Relation::Conflicts { a: 87, b: 41 }], "household");
            assert_eq!(compose_grounded_speech(&packet).source_nodes, [7, 1, 9, 2, 3]);
        }

        // Size limits are checked from lengths alone, before composing.
        let with_nodes = |id: i64, n: usize| {
            let mut c = candidate(id, "The meeting is on Friday.", 0.5);
            c.utterance.source_nodes = (0..n as i32).collect();
            c
        };
        let relation = Relation::Conflicts { a: 1, b: 2 };
        assert_eq!(check_bounds(&[], &[]), Ok(()));
        let full: Vec<Candidate> = (0..MAX_CANDIDATES as i64).map(|id| with_nodes(id, 8)).collect();
        assert_eq!(full.len() * 8, MAX_TOTAL_SOURCE_NODES);
        assert_eq!(check_bounds(&full, &vec![relation; MAX_RELATIONS]), Ok(()));
        assert_eq!(check_bounds(&[with_nodes(1, MAX_SOURCE_NODES_PER_UTTERANCE)], &[]), Ok(()));
        assert_eq!(check_bounds(&[with_nodes(1, MAX_SOURCE_NODES_PER_UTTERANCE + 1)], &[]), Err(Oversized::SourceNodes));
        assert_eq!(check_bounds(&[with_nodes(1, 100_000)], &[]), Err(Oversized::SourceNodes));
        let many: Vec<Candidate> = (0..=MAX_CANDIDATES as i64).map(|id| with_nodes(id, 1)).collect();
        assert_eq!(check_bounds(&many, &[]), Err(Oversized::Candidates));
        assert_eq!(check_bounds(&[], &vec![relation; MAX_RELATIONS + 1]), Err(Oversized::Relations));
        let mut heavy = full.clone();
        heavy[0].utterance.source_nodes.push(8);
        assert_eq!(check_bounds(&heavy, &[]), Err(Oversized::TotalSourceNodes));

        // A caller that skips the check still cannot get an oversized
        // provenance list admitted, and a hundred thousand ids cost nothing.
        let huge = with_nodes(5, 100_000);
        let packet = build_fact_packet(&[huge, with_nodes(6, MAX_SOURCE_NODES_PER_UTTERANCE)], &[], "household");
        assert_eq!(packet.rejected, [Rejection { utterance_id: 5, reason: RejectionReason::TooManySources }]);
        assert_eq!(compose_grounded_speech(&packet).source_nodes.len(), MAX_SOURCE_NODES_PER_UTTERANCE);
    }

    #[test]
    fn a_predicted_neighbour_is_only_ever_an_expectation() {
        let mut guess = candidate(7, "The delivery arrives on Tuesday.", 1.0);
        guess.status = FactStatus::Predicted;
        let known = candidate(8, "The delivery was ordered on Sunday.", 0.2);

        let packet = build_fact_packet(&[guess.clone(), known.clone()], &[], "household");
        let spoken = compose_grounded_speech(&packet);
        assert_eq!(spoken.intent, Intent::Uncertainty);
        assert_eq!(spoken.text, "I have not observed this, but I expect: The delivery arrives on Tuesday.");

        // A prediction neither replaces nor contradicts an observation.
        for relation in [Relation::Supersedes { newer: 7, older: 8 }, Relation::Conflicts { a: 7, b: 8 }] {
            let packet = build_fact_packet(&[guess.clone(), known.clone()], &[relation], "household");
            assert_eq!(compose_grounded_speech(&packet), spoken);
        }
        // Asked for by id, it is still framed as an expectation.
        let mut packet = build_fact_packet(&[known, guess], &[], "household");
        assert!(packet.promote(7) && !packet.promote(99));
        assert_eq!(compose_grounded_speech(&packet).intent, Intent::Uncertainty);
    }

    #[test]
    fn a_requested_utterance_is_rendered_or_refused_never_swapped() {
        let frame = ExpressionFrame::from_affect(0.2, 0.5, 0.5);
        let mut private = candidate(1, "The safe code is 4471.", 1.0);
        private.utterance.approved = false;
        let all = [private, candidate(2, "The kettle is descaled.", 0.9), candidate(3, "The bins go out on Thursday.", 0.1)];

        let free = plan(frame, &all, &[], "household", None);
        assert_eq!((free.status, free.refusal, free.utterance.id), (ExpressionStatus::Approved, None, 2));
        let asked = plan(frame, &all, &[], "household", Some(3));
        assert_eq!((asked.status, asked.utterance.text.as_str()), (ExpressionStatus::Approved, "The bins go out on Thursday."));

        for (id, scope, reason) in [
            (1, "household", RejectionReason::NotApproved),
            (2, "board", RejectionReason::OutOfScope),
            (99, "household", RejectionReason::Unknown),
        ] {
            let refused = plan(frame, &all, &[], scope, Some(id));
            assert_eq!((refused.status, refused.refusal), (ExpressionStatus::Refused, Some(reason)));
            assert_eq!(refused.utterance.intent, Intent::Silence);
            assert!(!serde_json::to_string(&refused).unwrap().contains("4471"));
        }
        let nothing = plan(frame, &all[..1], &[], "household", None);
        assert_eq!((nothing.status, nothing.refusal), (ExpressionStatus::Silence, None));
        assert_eq!(nothing.music, crate::music::affect_to_music(0.2, 0.5, 0.5), "music needs no facts");
    }

    #[test]
    fn prosody_follows_the_frame_within_bounds() {
        let calm = ExpressionFrame::from_affect(0.0, 0.5, 0.5);
        let neutral = ProsodyControls::from_frame(&calm);
        assert_eq!((neutral.rate_wpm, neutral.pitch_shift, neutral.pause_ms), (170, 0.0, 225));
        assert!((neutral.intensity - 0.65).abs() < 1e-6);
        let startled = ExpressionFrame { resolved_surprise: Some(1.0), ..calm };
        let (neutral, slowed) = (ProsodyControls::from_frame(&calm), ProsodyControls::from_frame(&startled));
        assert!(slowed.rate_wpm < neutral.rate_wpm && slowed.pause_ms > neutral.pause_ms);
        let extreme = ExpressionFrame {
            valence: 9.0,
            arousal: 9.0,
            energy: 9.0,
            latent_speed: 9.0,
            trajectory_turn: 9.0,
            predicted_motion: None,
            resolved_surprise: Some(-4.0),
            familiarity: f32::NAN,
        };
        let p = ProsodyControls::from_frame(&extreme);
        assert!((MIN_RATE_WPM..=MAX_RATE_WPM).contains(&p.rate_wpm) && p.pause_ms <= MAX_PAUSE_MS);
        assert!(p.pitch_shift.abs() <= MAX_PITCH_SHIFT && (0.0..=1.0).contains(&p.intensity));
        let raw = ProsodyControls { rate_wpm: 9000, pitch_shift: f32::NAN, pause_ms: 60_000, intensity: 4.0 }.clamped();
        assert_eq!(raw, ProsodyControls { rate_wpm: MAX_RATE_WPM, pitch_shift: 0.0, pause_ms: MAX_PAUSE_MS, intensity: 1.0 });
    }

    #[test]
    fn base64_matches_the_standard_vectors() {
        for (plain, encoded) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foobar", "Zm9vYmFy")] {
            assert_eq!(base64(plain.as_bytes()), encoded);
        }
        assert_eq!(base64(&[0xFB, 0xFF, 0xBE]), "+/++");
    }
}
