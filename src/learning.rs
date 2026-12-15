//! Closed-loop online learning from attributed outcomes. No language model,
//! no backpropagation through one, no database: bounded state in memory.
//!
//! Three learners that never read each other's state:
//!
//! - [`ActionOutcomePredictor`]: what follows an expressive action. A linear
//!   map over `[z, dz, affect, action, z (x) action, 1]`, updated online, with
//!   separate weights, baselines and error statistics for two objectives that
//!   measure different things: the listener's response and the system's own
//!   next state.
//! - [`PreferenceBandit`]: which approved expression a listener prefers in a
//!   context, from explicit structured feedback only. Being predictable is
//!   not being liked, so prediction error never enters it; and it holds no
//!   reference to factual memory, so being liked cannot make a fact true.
//! - [`VocabularyStore`]: labels a listener taught, scoped to that listener,
//!   with the provenance and revision history of every mapping.
//!
//! **Provenance decides what may be learned.** Every observation carries an
//! [`ObservationOrigin`]. The learners' mutating methods take an
//! [`ExternalEvidence`] or [`TeachingAuthority`] token, and those can only be
//! built from an eligible origin: there is no code path by which something
//! the system rendered, heard itself say or replayed internally changes a
//! prediction weight, a preference or a taught word. Such observations are
//! counted and scored read-only, as diagnostics, and nothing else.
//!
//! **Evaluation is prequential.** The only way to train the predictor is
//! [`ActionOutcomePredictor::learn`], which predicts, scores the prediction
//! against the persistence and mean-action baselines, records the score and
//! only then updates. No example is ever scored after it was trained on.

use std::collections::{BTreeMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::expression::Intent;
use crate::reasoning::{MAX_LATENT_ABS, distance, valid_latent};
use crate::predictor::{LATENT_DIM, Latent};

// ── Provenance ─────────────────────────────────────────────────────────────

/// Where an observation came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationOrigin {
    ExternalListener,
    ExplicitCorrection,
    ExternalSensor,
    SelfRendered,
    SelfHeard,
    InternalReplay,
}

impl ObservationOrigin {
    pub const ALL: [ObservationOrigin; 6] = [
        Self::ExternalListener,
        Self::ExplicitCorrection,
        Self::ExternalSensor,
        Self::SelfRendered,
        Self::SelfHeard,
        Self::InternalReplay,
    ];

    /// Evidence about the world outside the system.
    pub fn is_external(self) -> bool {
        matches!(self, Self::ExternalListener | Self::ExplicitCorrection | Self::ExternalSensor)
    }

    /// A person saying what a word means. A sensor cannot teach vocabulary.
    pub fn can_teach(self) -> bool {
        matches!(self, Self::ExternalListener | Self::ExplicitCorrection)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExternalListener => "external_listener",
            Self::ExplicitCorrection => "explicit_correction",
            Self::ExternalSensor => "external_sensor",
            Self::SelfRendered => "self_rendered",
            Self::SelfHeard => "self_heard",
            Self::InternalReplay => "internal_replay",
        }
    }
}

/// Proof that an observation is external. The field is private and
/// [`ExternalEvidence::from_origin`] is the only constructor, so the
/// predictor and the bandit cannot be updated from a self-generated origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalEvidence {
    origin: ObservationOrigin,
}

impl ExternalEvidence {
    pub fn from_origin(origin: ObservationOrigin) -> Option<ExternalEvidence> {
        origin.is_external().then_some(ExternalEvidence { origin })
    }

    pub fn origin(self) -> ObservationOrigin {
        self.origin
    }
}

/// Proof that a person taught or corrected something. Same construction as
/// [`ExternalEvidence`], narrower: listener and explicit correction only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TeachingAuthority {
    origin: ObservationOrigin,
}

impl TeachingAuthority {
    pub fn from_origin(origin: ObservationOrigin) -> Option<TeachingAuthority> {
        origin.can_teach().then_some(TeachingAuthority { origin })
    }

    pub fn origin(self) -> ObservationOrigin {
        self.origin
    }
}

/// Explicit structured feedback. Absence of feedback is `None` at every call
/// site: missing evidence, never a rejection and never an approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Feedback {
    Accept,
    Reject,
    Correct,
    Repeat,
    Slower,
    Faster,
    Calmer,
    Continue,
    Stop,
}

impl Feedback {
    /// How the expression that drew this feedback is valued, in `-1..=1`. A
    /// request to adjust (`slower`, `faster`, `calmer`, `repeat`) is a mild
    /// mark against the delivery that was used, not a rejection.
    pub fn reward(self) -> f32 {
        match self {
            Self::Accept | Self::Continue => 1.0,
            Self::Reject | Self::Stop => -1.0,
            Self::Correct => -0.5,
            Self::Repeat | Self::Slower | Self::Faster | Self::Calmer => -0.25,
        }
    }

    pub fn accepted(self) -> bool {
        matches!(self, Self::Accept | Self::Continue)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LearnError {
    /// A latent was not `LATENT_DIM` long, or a number was not finite.
    InvalidVector { field: &'static str },
    TooManyActionFeatures { limit: usize },
    TooManySourceNodes { limit: usize },
    InvalidContext { limit: usize },
    NilCorrelationId,
    /// A bounded store is full. Nothing was evicted to make room.
    CapacityExceeded { what: &'static str, limit: usize },
}

impl std::fmt::Display for LearnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidVector { field } => write!(f, "{field} must be {LATENT_DIM} finite numbers within ±{MAX_LATENT_ABS}"),
            Self::TooManyActionFeatures { limit } => write!(f, "at most {limit} finite action features"),
            Self::TooManySourceNodes { limit } => write!(f, "at most {limit} source nodes"),
            Self::InvalidContext { limit } => write!(f, "listener_scope and context are at most {limit} characters"),
            Self::NilCorrelationId => write!(f, "correlation_id must not be nil"),
            Self::CapacityExceeded { what, limit } => write!(f, "{what} is full ({limit})"),
        }
    }
}

// ── Action-conditioned outcome predictor ───────────────────────────────────

/// Features describing the expressive action itself (ask or assert, tempo,
/// familiarity of the motif, tension, silence...). Shorter vectors are
/// zero-padded.
pub const ACTION_FEATURES: usize = 8;
pub const AFFECT_DIM: usize = 3;
/// `[z, dz, affect, action, z (x) action, 1]`.
pub const FEATURE_DIM: usize = 2 * LATENT_DIM + AFFECT_DIM + ACTION_FEATURES + LATENT_DIM * ACTION_FEATURES + 1;
/// Distinct expressions with their own mean-action baseline. Further ones
/// fall back to persistence.
pub const MAX_TRACKED_ACTIONS: usize = 256;

/// Step size of the normalised update.
const LEARNING_RATE: f32 = 0.5;
/// Ridge penalty: weights decay toward zero, that is toward persistence.
const RIDGE: f32 = 1e-4;
/// Each feature is clipped to this magnitude.
const MAX_FEATURE: f32 = 8.0;
/// The error driving an update is clipped to this L2 norm.
const MAX_ERROR_NORM: f32 = 16.0;
/// Each output row of the weights is clipped to this L2 norm.
const MAX_ROW_NORM: f32 = 64.0;
/// Shrinkage of the mean-action baseline, as in the motor predictor.
const MEAN_ACTION_PRIOR: f64 = 20.0;

/// The two things a prediction can be about. They are different kinds of
/// vector (a reply versus a path summary), so nothing is shared between them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    /// Embedding of the attributed external reply.
    #[default]
    ListenerResponse,
    /// The system's own state after processing the reply.
    InternalState,
}

/// What was known when the action was taken.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionContext {
    pub state: Latent,
    /// The state before `state`; `None` at the start of a trajectory.
    pub previous_state: Option<Latent>,
    /// Valence, arousal, energy.
    pub affect: [f32; AFFECT_DIM],
    /// Which expression: the key of the mean-action baseline.
    pub expression_id: i64,
    pub action_features: Vec<f32>,
}

impl ActionContext {
    fn features(&self) -> Result<Vec<f32>, LearnError> {
        if !valid_latent(&self.state) {
            return Err(LearnError::InvalidVector { field: "state" });
        }
        if self.previous_state.as_ref().is_some_and(|p| !valid_latent(p)) {
            return Err(LearnError::InvalidVector { field: "previous_state" });
        }
        validate_features(&self.action_features, &self.affect)?;
        let clip = |x: f32| x.clamp(-MAX_FEATURE, MAX_FEATURE);
        let mut action = [0.0f32; ACTION_FEATURES];
        action.iter_mut().zip(&self.action_features).for_each(|(a, x)| *a = clip(*x));
        let mut phi = Vec::with_capacity(FEATURE_DIM);
        phi.extend(self.state.iter().map(|x| clip(*x)));
        match &self.previous_state {
            Some(previous) => phi.extend(self.state.iter().zip(previous).map(|(x, p)| clip(x - p))),
            None => phi.extend([0.0; LATENT_DIM]),
        }
        phi.extend(self.affect.iter().map(|x| clip(*x)));
        phi.extend(action);
        for z in &self.state {
            phi.extend(action.iter().map(|a| clip(z * a)));
        }
        phi.push(1.0);
        debug_assert_eq!(phi.len(), FEATURE_DIM);
        Ok(phi)
    }
}

fn validate_features(action: &[f32], affect: &[f32]) -> Result<(), LearnError> {
    if action.len() > ACTION_FEATURES || !action.iter().chain(affect).all(|x| x.is_finite()) {
        return Err(LearnError::TooManyActionFeatures { limit: ACTION_FEATURES });
    }
    Ok(())
}

fn l2(a: &Latent, b: &Latent) -> Result<f32, LearnError> {
    distance(a, b).map(|d| d as f32).ok_or(LearnError::InvalidVector { field: "prediction error" })
}

/// One prediction scored against what happened, made before any update.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PrequentialScore {
    pub objective: Objective,
    /// L2 error of the learned predictor.
    pub error: f32,
    /// L2 error of predicting "no change": the outcome equals the state.
    pub persistence_error: f32,
    /// L2 error of the state plus this expression's mean displacement so far.
    pub mean_action_error: f32,
}

/// Running prequential totals for one objective.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
pub struct PredictionStats {
    pub scored: u64,
    pub mean_error: Option<f32>,
    pub mean_persistence_error: Option<f32>,
    pub mean_mean_action_error: Option<f32>,
    /// Share of scored examples where the predictor was strictly closer.
    pub win_rate_vs_persistence: Option<f32>,
    pub win_rate_vs_mean_action: Option<f32>,
}

#[derive(Debug, Clone, Default)]
struct Totals {
    scored: u64,
    error: f64,
    persistence: f64,
    mean_action: f64,
    wins_persistence: u64,
    wins_mean_action: u64,
}

impl Totals {
    fn add(&mut self, score: &PrequentialScore) {
        self.scored += 1;
        self.error += score.error as f64;
        self.persistence += score.persistence_error as f64;
        self.mean_action += score.mean_action_error as f64;
        self.wins_persistence += (score.error < score.persistence_error) as u64;
        self.wins_mean_action += (score.error < score.mean_action_error) as u64;
    }

    fn stats(&self) -> PredictionStats {
        let mean = |total: f64| (self.scored > 0).then(|| (total / self.scored as f64) as f32);
        PredictionStats {
            scored: self.scored,
            mean_error: mean(self.error),
            mean_persistence_error: mean(self.persistence),
            mean_mean_action_error: mean(self.mean_action),
            win_rate_vs_persistence: mean(self.wins_persistence as f64),
            win_rate_vs_mean_action: mean(self.wins_mean_action as f64),
        }
    }
}

#[derive(Debug, Clone)]
struct Head {
    /// `LATENT_DIM` rows of `FEATURE_DIM`, predicting the displacement
    /// `outcome - state`. All zero is exactly the persistence baseline.
    weights: Vec<f32>,
    /// Per expression: how often it was seen and its summed displacement.
    actions: BTreeMap<i64, (u32, [f64; LATENT_DIM])>,
    totals: Totals,
}

impl Head {
    fn new() -> Head {
        Head { weights: vec![0.0; LATENT_DIM * FEATURE_DIM], actions: BTreeMap::new(), totals: Totals::default() }
    }

    fn displacement(&self, phi: &[f32]) -> Latent {
        let mut out = [0.0; LATENT_DIM];
        for (o, row) in out.iter_mut().zip(self.weights.chunks_exact(FEATURE_DIM)) {
            *o = row.iter().zip(phi).map(|(w, x)| w * x).sum();
        }
        out
    }

    fn mean_action(&self, context: &ActionContext) -> Latent {
        let mut out = context.state;
        if let Some((seen, sum)) = self.actions.get(&context.expression_id) {
            out.iter_mut().zip(sum).for_each(|(o, s)| *o += (s / (*seen as f64 + MEAN_ACTION_PRIOR)) as f32);
        }
        out
    }
}

/// Online ridge regression from an action in context to what follows.
///
/// The update is the RFC's `W <- W + eta (y - W phi) phi^T - eta lambda W`
/// with two guards that keep it bounded on any finite input: the step is
/// normalised by `1 + |phi|^2`, and the error, the features and each weight
/// row are norm-clipped. An update that would produce a non-finite weight is
/// dropped whole.
#[derive(Debug, Clone)]
pub struct ActionOutcomePredictor {
    heads: [Head; 2],
}

impl Default for ActionOutcomePredictor {
    fn default() -> Self {
        ActionOutcomePredictor { heads: [Head::new(), Head::new()] }
    }
}

impl ActionOutcomePredictor {
    fn head(&self, objective: Objective) -> &Head {
        &self.heads[objective as usize]
    }

    /// Predicted outcome. Reads only.
    pub fn predict(&self, objective: Objective, context: &ActionContext) -> Result<Latent, LearnError> {
        let phi = context.features()?;
        let mut out = self.head(objective).displacement(&phi);
        out.iter_mut().zip(&context.state).for_each(|(o, z)| *o += z);
        Ok(out)
    }

    /// Score the current prediction and both baselines against `outcome`.
    /// Reads only: nothing is recorded and nothing is learned.
    pub fn score(&self, objective: Objective, context: &ActionContext, outcome: &Latent) -> Result<PrequentialScore, LearnError> {
        if !valid_latent(outcome) {
            return Err(LearnError::InvalidVector { field: "outcome" });
        }
        Ok(PrequentialScore {
            objective,
            error: l2(&self.predict(objective, context)?, outcome)?,
            persistence_error: l2(&context.state, outcome)?,
            mean_action_error: l2(&self.head(objective).mean_action(context), outcome)?,
        })
    }

    /// Predict, score, record the score, then update: in that order, always.
    /// The returned score is of the prediction made before this example was
    /// seen. Needs proof that the outcome was observed externally.
    pub fn learn(
        &mut self,
        _evidence: ExternalEvidence,
        objective: Objective,
        context: &ActionContext,
        outcome: &Latent,
    ) -> Result<PrequentialScore, LearnError> {
        let score = self.score(objective, context, outcome)?;
        let phi = context.features()?;
        let head = &mut self.heads[objective as usize];
        // Error of the displacement prediction, norm-clipped.
        let predicted = head.displacement(&phi);
        // In f64, so that the difference of two large finite values stays finite.
        let mut wide = [0.0f64; LATENT_DIM];
        for (e, ((y, z), p)) in wide.iter_mut().zip(outcome.iter().zip(&context.state).zip(&predicted)) {
            *e = *y as f64 - *z as f64 - *p as f64;
        }
        let norm = wide.iter().map(|e| e * e).sum::<f64>().sqrt();
        let scale = if norm > MAX_ERROR_NORM as f64 { MAX_ERROR_NORM as f64 / norm } else { 1.0 };
        let error = wide.map(|e| (e * scale) as f32);
        let step = LEARNING_RATE / (1.0 + phi.iter().map(|x| x * x).sum::<f32>());
        let mut updated = head.weights.clone();
        for (row, e) in updated.chunks_exact_mut(FEATURE_DIM).zip(&error) {
            row.iter_mut().zip(&phi).for_each(|(w, x)| *w += step * e * x - LEARNING_RATE * RIDGE * *w);
            let norm = row.iter().map(|w| (*w as f64).powi(2)).sum::<f64>().sqrt() as f32;
            if norm > MAX_ROW_NORM {
                row.iter_mut().for_each(|w| *w *= MAX_ROW_NORM / norm);
            }
        }
        if !updated.iter().all(|w| w.is_finite()) {
            return Err(LearnError::InvalidVector { field: "weights" });
        }
        head.weights = updated;
        head.totals.add(&score);

        // Mean-action baseline: bounded number of expressions, first come.
        let tracked = head.actions.len();
        if tracked < MAX_TRACKED_ACTIONS || head.actions.contains_key(&context.expression_id) {
            let (seen, sum) = head.actions.entry(context.expression_id).or_insert((0, [0.0; LATENT_DIM]));
            if *seen < u32::MAX {
                *seen += 1;
                sum.iter_mut().zip(outcome.iter().zip(&context.state)).for_each(|(s, (y, z))| *s += *y as f64 - *z as f64);
            }
        }
        Ok(score)
    }

    pub fn stats(&self, objective: Objective) -> PredictionStats {
        self.head(objective).totals.stats()
    }
}

// ── Preference bandit ──────────────────────────────────────────────────────

pub const MAX_BANDIT_CONTEXTS: usize = 64;
pub const MAX_ARMS_PER_CONTEXT: usize = 64;
pub const MAX_CONTEXT_CHARS: usize = 128;
/// A utility follows the last this-many rewards, so a changed taste is tracked.
const PREFERENCE_WINDOW: u32 = 32;
const EXPLORATION: f32 = 0.5;

#[derive(Debug, Clone, Copy, Default)]
struct Arm {
    pulls: u32,
    utility: f32,
}

/// Per-context utility of approved expressions, learned from explicit
/// feedback. Bounded in contexts and in arms per context; when full, a new
/// context or arm is refused and nothing learned is evicted.
#[derive(Debug, Clone, Default)]
pub struct PreferenceBandit {
    contexts: BTreeMap<PreferenceContext, BTreeMap<i64, Arm>>,
    feedback: u64,
    accepted: u64,
}

impl PreferenceBandit {
    /// Learned utility in `-1..=1`; `None` when this arm has drawn no
    /// feedback in this context. No evidence is not zero.
    pub fn utility(&self, context: &PreferenceContext, arm: i64) -> Option<f32> {
        self.contexts.get(context)?.get(&arm).filter(|a| a.pulls > 0).map(|a| a.utility)
    }

    /// The arm to try among `approved`, by upper confidence bound. Only the
    /// caller's approved arms are ever returned; ties go to the lowest id.
    /// Deterministic: no randomness, reads only.
    pub fn select(&self, context: &PreferenceContext, approved: &[i64]) -> Option<i64> {
        self.select_with(context, approved, &|_| 0.0)
    }

    /// [`Self::select`] with a prior added to each arm's bound, for example
    /// what a predictor expects of it. The prior is advice, not evidence: it
    /// is clamped to `-1..=1`, ignored when not finite, and stored nowhere.
    pub fn select_with(&self, context: &PreferenceContext, approved: &[i64], prior: &dyn Fn(i64) -> f32) -> Option<i64> {
        let arms = self.contexts.get(context);
        let arm = |id: i64| arms.and_then(|a| a.get(&id)).copied().unwrap_or_default();
        let total: u32 = approved.iter().map(|id| arm(*id).pulls).sum();
        let bound = |id: i64| {
            let a = arm(id);
            let prior = Some(prior(id)).filter(|p| p.is_finite()).map_or(0.0, |p| p.clamp(-1.0, 1.0));
            a.utility + prior + EXPLORATION * (((total + 1) as f32).ln() / (a.pulls + 1) as f32).sqrt()
        };
        approved.iter().copied().min_by(|a, b| bound(*b).total_cmp(&bound(*a)).then(a.cmp(b)))
    }

    /// Move the arm's utility toward the feedback's reward. Returns the new
    /// utility. Needs proof that the feedback came from outside.
    pub fn update(&mut self, _evidence: ExternalEvidence, context: &PreferenceContext, arm: i64, feedback: Feedback) -> Result<f32, LearnError> {
        self.validate_update(context, arm)?;
        Ok(self.apply(context, arm, feedback))
    }

    fn validate_update(&self, context: &PreferenceContext, arm: i64) -> Result<(), LearnError> {
        if context.0.chars().count() > MAX_CONTEXT_CHARS || context.1.chars().count() > MAX_CONTEXT_CHARS {
            return Err(LearnError::InvalidContext { limit: MAX_CONTEXT_CHARS });
        }
        if let Some(arms) = self.contexts.get(context) {
            if !arms.contains_key(&arm) && arms.len() >= MAX_ARMS_PER_CONTEXT {
                return Err(LearnError::CapacityExceeded { what: "preference arms", limit: MAX_ARMS_PER_CONTEXT });
            }
        } else if self.contexts.len() >= MAX_BANDIT_CONTEXTS {
            return Err(LearnError::CapacityExceeded { what: "preference contexts", limit: MAX_BANDIT_CONTEXTS });
        }
        Ok(())
    }

    fn apply(&mut self, context: &PreferenceContext, arm: i64, feedback: Feedback) -> f32 {
        let arms = self.contexts.entry(context.clone()).or_default();
        let entry = arms.entry(arm).or_default();
        entry.pulls = entry.pulls.saturating_add(1);
        entry.utility = (entry.utility + (feedback.reward() - entry.utility) / entry.pulls.min(PREFERENCE_WINDOW) as f32).clamp(-1.0, 1.0);
        self.feedback += 1;
        self.accepted += feedback.accepted() as u64;
        entry.utility
    }

    /// Share of feedback that was `accept` or `continue`; `None` before any.
    pub fn acceptance_rate(&self) -> Option<f32> {
        (self.feedback > 0).then(|| self.accepted as f32 / self.feedback as f32)
    }
}

// ── Taught vocabulary ──────────────────────────────────────────────────────

pub const MAX_VOCAB_ENTRIES: usize = 1024;
pub const MAX_VOCAB_LABEL_CHARS: usize = 64;
/// Earlier meanings kept per label; the oldest are dropped beyond this.
pub const MAX_VOCAB_HISTORY: usize = 8;
/// Longest text searched for a taught label.
pub const MAX_RESOLVE_CHARS: usize = 500;
pub const MAX_TEMPO_DELTA: f32 = 100.0;
pub const MAX_VELOCITY_DELTA: f32 = 1.0;

/// What a taught label refers to. Always something the system already has:
/// a motif, a graph node, a delivery adjustment or a closed-list intent.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum VocabTarget {
    Motif(i64),
    Node(i32),
    /// Relative change of tempo (BPM) and loudness (`-1..=1`).
    ProsodyAdjust { delta_tempo: f32, delta_velocity: f32 },
    Intent(Intent),
}

/// A meaning a label had, and who gave it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct VocabRevision {
    pub revision: u32,
    pub target: VocabTarget,
    pub origin: ObservationOrigin,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correlation_id: Option<Uuid>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VocabEntry {
    /// Normalised label: the lookup key.
    pub label: String,
    pub listener_scope: String,
    #[serde(flatten)]
    pub current: VocabRevision,
    /// Earlier meanings, oldest first.
    pub history: Vec<VocabRevision>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TeachStatus {
    Taught,
    /// The label already meant exactly this.
    Unchanged,
    Corrected,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TeachError {
    /// The origin may not teach. Nothing was stored.
    Quarantined { origin: ObservationOrigin },
    InvalidLabel { limit: usize },
    InvalidScope { limit: usize },
    InvalidTarget,
    /// The label already means something else in this scope. Only an
    /// explicit correction replaces a meaning.
    NeedsExplicitCorrection { current: VocabTarget },
    Full { limit: usize },
}

impl std::fmt::Display for TeachError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Quarantined { origin } => write!(f, "origin {} may not teach vocabulary", origin.as_str()),
            Self::InvalidLabel { limit } => write!(f, "label must be 1..={limit} characters"),
            Self::InvalidScope { limit } => write!(f, "listener_scope must be 1..={limit} characters"),
            Self::InvalidTarget => write!(f, "target values must be finite"),
            Self::NeedsExplicitCorrection { .. } => write!(f, "the label already has another meaning; only an explicit_correction replaces it"),
            Self::Full { limit } => write!(f, "the vocabulary is full ({limit} entries)"),
        }
    }
}

/// Lower-case, whitespace collapsed, punctuation trimmed from each word's
/// edges: `"  Aurora! "` and `"aurora"` are the same label.
pub fn normalize_label(text: &str) -> String {
    let lowered = text.to_lowercase();
    let words: Vec<&str> = lowered.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric())).filter(|w| !w.is_empty()).collect();
    words.join(" ")
}

/// Scoped, provenance-tagged label mappings. A label taught to one listener
/// scope does not exist in another.
#[derive(Debug, Clone, Default)]
pub struct VocabularyStore {
    scopes: BTreeMap<String, BTreeMap<String, VocabEntry>>,
    entries: usize,
    corrections: u64,
}

impl VocabularyStore {
    pub fn len(&self) -> usize {
        self.entries
    }

    pub fn is_empty(&self) -> bool {
        self.entries == 0
    }

    pub fn corrections(&self) -> u64 {
        self.corrections
    }

    /// Teach `label` in `scope`. A first teaching stores it; repeating the
    /// same meaning changes nothing; a different meaning needs an explicit
    /// correction, which replaces it and keeps the old one in the history.
    /// When the store is full a new label is refused: taught words are never
    /// evicted to make room.
    pub fn teach(
        &mut self,
        authority: TeachingAuthority,
        scope: &str,
        label: &str,
        target: VocabTarget,
        correlation_id: Option<Uuid>,
    ) -> Result<(TeachStatus, &VocabEntry), TeachError> {
        let scope_chars = scope.chars().count();
        if scope_chars == 0 || scope_chars > MAX_CONTEXT_CHARS {
            return Err(TeachError::InvalidScope { limit: MAX_CONTEXT_CHARS });
        }
        let label = normalize_label(label);
        if label.is_empty() || label.chars().count() > MAX_VOCAB_LABEL_CHARS {
            return Err(TeachError::InvalidLabel { limit: MAX_VOCAB_LABEL_CHARS });
        }
        let target = match target {
            VocabTarget::ProsodyAdjust { delta_tempo, delta_velocity } if !(delta_tempo.is_finite() && delta_velocity.is_finite()) => {
                return Err(TeachError::InvalidTarget);
            }
            VocabTarget::ProsodyAdjust { delta_tempo, delta_velocity } => VocabTarget::ProsodyAdjust {
                delta_tempo: delta_tempo.clamp(-MAX_TEMPO_DELTA, MAX_TEMPO_DELTA),
                delta_velocity: delta_velocity.clamp(-MAX_VELOCITY_DELTA, MAX_VELOCITY_DELTA),
            },
            other => other,
        };
        let origin = authority.origin();
        let known = self.scopes.get(scope).and_then(|labels| labels.get(&label)).map(|entry| entry.current.target);
        let status = match known {
            None if self.entries >= MAX_VOCAB_ENTRIES => return Err(TeachError::Full { limit: MAX_VOCAB_ENTRIES }),
            None => TeachStatus::Taught,
            Some(current) if current == target => TeachStatus::Unchanged,
            Some(current) if origin != ObservationOrigin::ExplicitCorrection => {
                return Err(TeachError::NeedsExplicitCorrection { current });
            }
            Some(_) => TeachStatus::Corrected,
        };
        let labels = self.scopes.entry(scope.to_string()).or_default();
        let entry = labels.entry(label.clone()).or_insert_with(|| VocabEntry {
            label,
            listener_scope: scope.to_string(),
            current: VocabRevision { revision: 1, target, origin, correlation_id },
            history: Vec::new(),
        });
        match status {
            TeachStatus::Taught => self.entries += 1,
            TeachStatus::Unchanged => {}
            TeachStatus::Corrected => {
                if entry.history.len() == MAX_VOCAB_HISTORY {
                    entry.history.remove(0);
                }
                entry.history.push(entry.current);
                entry.current = VocabRevision { revision: entry.current.revision.saturating_add(1), target, origin, correlation_id };
                self.corrections += 1;
            }
        }
        Ok((status, entry))
    }

    /// The entry for exactly this label (after normalisation) in this scope.
    pub fn resolve(&self, scope: &str, label: &str) -> Option<&VocabEntry> {
        self.scopes.get(scope)?.get(&normalize_label(label))
    }

    /// The taught label mentioned in `text`: the longest run of whole words
    /// that is a label in this scope, the earliest such run on a tie. So
    /// "Play aurora" finds `aurora`. Reads only.
    pub fn resolve_phrase(&self, scope: &str, text: &str) -> Option<&VocabEntry> {
        if text.chars().count() > MAX_RESOLVE_CHARS {
            return None;
        }
        let labels = self.scopes.get(scope)?;
        let normalized = normalize_label(text);
        let words: Vec<&str> = normalized.split(' ').filter(|w| !w.is_empty()).collect();
        // A label is at most MAX_VOCAB_LABEL_CHARS long, so at most that many words.
        for length in (1..=words.len().min(MAX_VOCAB_LABEL_CHARS)).rev() {
            for run in words.windows(length) {
                if let Some(entry) = labels.get(&run.join(" ")) {
                    return Some(entry);
                }
            }
        }
        None
    }
}

// ── The engine: one gate in front of the three learners ────────────────────

pub const MAX_OUTCOME_SOURCE_NODES: usize = 32;
/// Recent outcomes remembered for deduplication.
pub const MAX_RECENT_OUTCOMES: usize = 1024;

/// What happened after an expression, as reported by whoever observed it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpressionOutcome {
    /// The id the expression was rendered under.
    pub correlation_id: Uuid,
    /// Projection revision the latents here belong to.
    #[serde(default)]
    pub projection_revision: i64,
    pub expression_id: i64,
    #[serde(default)]
    pub action_features: Vec<f32>,
    /// Provenance of the expression. Recorded with the request; learning
    /// never writes to these nodes or their edges.
    #[serde(default)]
    pub source_nodes: Vec<i32>,
    pub origin: ObservationOrigin,
    /// Embedding of what was observed in return; `None` if nothing was.
    #[serde(default)]
    pub observed_embedding: Option<Vec<f32>>,
    /// `None` is missing evidence, not a verdict.
    #[serde(default)]
    pub feedback: Option<Feedback>,
    /// What `observed_embedding` is: a reply, or the system's next state.
    #[serde(default)]
    pub objective: Objective,
    /// Latent state when the expression was chosen. Without it there is
    /// nothing to predict from, and no prediction is scored or learned.
    #[serde(default)]
    pub state: Option<Vec<f32>>,
    #[serde(default)]
    pub previous_state: Option<Vec<f32>>,
    /// Valence, arousal, energy at the time.
    #[serde(default)]
    pub affect: [f32; AFFECT_DIM],
    #[serde(default)]
    pub listener_scope: String,
    /// Caller-defined situation within the scope (for example a time of day).
    #[serde(default)]
    pub context: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Disposition {
    /// External, and at least one learner was updated.
    Applied,
    /// External, but it carried nothing to learn from.
    Recorded,
    /// Self-generated: counted as a diagnostic, nothing learned.
    Quarantined,
    /// Already recorded. Nothing happened.
    Duplicate,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OutcomeReceipt {
    pub correlation_id: Uuid,
    pub origin: ObservationOrigin,
    pub disposition: Disposition,
    /// The prediction made before this outcome was seen, scored against it.
    /// For a quarantined outcome this is a read-only diagnostic.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prediction: Option<PrequentialScore>,
    pub prediction_update_applied: bool,
    pub preference_update_applied: bool,
    /// The expression's utility for this listener after the update.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preference_utility: Option<f32>,
    /// The latents belong to a different projection from the active one; they
    /// are not comparable, so no prediction was scored or learned.
    pub stale_projection: bool,
    /// Why a learner that had evidence was not updated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct OriginCounts {
    pub external_listener: u64,
    pub explicit_correction: u64,
    pub external_sensor: u64,
    pub self_rendered: u64,
    pub self_heard: u64,
    pub internal_replay: u64,
}

impl OriginCounts {
    fn slot(&mut self, origin: ObservationOrigin) -> &mut u64 {
        match origin {
            ObservationOrigin::ExternalListener => &mut self.external_listener,
            ObservationOrigin::ExplicitCorrection => &mut self.explicit_correction,
            ObservationOrigin::ExternalSensor => &mut self.external_sensor,
            ObservationOrigin::SelfRendered => &mut self.self_rendered,
            ObservationOrigin::SelfHeard => &mut self.self_heard,
            ObservationOrigin::InternalReplay => &mut self.internal_replay,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LearningStats {
    /// Outcomes recorded, by origin. Only the three external origins can
    /// have changed anything below except `self_diagnostics`.
    pub observations: OriginCounts,
    pub external_observations: u64,
    /// Self-generated outcomes: counted here and nowhere else.
    pub quarantined_observations: u64,
    pub duplicate_observations: u64,
    /// Prequential error on external outcomes, per objective.
    pub listener_response: PredictionStats,
    pub internal_state: PredictionStats,
    /// Read-only scores of self-generated outcomes. Diagnostics of rendering
    /// and recognition; never part of the external metrics above.
    pub self_diagnostics: PredictionStats,
    pub projection_revision: Option<i64>,
    /// Times the predictor was reset because the projection changed.
    pub projection_resets: u64,
    pub stale_projection_observations: u64,
    pub preference_feedback: u64,
    pub preference_acceptance_rate: Option<f32>,
    /// External outcomes that carried no feedback: missing evidence.
    pub missing_feedback: u64,
    pub preference_contexts: usize,
    pub vocabulary_entries: usize,
    pub vocabulary_corrections: u64,
    /// Teaching attempts refused because the origin may not teach.
    pub quarantined_teachings: u64,
    pub llm_calls: u32,
}

fn latent(values: &[f32], field: &'static str) -> Result<Latent, LearnError> {
    let latent: Latent = values.try_into().map_err(|_| LearnError::InvalidVector { field })?;
    if valid_latent(&latent) { Ok(latent) } else { Err(LearnError::InvalidVector { field }) }
}

/// All PR 3 learning state: bounded, in memory, lost on restart. It writes
/// to no table and no graph edge.
#[derive(Debug, Default)]
pub struct LearningEngine {
    predictor: ActionOutcomePredictor,
    bandit: PreferenceBandit,
    vocabulary: VocabularyStore,
    observations: OriginCounts,
    duplicates: u64,
    missing_feedback: u64,
    quarantined_teachings: u64,
    self_diagnostics: Totals,
    projection_revision: Option<i64>,
    projection_resets: u64,
    stale_projection: u64,
    predictions: Recent<(Uuid, Objective)>,
    preferences: Recent<(Uuid, String)>,
    diagnostics: Recent<(Uuid, ObservationOrigin, Objective)>,
}

#[derive(Debug)]
struct Recent<K> {
    keys: HashSet<K>,
    order: VecDeque<K>,
}

impl<K> Default for Recent<K> {
    fn default() -> Self {
        Self { keys: HashSet::new(), order: VecDeque::new() }
    }
}

impl<K: Clone + Eq + std::hash::Hash> Recent<K> {
    fn insert(&mut self, key: K) {
        if self.keys.insert(key.clone()) {
            self.order.push_back(key);
            if self.order.len() > MAX_RECENT_OUTCOMES {
                self.keys.remove(&self.order.pop_front().unwrap());
            }
        }
    }
}

pub type PreferenceContext = (String, String);

pub fn preference_context(listener_scope: &str, context: &str) -> PreferenceContext {
    (listener_scope.to_owned(), context.to_owned())
}

impl LearningEngine {
    pub fn predictor(&self) -> &ActionOutcomePredictor {
        &self.predictor
    }

    pub fn bandit(&self) -> &PreferenceBandit {
        &self.bandit
    }

    pub fn vocabulary(&self) -> &VocabularyStore {
        &self.vocabulary
    }

    /// Record one outcome. Validation comes first and changes nothing. A
    /// self-generated origin is counted and, when it carries latents of the
    /// current projection, scored read-only; it never reaches a learner. An
    /// external origin scores its prediction, then updates the predictor,
    /// and updates the preference only if feedback is present.
    pub fn record(&mut self, outcome: &ExpressionOutcome) -> Result<OutcomeReceipt, LearnError> {
        self.record_with_projection(outcome, None, None)
    }

    /// The installed model wins. Standalone callers can explicitly replace
    /// the current fingerprint by naming it as the expected predecessor.
    pub fn record_with_projection(
        &mut self,
        outcome: &ExpressionOutcome,
        active: Option<i64>,
        replace: Option<i64>,
    ) -> Result<OutcomeReceipt, LearnError> {
        if outcome.correlation_id.is_nil() {
            return Err(LearnError::NilCorrelationId);
        }
        if outcome.source_nodes.len() > MAX_OUTCOME_SOURCE_NODES {
            return Err(LearnError::TooManySourceNodes { limit: MAX_OUTCOME_SOURCE_NODES });
        }
        if outcome.listener_scope.chars().count() > MAX_CONTEXT_CHARS || outcome.context.chars().count() > MAX_CONTEXT_CHARS {
            return Err(LearnError::InvalidContext { limit: MAX_CONTEXT_CHARS });
        }
        validate_features(&outcome.action_features, &outcome.affect)?;
        let observed = outcome.observed_embedding.as_deref().map(|v| latent(v, "observed_embedding")).transpose()?;
        let state = outcome.state.as_deref().map(|v| latent(v, "state")).transpose()?;
        let previous_state = outcome.previous_state.as_deref().map(|v| latent(v, "previous_state")).transpose()?;
        let transition = match (state, observed) {
            (Some(state), Some(observed)) => {
                let context = ActionContext {
                    state,
                    previous_state,
                    affect: outcome.affect,
                    expression_id: outcome.expression_id,
                    action_features: outcome.action_features.clone(),
                };
                Some((context, observed))
            }
            _ => None,
        };

        let mut receipt = OutcomeReceipt {
            correlation_id: outcome.correlation_id,
            origin: outcome.origin,
            disposition: Disposition::Duplicate,
            prediction: None,
            prediction_update_applied: false,
            preference_update_applied: false,
            preference_utility: None,
            stale_projection: false,
            note: None,
        };
        let id = outcome.correlation_id;
        let revision = outcome.projection_revision;
        let Some(evidence) = ExternalEvidence::from_origin(outcome.origin) else {
            let key = (id, outcome.origin, outcome.objective);
            if self.diagnostics.keys.contains(&key) {
                self.duplicates += 1;
                return Ok(receipt);
            }
            if let Some((context, observed)) = &transition
                && self.projection_revision == Some(revision)
                && active.is_none_or(|current| current == revision)
            {
                let score = self.predictor.score(outcome.objective, context, observed)?;
                self.self_diagnostics.add(&score);
                receipt.prediction = Some(score);
            }
            self.diagnostics.insert(key);
            *self.observations.slot(outcome.origin) += 1;
            receipt.disposition = Disposition::Quarantined;
            return Ok(receipt);
        };

        let prediction_key = (id, outcome.objective);
        let preference_key = (id, outcome.listener_scope.clone());
        let feedback = outcome.feedback.filter(|_| !self.preferences.keys.contains(&preference_key));
        let prediction = transition.filter(|_| !self.predictions.keys.contains(&prediction_key));
        if prediction.is_none() && feedback.is_none()
            && (self.predictions.keys.contains(&prediction_key) || outcome.feedback.is_some())
        {
            self.duplicates += 1;
            return Ok(receipt);
        }
        let key = preference_context(&outcome.listener_scope, &outcome.context);
        if feedback.is_some() {
            self.bandit.validate_update(&key, outcome.expression_id)?;
        }
        if let Some((context, observed)) = prediction {
            let authorized = match active {
                Some(current) => revision == current,
                None => self.projection_revision == Some(revision) || self.projection_revision == replace,
            };
            if authorized {
                let reset = self.projection_revision.is_some_and(|current| current != revision);
                // Stage a replacement so a rejected first score cannot erase either head.
                let mut fresh = reset.then(ActionOutcomePredictor::default);
                let predictor = fresh.as_mut().unwrap_or(&mut self.predictor);
                receipt.prediction = Some(predictor.learn(evidence, outcome.objective, &context, &observed)?);
                if let Some(fresh) = fresh {
                    self.predictor = fresh;
                    self.projection_resets += 1;
                }
                self.projection_revision = Some(revision);
                self.predictions.insert(prediction_key);
                receipt.prediction_update_applied = true;
            } else {
                self.stale_projection += 1;
                receipt.stale_projection = true;
            }
        }
        if let Some(feedback) = feedback {
            receipt.preference_utility = Some(self.bandit.apply(&key, outcome.expression_id, feedback));
            receipt.preference_update_applied = true;
            self.preferences.insert(preference_key);
        } else if outcome.feedback.is_none() {
            self.missing_feedback += 1;
        }
        *self.observations.slot(outcome.origin) += 1;
        receipt.disposition = if receipt.prediction_update_applied || receipt.preference_update_applied {
            Disposition::Applied
        } else {
            Disposition::Recorded
        };
        Ok(receipt)
    }

    /// Teach a label. An origin that may not teach is refused and counted.
    pub fn teach(
        &mut self,
        origin: ObservationOrigin,
        scope: &str,
        label: &str,
        target: VocabTarget,
        correlation_id: Option<Uuid>,
    ) -> Result<(TeachStatus, VocabEntry), TeachError> {
        let Some(authority) = TeachingAuthority::from_origin(origin) else {
            self.quarantined_teachings += 1;
            return Err(TeachError::Quarantined { origin });
        };
        self.vocabulary.teach(authority, scope, label, target, correlation_id).map(|(status, entry)| (status, entry.clone()))
    }

    /// Look a label up: exactly first, then as a mention inside a phrase.
    pub fn resolve(&self, scope: &str, text: &str) -> Option<&VocabEntry> {
        self.vocabulary.resolve(scope, text).or_else(|| self.vocabulary.resolve_phrase(scope, text))
    }

    pub fn stats(&self) -> LearningStats {
        let o = &self.observations;
        LearningStats {
            observations: o.clone(),
            external_observations: o.external_listener + o.explicit_correction + o.external_sensor,
            quarantined_observations: o.self_rendered + o.self_heard + o.internal_replay,
            duplicate_observations: self.duplicates,
            listener_response: self.predictor.stats(Objective::ListenerResponse),
            internal_state: self.predictor.stats(Objective::InternalState),
            self_diagnostics: self.self_diagnostics.stats(),
            projection_revision: self.projection_revision,
            projection_resets: self.projection_resets,
            stale_projection_observations: self.stale_projection,
            preference_feedback: self.bandit.feedback,
            preference_acceptance_rate: self.bandit.acceptance_rate(),
            missing_feedback: self.missing_feedback,
            preference_contexts: self.bandit.contexts.len(),
            vocabulary_entries: self.vocabulary.len(),
            vocabulary_corrections: self.vocabulary.corrections(),
            quarantined_teachings: self.quarantined_teachings,
            llm_calls: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ObservationOrigin::*;

    fn external() -> ExternalEvidence {
        ExternalEvidence::from_origin(ExternalListener).unwrap()
    }

    /// Deterministic values in `-1..1` (splitmix64).
    struct Noise(u64);
    impl Noise {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }

        fn latent(&mut self, scale: f32) -> Latent {
            let mut z = [0.0; LATENT_DIM];
            z.iter_mut().for_each(|x| *x = scale * self.next());
            z
        }
    }

    fn context(state: Latent, expression_id: i64) -> ActionContext {
        let mut action_features = vec![0.0; 2];
        action_features[expression_id as usize % 2] = 1.0;
        ActionContext { state, previous_state: None, affect: [0.0; 3], expression_id, action_features }
    }

    #[test]
    fn only_external_origins_yield_the_tokens_that_learning_requires() {
        for origin in ObservationOrigin::ALL {
            let external = matches!(origin, ExternalListener | ExplicitCorrection | ExternalSensor);
            assert_eq!(ExternalEvidence::from_origin(origin).is_some(), external, "{origin:?}");
            assert_eq!(TeachingAuthority::from_origin(origin).is_some(), matches!(origin, ExternalListener | ExplicitCorrection), "{origin:?}");
            assert_eq!(serde_json::to_value(origin).unwrap(), origin.as_str());
        }
        assert_eq!(ExternalEvidence::from_origin(ExternalSensor).unwrap().origin(), ExternalSensor);
    }

    #[test]
    fn predictor_starts_as_persistence_and_scores_before_it_learns() {
        let mut predictor = ActionOutcomePredictor::default();
        let mut noise = Noise(1);
        let mut state = noise.latent(1.0);
        state[0] = 0.0;
        let mut outcome = state;
        outcome[0] = 2.0;
        let ctx = context(state, 0);
        assert_eq!(predictor.predict(Objective::ListenerResponse, &ctx).unwrap(), state, "no evidence, no change predicted");

        let first = predictor.learn(external(), Objective::ListenerResponse, &ctx, &outcome).unwrap();
        assert_eq!((first.error, first.persistence_error, first.mean_action_error), (2.0, 2.0, 2.0), "scored before the update");
        let second = predictor.score(Objective::ListenerResponse, &ctx, &outcome).unwrap();
        assert!(second.error < first.error && second.mean_action_error < 2.0, "then it learned");
        let stats = predictor.stats(Objective::ListenerResponse);
        assert_eq!((stats.scored, stats.mean_error), (1, Some(2.0)), "score() records nothing");

        // The other objective shares nothing.
        assert_eq!(predictor.predict(Objective::InternalState, &ctx).unwrap(), state);
        assert_eq!(predictor.stats(Objective::InternalState), PredictionStats::default());
    }

    #[test]
    fn predictor_beats_both_baselines_on_a_state_dependent_action_effect() {
        // Two expressions. Each moves the outcome along a direction whose
        // sign depends on the state: invisible to a per-action mean.
        let mut noise = Noise(7);
        let (u, v) = (noise.latent(0.3), noise.latent(1.0));
        let mut predictor = ActionOutcomePredictor::default();
        let mut late = Totals::default();
        for step in 0..3000 {
            let state = noise.latent(1.0);
            let expression = (step % 2) as i64;
            let side: f32 = state.iter().zip(&u).map(|(z, u)| z * u).sum::<f32>() * if expression == 0 { 1.0 } else { -1.0 };
            let mut outcome = state;
            outcome.iter_mut().zip(&v).for_each(|(y, v)| *y += side * v + 0.02 * noise.next());
            let score = predictor.learn(external(), Objective::ListenerResponse, &context(state, expression), &outcome).unwrap();
            if step >= 2000 {
                late.add(&score);
            }
        }
        let stats = late.stats();
        let (model, persistence, mean_action) = (stats.mean_error.unwrap(), stats.mean_persistence_error.unwrap(), stats.mean_mean_action_error.unwrap());
        assert!(model < 0.5 * persistence && model < 0.5 * mean_action, "model {model}, persistence {persistence}, mean-action {mean_action}");
        assert!(stats.win_rate_vs_persistence.unwrap() > 0.8 && stats.win_rate_vs_mean_action.unwrap() > 0.8);
    }

    #[test]
    fn predictor_stays_finite_and_bounded_on_hostile_input() {
        let mut predictor = ActionOutcomePredictor::default();
        let huge = [MAX_LATENT_ABS; LATENT_DIM];
        let mut tiny = [0.0; LATENT_DIM];
        for step in 0..200 {
            tiny[0] = if step % 2 == 0 { MAX_LATENT_ABS } else { -MAX_LATENT_ABS };
            let ctx = ActionContext { state: huge, previous_state: Some(tiny), affect: [f32::MAX; 3], expression_id: step, action_features: vec![f32::MAX; ACTION_FEATURES] };
            predictor.learn(external(), Objective::InternalState, &ctx, &tiny).unwrap();
        }
        let head = predictor.head(Objective::InternalState);
        assert!(head.weights.iter().all(|w| w.is_finite()));
        for row in head.weights.chunks_exact(FEATURE_DIM) {
            assert!(row.iter().map(|w| w * w).sum::<f32>().sqrt() <= MAX_ROW_NORM * 1.001);
        }

        let ok = context([0.0; LATENT_DIM], 0);
        let nan = [f32::NAN; LATENT_DIM];
        let before = predictor.head(Objective::InternalState).weights.clone();
        assert_eq!(predictor.learn(external(), Objective::InternalState, &ok, &nan), Err(LearnError::InvalidVector { field: "outcome" }));
        assert_eq!(predictor.learn(external(), Objective::InternalState, &context(nan, 0), &ok.state), Err(LearnError::InvalidVector { field: "state" }));
        let wide = ActionContext { action_features: vec![0.0; ACTION_FEATURES + 1], ..ok.clone() };
        assert_eq!(predictor.predict(Objective::InternalState, &wide), Err(LearnError::TooManyActionFeatures { limit: ACTION_FEATURES }));
        assert_eq!(predictor.head(Objective::InternalState).weights, before, "a refused example changes nothing");
        assert_eq!(predictor.stats(Objective::InternalState).scored, 200);

        // The mean-action table is bounded: later expressions fall back to persistence.
        assert_eq!(predictor.head(Objective::InternalState).actions.len(), 200);
        for id in 200..400 {
            predictor.learn(external(), Objective::InternalState, &context([0.0; LATENT_DIM], id), &[1.0; LATENT_DIM]).unwrap();
        }
        assert_eq!(predictor.head(Objective::InternalState).actions.len(), MAX_TRACKED_ACTIONS);
    }

    #[test]
    fn bandit_learns_per_context_from_feedback_and_treats_silence_as_no_evidence() {
        let mut bandit = PreferenceBandit::default();
        let evening = preference_context("", "evening");
        let morning = preference_context("", "morning");
        let night = preference_context("", "night");
        assert_eq!(bandit.utility(&evening, 1), None, "no evidence is not zero");
        assert_eq!(bandit.acceptance_rate(), None);
        assert_eq!(bandit.select(&evening, &[3, 1, 2]), Some(1), "ties go to the lowest id");
        assert_eq!(bandit.select(&evening, &[]), None);

        // Evening: 1 is liked, 2 is not. Morning: the reverse.
        for _ in 0..20 {
            bandit.update(external(), &evening, 1, Feedback::Accept).unwrap();
            bandit.update(external(), &evening, 2, Feedback::Stop).unwrap();
            bandit.update(external(), &morning, 1, Feedback::Reject).unwrap();
            bandit.update(external(), &morning, 2, Feedback::Continue).unwrap();
        }
        assert_eq!((bandit.utility(&evening, 1), bandit.utility(&evening, 2)), (Some(1.0), Some(-1.0)));
        assert_eq!((bandit.select(&evening, &[1, 2]), bandit.select(&morning, &[1, 2])), (Some(1), Some(2)));
        assert_eq!(bandit.select(&evening, &[2]), Some(2), "only approved arms are ever returned");
        assert_eq!(bandit.utility(&night, 1), None, "contexts do not leak into each other");
        // A prior tips a close call, is clamped, and never outweighs much evidence by itself.
        assert_eq!(bandit.select_with(&night, &[1, 2], &|arm| if arm == 2 { 0.3 } else { 0.0 }), Some(2));
        assert_eq!(bandit.select_with(&evening, &[1, 2], &|arm| if arm == 2 { 1e9 } else { f32::NAN }), Some(1));
        assert_eq!(bandit.utility(&evening, 2), Some(-1.0), "and it is not stored");
        assert_eq!(bandit.acceptance_rate(), Some(0.5));

        // A changed taste is followed; an adjustment request is a mild mark.
        for _ in 0..200 {
            bandit.update(external(), &evening, 1, Feedback::Reject).unwrap();
        }
        assert!(bandit.utility(&evening, 1).unwrap() < -0.9);
        let mut mild = PreferenceBandit::default();
        assert_eq!(mild.update(external(), &preference_context("", "c"), 1, Feedback::Slower), Ok(-0.25));
        assert_eq!(mild.update(external(), &preference_context("", "c"), 2, Feedback::Correct), Ok(-0.5));
        for feedback in [Feedback::Accept, Feedback::Reject, Feedback::Correct, Feedback::Repeat, Feedback::Slower, Feedback::Faster, Feedback::Calmer, Feedback::Continue, Feedback::Stop] {
            assert!((-1.0..=1.0).contains(&feedback.reward()));
        }
    }

    #[test]
    fn bandit_is_bounded_and_refuses_instead_of_evicting() {
        let mut bandit = PreferenceBandit::default();
        for arm in 0..MAX_ARMS_PER_CONTEXT as i64 {
            bandit.update(external(), &preference_context("", "c0"), arm, Feedback::Accept).unwrap();
        }
        assert_eq!(bandit.update(external(), &preference_context("", "c0"), 999, Feedback::Accept), Err(LearnError::CapacityExceeded { what: "preference arms", limit: MAX_ARMS_PER_CONTEXT }));
        for context in 1..MAX_BANDIT_CONTEXTS {
            bandit.update(external(), &preference_context("", &format!("c{context}")), 0, Feedback::Accept).unwrap();
        }
        assert_eq!(bandit.update(external(), &preference_context("", "one more"), 0, Feedback::Accept), Err(LearnError::CapacityExceeded { what: "preference contexts", limit: MAX_BANDIT_CONTEXTS }));
        assert_eq!(bandit.update(external(), &preference_context("", &"x".repeat(MAX_CONTEXT_CHARS + 1)), 0, Feedback::Accept), Err(LearnError::InvalidContext { limit: MAX_CONTEXT_CHARS }));
        assert!(bandit.update(external(), &preference_context("", "c0"), 0, Feedback::Reject).is_ok(), "known arms keep learning when full");
        assert_eq!(bandit.feedback, (MAX_ARMS_PER_CONTEXT + MAX_BANDIT_CONTEXTS) as u64, "refused updates are not counted");
    }

    fn teacher(origin: ObservationOrigin) -> TeachingAuthority {
        TeachingAuthority::from_origin(origin).unwrap()
    }

    #[test]
    fn vocabulary_is_scoped_normalized_and_corrected_only_explicitly() {
        let mut vocabulary = VocabularyStore::default();
        let id = Uuid::new_v4();
        let (status, entry) = vocabulary.teach(teacher(ExternalListener), "household", "  Aurora! ", VocabTarget::Motif(7), Some(id)).unwrap();
        assert_eq!((status, entry.label.as_str(), entry.current.revision), (TeachStatus::Taught, "aurora", 1));
        assert_eq!((entry.current.origin, entry.current.correlation_id), (ExternalListener, Some(id)));

        for spelling in ["aurora", "AURORA", " Aurora. "] {
            assert_eq!(vocabulary.resolve("household", spelling).unwrap().current.target, VocabTarget::Motif(7));
        }
        assert!(vocabulary.resolve("office", "aurora").is_none(), "another scope never sees it");
        assert!(vocabulary.resolve("household", "auror").is_none(), "no fuzzy matches");

        // Repeating is idempotent; a different meaning needs an explicit correction.
        assert_eq!(vocabulary.teach(teacher(ExternalListener), "household", "aurora", VocabTarget::Motif(7), None).unwrap().0, TeachStatus::Unchanged);
        assert_eq!(
            vocabulary.teach(teacher(ExternalListener), "household", "aurora", VocabTarget::Motif(9), None).unwrap_err(),
            TeachError::NeedsExplicitCorrection { current: VocabTarget::Motif(7) }
        );
        assert_eq!(vocabulary.resolve("household", "aurora").unwrap().current.target, VocabTarget::Motif(7));
        let (status, entry) = vocabulary.teach(teacher(ExplicitCorrection), "household", "Aurora", VocabTarget::Motif(9), None).unwrap();
        assert_eq!((status, entry.current.revision, entry.current.target), (TeachStatus::Corrected, 2, VocabTarget::Motif(9)));
        assert_eq!(entry.history.len(), 1);
        assert_eq!((entry.history[0].target, entry.history[0].origin, entry.history[0].correlation_id), (VocabTarget::Motif(7), ExternalListener, Some(id)));
        assert_eq!((vocabulary.len(), vocabulary.corrections()), (1, 1));

        // The same label in another scope is its own entry.
        vocabulary.teach(teacher(ExternalListener), "office", "aurora", VocabTarget::Node(41), None).unwrap();
        assert_eq!(vocabulary.resolve("office", "aurora").unwrap().current.target, VocabTarget::Node(41));
        assert_eq!(vocabulary.resolve("household", "aurora").unwrap().current.target, VocabTarget::Motif(9));

        // History is bounded: the oldest meanings go first.
        for motif in 10..30 {
            vocabulary.teach(teacher(ExplicitCorrection), "household", "aurora", VocabTarget::Motif(motif), None).unwrap();
        }
        let entry = vocabulary.resolve("household", "aurora").unwrap();
        assert_eq!((entry.history.len(), entry.current.revision, entry.history[0].revision), (MAX_VOCAB_HISTORY, 22, 14));
    }

    #[test]
    fn phrases_resolve_to_the_longest_taught_label_deterministically() {
        let mut vocabulary = VocabularyStore::default();
        let listener = teacher(ExternalListener);
        vocabulary.teach(listener, "household", "aurora", VocabTarget::Motif(7), None).unwrap();
        vocabulary.teach(listener, "household", "aurora borealis", VocabTarget::Motif(8), None).unwrap();
        vocabulary.teach(listener, "household", "calmer", VocabTarget::ProsodyAdjust { delta_tempo: -500.0, delta_velocity: -0.2 }, None).unwrap();
        vocabulary.teach(listener, "household", "that one", VocabTarget::Intent(Intent::Confirm), None).unwrap();
        let target = |text: &str| vocabulary.resolve_phrase("household", text).map(|e| e.current.target);
        assert_eq!(target("Play aurora"), Some(VocabTarget::Motif(7)));
        assert_eq!(target("Please play Aurora Borealis, calmer."), Some(VocabTarget::Motif(8)), "longest label wins");
        assert_eq!(target("a bit calmer, then aurora"), Some(VocabTarget::ProsodyAdjust { delta_tempo: -MAX_TEMPO_DELTA, delta_velocity: -0.2 }), "earliest on a tie; adjustment clamped");
        assert_eq!(target("yes, that one"), Some(VocabTarget::Intent(Intent::Confirm)));
        assert_eq!(target("play auroras"), None, "whole words only");
        assert_eq!(target(&format!("aurora {}", "x".repeat(MAX_RESOLVE_CHARS))), None, "oversized text is not searched");
        assert!(vocabulary.resolve_phrase("office", "Play aurora").is_none());
    }

    #[test]
    fn vocabulary_is_bounded_and_rejects_invalid_teaching() {
        let mut vocabulary = VocabularyStore::default();
        let listener = teacher(ExternalListener);
        let motif = VocabTarget::Motif(1);
        assert_eq!(vocabulary.teach(listener, "", "word", motif, None).unwrap_err(), TeachError::InvalidScope { limit: MAX_CONTEXT_CHARS });
        assert_eq!(vocabulary.teach(listener, "s", " ?! ", motif, None).unwrap_err(), TeachError::InvalidLabel { limit: MAX_VOCAB_LABEL_CHARS });
        assert_eq!(vocabulary.teach(listener, "s", &"x".repeat(MAX_VOCAB_LABEL_CHARS + 1), motif, None).unwrap_err(), TeachError::InvalidLabel { limit: MAX_VOCAB_LABEL_CHARS });
        let nan = VocabTarget::ProsodyAdjust { delta_tempo: f32::NAN, delta_velocity: 0.0 };
        assert_eq!(vocabulary.teach(listener, "s", "word", nan, None).unwrap_err(), TeachError::InvalidTarget);
        assert!(vocabulary.is_empty());

        for i in 0..MAX_VOCAB_ENTRIES {
            vocabulary.teach(listener, &format!("scope{}", i % 7), &format!("word{i}"), motif, None).unwrap();
        }
        assert_eq!(vocabulary.teach(listener, "s", "one more", motif, None).unwrap_err(), TeachError::Full { limit: MAX_VOCAB_ENTRIES });
        assert_eq!(vocabulary.len(), MAX_VOCAB_ENTRIES);
        assert!(vocabulary.resolve("scope0", "word0").is_some(), "nothing was evicted");
        let corrected = vocabulary.teach(teacher(ExplicitCorrection), "scope0", "word0", VocabTarget::Motif(2), None).unwrap();
        assert_eq!(corrected.0, TeachStatus::Corrected, "a full store still accepts corrections");
    }

    fn outcome(origin: ObservationOrigin, noise: &mut Noise, feedback: Option<Feedback>) -> ExpressionOutcome {
        let state = noise.latent(1.0);
        let mut observed = state;
        observed[0] += 1.5;
        ExpressionOutcome {
            correlation_id: Uuid::new_v4(),
            projection_revision: 3,
            expression_id: 7,
            action_features: vec![1.0, 0.0],
            source_nodes: vec![41, 87],
            origin,
            observed_embedding: Some(observed.to_vec()),
            feedback,
            objective: Objective::ListenerResponse,
            state: Some(state.to_vec()),
            previous_state: None,
            affect: [0.2, 0.4, 0.6],
            listener_scope: "household".into(),
            context: "evening".into(),
        }
    }

    /// Everything external learning can read back, as one comparable value.
    fn external_view(engine: &LearningEngine, probe: &ActionContext) -> serde_json::Value {
        let stats = engine.stats();
        serde_json::json!({
            "listener_response": stats.listener_response,
            "internal_state": stats.internal_state,
            "prediction": engine.predictor().predict(Objective::ListenerResponse, probe).unwrap().to_vec(),
            "weights": engine.predictor().head(Objective::ListenerResponse).weights,
            "utility": engine.bandit().utility(&preference_context("household", "evening"), 7),
            "acceptance": stats.preference_acceptance_rate,
            "feedback": stats.preference_feedback,
            "missing_feedback": stats.missing_feedback,
            "vocabulary": stats.vocabulary_entries,
            "revision": stats.projection_revision,
            "resets": stats.projection_resets,
            "external": stats.external_observations,
        })
    }

    #[test]
    fn self_generated_outcomes_never_change_what_was_learned_from_outside() {
        let mut engine = LearningEngine::default();
        let mut noise = Noise(11);
        for _ in 0..30 {
            let receipt = engine.record(&outcome(ExternalListener, &mut noise, Some(Feedback::Accept))).unwrap();
            assert_eq!(receipt.disposition, Disposition::Applied);
            assert!(receipt.prediction_update_applied && receipt.preference_update_applied);
        }
        engine.teach(ExternalListener, "household", "aurora", VocabTarget::Motif(7), None).unwrap();
        let probe = context(noise.latent(1.0), 7);
        let before = external_view(&engine, &probe);

        // A flood of self-generated outcomes: rejections, a newer projection
        // revision, teaching attempts. Each is counted and nothing else.
        for (i, origin) in [SelfRendered, SelfHeard, InternalReplay].into_iter().cycle().take(300).enumerate() {
            let mut own = outcome(origin, &mut noise, Some(Feedback::Reject));
            if i % 3 == 0 {
                own.projection_revision = 99;
            }
            let receipt = engine.record(&own).unwrap();
            assert_eq!(receipt.disposition, Disposition::Quarantined, "{origin:?}");
            assert!(!receipt.prediction_update_applied && !receipt.preference_update_applied && receipt.preference_utility.is_none());
            assert_eq!(receipt.prediction.is_some(), own.projection_revision == 3, "a read-only diagnostic for the current projection only");
            let refused = engine.teach(origin, "household", "aurora", VocabTarget::Motif(666), None).unwrap_err();
            assert_eq!(refused, TeachError::Quarantined { origin });
            assert_eq!(engine.teach(origin, "household", "nova", VocabTarget::Motif(1), None).unwrap_err(), TeachError::Quarantined { origin });
        }
        assert_eq!(external_view(&engine, &probe), before, "bit for bit");
        assert_eq!(engine.resolve("household", "Play aurora").unwrap().current.target, VocabTarget::Motif(7));
        assert!(engine.resolve("household", "nova").is_none());

        let stats = engine.stats();
        assert_eq!((stats.external_observations, stats.quarantined_observations), (30, 300));
        assert_eq!((stats.observations.self_rendered, stats.observations.self_heard, stats.observations.internal_replay), (100, 100, 100));
        assert_eq!((stats.quarantined_teachings, stats.self_diagnostics.scored), (600, 200));
        assert_eq!((stats.listener_response.scored, stats.preference_feedback, stats.llm_calls), (30, 30, 0));
    }

    #[test]
    fn missing_feedback_and_missing_latents_are_missing_evidence() {
        let mut engine = LearningEngine::default();
        let mut noise = Noise(5);
        // No feedback: the prediction is learned, the preference is untouched.
        let silent = engine.record(&outcome(ExternalListener, &mut noise, None)).unwrap();
        assert!(silent.prediction_update_applied && !silent.preference_update_applied && silent.preference_utility.is_none());
        assert_eq!(engine.bandit().utility(&preference_context("household", "evening"), 7), None, "silence is neither approval nor rejection");
        assert_eq!((engine.stats().missing_feedback, engine.stats().preference_acceptance_rate), (1, None));

        // Feedback without latents: the preference is learned, nothing is predicted.
        let mut bare = outcome(ExplicitCorrection, &mut noise, Some(Feedback::Calmer));
        bare.state = None;
        let receipt = engine.record(&bare).unwrap();
        assert!(!receipt.prediction_update_applied && receipt.prediction.is_none() && receipt.preference_update_applied);
        assert_eq!(receipt.preference_utility, Some(-0.25));

        // Nothing at all: recorded, nothing applied.
        let mut empty = outcome(ExternalSensor, &mut noise, None);
        empty.observed_embedding = None;
        assert_eq!(engine.record(&empty).unwrap().disposition, Disposition::Recorded);
        assert_eq!(engine.stats().listener_response.scored, 1);
    }

    #[test]
    fn echo_flood_cannot_evict_external_retries() {
        let mut clean = LearningEngine::default();
        let mut noisy = LearningEngine::default();
        let mut event = outcome(ExternalListener, &mut Noise(7), Some(Feedback::Accept));
        event.correlation_id = Uuid::from_u128(1);
        assert_eq!(clean.record(&event), noisy.record(&event));
        let mut echo = event.clone();
        echo.origin = SelfHeard;
        for id in 2..=MAX_RECENT_OUTCOMES + 2 {
            echo.correlation_id = Uuid::from_u128(id as u128);
            assert_eq!(noisy.record(&echo).unwrap().disposition, Disposition::Quarantined);
        }
        assert_eq!(noisy.diagnostics.keys.len(), MAX_RECENT_OUTCOMES);
        for engine in [&mut clean, &mut noisy] {
            assert_eq!(engine.record(&event).unwrap().disposition, Disposition::Duplicate);
        }
        event.correlation_id = Uuid::from_u128(2);
        assert_eq!(clean.record(&event), noisy.record(&event));
        let probe = context([0.0; LATENT_DIM], 7);
        assert_eq!(external_view(&clean, &probe), external_view(&noisy, &probe));
    }

    #[test]
    fn predictions_and_verdicts_have_independent_retry_keys() {
        let mut engine = LearningEngine::default();
        let mut event = outcome(ExternalListener, &mut Noise(8), Some(Feedback::Accept));
        event.correlation_id = Uuid::from_u128(1);
        engine.record(&event).unwrap();
        event.objective = Objective::InternalState;
        let second = engine.record(&event).unwrap();
        assert!(second.prediction_update_applied && !second.preference_update_applied);
        assert_eq!(engine.stats().preference_feedback, 1);
        event.correlation_id = Uuid::from_u128(2);
        event.feedback = None;
        assert!(engine.record(&event).unwrap().prediction_update_applied);
        event.feedback = Some(Feedback::Accept);
        event.origin = ExplicitCorrection;
        let late = engine.record(&event).unwrap();
        assert!(!late.prediction_update_applied && late.preference_update_applied);
        assert_eq!(engine.record(&event).unwrap().disposition, Disposition::Duplicate);
        event.listener_scope = "another".into();
        assert!(engine.record(&event).unwrap().preference_update_applied);
        let stats = engine.stats();
        assert_eq!((stats.listener_response.scored, stats.internal_state.scored, stats.preference_feedback), (1, 2, 3));
    }

    #[test]
    fn projection_authority_uses_identity_in_both_directions() {
        let mut engine = LearningEngine::default();
        let mut event = outcome(ExternalListener, &mut Noise(9), None);
        for (i, revision) in [9, 2, i64::MAX, 4].into_iter().enumerate() {
            event.correlation_id = Uuid::from_u128(1 + i as u128);
            event.projection_revision = revision;
            let previous = engine.stats().projection_revision;
            let stale = engine.record_with_projection(&event, Some(99), previous).unwrap();
            assert!(stale.stale_projection);
            assert_eq!(engine.stats().projection_revision, previous);
            let accepted = engine.record_with_projection(&event, Some(revision), None).unwrap();
            assert!(accepted.prediction_update_applied);
            assert_eq!(engine.stats().projection_resets, i as u64);
            assert_eq!(engine.stats().listener_response.scored, 1);
        }
    }

    #[test]
    fn preference_keys_are_structured_and_capacity_failure_is_atomic() {
        let mut engine = LearningEngine::default();
        let mut event = outcome(ExternalListener, &mut Noise(10), Some(Feedback::Accept));
        let first = preference_context("a", "b\u{001f}c");
        let second = preference_context("a\u{001f}b", "c");
        for (id, key, feedback) in [(1, first.clone(), Feedback::Accept), (2, second.clone(), Feedback::Stop),
            (3, ("x".repeat(MAX_CONTEXT_CHARS), "y".repeat(MAX_CONTEXT_CHARS)), Feedback::Accept)] {
            event.correlation_id = Uuid::from_u128(id);
            (event.listener_scope, event.context) = key;
            event.feedback = Some(feedback);
            let result = engine.record(&event).unwrap();
            assert!(result.prediction_update_applied && result.preference_update_applied);
        }
        assert_eq!(engine.bandit.utility(&first, 7), Some(1.0));
        assert_eq!(engine.bandit.utility(&second, 7), Some(-1.0));
        for i in 3..MAX_BANDIT_CONTEXTS {
            engine.bandit.update(external(), &preference_context("scope", &i.to_string()), 7, Feedback::Accept).unwrap();
        }
        let before = engine.stats();
        event.correlation_id = Uuid::from_u128(4);
        event.context = "overflow".into();
        assert!(matches!(engine.record(&event), Err(LearnError::CapacityExceeded { .. })));
        assert_eq!(engine.stats(), before);
        (event.listener_scope, event.context) = first;
        let retry = engine.record(&event).unwrap();
        assert!(retry.prediction_update_applied && retry.preference_update_applied);
    }

    #[test]
    fn oversized_vectors_and_incomplete_feature_reports_leave_no_trace() {
        let mut engine = LearningEngine::default();
        let before = engine.stats();
        let mut event = outcome(ExternalListener, &mut Noise(11), Some(Feedback::Accept));
        event.correlation_id = Uuid::from_u128(1);
        for missing_state in [true, false] {
            let mut bad = event.clone();
            if missing_state { bad.state = None; } else { bad.observed_embedding = None; }
            bad.action_features = vec![0.0; ACTION_FEATURES + 1];
            assert!(matches!(engine.record(&bad), Err(LearnError::TooManyActionFeatures { .. })));
        }
        let huge = [1e38; LATENT_DIM];
        let head = Objective::ListenerResponse;
        let ctx = context([0.0; LATENT_DIM], 7);
        assert!(engine.predictor.learn(external(), head, &ctx, &huge).is_err());
        assert!(engine.predictor.learn(external(), head, &context(huge, 7), &ctx.state).is_err());
        assert!(engine.predictor.head(head).actions.is_empty());
        assert!(engine.predictor.head(head).weights.iter().all(|w| *w == 0.0));
        assert_eq!(engine.stats(), before);
        let score = engine.record(&event).unwrap().prediction.unwrap();
        assert!(score.error.is_finite() && score.error == score.mean_action_error);
    }

    #[test]
    fn outcomes_are_validated_deduplicated_and_bound_to_a_projection() {
        let mut engine = LearningEngine::default();
        let mut noise = Noise(3);
        let good = outcome(ExternalListener, &mut noise, Some(Feedback::Accept));
        let invalid = |change: &dyn Fn(&mut ExpressionOutcome)| {
            let mut bad = good.clone();
            change(&mut bad);
            bad
        };
        for (bad, error) in [
            (invalid(&|o| o.correlation_id = Uuid::nil()), LearnError::NilCorrelationId),
            (invalid(&|o| o.state = Some(vec![0.0; 3])), LearnError::InvalidVector { field: "state" }),
            (invalid(&|o| o.observed_embedding = Some(vec![f32::NAN; LATENT_DIM])), LearnError::InvalidVector { field: "observed_embedding" }),
            (invalid(&|o| o.previous_state = Some(vec![0.0; LATENT_DIM + 1])), LearnError::InvalidVector { field: "previous_state" }),
            (invalid(&|o| o.action_features = vec![0.0; ACTION_FEATURES + 1]), LearnError::TooManyActionFeatures { limit: ACTION_FEATURES }),
            (invalid(&|o| o.source_nodes = vec![1; MAX_OUTCOME_SOURCE_NODES + 1]), LearnError::TooManySourceNodes { limit: MAX_OUTCOME_SOURCE_NODES }),
            (invalid(&|o| o.listener_scope = "x".repeat(MAX_CONTEXT_CHARS + 1)), LearnError::InvalidContext { limit: MAX_CONTEXT_CHARS }),
        ] {
            assert_eq!(engine.record(&bad), Err(error));
        }
        assert_eq!(engine.stats().external_observations, 0, "a refused outcome is not counted");

        assert_eq!(engine.record(&good).unwrap().disposition, Disposition::Applied);
        let replay = engine.record(&good).unwrap();
        assert_eq!(replay.disposition, Disposition::Duplicate);
        assert!(!replay.prediction_update_applied && !replay.preference_update_applied);
        let stats = engine.stats();
        assert_eq!((stats.listener_response.scored, stats.preference_feedback, stats.duplicate_observations), (1, 1, 1));
        // The same expression may also be reported as heard by the system itself: a separate record.
        assert_eq!(engine.record(&invalid(&|o| o.origin = SelfHeard)).unwrap().disposition, Disposition::Quarantined);

        // Only an authorized change starts the predictor over.
        let mut old = outcome(ExternalListener, &mut noise, None);
        old.projection_revision = 2;
        let receipt = engine.record(&old).unwrap();
        assert!(receipt.stale_projection && !receipt.prediction_update_applied && receipt.prediction.is_none());
        let mut new = outcome(ExternalListener, &mut noise, None);
        new.projection_revision = 4;
        let receipt = engine.record_with_projection(&new, None, Some(3)).unwrap();
        let score = receipt.prediction.unwrap();
        assert_eq!(score.error, score.persistence_error, "reset to persistence before scoring");
        let stats = engine.stats();
        assert_eq!((stats.projection_revision, stats.projection_resets, stats.stale_projection_observations), (Some(4), 1, 1));
        assert_eq!(stats.listener_response.scored, 1, "statistics of the old projection are gone with it");
        assert_eq!(engine.bandit().utility(&preference_context("household", "evening"), 7), Some(1.0), "preferences are not latents and survive");

        // The deduplication window is bounded.
        for _ in 0..MAX_RECENT_OUTCOMES + 10 {
            let mut current = outcome(ExternalSensor, &mut noise, None);
            current.projection_revision = 4;
            engine.record(&current).unwrap();
        }
        assert_eq!((engine.predictions.keys.len(), engine.predictions.order.len()), (MAX_RECENT_OUTCOMES, MAX_RECENT_OUTCOMES));
    }
}
