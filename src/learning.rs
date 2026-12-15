//! Closed-loop online learning from attributed outcomes. No language model
//! and no backpropagation through one: bounded state in memory, which
//! serializes to one JSON document so that the caller can keep it across
//! restarts ([`LearningEngine::to_payload`]). This module itself touches no
//! database.
//!
//! Outcomes are attributed by the server. A rendering is remembered in a
//! bounded ledger ([`RenderedExpression`]); feedback that names its id takes
//! the expression, the listener, the situation and the latent state from
//! that record, and what was learned is read back where choices are made
//! ([`LearningEngine::fill_listener_utilities`],
//! [`LearningEngine::fill_action_utilities`], [`LearningEngine::resolve_all`]).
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

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::expression::{Candidate, Intent};
use crate::reasoning::{MAX_LATENT_ABS, PlanAction, distance, valid_latent};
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
    /// `affect` or `action_features` holds a number that is not finite.
    NonFiniteFeature { field: &'static str },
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
            Self::NonFiniteFeature { field } => write!(f, "{field} must be finite numbers"),
            Self::TooManyActionFeatures { limit } => write!(f, "at most {limit} action features"),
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
    if action.len() > ACTION_FEATURES {
        return Err(LearnError::TooManyActionFeatures { limit: ACTION_FEATURES });
    }
    for (field, values) in [("action_features", action), ("affect", affect)] {
        if !values.iter().all(|x| x.is_finite()) {
            return Err(LearnError::NonFiniteFeature { field });
        }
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

/// Running `f64` sums are stored as their bit patterns. A decimal round trip
/// through JSON may land one unit in the last place away, and a restored
/// engine must predict and score exactly as the one that was saved.
mod exact_f64 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u64(value.to_bits())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        u64::deserialize(deserializer).map(f64::from_bits)
    }
}

/// The same for the mean-action table: `expression -> (seen, summed displacement)`.
mod exact_actions {
    use super::LATENT_DIM;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    type Actions = BTreeMap<i64, (u32, [f64; LATENT_DIM])>;

    pub fn serialize<S: Serializer>(actions: &Actions, serializer: S) -> Result<S::Ok, S::Error> {
        let bits: BTreeMap<i64, (u32, [u64; LATENT_DIM])> = actions.iter().map(|(id, (seen, sum))| (*id, (*seen, sum.map(f64::to_bits)))).collect();
        bits.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Actions, D::Error> {
        let bits = BTreeMap::<i64, (u32, [u64; LATENT_DIM])>::deserialize(deserializer)?;
        Ok(bits.into_iter().map(|(id, (seen, sum))| (id, (seen, sum.map(f64::from_bits)))).collect())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Totals {
    scored: u64,
    #[serde(with = "exact_f64")]
    error: f64,
    #[serde(with = "exact_f64")]
    persistence: f64,
    #[serde(with = "exact_f64")]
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

    fn check(&self) -> Result<(), String> {
        let finite = [self.error, self.persistence, self.mean_action].iter().all(|x| x.is_finite() && *x >= 0.0);
        if finite && self.wins_persistence <= self.scored && self.wins_mean_action <= self.scored {
            Ok(())
        } else {
            Err("prediction totals are not finite or count more wins than scores".into())
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Head {
    /// `LATENT_DIM` rows of `FEATURE_DIM`, predicting the displacement
    /// `outcome - state`. All zero is exactly the persistence baseline.
    weights: Vec<f32>,
    /// Per expression: how often it was seen and its summed displacement.
    #[serde(with = "exact_actions")]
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

    fn check(&self) -> Result<(), String> {
        if self.weights.len() != LATENT_DIM * FEATURE_DIM || !self.weights.iter().all(|w| w.is_finite()) {
            return Err("predictor weights have the wrong shape or are not finite".into());
        }
        // The update never leaves a row above this norm; a little slack for rounding.
        if self.weights.chunks_exact(FEATURE_DIM).any(|row| row.iter().map(|w| (*w as f64).powi(2)).sum::<f64>().sqrt() > MAX_ROW_NORM as f64 * 1.01) {
            return Err("a predictor weight row exceeds its norm bound".into());
        }
        if self.actions.len() > MAX_TRACKED_ACTIONS || !self.actions.values().all(|(_, sum)| sum.iter().all(|s| s.is_finite())) {
            return Err("the mean-action table is too large or not finite".into());
        }
        self.totals.check()
    }
}

/// Online ridge regression from an action in context to what follows.
///
/// The update is the RFC's `W <- W + eta (y - W phi) phi^T - eta lambda W`
/// with two guards that keep it bounded on any finite input: the step is
/// normalised by `1 + |phi|^2`, and the error, the features and each weight
/// row are norm-clipped. An update that would produce a non-finite weight is
/// dropped whole.
#[derive(Debug, Clone, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct Arm {
    pulls: u32,
    utility: f32,
}

/// Per-context utility of approved expressions, learned from explicit
/// feedback. Bounded in contexts and in arms per context; when full, a new
/// context or arm is refused and nothing learned is evicted.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PreferenceBandit {
    #[serde(with = "context_list")]
    contexts: BTreeMap<PreferenceContext, BTreeMap<i64, Arm>>,
    feedback: u64,
    accepted: u64,
}

/// A context is a pair of strings, which JSON cannot use as a map key: the
/// contexts are stored as a list of `[listener_scope, context, arms]`.
mod context_list {
    use super::{Arm, PreferenceContext};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    type Contexts = BTreeMap<PreferenceContext, BTreeMap<i64, Arm>>;

    pub fn serialize<S: Serializer>(contexts: &Contexts, serializer: S) -> Result<S::Ok, S::Error> {
        let list: Vec<(&String, &String, &BTreeMap<i64, Arm>)> = contexts.iter().map(|((scope, context), arms)| (scope, context, arms)).collect();
        list.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Contexts, D::Error> {
        let list = Vec::<(String, String, BTreeMap<i64, Arm>)>::deserialize(deserializer)?;
        let count = list.len();
        let contexts: Contexts = list.into_iter().map(|(scope, context, arms)| ((scope, context), arms)).collect();
        if contexts.len() != count {
            return Err(serde::de::Error::custom("a preference context appears twice"));
        }
        Ok(contexts)
    }
}

impl PreferenceBandit {
    fn check(&self) -> Result<(), String> {
        if self.contexts.len() > MAX_BANDIT_CONTEXTS || self.accepted > self.feedback {
            return Err("too many preference contexts, or more acceptances than feedback".into());
        }
        for ((scope, context), arms) in &self.contexts {
            if scope.chars().count() > MAX_CONTEXT_CHARS || context.chars().count() > MAX_CONTEXT_CHARS || arms.len() > MAX_ARMS_PER_CONTEXT {
                return Err("a preference context is too long or holds too many arms".into());
            }
            if !arms.values().all(|arm| arm.pulls > 0 && u64::from(arm.pulls) <= self.feedback && arm.utility.is_finite() && (-1.0..=1.0).contains(&arm.utility)) {
                return Err("a preference utility is outside -1..=1".into());
            }
        }
        Ok(())
    }

    /// Learned utility in `-1..=1`; `None` when this arm has drawn no
    /// feedback in this context. No evidence is not zero.
    pub fn utility(&self, context: &PreferenceContext, arm: i64) -> Option<f32> {
        self.contexts.get(context)?.get(&arm).filter(|a| a.pulls > 0).map(|a| a.utility)
    }

    /// How many rewards this arm has drawn in this context. Reads only.
    pub fn evidence(&self, context: &PreferenceContext, arm: i64) -> u32 {
        self.contexts.get(context).and_then(|arms| arms.get(&arm)).map_or(0, |a| a.pulls)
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
        let total: u64 = approved.iter().map(|id| u64::from(arm(*id).pulls)).sum();
        let bound = |id: i64| {
            let a = arm(id);
            let prior = Some(prior(id)).filter(|p| p.is_finite()).map_or(0.0, |p| p.clamp(-1.0, 1.0));
            a.utility + prior + EXPLORATION * (((total + 1) as f32).ln() / (u64::from(a.pulls) + 1) as f32).sqrt()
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
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VocabRevision {
    pub revision: u32,
    pub target: VocabTarget,
    pub origin: ObservationOrigin,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_id: Option<Uuid>,
}

impl VocabRevision {
    /// What a stored revision must satisfy: a person taught it, and its
    /// numbers are inside the bounds teaching enforces.
    fn check(&self) -> Result<(), String> {
        let bounded = match self.target {
            VocabTarget::ProsodyAdjust { delta_tempo, delta_velocity } => {
                delta_tempo.is_finite() && delta_velocity.is_finite() && delta_tempo.abs() <= MAX_TEMPO_DELTA && delta_velocity.abs() <= MAX_VELOCITY_DELTA
            }
            _ => true,
        };
        if bounded && self.origin.can_teach() { Ok(()) } else { Err("a vocabulary revision has an origin that may not teach or an unbounded target".into()) }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VocabularyStore {
    scopes: BTreeMap<String, BTreeMap<String, VocabEntry>>,
    entries: usize,
    corrections: u64,
}

/// Taught labels one cue text may resolve to.
pub const MAX_CUES: usize = 8;

impl VocabularyStore {
    /// Check a stored vocabulary and recount it: the count is derived, never trusted.
    fn check(&mut self) -> Result<(), String> {
        let mut entries = 0usize;
        for (scope, labels) in &self.scopes {
            let scope_chars = scope.chars().count();
            if scope.contains('\0') || scope_chars == 0 || scope_chars > MAX_CONTEXT_CHARS {
                return Err("a vocabulary scope is empty or too long".into());
            }
            for (label, entry) in labels {
                let well_keyed = *label == entry.label && *scope == entry.listener_scope && normalize_label(label) == *label;
                if !well_keyed || label.is_empty() || label.chars().count() > MAX_VOCAB_LABEL_CHARS || entry.history.len() > MAX_VOCAB_HISTORY {
                    return Err("a vocabulary entry is filed under the wrong key or is out of bounds".into());
                }
                entry.current.check()?;
                entry.history.iter().try_for_each(VocabRevision::check)?;
                entries += 1;
            }
        }
        if entries > MAX_VOCAB_ENTRIES {
            return Err("the vocabulary holds too many entries".into());
        }
        self.entries = entries;
        Ok(())
    }

    /// Every taught label mentioned in `text`, left to right: at each word
    /// the longest label starting there wins and the scan resumes after it,
    /// so labels never overlap. `"Play aurora, calmer"` finds `aurora` and
    /// then `calmer`. At most [`MAX_CUES`]; oversized text is not searched.
    pub fn resolve_all(&self, scope: &str, text: &str) -> Vec<&VocabEntry> {
        let mut found = Vec::new();
        let Some(labels) = self.scopes.get(scope).filter(|_| text.chars().count() <= MAX_RESOLVE_CHARS) else { return found };
        let normalized = normalize_label(text);
        let words: Vec<&str> = normalized.split(' ').filter(|w| !w.is_empty()).collect();
        let mut at = 0;
        'scan: while at < words.len() && found.len() < MAX_CUES {
            for length in (1..=(words.len() - at).min(MAX_VOCAB_LABEL_CHARS)).rev() {
                if let Some(entry) = labels.get(&words[at..at + length].join(" ")) {
                    found.push(entry);
                    at += length;
                    continue 'scan;
                }
            }
            at += 1;
        }
        found
    }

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
        if scope.contains('\0') || scope_chars == 0 || scope_chars > MAX_CONTEXT_CHARS {
            return Err(TeachError::InvalidScope { limit: MAX_CONTEXT_CHARS });
        }
        let label = normalize_label(label);
        if label.contains('\0') || label.is_empty() || label.chars().count() > MAX_VOCAB_LABEL_CHARS {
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

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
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
    /// Renderings the server can still attribute feedback to.
    pub rendered_expressions: usize,
    pub learning_save_blocked: bool,
    pub llm_calls: u32,
}

fn latent(values: &[f32], field: &'static str) -> Result<Latent, LearnError> {
    let latent: Latent = values.try_into().map_err(|_| LearnError::InvalidVector { field })?;
    if valid_latent(&latent) { Ok(latent) } else { Err(LearnError::InvalidVector { field }) }
}

/// Renderings remembered for attribution; the oldest is forgotten first.
pub const MAX_RENDERED_EXPRESSIONS: usize = 2048;

/// What the server knows about one rendering it produced. Feedback that
/// names its `correlation_id` is attributed from this record, not from
/// anything the reporter claims: which expression it was, for which listener
/// and situation, and the latent state it was chosen in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderedExpression {
    pub correlation_id: Uuid,
    pub expression_id: i64,
    pub listener_scope: String,
    #[serde(default)]
    pub context: String,
    /// Latent state at rendering time; `None` when no projection was fitted.
    #[serde(default)]
    pub state_latent: Option<Latent>,
    /// Revision of the projection `state_latent` belongs to.
    #[serde(default)]
    pub projection_revision: Option<i64>,
    /// Valence, arousal, energy of the frame that was rendered.
    #[serde(default)]
    pub affect: [f32; AFFECT_DIM],
    #[serde(default)]
    pub action_features: Vec<f32>,
    pub rendered_at: chrono::DateTime<chrono::Utc>,
}

impl RenderedExpression {
    fn check(&self) -> Result<(), LearnError> {
        if self.correlation_id.is_nil() {
            return Err(LearnError::NilCorrelationId);
        }
        if self.listener_scope.contains('\0') || self.context.contains('\0') || self.listener_scope.chars().count() > MAX_CONTEXT_CHARS || self.context.chars().count() > MAX_CONTEXT_CHARS {
            return Err(LearnError::InvalidContext { limit: MAX_CONTEXT_CHARS });
        }
        validate_features(&self.action_features, &self.affect)?;
        if self.state_latent.as_ref().is_some_and(|z| self.projection_revision.is_none() || !valid_latent(z)) {
            return Err(LearnError::InvalidVector { field: "state_latent" });
        }
        Ok(())
    }

    /// The outcome of this rendering as the learners see it. Identity,
    /// audience, state and projection come from the record; the reporter
    /// contributes only what it observed: an origin, a verdict and, already
    /// projected by the server, the reply.
    pub fn outcome(&self, origin: ObservationOrigin, feedback: Option<Feedback>, observed: Option<Latent>, objective: Objective) -> ExpressionOutcome {
        ExpressionOutcome {
            correlation_id: self.correlation_id,
            projection_revision: self.projection_revision.unwrap_or(0),
            expression_id: self.expression_id,
            action_features: self.action_features.clone(),
            source_nodes: Vec::new(),
            origin,
            observed_embedding: observed.map(|z| z.to_vec()),
            feedback,
            objective,
            state: self.state_latent.map(|z| z.to_vec()),
            previous_state: None,
            affect: self.affect,
            listener_scope: self.listener_scope.clone(),
            context: self.context.clone(),
        }
    }
}

/// The attribution ledger: bounded, first in first out.
#[derive(Debug, Default)]
struct RenderLedger {
    entries: HashMap<Uuid, RenderedExpression>,
    order: VecDeque<Uuid>,
}

impl RenderLedger {
    fn insert(&mut self, entry: RenderedExpression) {
        let id = entry.correlation_id;
        if self.entries.insert(id, entry).is_none() {
            self.order.push_back(id);
            if self.order.len() > MAX_RENDERED_EXPRESSIONS {
                self.entries.remove(&self.order.pop_front().unwrap());
            }
        }
    }
}

impl Serialize for RenderLedger {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.order.iter().filter_map(|id| self.entries.get(id)))
    }
}

impl<'de> Deserialize<'de> for RenderLedger {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let list = Vec::<RenderedExpression>::deserialize(deserializer)?;
        if list.len() > MAX_RENDERED_EXPRESSIONS {
            return Err(serde::de::Error::custom("the render ledger holds too many entries"));
        }
        let mut ledger = RenderLedger::default();
        for entry in list {
            entry.check().map_err(serde::de::Error::custom)?;
            if ledger.entries.contains_key(&entry.correlation_id) {
                return Err(serde::de::Error::custom("duplicate rendering id"));
            }
            ledger.insert(entry);
        }
        Ok(ledger)
    }
}

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
struct RenderCredit {
    verdict: bool,
    listener_response: bool,
    internal_state: bool,
}

impl RenderCredit {
    fn prediction(&mut self, objective: Objective) -> &mut bool {
        match objective {
            Objective::ListenerResponse => &mut self.listener_response,
            Objective::InternalState => &mut self.internal_state,
        }
    }
}

/// All learning state: the three learners, their counters, the retry
/// windows and the attribution ledger. Bounded throughout. It serializes to
/// one JSON document (see [`LearningEngine::to_payload`]) and never writes
/// to a graph node or edge.
///
/// Deserializing validates: every bound the engine enforces while running is
/// checked again on what was stored, so a corrupted or hand-edited document
/// is refused whole instead of becoming state.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(try_from = "Stored")]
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
    /// One verdict per rendering, whatever scope the report names.
    preferences: Recent<Uuid>,
    diagnostics: Recent<(Uuid, ObservationOrigin, Objective)>,
    /// External outcomes whose prediction part was not learned (no latents,
    /// or latents of another projection): a retry of one is a duplicate.
    unlearned: Recent<(Uuid, Objective)>,
    rendered: RenderLedger,
    // General retry windows may expire while this render is still attributable.
    #[serde(default)]
    credits: BTreeMap<Uuid, RenderCredit>,
    /// Counts changes since the process started; decides whether a save is due.
    #[serde(skip)]
    generation: u64,
    #[serde(skip)]
    pub(crate) save_blocked: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// Version 1 has a complete snapshot. Missing learners must never silently reset.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Stored {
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
    preferences: Recent<Uuid>,
    diagnostics: Recent<(Uuid, ObservationOrigin, Objective)>,
    unlearned: Recent<(Uuid, Objective)>,
    rendered: RenderLedger,
    // General retry windows may expire while this render is still attributable.
    #[serde(default)]
    credits: BTreeMap<Uuid, RenderCredit>,
}

impl TryFrom<Stored> for LearningEngine {
    type Error = String;

    fn try_from(stored: Stored) -> Result<LearningEngine, String> {
        let Stored {
            predictor, bandit, mut vocabulary, observations, duplicates, missing_feedback, quarantined_teachings, self_diagnostics,
            projection_revision, projection_resets, stale_projection, predictions, preferences, diagnostics, unlearned, rendered, mut credits,
        } = stored;
        if credits.keys().any(|id| !rendered.entries.contains_key(id)) {
            return Err("credit without a rendering".into());
        }
        // Migrate any evidence still in a version-one retry window.
        for id in &preferences.order {
            if rendered.entries.contains_key(id) {
                credits.entry(*id).or_default().verdict = true;
            }
        }
        for &(id, objective) in &predictions.order {
            if rendered.entries.contains_key(&id) {
                *credits.entry(id).or_default().prediction(objective) = true;
            }
        }
        predictor.heads.iter().try_for_each(Head::check)?;
        if projection_revision.is_none() && predictor.heads.iter().any(|head| head.totals.scored != 0) {
            return Err("trained predictor has no projection revision".into());
        }
        let counts = [observations.external_listener, observations.explicit_correction, observations.external_sensor,
            observations.self_rendered, observations.self_heard, observations.internal_replay, duplicates, missing_feedback,
            quarantined_teachings, projection_resets, stale_projection, bandit.feedback, vocabulary.corrections,
            self_diagnostics.scored, predictor.heads[0].totals.scored, predictor.heads[1].totals.scored];
        if counts.iter().any(|&count| count > u64::MAX / 4) {
            return Err("stored counter exceeds safe range".into());
        }
        bandit.check()?;
        vocabulary.check()?;
        self_diagnostics.check()?;
        Ok(LearningEngine {
            predictor, bandit, vocabulary, observations, duplicates, missing_feedback, quarantined_teachings, self_diagnostics,
            projection_revision, projection_resets, stale_projection, predictions, preferences, diagnostics, unlearned, rendered, credits,
            generation: 0, save_blocked: Default::default(),
        })
    }
}

/// Version of the stored document. Another version is refused, not guessed at.
pub const LEARNING_PAYLOAD_VERSION: u32 = 1;
/// Largest stored document that is parsed at all. A full engine is about 3 MiB.
pub const MAX_LEARNING_PAYLOAD_BYTES: usize = 8 * 1024 * 1024;

/// Why stored learning state was not loaded. Nothing is loaded in part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PersistError {
    TooLarge { bytes: usize, limit: usize },
    UnsupportedVersion { found: u64 },
    /// Not the expected document, or it fails a bound the engine enforces.
    Invalid(String),
}

impl std::fmt::Display for PersistError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLarge { bytes, limit } => write!(f, "stored learning state is {bytes} bytes, more than the {limit} accepted"),
            Self::UnsupportedVersion { found } => write!(f, "stored learning state has version {found}, expected {LEARNING_PAYLOAD_VERSION}"),
            Self::Invalid(reason) => write!(f, "stored learning state is invalid: {reason}"),
        }
    }
}

impl std::error::Error for PersistError {}

#[derive(Serialize)]
struct PayloadOut<'a> {
    version: u32,
    engine: &'a LearningEngine,
}

#[derive(Deserialize)]
struct PayloadVersion {
    version: u64,
}

#[derive(Deserialize)]
struct PayloadIn {
    engine: LearningEngine,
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

impl<K: Serialize> Serialize for Recent<K> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(&self.order)
    }
}

impl<'de, K: Deserialize<'de> + Clone + Eq + std::hash::Hash> Deserialize<'de> for Recent<K> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let order = Vec::<K>::deserialize(deserializer)?;
        if order.len() > MAX_RECENT_OUTCOMES {
            return Err(serde::de::Error::custom("a retry window holds too many keys"));
        }
        let mut recent = Recent::default();
        order.into_iter().for_each(|key| recent.insert(key));
        Ok(recent)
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
        if outcome.listener_scope.contains('\0') || outcome.context.contains('\0') || outcome.listener_scope.chars().count() > MAX_CONTEXT_CHARS || outcome.context.chars().count() > MAX_CONTEXT_CHARS {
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
            self.generation += 1;
            *self.observations.slot(outcome.origin) += 1;
            receipt.disposition = Disposition::Quarantined;
            return Ok(receipt);
        };

        let prediction_key = (id, outcome.objective);
        // One verdict per rendering: the id alone is the key, so the same
        // expression cannot vote again under another scope string.
        let mut credit = self.credits.get(&id).copied().unwrap_or_default();
        let predicted = *credit.prediction(outcome.objective) || self.predictions.keys.contains(&prediction_key);
        let feedback = outcome.feedback.filter(|_| !credit.verdict && !self.preferences.keys.contains(&id));
        let prediction = transition.filter(|_| !predicted);
        let authorized = match active {
            Some(current) => revision == current,
            None => self.projection_revision == Some(revision) || self.projection_revision == replace,
        };
        let stale = prediction.is_some() && !authorized;
        let prediction = prediction.filter(|_| authorized);
        // Nothing here can be learned. If the same report was seen before
        // (learned, voted, or recorded as carrying nothing usable), it is a
        // retry: counted once as a duplicate and in no other statistic.
        if prediction.is_none() && feedback.is_none()
            && (predicted || outcome.feedback.is_some() || self.unlearned.keys.contains(&prediction_key))
        {
            self.duplicates += 1;
            return Ok(receipt);
        }
        let key = preference_context(&outcome.listener_scope, &outcome.context);
        if feedback.is_some() {
            self.bandit.validate_update(&key, outcome.expression_id)?;
        }
        if let Some((context, observed)) = prediction {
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
            // Remembered, so that a retry is recognised; latents of the
            // active projection arriving later under this id still learn.
            self.unlearned.insert(prediction_key);
            if stale {
                self.stale_projection += 1;
                receipt.stale_projection = true;
            }
        }
        if let Some(feedback) = feedback {
            receipt.preference_utility = Some(self.bandit.apply(&key, outcome.expression_id, feedback));
            receipt.preference_update_applied = true;
            self.preferences.insert(id);
        } else if outcome.feedback.is_none() {
            self.missing_feedback += 1;
        }
        self.generation += 1;
        *self.observations.slot(outcome.origin) += 1;
        if self.rendered.entries.contains_key(&id) && (receipt.prediction_update_applied || receipt.preference_update_applied) {
            credit.verdict |= receipt.preference_update_applied;
            *credit.prediction(outcome.objective) |= receipt.prediction_update_applied;
            self.credits.insert(id, credit);
        }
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
            self.generation += 1;
            return Err(TeachError::Quarantined { origin });
        };
        let taught = self.vocabulary.teach(authority, scope, label, target, correlation_id).map(|(status, entry)| (status, entry.clone()))?;
        if taught.0 != TeachStatus::Unchanged {
            self.generation += 1;
        }
        Ok(taught)
    }

    /// Look a label up: exactly first, then as a mention inside a phrase.
    pub fn resolve(&self, scope: &str, text: &str) -> Option<&VocabEntry> {
        self.vocabulary.resolve(scope, text).or_else(|| self.vocabulary.resolve_phrase(scope, text))
    }

    /// Every taught label a cue text mentions, in order. See
    /// [`VocabularyStore::resolve_all`]. Reads only.
    pub fn resolve_all(&self, scope: &str, text: &str) -> Vec<&VocabEntry> {
        self.vocabulary.resolve_all(scope, text)
    }

    /// Remember a rendering so that feedback naming its id can be attributed
    /// by the server. Nothing is learned here: rendering proves nothing about
    /// a listener. Beyond [`MAX_RENDERED_EXPRESSIONS`] the oldest is forgotten.
    pub fn record_rendered(&mut self, rendered: RenderedExpression) -> Result<(), LearnError> {
        rendered.check()?;
        if self.rendered.order.len() == MAX_RENDERED_EXPRESSIONS && !self.rendered.entries.contains_key(&rendered.correlation_id) {
            self.credits.remove(self.rendered.order.front().unwrap());
        }
        self.rendered.insert(rendered);
        self.generation += 1;
        Ok(())
    }

    /// The server's record of a rendering, while it is remembered.
    pub fn rendered(&self, correlation_id: Uuid) -> Option<&RenderedExpression> {
        self.rendered.entries.get(&correlation_id)
    }

    /// Give every candidate without an explicit `listener_utility` the one
    /// learned for it in this listener's situation, when there is one. A
    /// value the caller set is never replaced, and a candidate without
    /// evidence stays without. Returns how many were filled. Reads only.
    pub fn fill_listener_utilities(&self, listener_scope: &str, context: &str, candidates: &mut [Candidate]) -> usize {
        let key = preference_context(listener_scope, context);
        let mut filled = 0;
        for candidate in candidates.iter_mut().filter(|c| c.listener_utility.is_none()) {
            candidate.listener_utility = self.bandit.utility(&key, candidate.utterance.id);
            filled += candidate.listener_utility.is_some() as usize;
        }
        filled
    }

    /// The same for plan actions: a missing `utility` is read from the arm
    /// of the expression the action would render. Reads only.
    pub fn fill_action_utilities(&self, listener_scope: &str, context: &str, actions: &mut [PlanAction]) -> usize {
        let key = preference_context(listener_scope, context);
        let mut filled = 0;
        for action in actions.iter_mut().filter(|a| a.utility.is_none()) {
            action.utility = action.expression_id.and_then(|arm| self.bandit.utility(&key, arm));
            filled += action.utility.is_some() as usize;
        }
        filled
    }

    /// Stored state could not be verified or safely replaced.
    pub fn learning_save_blocked(&self) -> bool {
        self.save_blocked.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Changes since the process started.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The whole engine as one versioned JSON document.
    pub fn to_payload(&self) -> Result<String, PersistError> {
        let payload = serde_json::to_string(&PayloadOut { version: LEARNING_PAYLOAD_VERSION, engine: self })
            .map_err(|e| PersistError::Invalid(e.to_string()))?;
        if payload.len() > MAX_LEARNING_PAYLOAD_BYTES {
            return Err(PersistError::TooLarge { bytes: payload.len(), limit: MAX_LEARNING_PAYLOAD_BYTES });
        }
        Ok(payload)
    }

    /// Rebuild an engine from a stored document, or refuse it whole: too
    /// large (checked before parsing), another version, not the expected
    /// shape, or outside a bound the running engine enforces.
    pub fn from_payload(payload: &str) -> Result<LearningEngine, PersistError> {
        if payload.len() > MAX_LEARNING_PAYLOAD_BYTES {
            return Err(PersistError::TooLarge { bytes: payload.len(), limit: MAX_LEARNING_PAYLOAD_BYTES });
        }
        let invalid = |e: serde_json::Error| PersistError::Invalid(e.to_string());
        let found = serde_json::from_str::<PayloadVersion>(payload).map_err(invalid)?.version;
        if found != LEARNING_PAYLOAD_VERSION as u64 {
            return Err(PersistError::UnsupportedVersion { found });
        }
        Ok(serde_json::from_str::<PayloadIn>(payload).map_err(invalid)?.engine)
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
            rendered_expressions: self.rendered.order.len(),
            learning_save_blocked: self.learning_save_blocked(),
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
        // One rendering, one verdict: another scope string does not buy a second vote.
        event.listener_scope = "another".into();
        assert_eq!(engine.record(&event).unwrap().disposition, Disposition::Duplicate);
        assert_eq!(engine.bandit().utility(&preference_context("another", "evening"), 7), None);
        let stats = engine.stats();
        assert_eq!((stats.listener_response.scored, stats.internal_state.scored, stats.preference_feedback), (1, 2, 2));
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

    #[test]
    fn retries_of_empty_and_stale_reports_are_duplicates_and_inflate_no_counter() {
        let mut engine = LearningEngine::default();
        let mut noise = Noise(21);
        engine.record(&outcome(ExternalListener, &mut noise, None)).unwrap();

        // Nothing to learn from: no latents, no verdict.
        let mut empty = outcome(ExternalSensor, &mut noise, None);
        empty.state = None;
        // Latents of a projection that is not the active one.
        let mut stale = outcome(ExternalListener, &mut noise, None);
        stale.projection_revision = 2;
        // The same, with a verdict: the verdict counts once, the latents never.
        let mut voted = outcome(ExternalListener, &mut noise, Some(Feedback::Accept));
        voted.projection_revision = 2;
        for (event, first) in [(&empty, Disposition::Recorded), (&stale, Disposition::Recorded), (&voted, Disposition::Applied)] {
            assert_eq!(engine.record(event).unwrap().disposition, first);
        }
        let once = engine.stats();
        assert_eq!((once.external_observations, once.missing_feedback, once.stale_projection_observations, once.preference_feedback), (4, 3, 2, 1));
        for _ in 0..5 {
            for event in [&empty, &stale, &voted] {
                let retry = engine.record(event).unwrap();
                assert_eq!(retry.disposition, Disposition::Duplicate);
                assert!(!retry.stale_projection && !retry.preference_update_applied);
            }
        }
        let after = engine.stats();
        assert_eq!(after.duplicate_observations, 15);
        assert_eq!(LearningStats { duplicate_observations: 0, ..after }, once, "a retry moves the duplicate counter and nothing else");

        // What could not be learned at first still can be, once it arrives usable.
        empty.state = stale.state.clone();
        assert!(engine.record(&empty).unwrap().prediction_update_applied, "latents arriving later under the same id");
        stale.projection_revision = 3;
        assert!(engine.record(&stale).unwrap().prediction_update_applied, "the same report under the active projection");

        // A number that is not finite is named for what it is.
        let mut bad = outcome(ExternalListener, &mut noise, None);
        bad.affect[1] = f32::NAN;
        assert_eq!(engine.record(&bad), Err(LearnError::NonFiniteFeature { field: "affect" }));
        bad.affect[1] = 0.0;
        bad.action_features = vec![f32::INFINITY];
        assert_eq!(engine.record(&bad), Err(LearnError::NonFiniteFeature { field: "action_features" }));
        bad.action_features = vec![0.0; ACTION_FEATURES + 1];
        assert_eq!(engine.record(&bad), Err(LearnError::TooManyActionFeatures { limit: ACTION_FEATURES }));
        assert!(LearnError::NonFiniteFeature { field: "affect" }.to_string().contains("affect"));
    }

    fn rendering(id: u128, expression_id: i64, state: Option<Latent>) -> RenderedExpression {
        RenderedExpression {
            correlation_id: Uuid::from_u128(id),
            expression_id,
            listener_scope: "household".into(),
            context: "evening".into(),
            state_latent: state,
            projection_revision: state.map(|_| 3),
            affect: [0.2, 0.4, 0.6],
            action_features: vec![1.0, 0.0],
            rendered_at: chrono::DateTime::from_timestamp(1_700_000_000 + id as i64, 0).unwrap(),
        }
    }

    #[test]
    fn retained_render_cannot_learn_twice_after_retry_eviction_and_restart() {
        let mut engine = LearningEngine::default();
        let render = rendering(1, 41, Some([0.1; LATENT_DIM]));
        let event = render.outcome(ExternalListener, Some(Feedback::Accept), Some([0.2; LATENT_DIM]), Objective::ListenerResponse);
        engine.record_rendered(render).unwrap();
        assert_eq!(engine.record(&event).unwrap().disposition, Disposition::Applied);
        for id in 2..=MAX_RECENT_OUTCOMES as u128 + 1 {
            engine.preferences.insert(Uuid::from_u128(id));
            engine.predictions.insert((Uuid::from_u128(id), Objective::ListenerResponse));
        }
        let mut restored = LearningEngine::from_payload(&engine.to_payload().unwrap()).unwrap();
        assert_eq!(restored.record(&event).unwrap().disposition, Disposition::Duplicate);
        assert_eq!(restored.stats().preference_feedback, 1);
    }

    #[test]
    fn feedback_is_attributed_from_the_servers_record_of_the_rendering() {
        let mut engine = LearningEngine::default();
        let mut noise = Noise(31);
        let state = noise.latent(1.0);
        engine.record_rendered(rendering(1, 41, Some(state))).unwrap();
        let before = engine.stats();
        assert_eq!((before.rendered_expressions, before.external_observations, before.preference_feedback), (1, 0, 0), "rendering teaches nothing");

        // The reporter supplies an origin, a verdict and a reply. Everything else is the record's.
        let record = engine.rendered(Uuid::from_u128(1)).unwrap().clone();
        let mut reply = state;
        reply[0] += 1.0;
        let attributed = record.outcome(ExternalListener, Some(Feedback::Reject), Some(reply), Objective::ListenerResponse);
        assert_eq!((attributed.expression_id, attributed.listener_scope.as_str(), attributed.context.as_str()), (41, "household", "evening"));
        assert_eq!((attributed.projection_revision, attributed.state.as_deref()), (3, Some(&state[..])));
        let receipt = engine.record_with_projection(&attributed, Some(3), None).unwrap();
        assert!(receipt.prediction_update_applied && receipt.preference_update_applied);
        assert_eq!(engine.bandit().utility(&preference_context("household", "evening"), 41), Some(-1.0));

        // The same rendering cannot vote again, under any scope.
        let mut elsewhere = attributed.clone();
        elsewhere.listener_scope = "office".into();
        elsewhere.feedback = Some(Feedback::Accept);
        assert_eq!(engine.record_with_projection(&elsewhere, Some(3), None).unwrap().disposition, Disposition::Duplicate);
        assert_eq!(engine.stats().preference_feedback, 1);
        // Once the projection has moved on, the recorded state is stale and says so.
        engine.record_rendered(rendering(2, 41, Some(state))).unwrap();
        let later = engine.rendered(Uuid::from_u128(2)).unwrap().outcome(ExternalListener, None, Some(reply), Objective::ListenerResponse);
        assert!(engine.record_with_projection(&later, Some(4), None).unwrap().stale_projection);

        // Learned utilities reach candidates and actions that carry none of their own.
        let utterance = |id: i64| crate::expression::Utterance {
            id, source_nodes: vec![id as i32], text: "x".into(), intent: Intent::Recall, approved: true, listener_scope: "household".into(),
        };
        let mut candidates = vec![Candidate::new(utterance(41)), Candidate::new(utterance(87)), Candidate::new(utterance(41))];
        candidates[2].listener_utility = Some(0.9);
        assert_eq!(engine.fill_listener_utilities("household", "evening", &mut candidates), 1);
        assert_eq!(candidates.iter().map(|c| c.listener_utility).collect::<Vec<_>>(), [Some(-1.0), None, Some(0.9)], "explicit values win; no evidence stays none");
        assert_eq!(engine.fill_listener_utilities("household", "morning", &mut [Candidate::new(utterance(41))]), 0, "another situation knows nothing");
        let action = |id: &str, expression_id, utility| PlanAction {
            action_id: id.into(), delta: [0.0; LATENT_DIM], requires: vec![], forbidden: vec![], approved: true, utility, expression_id, relation: None,
        };
        let mut actions = [action("say", Some(41), None), action("set", Some(41), Some(0.5)), action("wait", None, None)];
        assert_eq!(engine.fill_action_utilities("household", "evening", &mut actions), 1);
        assert_eq!(actions.iter().map(|a| a.utility).collect::<Vec<_>>(), [Some(-1.0), Some(0.5), None]);

        // The ledger is bounded, oldest out first, and refuses what it could not use.
        for id in 10..10 + MAX_RENDERED_EXPRESSIONS as u128 {
            engine.record_rendered(rendering(id, 7, None)).unwrap();
        }
        assert_eq!(engine.stats().rendered_expressions, MAX_RENDERED_EXPRESSIONS);
        assert!(engine.rendered(Uuid::from_u128(1)).is_none() && engine.rendered(Uuid::from_u128(10)).is_some());
        assert_eq!(engine.record_rendered(rendering(0, 7, None)), Err(LearnError::NilCorrelationId));
        assert_eq!(engine.record_rendered(rendering(5, 7, Some([f32::NAN; LATENT_DIM]))), Err(LearnError::InvalidVector { field: "state_latent" }));
        let wide = RenderedExpression { listener_scope: "x".repeat(MAX_CONTEXT_CHARS + 1), ..rendering(5, 7, None) };
        assert_eq!(engine.record_rendered(wide), Err(LearnError::InvalidContext { limit: MAX_CONTEXT_CHARS }));
    }

    #[test]
    fn a_cue_resolves_to_every_taught_label_it_mentions_in_order() {
        let mut engine = LearningEngine::default();
        let calmer = VocabTarget::ProsodyAdjust { delta_tempo: -20.0, delta_velocity: -0.2 };
        engine.teach(ExternalListener, "household", "aurora", VocabTarget::Motif(7), None).unwrap();
        engine.teach(ExternalListener, "household", "aurora borealis", VocabTarget::Motif(8), None).unwrap();
        engine.teach(ExternalListener, "household", "calmer", calmer, None).unwrap();
        let targets = |scope: &str, text: &str| engine.resolve_all(scope, text).iter().map(|e| e.current.target).collect::<Vec<_>>();
        assert_eq!(targets("household", "Play aurora, calmer"), [VocabTarget::Motif(7), calmer]);
        assert_eq!(targets("household", "calmer! then Aurora Borealis."), [calmer, VocabTarget::Motif(8)], "longest label at each position, no overlap");
        assert_eq!(targets("household", "play something"), []);
        assert_eq!(targets("office", "Play aurora, calmer"), [], "another listener's words");
        assert_eq!(targets("household", &format!("aurora {}", "x".repeat(MAX_RESOLVE_CHARS))), []);
        assert_eq!(engine.resolve_all("household", &"aurora ".repeat(40)).len(), MAX_CUES);
    }

    fn practised_engine() -> LearningEngine {
        let mut engine = LearningEngine::default();
        let mut noise = Noise(41);
        for i in 0..40u128 {
            let mut event = outcome(if i % 4 == 0 { SelfHeard } else { ExternalListener }, &mut noise, Some(if i % 3 == 0 { Feedback::Stop } else { Feedback::Accept }));
            event.correlation_id = Uuid::from_u128(100 + i);
            event.expression_id = (i % 3) as i64;
            event.context = if i % 2 == 0 { "evening".into() } else { "a\u{1f}b".into() };
            engine.record(&event).unwrap();
        }
        engine.teach(ExternalListener, "household", "aurora", VocabTarget::Motif(7), Some(Uuid::from_u128(9))).unwrap();
        engine.teach(ExplicitCorrection, "household", "aurora", VocabTarget::Node(41), None).unwrap();
        engine.teach(ExternalListener, "household", "calmer", VocabTarget::ProsodyAdjust { delta_tempo: -20.0, delta_velocity: -0.2 }, None).unwrap();
        engine.teach(ExternalListener, "office", "that one", VocabTarget::Intent(Intent::Confirm), None).unwrap();
        let _ = engine.teach(SelfHeard, "household", "nova", VocabTarget::Motif(1), None);
        engine.record_rendered(rendering(1, 41, Some(noise.latent(1.0)))).unwrap();
        engine.record_rendered(rendering(2, 87, None)).unwrap();
        engine
    }

    #[test]
    fn the_engine_survives_a_json_round_trip_exactly_and_keeps_learning_after_it() {
        let engine = practised_engine();
        let payload = engine.to_payload().unwrap();
        let mut restored = LearningEngine::from_payload(&payload).unwrap();
        assert_eq!(restored.to_payload().unwrap(), payload, "nothing lost, nothing reordered");
        assert_eq!(restored.stats(), engine.stats());
        assert_eq!(restored.generation(), 0, "a restored engine has nothing new to save");
        let probe = context(Noise(5).latent(1.0), 1);
        assert_eq!(external_view(&restored, &probe), external_view(&engine, &probe), "weights, baselines and preferences bit for bit");
        assert_eq!(restored.resolve("household", "Play aurora").unwrap(), engine.resolve("household", "aurora").unwrap());
        assert_eq!(restored.rendered(Uuid::from_u128(1)), engine.rendered(Uuid::from_u128(1)));

        // Retry windows came back: what was learned before the restart is still a duplicate.
        let mut replay = outcome(ExternalListener, &mut Noise(41), Some(Feedback::Accept));
        replay.correlation_id = Uuid::from_u128(101);
        assert_eq!(restored.record(&replay).unwrap().disposition, Disposition::Duplicate);
        let mut fresh = outcome(ExternalListener, &mut Noise(77), Some(Feedback::Accept));
        fresh.correlation_id = Uuid::from_u128(999);
        assert_eq!(restored.record(&fresh).unwrap().disposition, Disposition::Applied);
        assert_eq!(restored.generation(), 1);

        assert!(LearningEngine::from_payload(r#"{"version":1,"engine":{}}"#).is_err());
        let empty = LearningEngine::default();
        assert_eq!(empty.stats(), LearningEngine::default().stats());
        assert_eq!(LearningEngine::from_payload(&LearningEngine::default().to_payload().unwrap()).unwrap().stats(), empty.stats());
    }

    #[test]
    fn corrupted_or_oversized_stored_state_is_refused_whole() {
        let payload = practised_engine().to_payload().unwrap();
        let document: serde_json::Value = serde_json::from_str(&payload).unwrap();
        let refused = |change: &dyn Fn(&mut serde_json::Value)| {
            let mut broken = document.clone();
            change(&mut broken);
            LearningEngine::from_payload(&broken.to_string()).unwrap_err()
        };
        let invalid = |change: &dyn Fn(&mut serde_json::Value)| match refused(change) {
            PersistError::Invalid(reason) => reason,
            other => panic!("expected an invalid document, got {other:?}"),
        };

        for garbage in ["", "null", "[]", "{", "{\"version\":1}", "{\"engine\":{}}", "{\"version\":\"1\",\"engine\":{}}", "\u{0}\u{1}"] {
            assert!(matches!(LearningEngine::from_payload(garbage), Err(PersistError::Invalid(_))), "{garbage:?}");
        }
        assert_eq!(refused(&|d| d["version"] = 2.into()), PersistError::UnsupportedVersion { found: 2 });
        let oversized = format!("{{\"version\":1,\"engine\":{{}},\"pad\":\"{}\"}}", "x".repeat(MAX_LEARNING_PAYLOAD_BYTES));
        assert!(matches!(LearningEngine::from_payload(&oversized), Err(PersistError::TooLarge { limit: MAX_LEARNING_PAYLOAD_BYTES, .. })));

        invalid(&|d| { d["engine"].as_object_mut().unwrap().remove("bandit"); });
        invalid(&|d| d["engine"]["observations"]["external_listener"] = u64::MAX.into());
        invalid(&|d| d["engine"]["rendered"][1] = d["engine"]["rendered"][0].clone());
        invalid(&|d| d["engine"]["rendered"][0]["projection_revision"] = serde_json::Value::Null);
        // Shape and type errors.
        invalid(&|d| d["engine"]["predictor"] = 5.into());
        invalid(&|d| d["engine"]["bandit"]["contexts"] = serde_json::json!({"household": {}}));
        invalid(&|d| d["engine"]["rendered"][0]["correlation_id"] = "not a uuid".into());
        // Every bound the running engine enforces is enforced on what was stored.
        invalid(&|d| { d["engine"]["predictor"]["heads"][0]["weights"].as_array_mut().unwrap().pop(); });
        invalid(&|d| d["engine"]["predictor"]["heads"][1]["weights"][3] = serde_json::Value::Null);
        invalid(&|d| d["engine"]["predictor"]["heads"][0]["weights"] = serde_json::json!(vec![1e30f32; LATENT_DIM * FEATURE_DIM]));
        invalid(&|d| d["engine"]["predictor"]["heads"][0]["totals"]["wins_persistence"] = u64::MAX.into());
        invalid(&|d| d["engine"]["bandit"]["contexts"][0][2]["0"]["utility"] = 7.5.into());
        invalid(&|d| d["engine"]["bandit"]["contexts"][0][0] = "x".repeat(MAX_CONTEXT_CHARS + 1).into());
        invalid(&|d| { let first = d["engine"]["bandit"]["contexts"][0].clone(); d["engine"]["bandit"]["contexts"].as_array_mut().unwrap().push(first); });
        invalid(&|d| d["engine"]["bandit"]["contexts"] = (0..=MAX_BANDIT_CONTEXTS).map(|i| serde_json::json!(["s", i.to_string(), {}])).collect());
        invalid(&|d| d["engine"]["vocabulary"]["scopes"]["household"]["aurora"]["label"] = "nova".into());
        invalid(&|d| d["engine"]["vocabulary"]["scopes"]["household"]["aurora"]["origin"] = "self_heard".into());
        invalid(&|d| d["engine"]["vocabulary"]["scopes"]["household"]["calmer"]["target"]["value"]["delta_tempo"] = 1e9.into());
        invalid(&|d| {
            let earlier = d["engine"]["vocabulary"]["scopes"]["household"]["aurora"]["history"][0].clone();
            d["engine"]["vocabulary"]["scopes"]["household"]["aurora"]["history"] = serde_json::json!(vec![earlier; MAX_VOCAB_HISTORY + 1]);
        });
        invalid(&|d| d["engine"]["predictions"] = serde_json::json!(vec![serde_json::json!([Uuid::from_u128(1), "listener_response"]); MAX_RECENT_OUTCOMES + 1]));
        invalid(&|d| {
            let one = d["engine"]["rendered"][0].clone();
            d["engine"]["rendered"] = serde_json::json!(vec![one; MAX_RENDERED_EXPRESSIONS + 1]);
        });
        invalid(&|d| d["engine"]["rendered"][0]["state_latent"] = serde_json::json!(vec![1e30f32; LATENT_DIM]));
        invalid(&|d| d["engine"]["rendered"][0]["action_features"] = serde_json::json!(vec![0.0; ACTION_FEATURES + 1]));

        // The stored entry count is derived, not believed.
        let mut miscounted = document.clone();
        miscounted["engine"]["vocabulary"]["entries"] = 9999.into();
        assert_eq!(LearningEngine::from_payload(&miscounted.to_string()).unwrap().stats().vocabulary_entries, 3);
    }
}
