//! Intrinsic goals and the habit-or-plan gate. No language model.
//!
//! Two small circuits, both pure functions over state RGW already has:
//!
//! **Goal arbiter** (the role the dorsal anterior cingulate plays: noticing
//! that something needs control). Four drives read existing substrates and
//! propose goals; nothing is asked of a model and nothing is invented:
//!
//! | Drive | Fires on | Goal |
//! |---|---|---|
//! | `EpistemicCoherence` | a conflict in the [`DeductionReport`], an open question | [`GoalKind::ResolveConflict`], [`GoalKind::AnswerQuestion`] |
//! | `DependencyUnblocking` | a wanted node deduced `blocked` | [`GoalKind::Unblock`], one per root cause, by backward chaining |
//! | `PredictiveCuriosity` | prediction error that is *falling* | [`GoalKind::ExploreRegion`] |
//! | `Homeostasis` | low energy, high friction | [`GoalKind::Rest`], [`GoalKind::Consolidate`] |
//!
//! Curiosity follows learning progress (`e_prev - e_recent`), never raw
//! error: a region that stays unpredictable is noise, and noise is not
//! interesting however large it is.
//!
//! Goals are ranked by expected free energy in its value form,
//! `pragmatic_value + epistemic_value - effort_cost` (higher is better),
//! with effort costing more when energy is low. The queue holds at most
//! [`MAX_ACTIVE_GOALS`]; every goal expires, and every goal carries a
//! [`GoalPredicate`] that an observation can check, so "done" is verified
//! and never assumed. Ties are broken by drive, then kind, then age.
//!
//! **Habit-or-plan gate** (the basal ganglia's part: let a cached response
//! through, or hold it for deliberation). [`arbitrate`] releases the learned
//! habit only when it is familiar, nothing conflicts, nothing wanted is
//! blocked and recent prediction error is low. Otherwise it escalates to
//! deliberate planning and says why.
//!
//! A goal is a description of something worth doing. This module executes
//! nothing, writes nothing, and cannot approve an action: a habit is only
//! ever chosen among actions the caller already approved, under the
//! listener scope the caller named.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::learning::{PreferenceBandit, PreferenceContext};
use crate::reasoning::{BackwardChain, ConflictKind, DeductionReport, PlanAction, ReasoningGraph, SubGoal, action_is_legal, backward_chain_unblock};

pub const MAX_ACTIVE_GOALS: usize = 16;
pub const DEFAULT_GOAL_TTL_SECS: f64 = 3600.0;
pub const MAX_GOAL_TTL_SECS: f64 = 7.0 * 86_400.0;
pub const MAX_REGION_CHARS: usize = 64;
pub const MAX_QUESTION_CHARS: usize = 160;
/// Most wanted nodes one observation may name.
pub const MAX_GOAL_TARGETS: usize = 32;
/// Most learning-progress regions one observation may carry.
pub const MAX_PROGRESS_REGIONS: usize = 64;
/// Most root causes turned into goals for one blocked target.
const MAX_ROOT_CAUSES_PER_TARGET: usize = 4;
/// Most open questions turned into goals per observation.
const MAX_QUESTION_GOALS: usize = 3;

/// `RGW_GOALS_ENABLED`: off unless set to `1`, `true` or `on`. Off means the
/// goal queue is never changed; previews still work.
pub fn enabled_from_env_value(value: Option<&str>) -> bool {
    crate::core::opt_in(value)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Drive {
    DependencyUnblocking,
    EpistemicCoherence,
    Homeostasis,
    PredictiveCuriosity,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GoalKind {
    /// Settle a contradiction or a cycle among these nodes.
    ResolveConflict { conflict: ConflictKind, nodes: Vec<i32> },
    /// Free `target` by settling `root_cause` (the target itself when no
    /// root cause could be traced).
    Unblock { target: i32, root_cause: i32 },
    /// Close an open question.
    AnswerQuestion { question: String },
    /// Look further into a domain or cluster where prediction is improving.
    ExploreRegion { domain_or_cluster: String },
    /// Friction is high: consolidate before taking on more.
    Consolidate,
    /// Energy is low: rest.
    Rest,
}

/// How to tell, from an observation, that a goal is done.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "check", rename_all = "snake_case")]
pub enum GoalPredicate {
    /// The deduction no longer reports this conflict.
    ConflictResolved { conflict: ConflictKind, nodes: Vec<i32> },
    /// The deduction no longer has this node as blocked.
    NodeUnblocked { node: i32 },
    /// The question is no longer open.
    QuestionClosed { question: String },
    /// Prediction in the region has stopped improving: what there was to
    /// learn has been learned.
    ProgressExhausted { region: String, min_progress: f32 },
    EnergyAtLeast { energy: f32 },
    FrictionAtMost { friction: f32 },
}

impl GoalPredicate {
    /// `Some(true)` when the observation shows the goal done, `Some(false)`
    /// when it shows it is not, `None` when the observation cannot tell
    /// (no usable report, a node or region it does not cover). An
    /// unverifiable goal is never completed; it waits or expires.
    pub fn satisfied(&self, obs: &Observation) -> Option<bool> {
        let report = obs.report.filter(|report| report.error.is_none() && !report.truncated);
        match self {
            Self::ConflictResolved { conflict, nodes } => {
                let report = report?;
                // Every node must still be in view, or the conflict may simply be out of sight.
                nodes.iter().all(|node| report.node(*node).is_some()).then(|| !report.conflicts.iter().any(|c| c.kind == *conflict && c.nodes == *nodes))
            }
            Self::NodeUnblocked { node } => report?.node(*node).map(|state| !state.blocked),
            Self::QuestionClosed { question } => Some(!obs.open_questions.iter().any(|open| clip(open, MAX_QUESTION_CHARS) == *question)),
            Self::ProgressExhausted { region, min_progress } => {
                obs.learning_progress.iter().find(|p| p.region == *region).map(|p| p.progress() <= *min_progress)
            }
            Self::EnergyAtLeast { energy } => obs.energy.is_finite().then(|| obs.energy >= *energy),
            Self::FrictionAtMost { friction } => obs.friction.is_finite().then(|| obs.friction <= *friction),
        }
    }
}

/// Prediction error in one region over two consecutive windows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearningProgress {
    /// A domain or cluster name.
    pub region: String,
    /// Mean prediction error of the earlier window.
    pub e_prev: f32,
    /// Mean prediction error of the later window.
    pub e_recent: f32,
}

impl LearningProgress {
    /// `e_prev - e_recent`: positive when prediction is getting better.
    /// 0 when either error is not a finite, non-negative number.
    pub fn progress(&self) -> f32 {
        let valid = |e: f32| e.is_finite() && e >= 0.0;
        if valid(self.e_prev) && valid(self.e_recent) { self.e_prev - self.e_recent } else { 0.0 }
    }

    /// Split a series of prediction errors (oldest first) into an earlier
    /// and a later half and compare their means. `None` with fewer than
    /// four finite errors: two points per window is the least that says
    /// anything.
    pub fn from_errors(region: &str, errors: &[f32]) -> Option<LearningProgress> {
        let finite: Vec<f32> = errors.iter().copied().filter(|e| e.is_finite() && *e >= 0.0).collect();
        if finite.len() < 4 {
            return None;
        }
        let (earlier, later) = finite.split_at(finite.len() / 2);
        let mean = |xs: &[f32]| (xs.iter().map(|x| *x as f64).sum::<f64>() / xs.len() as f64) as f32;
        Some(LearningProgress { region: region.to_owned(), e_prev: mean(earlier), e_recent: mean(later) })
    }
}

/// Everything the arbiter looks at. All of it is borrowed, existing state.
#[derive(Debug, Clone, Copy)]
pub struct Observation<'a> {
    /// The lived graph and its deduction, when there is one.
    pub graph: Option<&'a ReasoningGraph>,
    pub report: Option<&'a DeductionReport>,
    /// Nodes that are wanted: a blocked one becomes an unblocking goal.
    pub targets: &'a [i32],
    pub open_questions: &'a [String],
    pub learning_progress: &'a [LearningProgress],
    /// `SelfModel::energy`, `0..=1`.
    pub energy: f32,
    /// `0..=1`; see [`friction_of`].
    pub friction: f32,
    pub now_secs: f64,
}

impl Observation<'_> {
    /// An observation of nothing: full energy, no friction, no graph.
    pub fn idle(now_secs: f64) -> Observation<'static> {
        Observation { graph: None, report: None, targets: &[], open_questions: &[], learning_progress: &[], energy: 1.0, friction: 0.0, now_secs }
    }
}

/// Friction as one number: the deepest wound the self-model carries.
pub fn friction_of(wounds: &std::collections::HashMap<String, f32>) -> f32 {
    wounds.values().copied().filter(|w| w.is_finite()).fold(0.0f32, f32::max).clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GoalConfig {
    /// Learning progress has to exceed this to be worth exploring.
    pub min_progress: f32,
    /// Below this energy, rest becomes a goal.
    pub low_energy: f32,
    /// Above this friction, consolidation becomes a goal.
    pub high_friction: f32,
    /// How long a goal lives, at most [`MAX_GOAL_TTL_SECS`].
    pub ttl_secs: f64,
}

impl Default for GoalConfig {
    fn default() -> Self {
        GoalConfig { min_progress: 0.05, low_energy: 0.25, high_friction: 0.6, ttl_secs: DEFAULT_GOAL_TTL_SECS }
    }
}

impl GoalConfig {
    fn ttl(&self) -> f64 {
        if self.ttl_secs.is_finite() && self.ttl_secs > 0.0 { self.ttl_secs.min(MAX_GOAL_TTL_SECS) } else { DEFAULT_GOAL_TTL_SECS }
    }
}

/// A goal a drive proposes, before it is queued.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GoalProposal {
    pub drive: Drive,
    #[serde(flatten)]
    pub kind: GoalKind,
    pub predicate: GoalPredicate,
    /// What reaching it is worth in itself, `0..=1`.
    pub pragmatic_value: f32,
    /// What would be learned on the way, `0..=1`.
    pub epistemic_value: f32,
    /// What it costs to pursue, `0..=2`.
    pub effort_cost: f32,
}

impl GoalProposal {
    /// Expected free energy, value form: higher is better.
    pub fn efe(&self) -> f32 {
        let value = self.pragmatic_value + self.epistemic_value - self.effort_cost;
        if value.is_finite() { value } else { f32::MIN }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Goal {
    pub id: u64,
    #[serde(flatten)]
    pub proposal: GoalProposal,
    /// `pragmatic_value + epistemic_value - effort_cost` at proposal time.
    pub efe: f32,
    pub created_at_secs: f64,
    pub ttl_secs: f64,
    pub expires_at_secs: f64,
}

fn clip(text: &str, limit: usize) -> String {
    text.trim().chars().take(limit).collect()
}

/// Best first: higher EFE, then drive, then kind, in a total order.
fn rank(a: &GoalProposal, b: &GoalProposal) -> Ordering {
    b.efe().total_cmp(&a.efe()).then(a.drive.cmp(&b.drive)).then_with(|| a.kind.cmp(&b.kind))
}

/// What the four drives propose for one observation, best first. Pure and
/// deterministic; bounded by the bounds of its inputs.
pub fn propose_goals(obs: &Observation, config: &GoalConfig) -> Vec<GoalProposal> {
    let mut out: Vec<GoalProposal> = Vec::new();
    // Effort weighs more on low energy. Homeostatic goals are exempt: rest is cheap when tired.
    let energy = if obs.energy.is_finite() { obs.energy.clamp(0.0, 1.0) } else { 1.0 };
    let tired = 1.0 + (1.0 - energy);
    let report = obs.report.filter(|report| report.error.is_none());

    // Epistemic coherence: what the deduction could not settle.
    for conflict in report.iter().flat_map(|report| &report.conflicts) {
        let pragmatic = if conflict.kind == ConflictKind::Contradiction { 0.6 } else { 0.5 };
        out.push(GoalProposal {
            drive: Drive::EpistemicCoherence,
            kind: GoalKind::ResolveConflict { conflict: conflict.kind, nodes: conflict.nodes.clone() },
            predicate: GoalPredicate::ConflictResolved { conflict: conflict.kind, nodes: conflict.nodes.clone() },
            pragmatic_value: pragmatic,
            epistemic_value: 0.5,
            effort_cost: (0.1 + 0.05 * conflict.nodes.len().min(8) as f32) * tired,
        });
    }
    for question in obs.open_questions.iter().rev().map(|q| clip(q, MAX_QUESTION_CHARS)).filter(|q| !q.is_empty()).take(MAX_QUESTION_GOALS) {
        out.push(GoalProposal {
            drive: Drive::EpistemicCoherence,
            kind: GoalKind::AnswerQuestion { question: question.clone() },
            predicate: GoalPredicate::QuestionClosed { question },
            pragmatic_value: 0.2,
            epistemic_value: 0.4,
            effort_cost: 0.2 * tired,
        });
    }

    // Dependency unblocking: a wanted node that is blocked, traced to its roots.
    for &target in obs.targets.iter().take(MAX_GOAL_TARGETS) {
        let Some(report) = report.filter(|report| report.node(target).is_some_and(|state| state.blocked)) else { continue };
        let chain = obs.graph.map(|graph| backward_chain_unblock(graph, report, target));
        let roots: Vec<(i32, usize)> = match &chain {
            Some(chain) if !chain.steps.is_empty() => chain.steps.iter().take(MAX_ROOT_CAUSES_PER_TARGET).map(|step| (step.node, step.depth)).collect(),
            _ => vec![(target, 1)],
        };
        for (root_cause, depth) in roots {
            out.push(GoalProposal {
                drive: Drive::DependencyUnblocking,
                kind: GoalKind::Unblock { target, root_cause },
                predicate: GoalPredicate::NodeUnblocked { node: target },
                pragmatic_value: 0.9,
                epistemic_value: 0.1,
                effort_cost: (0.1 + 0.1 * depth.min(8) as f32) * tired,
            });
        }
    }

    // Predictive curiosity: only where prediction is measurably improving.
    for progress in obs.learning_progress.iter().take(MAX_PROGRESS_REGIONS) {
        let gain = progress.progress();
        let region = progress.region.trim();
        if !config.min_progress.is_finite() || config.min_progress < 0.0 || gain <= config.min_progress || region.is_empty() || region.chars().count() > MAX_REGION_CHARS {
            continue;
        }
        out.push(GoalProposal {
            drive: Drive::PredictiveCuriosity,
            kind: GoalKind::ExploreRegion { domain_or_cluster: region.to_owned() },
            predicate: GoalPredicate::ProgressExhausted { region: progress.region.clone(), min_progress: config.min_progress },
            pragmatic_value: 0.0,
            epistemic_value: gain.min(1.0),
            effort_cost: 0.15 * tired,
        });
    }

    // Homeostasis: the more depleted, the more it is worth.
    if obs.energy.is_finite() && obs.energy < config.low_energy {
        out.push(GoalProposal {
            drive: Drive::Homeostasis,
            kind: GoalKind::Rest,
            predicate: GoalPredicate::EnergyAtLeast { energy: (config.low_energy + 0.1).min(1.0) },
            pragmatic_value: (1.0 - energy).clamp(0.0, 1.0),
            epistemic_value: 0.0,
            effort_cost: 0.05,
        });
    }
    if obs.friction.is_finite() && obs.friction > config.high_friction {
        out.push(GoalProposal {
            drive: Drive::Homeostasis,
            kind: GoalKind::Consolidate,
            predicate: GoalPredicate::FrictionAtMost { friction: (config.high_friction - 0.1).max(0.0) },
            pragmatic_value: obs.friction.clamp(0.0, 1.0),
            epistemic_value: 0.1,
            effort_cost: 0.1,
        });
    }

    out.sort_by(rank);
    out.dedup_by(|b, a| a.kind == b.kind);
    out
}

/// What one observation changed in the queue.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct ArbiterUpdate {
    /// Ids of goals queued by this observation.
    pub added: Vec<u64>,
    /// Ids of goals whose predicate the observation verified.
    pub completed: Vec<u64>,
    pub expired: Vec<u64>,
    /// Goals that lost their place to better ones (proposed or queued).
    pub dropped: usize,
}

/// The bounded queue of active goals.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct GoalArbiter {
    goals: Vec<Goal>,
    next_id: u64,
    completed_total: u64,
    expired_total: u64,
    dropped_total: u64,
}

impl GoalArbiter {
    pub fn new() -> GoalArbiter {
        GoalArbiter::default()
    }

    /// Active goals, best first.
    pub fn goals(&self) -> &[Goal] {
        &self.goals
    }

    /// The goal that currently wins arbitration.
    pub fn top(&self) -> Option<&Goal> {
        self.goals.first()
    }

    pub fn completed_total(&self) -> u64 {
        self.completed_total
    }

    pub fn expired_total(&self) -> u64 {
        self.expired_total
    }

    /// Take in one observation: expire what ran out, complete what the
    /// observation verifies, queue what the drives now propose, and keep the
    /// best [`MAX_ACTIVE_GOALS`]. A goal already queued is not queued twice
    /// and does not get a longer life from being proposed again.
    pub fn observe(&mut self, obs: &Observation, config: &GoalConfig) -> ArbiterUpdate {
        let mut update = ArbiterUpdate::default();
        let now = obs.now_secs;
        self.goals.retain(|goal| {
            // A clock that cannot be read expires nothing and completes nothing.
            if now.is_finite() && now >= goal.expires_at_secs {
                update.expired.push(goal.id);
                false
            } else if now.is_finite() && goal.proposal.predicate.satisfied(obs) == Some(true) {
                update.completed.push(goal.id);
                false
            } else {
                true
            }
        });
        self.expired_total += update.expired.len() as u64;
        self.completed_total += update.completed.len() as u64;
        if !now.is_finite() || now + config.ttl() <= now {
            return update;
        }

        let ttl_secs = config.ttl();
        for proposal in propose_goals(obs, config) {
            if self.goals.iter().any(|goal| goal.proposal.kind == proposal.kind) {
                continue;
            }
            // Nothing is queued that the same observation already shows done.
            if proposal.predicate.satisfied(obs) == Some(true) {
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            update.added.push(id);
            self.goals.push(Goal { id, efe: proposal.efe(), proposal, created_at_secs: now, ttl_secs, expires_at_secs: now + ttl_secs });
        }
        self.goals.sort_by(|a, b| rank(&a.proposal, &b.proposal).then(a.id.cmp(&b.id)));
        if self.goals.len() > MAX_ACTIVE_GOALS {
            for goal in self.goals.drain(MAX_ACTIVE_GOALS..) {
                update.added.retain(|id| *id != goal.id);
                update.dropped += 1;
            }
        }
        self.dropped_total += update.dropped as u64;
        update
    }

    /// Filter a state snapshot without completing goals from an empty observation.
    pub fn expire(&mut self, now: f64) {
        if now.is_finite() {
            let before = self.goals.len();
            self.goals.retain(|goal| goal.expires_at_secs > now);
            self.expired_total += (before - self.goals.len()) as u64;
        }
    }

    /// What [`Self::observe`] would leave in the queue, without changing it.
    pub fn preview(&self, obs: &Observation, config: &GoalConfig) -> (GoalArbiter, ArbiterUpdate) {
        let mut copy = self.clone();
        let update = copy.observe(obs, config);
        (copy, update)
    }
}

// ── Habit or plan ──────────────────────────────────────────────────────────

/// Rewards after which a preference counts as half familiar.
const HABIT_HALF_EVIDENCE: f32 = 4.0;

/// The cached response: the approved action this listener has liked most.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Habit {
    pub action_id: String,
    /// The preference arm (expression) the action renders.
    pub expression_id: i64,
    /// Learned utility in `-1..=1`.
    pub utility: f32,
    /// Rewards the arm has drawn in this context.
    pub evidence: u32,
    /// `max(utility, 0) * evidence / (evidence + 4)`: liked, and often enough.
    pub confidence: f32,
}

/// The strongest habit among `actions` for this listener and situation.
///
/// Only an action that is approved, legal under `report`, and names an
/// expression with feedback in exactly this `context` can be a habit. The
/// context is `(listener_scope, context)`: what one listener taught is never
/// read for another. Highest utility wins; ties go to the lower `action_id`.
pub fn habit_candidate(bandit: &PreferenceBandit, context: &PreferenceContext, actions: &[PlanAction], report: &DeductionReport) -> Option<Habit> {
    use crate::reasoning::{MAX_ACTION_ID_CHARS, MAX_ACTION_NODE_REFS, MAX_PLAN_ACTIONS, valid_latent};
    let mut ids = std::collections::HashSet::new();
    if context.0.trim().is_empty() || actions.len() > MAX_PLAN_ACTIONS || actions.iter().any(|action| {
        action.action_id.trim().is_empty() || action.action_id.chars().count() > MAX_ACTION_ID_CHARS
            || !ids.insert(&action.action_id) || !valid_latent(&action.delta)
            || action.requires.len() + action.forbidden.len() > MAX_ACTION_NODE_REFS
    }) {
        return None;
    }
    actions
        .iter()
        .filter(|action| action.approved && action_is_legal(action, report)
            && action.requires.iter().all(|id| report.node(*id).is_some_and(|n|
                !n.blocked && !n.superseded && n.status != crate::reasoning::NodeStatus::Unknown)))
        .filter_map(|action| {
            let expression_id = action.expression_id?;
            let utility = bandit.utility(context, expression_id)?;
            let evidence = bandit.evidence(context, expression_id);
            let confidence = utility.max(0.0) * evidence as f32 / (evidence as f32 + HABIT_HALF_EVIDENCE);
            Some(Habit { action_id: action.action_id.clone(), expression_id, utility, evidence, confidence })
        })
        .min_by(|a, b| b.utility.total_cmp(&a.utility).then_with(|| a.action_id.cmp(&b.action_id)))
}

/// What the gate looks at besides the habit itself.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GateSignals {
    /// Conflicts the deduction reports.
    pub conflict_count: usize,
    /// A wanted node is blocked.
    pub goal_blocked: bool,
    /// Recent prediction error (surprise), `0..=1`.
    pub prediction_error: Option<f32>,
}

impl GateSignals {
    /// The signals an observation carries, with the given surprise.
    pub fn from_observation(obs: &Observation, prediction_error: impl Into<Option<f32>>) -> GateSignals {
        let report = obs.report.filter(|report| report.error.is_none());
        GateSignals {
            conflict_count: report.map_or(0, |report| report.conflicts.len()),
            goal_blocked: obs.targets.iter().any(|target| report.and_then(|r| r.node(*target)).is_none_or(|state|
                state.blocked || state.superseded || state.status == crate::reasoning::NodeStatus::ObservedFailed)),
            prediction_error: prediction_error.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GateThresholds {
    /// A habit below this confidence is not trusted to run unattended.
    pub min_habit_confidence: f32,
    /// Prediction error above this is surprise: stop and think.
    pub max_prediction_error: f32,
}

impl Default for GateThresholds {
    fn default() -> Self {
        GateThresholds { min_habit_confidence: 0.5, max_prediction_error: 0.3 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum EscalationReason {
    Conflict { count: usize },
    GoalBlocked,
    UnknownSurprise,
    Surprise { prediction_error: f32, threshold: f32 },
    /// There is no approved, legal action with feedback from this listener.
    NoHabit,
    LowHabitConfidence { confidence: f32, threshold: f32 },
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum ArbitrationDecision {
    /// Familiar, calm, unobstructed: the cached response may go ahead.
    Habit { habit: Habit },
    /// Something needs thought: plan, with backward chaining where a goal
    /// is blocked. Every reason is listed.
    DeliberatePlan { reasons: Vec<EscalationReason> },
}

impl ArbitrationDecision {
    pub fn is_habit(&self) -> bool {
        matches!(self, Self::Habit { .. })
    }
}

/// The gate. A habit is released only when every check passes; any one
/// failing escalates. A prediction error that is not a number is surprise.
pub fn arbitrate(signals: &GateSignals, habit: Option<Habit>, thresholds: &GateThresholds) -> ArbitrationDecision {
    let mut reasons = Vec::new();
    if signals.conflict_count > 0 {
        reasons.push(EscalationReason::Conflict { count: signals.conflict_count });
    }
    if signals.goal_blocked {
        reasons.push(EscalationReason::GoalBlocked);
    }
    match signals.prediction_error {
        None => reasons.push(EscalationReason::UnknownSurprise),
        Some(error) if !(0.0..=GateThresholds::default().max_prediction_error).contains(&thresholds.max_prediction_error)
            || !(0.0..=thresholds.max_prediction_error).contains(&error) => {
            reasons.push(EscalationReason::Surprise { prediction_error: error, threshold: thresholds.max_prediction_error });
        }
        Some(_) => {}
    }
    match &habit {
        None => reasons.push(EscalationReason::NoHabit),
        Some(habit) if !(GateThresholds::default().min_habit_confidence..=1.0).contains(&thresholds.min_habit_confidence)
            || !(thresholds.min_habit_confidence..=1.0).contains(&habit.confidence)
            || !(0.0..=1.0).contains(&habit.utility) || habit.evidence == 0 => {
            reasons.push(EscalationReason::LowHabitConfidence { confidence: habit.confidence, threshold: thresholds.min_habit_confidence })
        }
        Some(_) => {}
    }
    match habit {
        Some(habit) if reasons.is_empty() => ArbitrationDecision::Habit { habit },
        _ => ArbitrationDecision::DeliberatePlan { reasons },
    }
}

/// The macro level of a deliberate plan: for every wanted node that is
/// blocked, the chain of root causes to settle, in order.
pub fn unblocking_chains(obs: &Observation) -> Vec<BackwardChain> {
    let (Some(graph), Some(report)) = (obs.graph, obs.report) else { return Vec::new() };
    let mut seen = std::collections::HashSet::new();
    obs.targets
        .iter()
        .take(MAX_GOAL_TARGETS)
        .filter(|target| seen.insert(**target))
        .map(|target| backward_chain_unblock(graph, report, *target))
        .filter(|chain| chain.goal_blocked)
        .collect()
}

/// The sub-goals of all chains in one order: deepest first, each root once.
pub fn ordered_sub_goals(chains: &[BackwardChain]) -> Vec<SubGoal> {
    let mut seen = std::collections::HashSet::new();
    let mut steps: Vec<SubGoal> = chains.iter().flat_map(|chain| chain.steps.iter().copied()).filter(|step| seen.insert((step.node, step.kind))).collect();
    steps.sort_by(|a, b| b.depth.cmp(&a.depth).then(a.node.cmp(&b.node)).then(a.kind.cmp(&b.kind)));
    steps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::{ExternalEvidence, Feedback, ObservationOrigin, preference_context};
    use crate::reasoning::{CausalEdge, CausalRelation::*, FactNode, NodeStatus::{self, *}, SubGoalKind, deduce};

    fn graph(nodes: &[(i32, NodeStatus)], edges: &[(i32, crate::reasoning::CausalRelation, i32)]) -> ReasoningGraph {
        ReasoningGraph {
            nodes: nodes.iter().map(|(id, status)| FactNode::new(*id, format!("fact {id}"), *status)).collect(),
            edges: edges.iter().map(|(from, relation, to)| CausalEdge { from: *from, relation: *relation, to: *to }).collect(),
        }
    }

    fn kinds(arbiter: &GoalArbiter) -> Vec<GoalKind> {
        arbiter.goals().iter().map(|goal| goal.proposal.kind.clone()).collect()
    }

    fn progress(region: &str, e_prev: f32, e_recent: f32) -> LearningProgress {
        LearningProgress { region: region.into(), e_prev, e_recent }
    }

    #[test]
    fn each_drive_fires_on_its_own_substrate_and_on_nothing_else() {
        let config = GoalConfig::default();
        assert!(propose_goals(&Observation::idle(0.0), &config).is_empty(), "a calm, idle observation wants nothing");

        // 10 wants 11, which needs failed 12; 20 and 21 actively contradict.
        let g = graph(
            &[(10, Unknown), (11, Unknown), (12, ObservedFailed), (20, ObservedActive), (21, ObservedActive)],
            &[(10, Requires, 11), (11, Requires, 12), (20, Contradicts, 21)],
        );
        let report = deduce(&g);
        let questions = vec!["Why did the sync fail?".to_string()];
        let regions = [progress("orbits", 0.8, 0.3), progress("static", 0.9, 0.9), progress("worse", 0.2, 0.6)];
        let obs = Observation {
            graph: Some(&g),
            report: Some(&report),
            targets: &[10, 20],
            open_questions: &questions,
            learning_progress: &regions,
            energy: 0.1,
            friction: 0.8,
            now_secs: 0.0,
        };
        let proposed = propose_goals(&obs, &config);
        let by_drive = |drive: Drive| proposed.iter().filter(|p| p.drive == drive).map(|p| p.kind.clone()).collect::<Vec<_>>();
        assert_eq!(by_drive(Drive::DependencyUnblocking), [GoalKind::Unblock { target: 10, root_cause: 12 }]);
        assert_eq!(by_drive(Drive::EpistemicCoherence), [
            GoalKind::ResolveConflict { conflict: ConflictKind::Contradiction, nodes: vec![20, 21] },
            GoalKind::AnswerQuestion { question: "Why did the sync fail?".into() },
        ]);
        assert_eq!(by_drive(Drive::PredictiveCuriosity), [GoalKind::ExploreRegion { domain_or_cluster: "orbits".into() }]);
        assert_eq!(by_drive(Drive::Homeostasis), [GoalKind::Rest, GoalKind::Consolidate]);
        assert!(proposed.windows(2).all(|w| w[0].efe() >= w[1].efe()), "best first");
        for p in &proposed {
            assert!(p.efe().is_finite() && (p.efe() - (p.pragmatic_value + p.epistemic_value - p.effort_cost)).abs() < 1e-6);
        }
        let mut invalid = proposed[0].clone();
        invalid.effort_cost = f32::NAN;
        assert!(invalid.efe().is_finite() && invalid.efe() < proposed.last().unwrap().efe());
        assert_eq!(proposed, propose_goals(&obs, &config), "deterministic");

        // The same world, rested: effort is cheaper, so the same goal scores higher.
        let rested = Observation { energy: 1.0, friction: 0.0, ..obs };
        let unblock = |list: &[GoalProposal]| list.iter().find(|p| p.drive == Drive::DependencyUnblocking).unwrap().efe();
        assert!(unblock(&propose_goals(&rested, &config)) > unblock(&proposed));
        assert!(propose_goals(&rested, &config).iter().all(|p| p.drive != Drive::Homeostasis));
    }

    #[test]
    fn curiosity_follows_learning_progress_and_never_raw_error() {
        let config = GoalConfig::default();
        let explore = |regions: &[LearningProgress]| {
            let obs = Observation { learning_progress: regions, ..Observation::idle(0.0) };
            propose_goals(&obs, &config).into_iter().map(|p| (p.kind, p.epistemic_value)).collect::<Vec<_>>()
        };
        // Huge, constant error is noise: nothing to learn, nothing proposed.
        assert!(explore(&[progress("noise", 0.99, 0.99), progress("louder", 0.5, 0.99)]).is_empty());
        // Progress at exactly the threshold is not enough; just over it is.
        assert!(explore(&[progress("edge", 0.35, 0.30)]).is_empty());
        let found = explore(&[progress("small", 0.36, 0.30), progress("large", 0.9, 0.1)]);
        assert_eq!(found.iter().map(|(kind, _)| kind.clone()).collect::<Vec<_>>(), [
            GoalKind::ExploreRegion { domain_or_cluster: "large".into() },
            GoalKind::ExploreRegion { domain_or_cluster: "small".into() },
        ]);
        assert!((found[0].1 - 0.8).abs() < 1e-6, "epistemic value is the progress itself");
        // Garbage in is no progress, and unusable region names are skipped.
        for bad in [progress("nan", f32::NAN, 0.1), progress("inf", f32::INFINITY, 0.1), progress("neg", 0.9, -5.0), progress("", 0.9, 0.1), progress(&"x".repeat(MAX_REGION_CHARS + 1), 0.9, 0.1)] {
            assert!(explore(std::slice::from_ref(&bad)).is_empty(), "{bad:?}");
        }

        assert_eq!(LearningProgress::from_errors("r", &[0.9, 0.8, 0.3, 0.2]), Some(progress("r", 0.85, 0.25)));
        assert_eq!(LearningProgress::from_errors("r", &[0.9, f32::NAN, 0.3]), None, "too few finite errors");
        let flat = LearningProgress::from_errors("r", &[0.7; 8]).unwrap();
        assert_eq!(flat.progress(), 0.0);
    }

    #[test]
    fn the_queue_is_bounded_expires_and_completes_only_what_is_verified() {
        let config = GoalConfig { ttl_secs: 100.0, ..GoalConfig::default() };
        let mut arbiter = GoalArbiter::new();
        let g = graph(&[(1, Unknown), (2, ObservedFailed), (3, ObservedActive), (4, ObservedActive)], &[(1, Requires, 2), (3, Contradicts, 4)]);
        let report = deduce(&g);
        let obs = Observation { graph: Some(&g), report: Some(&report), targets: &[1], ..Observation::idle(0.0) };
        let first = arbiter.observe(&obs, &config);
        assert_eq!(first.added.len(), 2);
        assert_eq!(kinds(&arbiter), [
            GoalKind::ResolveConflict { conflict: ConflictKind::Contradiction, nodes: vec![3, 4] },
            GoalKind::Unblock { target: 1, root_cause: 2 },
        ]);
        assert!(arbiter.goals().iter().all(|goal| goal.expires_at_secs == 100.0 && goal.ttl_secs == 100.0 && goal.created_at_secs == 0.0));

        // Seeing the same thing again queues nothing and extends nothing.
        let again = arbiter.observe(&Observation { now_secs: 50.0, ..obs }, &config);
        assert_eq!((again.added.len(), arbiter.goals().len()), (0, 2));
        assert!(arbiter.goals().iter().all(|goal| goal.expires_at_secs == 100.0));

        // An observation that cannot see the graph completes nothing.
        let blind = arbiter.observe(&Observation::idle(60.0), &config);
        assert!(blind.completed.is_empty() && arbiter.goals().len() == 2);
        let cut = DeductionReport { truncated: true, ..DeductionReport::default() };
        assert!(arbiter.observe(&Observation { report: Some(&cut), ..Observation::idle(61.0) }, &config).completed.is_empty());

        // The prerequisite is repaired: the unblocking goal is verified done; the conflict remains.
        let repaired = graph(&[(1, Unknown), (2, Resolved), (3, ObservedActive), (4, ObservedActive)], &[(1, Requires, 2), (3, Contradicts, 4)]);
        let repaired_report = deduce(&repaired);
        let done = arbiter.observe(&Observation { graph: Some(&repaired), report: Some(&repaired_report), targets: &[1], ..Observation::idle(70.0) }, &config);
        assert_eq!((done.completed.len(), arbiter.completed_total()), (1, 1));
        assert_eq!(kinds(&arbiter), [GoalKind::ResolveConflict { conflict: ConflictKind::Contradiction, nodes: vec![3, 4] }]);

        // Time runs out for the rest.
        let late = arbiter.observe(&Observation::idle(100.0), &config);
        assert_eq!((late.expired.len(), arbiter.expired_total(), arbiter.goals().len()), (1, 1, 0));
        // A clock that is not a number changes nothing.
        arbiter.observe(&obs, &config);
        let frozen = arbiter.clone();
        assert_eq!(arbiter.observe(&Observation { now_secs: f64::NAN, ..obs }, &config), ArbiterUpdate::default());
        assert_eq!(arbiter, frozen);

        // More proposals than places: the best sixteen stay, deterministically.
        let regions: Vec<LearningProgress> = (0..40).map(|i| progress(&format!("r{i:02}"), 0.9, 0.5 - (i % 4) as f32 * 0.1)).collect();
        let crowded = Observation { learning_progress: &regions, ..Observation::idle(0.0) };
        let mut full = GoalArbiter::new();
        let update = full.observe(&crowded, &config);
        assert_eq!((full.goals().len(), update.added.len(), update.dropped), (MAX_ACTIVE_GOALS, MAX_ACTIVE_GOALS, 40 - MAX_ACTIVE_GOALS));
        assert!(full.goals().windows(2).all(|w| w[0].efe >= w[1].efe));
        // Equal scores are ordered by region name, not by arrival.
        let mut reversed = regions.clone();
        reversed.reverse();
        let mut other = GoalArbiter::new();
        other.observe(&Observation { learning_progress: &reversed, ..Observation::idle(0.0) }, &config);
        assert_eq!(kinds(&full), kinds(&other));
        // A better goal displaces the worst queued one.
        let urgent = full.observe(&Observation { energy: 0.0, learning_progress: &regions, ..Observation::idle(1.0) }, &config);
        assert_eq!((urgent.added.len(), full.goals().len()), (1, MAX_ACTIVE_GOALS), "of everything proposed, only rest earns a place");
        assert_eq!(urgent.dropped, 25, "one queued goal gave way, and 24 weaker proposals never got in");
        assert_eq!(full.top().unwrap().proposal.kind, GoalKind::Rest);

        // A preview leaves the queue as it was.
        let before = full.clone();
        let (after, preview) = full.preview(&Observation { friction: 0.9, ..Observation::idle(2.0) }, &config);
        assert_eq!(full, before);
        assert!(preview.added.len() == 1 && after.goals().iter().any(|goal| goal.proposal.kind == GoalKind::Consolidate));
    }

    #[test]
    fn homeostatic_goals_complete_with_hysteresis() {
        let config = GoalConfig::default();
        let mut arbiter = GoalArbiter::new();
        arbiter.observe(&Observation { energy: 0.1, friction: 0.9, ..Observation::idle(0.0) }, &config);
        assert_eq!(kinds(&arbiter), [GoalKind::Consolidate, GoalKind::Rest]);
        // Just above the trigger is not yet recovered.
        let barely = arbiter.observe(&Observation { energy: 0.3, friction: 0.55, ..Observation::idle(1.0) }, &config);
        assert!(barely.completed.is_empty() && barely.added.is_empty());
        let recovered = arbiter.observe(&Observation { energy: 0.4, friction: 0.4, ..Observation::idle(2.0) }, &config);
        assert_eq!((recovered.completed.len(), arbiter.goals().len()), (2, 0));
        assert_eq!(friction_of(&[("a".to_string(), 0.3), ("b".to_string(), 7.0), ("c".to_string(), f32::NAN)].into_iter().collect()), 1.0);
        assert_eq!(friction_of(&Default::default()), 0.0);
    }

    fn action(id: &str, expression_id: i64, approved: bool) -> PlanAction {
        PlanAction { action_id: id.into(), delta: [0.0; crate::predictor::LATENT_DIM], requires: vec![], forbidden: vec![], approved, utility: None, expression_id: Some(expression_id), relation: None }
    }

    fn taught(feedback: &[(&str, i64, Feedback, usize)]) -> PreferenceBandit {
        let evidence = ExternalEvidence::from_origin(ObservationOrigin::ExternalListener).unwrap();
        let mut bandit = PreferenceBandit::default();
        for (scope, arm, kind, times) in feedback {
            for _ in 0..*times {
                bandit.update(evidence, &preference_context(scope, "evening"), *arm, *kind).unwrap();
            }
        }
        bandit
    }

    #[test]
    fn a_habit_is_only_ever_an_approved_legal_action_this_listener_taught() {
        let bandit = taught(&[("room", 1, Feedback::Accept, 12), ("room", 2, Feedback::Accept, 12), ("room", 3, Feedback::Reject, 12), ("room", 4, Feedback::Accept, 1), ("other", 5, Feedback::Accept, 12)]);
        let g = graph(&[(9, ObservedFailed)], &[]);
        let report = deduce(&g);
        let room = preference_context("room", "evening");
        let actions = vec![
            action("unapproved", 1, false),
            PlanAction { requires: vec![9], ..action("illegal", 2, true) },
            action("disliked", 3, true),
            action("new", 4, true),
            action("elsewhere", 5, true),
            PlanAction { expression_id: None, ..action("silent", 0, true) },
        ];
        let habit = habit_candidate(&bandit, &room, &actions, &report).unwrap();
        assert_eq!((habit.action_id.as_str(), habit.evidence), ("new", 1), "the liked arms are unapproved, illegal, or another listener's");
        assert!(habit.confidence < 0.3, "one reward is not yet a habit");
        // Another listener's scope sees only what that listener taught.
        assert_eq!(habit_candidate(&bandit, &preference_context("other", "evening"), &actions, &report).unwrap().action_id, "elsewhere");
        assert!(habit_candidate(&bandit, &preference_context("stranger", "evening"), &actions, &report).is_none());
        // Approving the liked action makes it the habit; an incomplete report allows none.
        let approved = vec![action("liked", 1, true), action("also", 2, true), action("disliked", 3, true)];
        assert!(habit_candidate(&bandit, &room, &[action("same", 1, true), action("same", 2, false)], &report).is_none());
        let strong = habit_candidate(&bandit, &room, &approved, &report).unwrap();
        assert_eq!(strong.action_id, "also", "equal utility: lower action_id");
        assert!(strong.confidence >= 0.7 && strong.utility > 0.9);
        let cut = DeductionReport { truncated: true, ..DeductionReport::default() };
        assert!(habit_candidate(&bandit, &room, &approved, &cut).is_none());
    }

    #[test]
    fn the_gate_releases_a_habit_only_when_everything_is_calm() {
        let habit = |confidence: f32| Habit { action_id: "greet".into(), expression_id: 1, utility: 0.9, evidence: 20, confidence };
        let calm = GateSignals { conflict_count: 0, goal_blocked: false, prediction_error: Some(0.1) };
        let thresholds = GateThresholds::default();
        assert_eq!(arbitrate(&calm, Some(habit(0.8)), &thresholds), ArbitrationDecision::Habit { habit: habit(0.8) });

        let reasons = |signals: GateSignals, h: Option<Habit>| match arbitrate(&signals, h, &thresholds) {
            ArbitrationDecision::DeliberatePlan { reasons } => reasons,
            ArbitrationDecision::Habit { .. } => panic!("escalation expected"),
        };
        assert_eq!(reasons(GateSignals { prediction_error: None, ..calm }, Some(habit(1.0))), [EscalationReason::UnknownSurprise]);
        assert_eq!(reasons(GateSignals { conflict_count: 2, ..calm }, Some(habit(0.8))), [EscalationReason::Conflict { count: 2 }]);
        assert_eq!(reasons(GateSignals { goal_blocked: true, ..calm }, Some(habit(0.8))), [EscalationReason::GoalBlocked]);
        assert_eq!(reasons(GateSignals { prediction_error: Some(0.31), ..calm }, Some(habit(0.8))), [EscalationReason::Surprise { prediction_error: 0.31, threshold: 0.3 }]);
        assert_eq!(reasons(calm, None), [EscalationReason::NoHabit]);
        assert_eq!(reasons(calm, Some(habit(0.49))), [EscalationReason::LowHabitConfidence { confidence: 0.49, threshold: 0.5 }]);
        assert_eq!(reasons(GateSignals { conflict_count: 1, goal_blocked: true, prediction_error: Some(0.9) }, None).len(), 4, "every reason is listed");
        for bad in [f32::NEG_INFINITY, -0.1, f32::INFINITY, f32::NAN] {
            assert!(!arbitrate(&GateSignals { prediction_error: Some(bad), ..calm }, Some(habit(0.8)), &thresholds).is_habit());
            assert!(!arbitrate(&calm, Some(habit(bad)), &thresholds).is_habit());
        }
        assert!(!arbitrate(&GateSignals { prediction_error: Some(0.9), ..calm }, Some(habit(0.8)),
            &GateThresholds { max_prediction_error: 1.0, ..thresholds }).is_habit());
        // Not-a-number never passes a threshold.
        assert!(!arbitrate(&GateSignals { prediction_error: Some(f32::NAN), ..calm }, Some(habit(0.8)), &thresholds).is_habit());
        assert!(!arbitrate(&calm, Some(habit(f32::NAN)), &thresholds).is_habit());
        assert!(arbitrate(&GateSignals { prediction_error: Some(0.3), ..calm }, Some(habit(0.5)), &thresholds).is_habit(), "thresholds are inclusive");
    }

    #[test]
    fn signals_and_chains_are_read_from_the_observation() {
        // 1 needs 2 needs failed 3; active 4 blocks 2; 5 is wanted and free.
        let g = graph(
            &[(1, Unknown), (2, Unknown), (3, ObservedFailed), (4, ObservedActive), (5, Unknown), (6, ObservedActive), (7, ObservedActive)],
            &[(1, Requires, 2), (2, Requires, 3), (4, Blocks, 2), (6, Contradicts, 7)],
        );
        let report = deduce(&g);
        let obs = Observation { graph: Some(&g), report: Some(&report), targets: &[1, 5, 1], ..Observation::idle(0.0) };
        assert_eq!(GateSignals::from_observation(&obs, 0.2), GateSignals { conflict_count: 1, goal_blocked: true, prediction_error: Some(0.2) });
        let free = Observation { targets: &[5], ..obs };
        assert!(!GateSignals::from_observation(&free, 0.0).goal_blocked);
        assert_eq!(GateSignals::from_observation(&Observation::idle(0.0), 0.0), GateSignals { conflict_count: 0, goal_blocked: false, prediction_error: Some(0.0) });

        let chains = unblocking_chains(&obs);
        assert_eq!(chains.len(), 1, "one chain per blocked target, each target once");
        let steps = ordered_sub_goals(&chains);
        assert_eq!(steps.iter().map(|s| (s.node, s.kind, s.unblocks, s.depth)).collect::<Vec<_>>(), [
            (3, SubGoalKind::RestorePrerequisite, 2, 2),
            (4, SubGoalKind::ClearBlocker, 2, 2),
        ]);
        assert!(unblocking_chains(&free).is_empty() && unblocking_chains(&Observation::idle(0.0)).is_empty());

        for off in [None, Some(""), Some("0"), Some("no")] {
            assert!(!enabled_from_env_value(off));
        }
        assert!(enabled_from_env_value(Some("true")));
    }
}
