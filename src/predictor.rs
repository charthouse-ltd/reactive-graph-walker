//! Skill-gated structural predictor. A frozen 32-dimensional encoder anchors
//! the wider dynamics space. Translation, ridge and a residual MLP compete
//! on pair-disjoint graph queries against three persistence controls.
//!
//! Around a motor decision the engine records what it expected before acting
//! (a decision snapshot) and, once a verified outcome arrives, the residual
//! between expectation and observation. Only explicit plan mode can steer
//! motor ranking, after both independent skill gates pass.
//!
//! Scope. There are two separate predictors and they must not be confused:
//!
//!   * structural: the structural models are fitted on graph edges and predict
//!     a neighbouring graph embedding. Their MRR says how well the graph's own
//!     structure is predicted. They are conditioned on edge type, not on a
//!     motor action, and are never trained on motor consequences.
//!   * motor: the expectation stored in a decision snapshot is persistence, or
//!     the shrunk mean change observed after that action. A separate action MLP
//!     learns only from verified outcomes.
//!
//! This build makes no claim of action-conditioned ridge skill.
//!
//! This module has no database code. Durable storage is an optional
//! [`TransitionStore`]; without one the ledger lives in memory.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use serde::Serialize;

// ── Named constants. Tuning happens here, with a test. ─────────────────────

#[path = "predictor_action.rs"]
mod action;
#[path = "predictor_eval.rs"]
mod eval;
#[path = "predictor_mlp.rs"]
mod mlp;
use eval::{Edge, Linear, pair};
use mlp::{DynamicsProjection, MAX_D, Query, Vector, unit};

pub const DYNAMICS_DIM: usize = 64;
pub const MLP_MAX_STEPS: usize = 2000;
pub const DEFAULT_EXCLUDED_EDGE_TYPES: &[&str] = &["knn_bootstrap"];

#[derive(Debug, Clone)]
pub struct DynamicsConfig {
    pub excluded_edge_types: Vec<String>,
    pub chrono_pairs: bool,
    pub max_chrono_gap_secs: f64,
    /// PCA width for linear controls and projected MLP ablations.
    pub dynamics_dim: usize,
    /// None selects raw-space dynamics for embeddings wider than MAX_D.
    pub full_space: Option<bool>,
    /// Keep a losing MLP available to as_kind for explicit benchmark ablations.
    pub retain_mlp: bool,
    pub mlp_max_steps: usize,
}
impl Default for DynamicsConfig {
    fn default() -> Self {
        Self {
            excluded_edge_types: DEFAULT_EXCLUDED_EDGE_TYPES
                .iter()
                .copied()
                .chain(["knn_*"])
                .map(str::to_owned)
                .collect(),
            chrono_pairs: false,
            max_chrono_gap_secs: 86_400.,
            dynamics_dim: DYNAMICS_DIM,
            full_space: None,
            retain_mlp: false,
            mlp_max_steps: MLP_MAX_STEPS,
        }
    }
}
impl DynamicsConfig {
    pub fn from_env() -> Self {
        let mut c = Self::default();
        if let Ok(v) = std::env::var("RGW_JEPA_EXCLUDE_EDGES") {
            c.excluded_edge_types = v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
        }
        c.chrono_pairs = std::env::var("RGW_JEPA_CHRONO_PAIRS").as_deref() == Ok("1");
        if let Ok(v) = std::env::var("RGW_JEPA_DYNAMICS_DIM") {
            c.dynamics_dim = v.parse().unwrap_or(DYNAMICS_DIM).clamp(LATENT_DIM, MAX_D);
        }
        c.full_space = match std::env::var("RGW_JEPA_FULL_SPACE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        };
        if let Ok(v) = std::env::var("RGW_JEPA_MLP_MAX_STEPS") {
            c.mlp_max_steps = v.parse().unwrap_or(MLP_MAX_STEPS).min(MLP_MAX_STEPS);
        }
        c
    }
    fn excludes(&self, name: &str) -> bool {
        self.excluded_edge_types
            .iter()
            .any(|e| e == name || (e == "knn_*" && name.starts_with("knn_")))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SplitMode {
    Temporal,
    CanonicalHoldout,
    LeaveOneOut,
}

#[derive(Debug, Clone, Serialize)]
pub struct RelationSkill {
    pub relation: String,
    pub raw_mrr: f32,
    /// Raw, translation, ridge and MLP in that order.
    pub model_hits: [[f32; 2]; 4],
    pub mlp_z_vs_raw: Option<f32>,
    pub queries: usize,
    pub baseline_mrr: f32,
    pub translation_mrr: f32,
    pub ridge_mrr: f32,
    pub mlp_mrr: f32,
    pub predictor_mrr: f32,
    pub hits_at_1: f32,
    pub hits_at_5: f32,
}

/// Width of the latent state.
pub const LATENT_DIM: usize = 32;
/// Decision states kept per snapshot (the current one and two before it).
pub const HISTORY: usize = 3;
/// Version of the encoding rule (projection + path centroid). Bump on change.
pub const ENCODER_VERSION: i32 = 1;
/// Distinct edge types that get their own relation; rarer ones share "other".
pub const MAX_EDGE_TYPES: usize = 16;
/// Directed relations: every edge type forwards and backwards, plus "other".
pub const MAX_RELATIONS: usize = 2 * (MAX_EDGE_TYPES + 1);
/// Hard bounds of the shadow rollout (stack-allocated beam).
pub const MAX_BEAM: usize = 8;
pub const MAX_HORIZON: usize = 8;
/// Shadow rollout defaults.
pub const ROLLOUT_HORIZON: usize = 3;
pub const ROLLOUT_BEAM: usize = 3;
pub const ROLLOUT_DISCOUNT: f32 = 0.85;

#[cfg(test)]
const FEATURES_MAX: usize = LATENT_DIM + MAX_RELATIONS + 1;
/// Embeddings sampled to fit the projection, and power iterations run on them.
const PCA_SAMPLE_CAP: usize = 2048;

const PCA_SEED: u64 = 0x5EED_1A7E_17_u64;
/// Ridge strength relative to the mean diagonal of the normal matrix.
const RIDGE_RELATIVE_LAMBDA: f64 = 0.1;
/// Pseudo-count pulling a relation's displacement towards zero (the copy model).
const TRANSLATION_SHRINK: f64 = 2.0;
/// Leave-one-edge-out evaluation bounds.
const RANK_CANDIDATE_CAP: usize = 2048;
/// Self-gate: below these there is not enough evidence to claim anything.
pub const GATE_MIN_NODES: usize = 8;
pub const GATE_MIN_QUERIES: usize = 20;
/// Self-gate: the predictor's MRR must exceed every control by this factor,
/// and the mean per-edge gain over each must exceed this many standard errors.
pub const GATE_RELATIVE_MARGIN: f32 = 1.10;
pub const GATE_Z: f32 = 3.0;
/// Path centroid: most recent distinct nodes, geometric recency weights.
const CENTROID_NODES: usize = 8;
const CENTROID_DECAY: f32 = 0.8;
/// Action-conditioned mean residual: pseudo-count and minimum evidence.
const ACTION_SHRINK: f64 = 20.0;
pub const ACTION_MIN_TRANSITIONS: u32 = 20;
/// Evidence window: the most recent executed decisions (sent, observed or
/// ready), by decision time. Statistics are computed from exactly this window,
/// in this order, so a restart reproduces them.
pub const LEDGER_CAP: usize = 2048;
/// Decisions that were never executed (proposed or excluded) are kept in a
/// window of their own, so they cannot push executed samples out.
pub const PENDING_CAP: usize = 512;
const RESIDUAL_CAP: usize = 256;
const CALIBRATION_MIN: usize = 8;
/// A proposal approved later than this no longer matches its snapshot.
pub const STALE_SECS: f64 = 900.0;
/// Outcome resolutions (embedding inference) allowed in flight at once.
const MAX_IN_FLIGHT: usize = 8;

pub type Latent = [f32; LATENT_DIM];

// ── Small numeric helpers ──────────────────────────────────────────────────

// Reductions accumulate in f64: squares and products of large finite f32
// values would otherwise overflow to infinity.

fn dot64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| *x as f64 * *y as f64).sum()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot64(a, b) as f32
}

fn norm(a: &[f32]) -> f32 {
    dot64(a, a).sqrt() as f32
}

/// Cosine similarity; 0 when either vector has no length.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let d = (dot64(a, a) * dot64(b, b)).sqrt();
    if d <= 1e-12 || !d.is_finite() { 0.0 } else { (dot64(a, b) / d) as f32 }
}

fn l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = *x as f64 - *y as f64;
            d * d
        })
        .sum::<f64>()
        .sqrt() as f32
}

/// Unix seconds, at the microsecond resolution the sidecar table stores, so a
/// timestamp read back after a restart is the same number.
fn now_secs() -> f64 {
    let micros = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as u64)
        .unwrap_or(0);
    micros as f64 / 1e6
}

fn micros(seconds: f64) -> u64 {
    if seconds.is_finite() && seconds > 0.0 { (seconds * 1e6).round() as u64 } else { 0 }
}

/// Deterministic generator for the projection's starting basis.
struct SplitMix(u64);

impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [-1, 1).
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

// ── Mode ───────────────────────────────────────────────────────────────────

/// `RGW_JEPA_MODE`. Unset, empty and unknown values are `Off`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum JepaMode {
    /// No fitting, no queries, no writes, no snapshots.
    Off,
    /// Fit, predict and record. Changes no decision.
    Observe,
    /// Allow planning after the applicable skill gates pass.
    Plan,
}

impl JepaMode {
    pub fn from_env_value(v: Option<&str>) -> JepaMode {
        match v.unwrap_or("").trim().to_ascii_lowercase().as_str() {
            "plan" => JepaMode::Plan,
            "observe" => JepaMode::Observe,
            "off" | "" => JepaMode::Off,
            other => {
                tracing::warn!("[jepa] unknown RGW_JEPA_MODE={:?}; using off (valid: off|observe|plan)", other);
                JepaMode::Off
            }
        }
    }

    pub fn effective(self, skilled: bool) -> Self {
        if self == Self::Plan && !skilled { Self::Observe } else { self }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            JepaMode::Off => "off",
            JepaMode::Plan => "plan",
            JepaMode::Observe => "observe",
        }
    }
}

// ── Projection: centred PCA to LATENT_DIM ──────────────────────────────────

/// Frozen linear encoder: `z = basis · (embedding − mean)`.
///
/// Embeddings share a large mean component, so "predict the mean" looks good
/// on raw vectors; centring removes it. Rank cannot exceed `nodes − 1`, so on
/// tiny graphs the trailing basis rows are zero.
#[derive(Debug, Clone)]
pub struct Projection {
    dim: usize,
    rank: usize,
    revision: i64,
    fitted_nodes: usize,
    mean: Vec<f32>,
    /// `LATENT_DIM × dim`, row-major, orthonormal rows (or zero rows).
    basis: Vec<f32>,
}

impl Projection {
    /// Fit on a set of same-width finite embeddings. `None` when there are
    /// fewer than two, or any is malformed.
    pub fn fit(embeddings: &[&[f32]], revision: i64) -> Option<Projection> {
        let n = embeddings.len();
        if n < 2 {
            return None;
        }
        let dim = embeddings[0].len();
        if dim == 0 || embeddings.iter().any(|e| e.len() != dim || e.iter().any(|v| !v.is_finite())) {
            return None;
        }

        let mut mean64 = vec![0.0f64; dim];
        for e in embeddings {
            for d in 0..dim {
                mean64[d] += e[d] as f64;
            }
        }
        let mean: Vec<f32> = mean64.iter().map(|s| (*s / n as f64) as f32).collect();

        let DynamicsProjection { basis, rank } = DynamicsProjection::fit(embeddings, &mean, LATENT_DIM, &[]);
        if rank == 0 { return None; }
        Some(Projection { dim, rank, revision, fitted_nodes: n, mean, basis })
    }

    /// Rebuild a stored projection. `None` when it is malformed, so a corrupt
    /// checkpoint falls back to a fresh fit.
    pub fn from_parts(
        dim: usize,
        rank: usize,
        revision: i64,
        fitted_nodes: usize,
        mean: Vec<f32>,
        basis: Vec<f32>,
    ) -> Option<Projection> {
        let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
        if dim == 0
            || rank == 0
            || rank > dim
            || rank > LATENT_DIM
            || mean.len() != dim
            || basis.len() != LATENT_DIM * dim
            || !finite(&mean)
            || !finite(&basis)
        {
            return None;
        }
        // Every row is a unit vector or all zero, and the declared rank is the
        // number of unit rows: an all-zero basis cannot claim a positive rank.
        let mut unit_rows = 0;
        for j in 0..LATENT_DIM {
            let row = &basis[j * dim..(j + 1) * dim];
            let length = dot64(row, row).sqrt();
            if (length - 1.0).abs() <= 1e-2 {
                unit_rows += 1;
            } else if length > 1e-6 {
                return None;
            }
        }
        if unit_rows != rank {
            return None;
        }
        Some(Projection { dim, rank, revision, fitted_nodes, mean, basis })
    }

    /// Identity derived from the encoder's content (width, mean and basis),
    /// so two different fits never share a revision and the same fit always
    /// has the same one. Positive.
    pub fn fingerprint(&self) -> i64 {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        let mut eat = |bytes: &[u8]| {
            for b in bytes {
                h ^= *b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        };
        eat(&(self.dim as u64).to_le_bytes());
        eat(&(self.rank as u64).to_le_bytes());
        for v in self.mean.iter().chain(self.basis.iter()) {
            eat(&v.to_bits().to_le_bytes());
        }
        ((h >> 1) as i64).max(1)
    }

    /// The same projection, identified by its content.
    pub fn with_content_revision(mut self) -> Projection {
        self.revision = self.fingerprint();
        self
    }

    /// `None` for an embedding of the wrong width or with non-finite values,
    /// and when the latent itself would not be finite.
    pub fn project(&self, embedding: &[f32]) -> Option<Latent> {
        if embedding.len() != self.dim || embedding.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut z = [0.0f32; LATENT_DIM];
        for (j, out) in z.iter_mut().enumerate() {
            let row = &self.basis[j * self.dim..(j + 1) * self.dim];
            let mut acc = 0.0f64;
            for d in 0..self.dim {
                acc += (embedding[d] as f64 - self.mean[d] as f64) * row[d] as f64;
            }
            let value = acc as f32;
            if !value.is_finite() {
                return None;
            }
            *out = value;
        }
        Some(z)
    }

    pub fn dim(&self) -> usize { self.dim }
    pub fn rank(&self) -> usize { self.rank }
    pub fn revision(&self) -> i64 { self.revision }
    pub fn fitted_nodes(&self) -> usize { self.fitted_nodes }
    pub fn mean(&self) -> &[f32] { &self.mean }
    pub fn basis(&self) -> &[f32] { &self.basis }
}

// ── Model ──────────────────────────────────────────────────────────────────

/// A graph node as the predictor sees it.
#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct NodeInput {
    pub created_at: Option<f64>,
    pub id: i32,
    pub domain: String,
    pub embedding: Vec<f32>,
}

/// A graph edge as the predictor sees it.
#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct EdgeInput {
    pub weight: Option<f32>,
    pub created_at: Option<f64>,
    #[serde(alias = "src")]
    pub source: i32,
    #[serde(alias = "dst")]
    pub target: i32,
    pub edge_type: String,
}

/// Rung of the predictor ladder in use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    /// No skill shown: the next embedding is assumed equal to the current one.
    Copy,
    /// One displacement vector per directed relation.
    Translation,
    /// Ridge regression of the displacement on state and relation.
    Ridge,
    ResidualMlp,
    FullSpaceResidualMlp,
}

/// Held-out evidence for (or against) the predictor on one graph.
#[derive(Debug, Clone, Serialize)]
pub struct Skill {
    pub excluded_edges: usize,
    pub split_mode: SplitMode,
    pub dynamics_dim: usize,
    pub mlp_mrr: f32,
    pub mlp_effective_rank: f32,
    pub mlp_dim: usize,
    pub mlp_steps: usize,
    pub mlp_z_vs_raw: Option<f32>,
    pub eval_cutoff_ts: Option<f64>,
    pub per_relation: Vec<RelationSkill>,
    pub hits_at_1: f32,
    pub hits_at_5: f32,
    pub nodes: usize,
    pub edges: usize,
    pub relations: usize,
    /// Ranking queries evaluated.
    pub queries: usize,
    /// Held-out edges actually evaluated (a deterministic sample of `edges`),
    /// and the candidate nodes each target was ranked among.
    pub evaluated_edges: usize,
    pub ranked_candidates: usize,
    /// The strongest of the three controls below.
    pub baseline_mrr: f32,
    pub baseline_mrr_raw_cosine: f32,
    pub baseline_mrr_latent_cosine: f32,
    /// Persistence ranked by the predictors' own metric: nearest latent by L2
    /// with no displacement. A predictor that learned nothing scores exactly this.
    pub baseline_mrr_latent_l2: f32,
    pub translation_mrr: f32,
    pub ridge_mrr: f32,
    /// MRR of the selected challenger.
    pub predictor_mrr: f32,
    pub candidate: ModelKind,
    /// Mean reciprocal-rank gain per held-out edge over the control it beats
    /// by the least, and the standard error of that gain.
    pub mean_rr_gain: f32,
    pub gain_stderr: f32,
    pub skilled: bool,
    pub reason: &'static str,
}

impl Skill {
    fn none(nodes: usize, edges: usize, relations: usize, reason: &'static str) -> Skill {
        Skill {
            excluded_edges: 0,
            split_mode: SplitMode::LeaveOneOut,
            dynamics_dim: DYNAMICS_DIM,
            mlp_mrr: 0.,
            mlp_effective_rank: 0.,
            mlp_dim: 0,
            mlp_steps: 0,
            mlp_z_vs_raw: None,
            eval_cutoff_ts: None,
            per_relation: Vec::new(),
            hits_at_1: 0.,
            hits_at_5: 0.,
            nodes,
            edges,
            relations,
            queries: 0,
            evaluated_edges: 0,
            ranked_candidates: 0,
            baseline_mrr: 0.0,
            baseline_mrr_raw_cosine: 0.0,
            baseline_mrr_latent_cosine: 0.0,
            baseline_mrr_latent_l2: 0.0,
            translation_mrr: 0.0,
            ridge_mrr: 0.0,
            predictor_mrr: 0.0,
            candidate: ModelKind::Copy,
            mean_rr_gain: 0.0,
            gain_stderr: 0.0,
            skilled: false,
            reason,
        }
    }
}

/// Result of a shadow rollout.
#[derive(Debug, Clone, Copy)]
pub struct Rollout {
    /// Directed relation of the first step of the best trajectory.
    pub first_relation: usize,
    /// Discounted goal alignment summed over the horizon.
    pub score: f32,
    pub end: Latent,
    pub evaluations: u32,
}

/// Per-walk surprise: mean over the hops whose endpoints are both known.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct WalkSurprise {
    pub hops: usize,
    /// Control: cosine distance between consecutive nodes.
    pub control: f32,
    /// Cosine distance between the predicted and the actual next node.
    /// `None` while the model is gated.
    pub predicted: Option<f32>,
}

/// An immutable fitted model. Published behind an `Arc`; never mutated.
#[derive(Debug, Clone)]
pub struct Model {
    projection: Option<Projection>,
    ids: Vec<i32>,
    latents: Vec<Latent>,
    index: HashMap<i32, usize>,
    domain_centroids: HashMap<String, Latent>,
    edge_types: Vec<String>,
    /// Directed relation of a hop `(from, to)`.
    pairs: HashMap<(i32, i32), u16>,
    neighbors: HashMap<i32, Vec<i32>>,
    trained_relations: BTreeSet<usize>,
    relations: usize,
    dynamics: Vec<Vector>,
    linear: Linear,
    mlp: Option<mlp::ResidualMlp>,
    raw_units: Vec<Vec<f32>>,
    kind: ModelKind,
    skill: Skill,
    fit_micros: u64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct PlannedHop {
    pub relation: String,
    pub node_id: i32,
    pub snippet: String,
    pub uncertainty: f32,
    pub contradiction: bool,
}

#[derive(Serialize)]
pub(crate) struct PlanWeights {
    goal: f32,
    surprise: f32,
    novelty: f32,
    contradiction: f32,
}

pub(crate) const PLAN_WEIGHTS: PlanWeights = PlanWeights {
    goal: 0.5, surprise: 0.15, novelty: 0.1, contradiction: 0.25,
};

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct Energy {
    pub goal_alignment: f32,
    pub mean_uncertainty: f32,
    pub novelty_bonus: f32,
    pub contradiction_penalty: f32,
    pub total: f32,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct PlannedTrajectory {
    pub hops: Vec<PlannedHop>,
    pub energy: Energy,
}

impl Model {
    /// Seed a bounded, deterministic neighbourhood at both ends. The scoped
    /// reasoning reader rechecks visibility before any hop can use these IDs.
    pub fn plan_seeds(&self, start: i32, goal: i32) -> Vec<i32> {
        let mut ids = vec![start];
        if start != goal { ids.push(goal); }
        for i in 0..48 {
            let Some(id) = ids.get(i) else { break };
            if let Some(neighbors) = self.neighbors.get(id) {
                for &next in neighbors.iter().take(16) {
                    if !ids.contains(&next) { ids.push(next); }
                    if ids.len() == 48 { return ids; }
                }
            }
        }
        ids
    }

    fn planning_vector(&self, id: i32) -> Option<&[f32]> {
        let i = *self.index.get(&id)?;
        Some(if self.kind == ModelKind::FullSpaceResidualMlp {
            &self.raw_units[i]
        } else {
            &self.latents[i]
        })
    }

    /// Keep predictions continuous. Nearest visible neighbours ground the
    /// explanation and proof checks, never replace the model's next state.
    pub fn plan_trajectory(
        &self, start: i32, goal: i32, horizon: usize, beam_width: usize,
        allowed: Option<&[String]>, graph: &crate::reasoning::ReasoningGraph,
    ) -> Vec<PlannedTrajectory> {
        if !self.skill.skilled || self.kind == ModelKind::Copy || self.kind != self.skill.candidate {
            return vec![];
        }
        let report = crate::reasoning::evaluate_graph(graph);
        if report.error.is_some() || report.truncated || report.node(start).is_none() || report.node(goal).is_none() {
            return vec![];
        }
        let (Some(initial), Some(target)) = (self.planning_vector(start), self.planning_vector(goal)) else {
            return vec![];
        };
        let full = self.kind == ModelKind::FullSpaceResidualMlp;
        let similarity = |x: &[f32], y: &[f32]| {
            (if full { mlp::inner(x, y) } else { cosine(x, y) }).clamp(-1., 1.)
        };
        let candidates: Vec<_> = self.plan_seeds(start, goal).into_iter().filter_map(|id| {
            let node = graph.nodes.iter().find(|n| n.id == id)?;
            Some((node, self.planning_vector(id)?, report.contradicts_step(id)))
        }).collect();
        let relations: Vec<_> = self.trained_relations.iter().copied()
            .filter(|&r| allowed.is_none_or(|a| a.contains(&self.relation_name(r)))).collect();
        if relations.is_empty() { return vec![]; }
        let horizon = horizon.clamp(1, 5);
        let width = beam_width.clamp(1, 5);
        // Share the forward-pass budget evenly across depths and parents.
        // Rotate the frequency-ordered list so later types also get a turn.
        let budget = if full { 48 } else { 160 };
        let mut frontier = vec![(initial.to_vec(), PlannedTrajectory::default())];
        let mut remaining = budget;
        for depth in 0..horizon {
            let mut next = Vec::new();
            let quota = (remaining / (horizon - depth) / frontier.len()).min(relations.len());
            for (parent, (state, path)) in frontier.iter().enumerate() {
                for offset in 0..quota {
                    let r = relations[((parent + depth) * quota + offset) % relations.len()];
                    remaining -= 1;
                    let z = if full {
                        self.mlp.as_ref().unwrap().predict_unit(state, r)
                    } else {
                        self.predict(state.as_slice().try_into().unwrap(), r).to_vec()
                    };
                    if !z.iter().all(|v| v.is_finite()) { continue; }
                    let Some((node, confidence, contradiction)) = candidates.iter()
                        .map(|&(n, v, c)| (n, similarity(&z, v), c))
                        .max_by(|a, b| a.1.total_cmp(&b.1)) else { continue };
                    let mut child = path.clone();
                    let uncertainty = (1. - confidence) * 0.5;
                    child.hops.push(PlannedHop {
                        relation: self.relation_name(r), node_id: node.id,
                        snippet: node.label.chars().take(120).collect(), uncertainty, contradiction,
                    });
                    let e = &mut child.energy;
                    e.goal_alignment = similarity(&z, target);
                    e.mean_uncertainty += (uncertainty - e.mean_uncertainty) / (depth + 1) as f32;
                    e.novelty_bonus = (1. - similarity(&z, initial)) * 0.5;
                    e.contradiction_penalty = e.contradiction_penalty.max(f32::from(contradiction));
                    let w = &PLAN_WEIGHTS;
                    e.total = w.goal * e.goal_alignment - w.surprise * e.mean_uncertainty
                        + w.novelty * e.novelty_bonus - w.contradiction * e.contradiction_penalty;
                    next.push((z, child));
                }
            }
            if next.is_empty() { return vec![]; }
            next.sort_by(|a, b| b.1.energy.total.total_cmp(&a.1.energy.total));
            next.truncate(width);
            frontier = next;
        }
        frontier.into_iter().map(|(_, path)| path).collect()
    }
}

/// In-place Cholesky of a symmetric `p × p` matrix; the lower triangle becomes
/// `L`. False when the matrix is not positive definite.
fn cholesky(a: &mut [f64], p: usize) -> bool {
    for i in 0..p {
        for j in 0..=i {
            let mut sum = a[i * p + j];
            for k in 0..j {
                sum -= a[i * p + k] * a[j * p + k];
            }
            if i == j {
                if !(sum > 0.0) || !sum.is_finite() {
                    return false;
                }
                a[i * p + i] = sum.sqrt();
            } else {
                a[i * p + j] = sum / a[j * p + j];
            }
        }
    }
    true
}

/// Solve `L Lᵀ x = b` in place.
fn cholesky_solve(l: &[f64], p: usize, b: &mut [f64]) {
    for i in 0..p {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * p + k] * b[k];
        }
        b[i] = sum / l[i * p + i];
    }
    for i in (0..p).rev() {
        let mut sum = b[i];
        for k in i + 1..p {
            sum -= l[k * p + i] * b[k];
        }
        b[i] = sum / l[i * p + i];
    }
}

impl Model {
    /// A model that knows nothing and predicts nothing.
    pub fn empty() -> Model {
        Model {
            projection: None,
            ids: Vec::new(),
            latents: Vec::new(),
            index: HashMap::new(),
            domain_centroids: HashMap::new(),
            edge_types: Vec::new(),
            pairs: HashMap::new(),
            neighbors: HashMap::new(),
            trained_relations: BTreeSet::new(),
            relations: 0,
            dynamics: Vec::new(),
            linear: Linear::default(),
            mlp: None,
            raw_units: vec![],
            kind: ModelKind::Copy,
            skill: Skill::none(0, 0, 0, "not_fitted"),
            fit_micros: 0,
        }
    }

    /// Fit from a graph. `projection`, when given and compatible, is reused so
    /// latents stay comparable across restarts; otherwise a new one is fitted.
    /// Always returns a model: without enough data it is gated to `Copy`.
    pub fn fit(nodes: &[NodeInput], edges: &[EdgeInput], projection: Option<Projection>) -> Model {
        Self::fit_with_config(nodes, edges, projection, &DynamicsConfig::default())
    }

    pub fn fit_with_config(nodes: &[NodeInput], edges: &[EdgeInput], projection: Option<Projection>, config: &DynamicsConfig) -> Model {
        let started = std::time::Instant::now();
        let mut filtered: Vec<_> = edges.iter().filter(|e| !config.excludes(&e.edge_type)).collect();
        let excluded = edges.len() - filtered.len();

        // Nodes with a usable embedding, first occurrence of each id. A stored
        // projection of another width cannot encode this graph: refit.
        let dim = nodes.iter().find(|n| !n.embedding.is_empty()).map(|n| n.embedding.len()).unwrap_or(0);
        let projection = projection.filter(|p| p.dim() == dim);
        let mut seen: HashSet<i32> = HashSet::new();
        let valid: Vec<&NodeInput> = nodes
            .iter()
            .filter(|n| n.embedding.len() == dim && dim > 0 && n.embedding.iter().all(|v| v.is_finite()))
            .filter(|n| seen.insert(n.id))
            .collect();
        let refs: Vec<&[f32]> = valid.iter().map(|n| n.embedding.as_slice()).collect();

        let projection = match projection {
            Some(p) => Some(p),
            None => Projection::fit(&refs, 0).map(Projection::with_content_revision),
        };
        let Some(projection) = projection else {
            let mut model = Model::empty();
            model.skill = Skill::none(valid.len(), edges.len(), 0, "insufficient_data");
            model.skill.excluded_edges = excluded;
            model.skill.dynamics_dim = config.dynamics_dim.clamp(LATENT_DIM, MAX_D);
            return model;
        };

        let mut ids = Vec::with_capacity(valid.len());
        let mut latents: Vec<Latent> = Vec::with_capacity(valid.len());
        let mut index = HashMap::with_capacity(valid.len());
        let mut raw: Vec<&[f32]> = Vec::with_capacity(valid.len());
        let mut domain_sums: HashMap<&str, ([f64; LATENT_DIM], u32)> = HashMap::new();
        for n in &valid {
            let Some(z) = projection.project(&n.embedding) else { continue };
            index.insert(n.id, ids.len());
            ids.push(n.id);
            latents.push(z);
            raw.push(n.embedding.as_slice());
            if !n.domain.is_empty() {
                let entry = domain_sums.entry(n.domain.as_str()).or_insert(([0.0; LATENT_DIM], 0));
                for d in 0..LATENT_DIM {
                    entry.0[d] += z[d] as f64;
                }
                entry.1 += 1;
            }
        }
        let domain_centroids: HashMap<String, Latent> = domain_sums
            .into_iter()
            .map(|(domain, (sum, count))| {
                let mut c = [0.0f32; LATENT_DIM];
                for d in 0..LATENT_DIM {
                    c[d] = (sum[d] / count as f64) as f32;
                }
                (domain.to_string(), c)
            })
            .collect();

        let chrono = eval::chronological(&valid, &index, config);
        filtered.extend(&chrono);
        let edges = filtered.as_slice();
        // Edge types by frequency; the tail shares one "other" slot.
        let mut type_counts: HashMap<&str, usize> = HashMap::new();
        for e in edges {
            *type_counts.entry(e.edge_type.as_str()).or_insert(0) += 1;
        }
        let mut ordered: Vec<(&str, usize)> = type_counts.into_iter().collect();
        ordered.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let overflow = ordered.len() > MAX_EDGE_TYPES;
        let mut edge_types: Vec<String> =
            ordered.iter().take(MAX_EDGE_TYPES).map(|(t, _)| t.to_string()).collect();
        let slot_of: HashMap<&str, usize> =
            ordered.iter().take(MAX_EDGE_TYPES).enumerate().map(|(i, (t, _))| (*t, i)).collect();
        if overflow {
            edge_types.push("other".to_string());
        }
        let other_slot = edge_types.len().saturating_sub(1);
        let relations = 2 * edge_types.len();

        // Usable edges as (source index, target index, type slot), deduplicated.
        let mut triples: Vec<Edge> = Vec::new();
        let mut seen_triples: HashSet<(usize, usize, usize)> = HashSet::new();
        let mut pairs: HashMap<(i32, i32), u16> = HashMap::new();
        for e in edges {
            let (Some(&s), Some(&t)) = (index.get(&e.source), index.get(&e.target)) else { continue };
            if s == t {
                continue;
            }
            let slot = slot_of.get(e.edge_type.as_str()).copied().unwrap_or(other_slot);
            if !seen_triples.insert((s, t, slot)) {
                continue;
            }
            triples.push(Edge::new(s, t, slot, e));
            pairs.entry((e.source, e.target)).or_insert((2 * slot) as u16);
            pairs.entry((e.target, e.source)).or_insert((2 * slot + 1) as u16);
        }

        let mut neighbors = HashMap::<i32, Vec<i32>>::new();
        for &(from, to) in pairs.keys() {
            neighbors.entry(from).or_default().push(to);
        }
        for list in neighbors.values_mut() {
            list.sort_unstable();
            list.truncate(16);
        }
        let mut model = Model {
            neighbors,
            trained_relations: BTreeSet::new(),
            projection: Some(projection),
            ids,
            latents,
            index,
            domain_centroids,
            edge_types,
            pairs,
            relations,
            dynamics: Vec::new(),
            linear: Linear::default(),
            mlp: None,
            raw_units: vec![],
            kind: ModelKind::Copy,
            skill: Skill::none(0, 0, 0, "insufficient_data"),
            fit_micros: 0,
        };
        model.train(&triples, &raw, config);
        model.skill.excluded_edges = excluded;
        model.fit_micros = started.elapsed().as_micros() as u64;
        model
    }

    pub(crate) fn add_excluded_edges(&mut self, count: usize) {
        self.skill.excluded_edges += count;
    }

    /// One prediction step: the expected next latent after following
    /// `relation` from `z`. `Copy` (gated) returns `z`.
    #[inline]
    pub fn predict(&self, z: &Latent, relation: usize) -> Latent {
        if relation >= self.relations {
            return *z;
        }
        let out = if self.kind == ModelKind::FullSpaceResidualMlp {
            let p = self.projection.as_ref().unwrap();
            let mut x = p.mean.clone();
            for (&a, row) in z.iter().zip(p.basis.chunks_exact(p.dim)) {
                for (v, q) in x.iter_mut().zip(row) {
                    *v += a * q;
                }
            }
            p.project(&self.mlp.as_ref().unwrap().predict_unit(&mlp::normalize(&x), relation))
                .unwrap_or(*z)
        } else if self.kind == ModelKind::ResidualMlp {
            let mut lifted = [0.; MAX_D];
            lifted[..LATENT_DIM].copy_from_slice(z);
            let next = self.predict_full(&lifted, relation);
            let mut out = [0.; LATENT_DIM];
            out.copy_from_slice(&next[..LATENT_DIM]);
            out
        } else {
            // Zero-lift and slice a linear map by evaluating its leading block.
            self.linear.predict(z, relation, self.skill.dynamics_dim, self.kind)
        };
        // An overflowing prediction is not a prediction: fall back to persistence.
        if out.iter().any(|v| !v.is_finite()) {
            return *z;
        }
        out
    }

    /// Bounded beam rollout towards `goal`: every directed relation is tried
    /// at each step, the `beam` best partial trajectories survive. Shadow
    /// only: the result is recorded, never acted on.
    /// `None` while the model is gated.
    pub fn rollout(&self, start: &Latent, goal: &Latent, horizon: usize, beam: usize) -> Option<Rollout> {
        if self.kind == ModelKind::Copy || self.relations == 0 {
            return None;
        }
        self.beam_search(
            *start,
            horizon,
            beam,
            |x, r| self.predict(x, r),
            |x| cosine(x, goal),
            |x| Some(*x),
        )
    }

    /// One raw-space step for the full-width model.
    pub fn predict_from_node(&self, id: i32, relation: usize) -> Option<Vec<f32>> {
        if self.kind != ModelKind::FullSpaceResidualMlp || relation >= self.relations {
            return None;
        }
        Some(
            self.mlp
                .as_ref()?
                .predict_unit(&self.raw_units[*self.index.get(&id)?], relation),
        )
    }

    /// Keep every intermediate state and the goal in raw space until returning the endpoint.
    pub fn rollout_from_node(&self, start: i32, goal: i32, horizon: usize, beam: usize) -> Option<Rollout> {
        if self.kind != ModelKind::FullSpaceResidualMlp {
            return self.rollout(&self.latent(start)?, &self.latent(goal)?, horizon, beam);
        }
        let net = self.mlp.as_ref()?;
        let target = &self.raw_units[*self.index.get(&goal)?];
        self.beam_search(
            self.raw_units[*self.index.get(&start)?].clone(),
            horizon,
            beam,
            |x, r| net.predict_unit(x, r),
            |x| dot(x, target),
            |x| self.project(x),
        )
    }

    fn beam_search<T: Clone>(
        &self,
        start: T,
        horizon: usize,
        beam: usize,
        step: impl Fn(&T, usize) -> T,
        similarity: impl Fn(&T) -> f32,
        project: impl Fn(&T) -> Option<Latent>,
    ) -> Option<Rollout> {
        #[derive(Clone)]
        struct Item<T> {
            z: T,
            score: f32,
            first: usize,
        }
        let horizon = horizon.clamp(1, MAX_HORIZON);
        let beam = beam.clamp(1, MAX_BEAM);
        let blank = Item {
            z: start,
            score: 0.0,
            first: usize::MAX,
        };
        let mut frontier = std::array::from_fn::<_, MAX_BEAM, _>(|_| blank.clone());
        let mut width = 1;
        let mut evaluations = 0u32;
        let mut discount = 1.0f32;
        for _ in 0..horizon {
            let mut next = std::array::from_fn::<_, MAX_BEAM, _>(|_| blank.clone());
            let mut next_width = 0;
            for item in frontier.iter().take(width) {
                for relation in 0..self.relations {
                    let z = step(&item.z, relation);
                    evaluations += 1;
                    let candidate = Item {
                        score: item.score + discount * similarity(&z),
                        z,
                        first: if item.first == usize::MAX { relation } else { item.first },
                    };
                    if next_width < beam {
                        next[next_width] = candidate;
                        next_width += 1;
                    } else {
                        let mut worst = 0;
                        for i in 1..next_width {
                            if next[i].score < next[worst].score {
                                worst = i;
                            }
                        }
                        if candidate.score > next[worst].score {
                            next[worst] = candidate;
                        }
                    }
                }
            }
            frontier = next;
            width = next_width;
            discount *= ROLLOUT_DISCOUNT;
        }
        let mut best = &frontier[0];
        for item in frontier.iter().take(width).skip(1) {
            if item.score > best.score {
                best = item;
            }
        }
        Some(Rollout {
            first_relation: best.first,
            score: best.score,
            end: project(&best.z)?,
            evaluations,
        })
    }

    /// Surprise of a walk, hop by hop. `None` when no hop has both ends known.
    pub fn walk_surprise(&self, path: &[i32]) -> Option<WalkSurprise> {
        let (mut hops, mut control, mut predicted) = (0usize, 0.0f32, 0.0f32);
        for w in path.windows(2) {
            let (Some(&a), Some(&b)) = (self.index.get(&w[0]), self.index.get(&w[1])) else {
                continue;
            };
            if a == b {
                continue;
            }
            let (za, zb): (&[f32], &[f32]) = if self.kind == ModelKind::FullSpaceResidualMlp {
                (&self.raw_units[a], &self.raw_units[b])
            } else if self.dynamics.is_empty() {
                (&self.latents[a], &self.latents[b])
            } else {
                let d = self.skill.dynamics_dim;
                (&self.dynamics[a][..d], &self.dynamics[b][..d])
            };
            let distance = 1.0 - cosine(za, zb);
            control += distance;
            predicted += match self.pairs.get(&(w[0], w[1])) {
                Some(&relation) if self.kind == ModelKind::FullSpaceResidualMlp => {
                    1. - cosine(&self.mlp.as_ref()?.predict_unit(za, relation as usize), zb)
                }
                Some(&relation) if self.kind != ModelKind::Copy => {
                    1.0 - cosine(&self.predict_full(&self.dynamics[a], relation as usize)[..zb.len()], zb)
                }
                _ => distance,
            };
            hops += 1;
        }
        if hops == 0 {
            return None;
        }
        Some(WalkSurprise {
            hops,
            control: control / hops as f32,
            predicted: (self.kind != ModelKind::Copy).then(|| predicted / hops as f32),
        })
    }

    /// Latent state of a walk: recency-weighted centroid of its most recent
    /// distinct known nodes. `None` when it visited no known node.
    pub fn encode_path(&self, path: &[i32]) -> Option<Latent> {
        let mut seen = [0i32; CENTROID_NODES];
        let mut used = 0;
        let mut acc = [0.0f32; LATENT_DIM];
        let (mut weight, mut total) = (1.0f32, 0.0f32);
        for &id in path.iter().rev() {
            if used == CENTROID_NODES {
                break;
            }
            if seen[..used].contains(&id) {
                continue;
            }
            let Some(&i) = self.index.get(&id) else { continue };
            seen[used] = id;
            used += 1;
            for d in 0..LATENT_DIM {
                acc[d] += weight * self.latents[i][d];
            }
            total += weight;
            weight *= CENTROID_DECAY;
        }
        if used == 0 {
            return None;
        }
        for v in acc.iter_mut() {
            *v /= total;
        }
        Some(acc)
    }

    /// Project a raw embedding with this model's encoder.
    pub fn project(&self, embedding: &[f32]) -> Option<Latent> {
        self.projection.as_ref().and_then(|p| p.project(embedding))
    }

    pub fn domain_centroid(&self, domain: &str) -> Option<Latent> {
        self.domain_centroids.get(domain).copied()
    }

    pub fn latent(&self, node_id: i32) -> Option<Latent> {
        self.index.get(&node_id).map(|&i| self.latents[i])
    }

    /// Directed relation a hop `from → to` follows, if the edge was known at fit time.
    pub fn relation_of(&self, from: i32, to: i32) -> Option<usize> {
        self.pairs.get(&(from, to)).map(|&r| r as usize)
    }

    /// Readable name of a directed relation (`type` forwards, `type~` backwards).
    pub fn relation_name(&self, relation: usize) -> String {
        match self.edge_types.get(relation / 2) {
            Some(name) if relation % 2 == 0 => name.clone(),
            Some(name) => format!("{name}~"),
            None => String::new(),
        }
    }

    /// The directed relation with this readable name (`type`, or `type~`
    /// against the edge), if the model was fitted with it.
    pub fn relation_named(&self, name: &str) -> Option<usize> {
        (!name.is_empty()).then(|| (0..self.relations).find(|relation| self.relation_name(*relation) == name)).flatten()
    }

    /// The same weights on another rung of the ladder, for benchmarks and
    /// ablations. A losing MLP is available only with `retain_mlp` enabled.
    pub fn as_kind(&self, kind: ModelKind) -> Option<Model> {
        let available = match kind {
            ModelKind::Copy => true,
            ModelKind::Translation => self.skill.skilled && self.kind != ModelKind::Copy,
            ModelKind::Ridge => self.kind != ModelKind::Copy && !self.linear.ridge.is_empty(),
            ModelKind::ResidualMlp => self.mlp.is_some() && self.raw_units.is_empty(),
            ModelKind::FullSpaceResidualMlp => self.mlp.is_some() && !self.raw_units.is_empty(),
        };
        available.then(|| Model { kind, ..self.clone() })
    }

    pub fn projection(&self) -> Option<&Projection> { self.projection.as_ref() }
    pub fn is_fitted(&self) -> bool { self.projection.is_some() }
    /// Revision of the encoder; 0 while unfitted.
    pub fn revision(&self) -> i64 { self.projection.as_ref().map(|p| p.revision()).unwrap_or(0) }
    pub fn kind(&self) -> ModelKind { self.kind }
    pub fn skill(&self) -> &Skill { &self.skill }
    pub fn relations(&self) -> usize { self.relations }
    pub fn node_count(&self) -> usize { self.ids.len() }

    fn diagnostics(&self) -> serde_json::Value {
        serde_json::json!({
            "fitted": self.is_fitted(),
            "revision": self.revision(),
            "encoder_version": ENCODER_VERSION,
            "latent_dim": LATENT_DIM,
            "dynamics_dim": self.skill.dynamics_dim,
            "latent_rank": self.projection.as_ref().map(|p| p.rank()).unwrap_or(0),
            "embedding_dim": self.projection.as_ref().map(|p| p.dim()).unwrap_or(0),
            "kind": self.kind,
            "active": self.kind != ModelKind::Copy,
            "edge_types": self.edge_types,
            "fit_micros": self.fit_micros,
            // What `skill` measures: prediction of graph structure along edges,
            // conditioned on edge type. It says nothing about motor actions.
            "scope": "graph_structure",
            "trained_on": "graph_edges",
            "skill": self.skill,
        })
    }
}

/// A synthetic graph with learnable structure, for tests and benchmarks.
///
/// `chains` triples of nodes `(a, b, c)` with ids `3k+1, 3k+2, 3k+3` and
/// domains `alpha`, `beta`, `gamma`. Within a triple `b = a + d1` and
/// `c = a + d2` for two offsets shared by all triples, so each of the three
/// edge types is a real translation that cosine similarity alone cannot rank.
/// Deterministic in `seed`.
pub fn synthetic_graph(seed: u64, chains: usize, dim: usize) -> (Vec<NodeInput>, Vec<EdgeInput>) {
    let mut rng = SplitMix(seed);
    // Roughly unit-variance noise from four uniforms.
    fn gauss(rng: &mut SplitMix) -> f32 {
        (rng.next_f32() + rng.next_f32() + rng.next_f32() + rng.next_f32()) * 0.866
    }
    let scale = 1.0 / (dim.max(1) as f32).sqrt();
    let d1: Vec<f32> = (0..dim).map(|_| gauss(&mut rng) * 2.0 * scale).collect();
    let d2: Vec<f32> = (0..dim).map(|_| gauss(&mut rng) * 2.0 * scale).collect();
    let mut nodes = Vec::with_capacity(chains * 3);
    let mut edges = Vec::with_capacity(chains * 3);
    for k in 0..chains {
        let base: Vec<f32> = (0..dim).map(|_| gauss(&mut rng) * scale).collect();
        let id = (k * 3) as i32 + 1;
        for (offset, domain, shift) in [(0, "alpha", None), (1, "beta", Some(&d1)), (2, "gamma", Some(&d2))] {
            let embedding: Vec<f32> = (0..dim)
                .map(|i| base[i] + shift.map(|s| s[i]).unwrap_or(0.0) + gauss(&mut rng) * 0.01 * scale)
                .collect();
            nodes.push(NodeInput { created_at: None, id: id + offset, domain: domain.to_string(), embedding });
        }
        for (source, target, edge_type) in [(id, id + 1, "leads_to"), (id, id + 2, "contrasts"), (id + 1, id + 2, "refines")] {
            edges.push(EdgeInput { weight: None, created_at: None, source, target, edge_type: edge_type.to_string() });
        }
    }
    (nodes, edges)
}

// ── Decision ledger ────────────────────────────────────────────────────────

/// Lifecycle of a decision snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TransitionStatus {
    /// Captured; proposed and awaiting a human decision.
    Decided,
    /// The command was delivered; an outcome may arrive.
    Sent,
    /// A verified outcome arrived, without a usable observation.
    Observed,
    /// A verified outcome arrived and was encoded: usable for learning.
    Ready,
    /// Dropped, shadowed, rejected, failed or stale: never a learning sample.
    Excluded,
}

impl TransitionStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            TransitionStatus::Decided => "decided",
            TransitionStatus::Sent => "sent",
            TransitionStatus::Observed => "observed",
            TransitionStatus::Ready => "ready",
            TransitionStatus::Excluded => "excluded",
        }
    }

    pub fn parse(s: &str) -> Option<TransitionStatus> {
        Some(match s {
            "decided" => TransitionStatus::Decided,
            "sent" => TransitionStatus::Sent,
            "observed" => TransitionStatus::Observed,
            "ready" => TransitionStatus::Ready,
            "excluded" => TransitionStatus::Excluded,
            _ => return None,
        })
    }
}

/// One decision snapshot and, later, what was observed after it.
/// Mirrors a row of the `rgw_world_transitions` sidecar table.
#[derive(Debug, Clone, Serialize)]
pub struct Transition {
    pub persona_key: String,
    pub correlation_id: uuid::Uuid,
    /// Unix seconds.
    pub decision_at: f64,
    pub sent_at: Option<f64>,
    pub observed_at: Option<f64>,
    pub action: String,
    pub domain: String,
    pub model_revision: i64,
    pub encoder_version: i32,
    /// Which rule produced `predicted_next`: `persistence` or `action_mean`.
    pub predictor: String,
    /// `HISTORY × LATENT_DIM`, oldest first; the last block is the decision state.
    pub state_history: Vec<f32>,
    /// How many of the `HISTORY` blocks are real (the rest repeat the oldest).
    pub history_len: i16,
    /// Valence, arousal and energy at decision time.
    pub affect: Option<Vec<f32>>,
    pub goal_vector: Option<Vec<f32>>,
    pub predicted_next: Vec<f32>,
    pub observed_next: Option<Vec<f32>>,
    /// `‖predicted_next − observed_next‖₂`.
    pub prediction_error: Option<f32>,
    /// The same residual for the persistence prediction (next = current).
    pub baseline_error: Option<f32>,
    /// Robustly calibrated surprise in 0..1. Recorded, never applied.
    pub surprise: Option<f32>,
    pub walk_surprise: Option<f32>,
    pub walk_control: Option<f32>,
    pub success: Option<bool>,
    pub status: TransitionStatus,
    /// Revision of the outcome callback this row reflects. Revisions are
    /// issued per snapshot in authoritative callback order (1 for the first);
    /// a correction replaces, never adds, and an older callback never
    /// overwrites a newer one.
    pub outcome_revision: i64,
    /// Bumped on every change of this snapshot (entered, sent, excluded,
    /// resolved). The durable row only ever moves to a higher one.
    pub lifecycle_revision: i64,
    /// Shadow rollout summary, when the model is active and a goal is known.
    pub shadow: Option<serde_json::Value>,
    /// Identity of the graph the decision was taken on (empty when the engine
    /// was never bound to one). History is only ever restored into a model of
    /// the same graph, whatever the encoder revision happens to be.
    pub graph_key: String,
    /// Fingerprint of the authoritative outcome this row reflects
    /// ([`outcome_fingerprint`]): success flag, outcome text and lesson.
    /// `None` until resolved, or when resolved without the callback itself.
    pub outcome_fingerprint: Option<String>,
}

impl Transition {
    /// The decision state (last block of the history).
    pub fn state(&self) -> &[f32] {
        let start = self.state_history.len().saturating_sub(LATENT_DIM);
        &self.state_history[start..]
    }

    /// Row shape the sidecar table enforces, every number finite, and the
    /// lifecycle fields consistent with the status.
    pub fn well_formed(&self) -> bool {
        let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
        let optional = |v: &Option<Vec<f32>>, len: usize| v.as_ref().is_none_or(|x| x.len() == len && finite(x));
        let residual = |v: Option<f32>| v.is_none_or(|x| x.is_finite() && x >= 0.0);
        let scalar = |v: Option<f32>| v.is_none_or(|x| x.is_finite());
        let time = |v: Option<f64>| v.is_none_or(|x| x.is_finite() && x >= 0.0);
        let resolved = matches!(self.status, TransitionStatus::Observed | TransitionStatus::Ready);
        let observed = self.observed_next.is_some() && self.prediction_error.is_some() && self.baseline_error.is_some();
        self.state_history.len() == HISTORY * LATENT_DIM
            && self.predicted_next.len() == LATENT_DIM
            && finite(&self.state_history)
            && finite(&self.predicted_next)
            && optional(&self.observed_next, LATENT_DIM)
            && optional(&self.goal_vector, LATENT_DIM)
            && optional(&self.affect, 3)
            && residual(self.prediction_error)
            && residual(self.baseline_error)
            && self.surprise.is_none_or(|s| (0.0..=1.0).contains(&s))
            && scalar(self.walk_surprise)
            && scalar(self.walk_control)
            && self.decision_at.is_finite()
            && self.decision_at >= 0.0
            && time(self.sent_at)
            && time(self.observed_at)
            && (1..=HISTORY as i16).contains(&self.history_len)
            && self.outcome_revision >= 0
            && self.lifecycle_revision >= 0
            // An observation and its residuals exist exactly when the row is ready.
            && observed == (self.status == TransitionStatus::Ready)
            && (self.status == TransitionStatus::Ready || self.observed_next.is_none())
            // Only a resolved row carries an outcome.
            && (resolved || (self.outcome_revision == 0 && self.success.is_none() && self.observed_at.is_none()))
            && (!resolved || self.outcome_revision >= 1)
    }
}

/// Durable sink for transitions. Implementations must not block.
pub trait TransitionStore: Send + Sync {
    fn save(&self, transition: &Transition);

    /// Ask for everything accepted so far to be written.
    fn flush(&self) -> Flush {
        Flush::Idle
    }
}

/// What a store answers when asked to flush.
pub enum Flush {
    /// The store holds nothing back: there is nothing to wait for.
    Idle,
    /// The marker was accepted. Fires `true` once everything accepted before
    /// it has been written, retries included. `false`, or a dropped sender,
    /// means it was not.
    Pending(tokio::sync::oneshot::Receiver<bool>),
    /// The writer's queue is full and could not take the marker: ask again.
    Busy,
    /// The writer is gone; nothing more will be written.
    Closed,
}

/// A verified outcome, as the motor gate stored it.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifiedOutcome {
    /// The text that is embedded as the observation ([`outcome_text`]).
    pub text: String,
    pub success: Option<bool>,
    /// [`outcome_fingerprint`] of the stored callback.
    pub fingerprint: String,
}

impl VerifiedOutcome {
    pub fn new(outcome: &str, lesson: Option<&str>, success: Option<bool>) -> VerifiedOutcome {
        VerifiedOutcome {
            text: outcome_text(outcome, lesson),
            success,
            fingerprint: outcome_fingerprint(outcome, lesson, success),
        }
    }
}

/// Content identity of an authoritative outcome: its success flag, outcome
/// text and lesson, each length-prefixed so no two different callbacks read
/// alike. Stored with the row it resolved, so a restart can tell a corrected
/// callback from the one already applied without relying on clocks.
/// 128 bits of FNV-1a, in hex. Change detection, not a security boundary.
pub fn outcome_fingerprint(outcome: &str, lesson: Option<&str>, success: Option<bool>) -> String {
    let mut lanes: [u64; 2] = [0xCBF2_9CE4_8422_2325, 0x6C62_272E_07BB_0142];
    let mut eat = |bytes: &[u8]| {
        for b in bytes {
            for (i, h) in lanes.iter_mut().enumerate() {
                *h ^= (*b as u64).wrapping_add(i as u64 * 0x9E);
                *h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
    };
    eat(&[match success {
        None => 0u8,
        Some(false) => 1,
        Some(true) => 2,
    }]);
    eat(&(outcome.len() as u64).to_le_bytes());
    eat(outcome.as_bytes());
    match lesson {
        None => eat(&[0]),
        Some(lesson) => {
            eat(&[1]);
            eat(&(lesson.len() as u64).to_le_bytes());
            eat(lesson.as_bytes());
        }
    }
    format!("{:016x}{:016x}", lanes[0], lanes[1])
}

/// What reconciliation knew about an executed snapshot before it read the
/// authoritative record. Its outcome may only be applied while the snapshot
/// has received no callback since ([`Engine::resolve_reconciled`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ReconcileTicket {
    pub correlation_id: uuid::Uuid,
    pub status: TransitionStatus,
    /// Fingerprint of the outcome the snapshot reflected.
    pub outcome_fingerprint: Option<String>,
    /// Latest outcome revision issued or applied when the ticket was taken.
    basis: i64,
}

/// Which memories a predictor is trained on.
///
/// The memory graph may be deployment-local (one persona per schema) or shared
/// between personas. With `persona` set, only that persona's memories and the
/// edges between them are loaded. Without it the graph must hold a single
/// persona: the loader refuses a shared table rather than train across it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GraphScope {
    pub persona: Option<String>,
}

impl GraphScope {
    /// `RGW_JEPA_GRAPH_PERSONA`. Unset or blank means deployment-local;
    /// `":untagged:"` explicitly selects `persona = ''` rows only.
    pub fn from_env_value(v: Option<&str>) -> GraphScope {
        let persona = v.map(str::trim).filter(|p| !p.is_empty()).map(|p| {
            if p == ":untagged:" { String::new() } else { p.to_string() }
        });
        GraphScope { persona }
    }

    /// Stable label of this scope inside a graph identity.
    pub fn label(&self) -> String {
        match &self.persona {
            Some(p) if p.is_empty() => "persona:untagged".to_string(),
            Some(p) => format!("persona:{p}"),
            None => "all".to_string(),
        }
    }
}

/// Text → raw embedding, for encoding a reported outcome.
pub type Embedder = Arc<dyn Fn(&str) -> Option<Vec<f32>> + Send + Sync>;

/// How the motor gate handled the command of a captured decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    Sent,
    /// Proposed; a human may still approve or reject it.
    Queued,
    /// Dropped, shadowed or failed: nothing was executed.
    NotExecuted,
}

impl From<&crate::motor::DispatchOutcome> for Delivery {
    fn from(outcome: &crate::motor::DispatchOutcome) -> Delivery {
        use crate::motor::DispatchOutcome;
        match outcome {
            DispatchOutcome::Sent(..) => Delivery::Sent,
            DispatchOutcome::Queued(_) => Delivery::Queued,
            DispatchOutcome::Dropped | DispatchOutcome::Shadowed | DispatchOutcome::SendFailed(_) => {
                Delivery::NotExecuted
            }
        }
    }
}

/// A snapshot taken before dispatch, waiting to learn how dispatch went.
#[derive(Debug, Clone)]
pub struct PendingDecision(pub(crate) Transition);

impl PendingDecision {
    pub fn transition(&self) -> &Transition { &self.0 }
}

/// What an outcome callback did to the ledger.
#[derive(Debug, Clone, PartialEq)]
pub enum Resolution {
    /// Mode is off.
    Disabled,
    /// No snapshot carries this correlation id.
    Unmatched,
    /// The snapshot's command was never executed.
    NotSent,
    /// A newer callback for the same snapshot arrived first: this one is stale
    /// and changed nothing.
    Superseded,
    Resolved {
        /// 1 for the first callback, higher for duplicates and corrections.
        revision: i64,
        prediction_error: Option<f32>,
        baseline_error: Option<f32>,
    },
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Counters {
    pub walks_observed: u64,
    pub decisions_captured: u64,
    pub decisions_unencodable: u64,
    /// Decisions made before the model was fitted and its ledger restored:
    /// not captured, but never lost without a trace.
    pub decisions_before_ready: u64,
    pub sent: u64,
    pub proposed: u64,
    pub excluded: u64,
    pub stale_excluded: u64,
    pub outcomes_resolved: u64,
    pub outcomes_repeated: u64,
    pub outcomes_unmatched: u64,
    pub outcomes_not_sent: u64,
    /// Stale callbacks dropped because a newer one for the same snapshot won.
    pub outcomes_superseded: u64,
    /// Later outcomes for a walk trace that already resolved: the first one
    /// is the only one a backend-driven walk ever learns from.
    pub walk_outcomes_ignored: u64,
    /// Reconciled outcomes dropped because a live callback arrived after the
    /// authoritative record had been read: the live one is the newer truth.
    pub reconciliations_superseded: u64,
    pub observations_missing: u64,
    pub restored: u64,
    /// Snapshots that left a bounded window (their evidence left with them).
    pub evicted: u64,
    pub storage_failures: u64,
    /// Writes given up on after every retry failed.
    pub storage_abandoned: u64,
}

#[derive(Debug, Clone)]
struct ActionStats {
    /// Encoded outcomes, and the sum of their observed state changes.
    n: u32,
    sum: [f64; LATENT_DIM],
    /// Outcomes with a reported success flag, and how many were true.
    scored: u32,
    successes: u32,
}

impl ActionStats {
    fn new() -> ActionStats {
        ActionStats { n: 0, sum: [0.0; LATENT_DIM], scored: 0, successes: 0 }
    }
}

#[derive(Debug, Clone, Serialize)]
struct Residual {
    correlation_id: uuid::Uuid,
    action: String,
    prediction_error: f32,
    baseline_error: f32,
    surprise: Option<f32>,
    observed_at: f64,
}

/// Position of a snapshot in its window: decision time, then id. The same
/// order the sidecar table is read back in.
type OrderKey = (u64, uuid::Uuid);

fn order_key(t: &Transition) -> OrderKey {
    (micros(t.decision_at), t.correlation_id)
}

/// Statuses of a command that was actually delivered.
fn is_executed(status: TransitionStatus) -> bool {
    matches!(status, TransitionStatus::Sent | TransitionStatus::Observed | TransitionStatus::Ready)
}

fn has_evidence(status: TransitionStatus) -> bool {
    matches!(status, TransitionStatus::Observed | TransitionStatus::Ready)
}

/// The ledger: two bounded windows over one map of snapshots.
///
/// Evidence policy. The statistics (`actions`, `residuals`) are a pure
/// function of the executed window, recomputed in window order whenever its
/// evidence changes. A snapshot that leaves the window takes its evidence with
/// it, a correction replaces evidence in place, and a restart that reloads the
/// same window computes the same numbers.
struct State {
    entries: HashMap<uuid::Uuid, Transition>,
    /// Executed snapshots, oldest first; at most [`LEDGER_CAP`].
    executed: BTreeSet<OrderKey>,
    /// Proposed and excluded snapshots, oldest first; at most [`PENDING_CAP`].
    pending: BTreeSet<OrderKey>,
    /// Latest outcome revision issued per snapshot, in callback order. An
    /// entry exists only while that revision has not been applied yet.
    issued: HashMap<uuid::Uuid, i64>,
    /// Latest decision time handed out, in microseconds: decision times are
    /// strictly increasing, so window order is decision order.
    clock: u64,
    actions: HashMap<String, ActionStats>,
    action_cache: Arc<OnceLock<Arc<action::ActionModel>>>,
    /// Residuals of the window, by observation time; at most [`RESIDUAL_CAP`].
    residuals: Vec<Residual>,
    counters: Counters,
    walk_control_sum: f64,
    walk_predicted_sum: f64,
    walk_predicted_count: u64,
    last_walk: Option<WalkSurprise>,
    /// Projection revision the evidence (`actions`, `residuals`) and the
    /// history handed to new decisions belong to. Latents of different
    /// revisions live in different coordinate systems, so snapshots of any
    /// other revision stay in the ledger but contribute nothing.
    revision: i64,
}

impl State {
    fn new() -> State {
        State {
            entries: HashMap::new(),
            executed: BTreeSet::new(),
            pending: BTreeSet::new(),
            issued: HashMap::new(),
            clock: 0,
            actions: HashMap::new(),
            action_cache: Arc::default(),
            residuals: Vec::new(),
            counters: Counters::default(),
            walk_control_sum: 0.0,
            walk_predicted_sum: 0.0,
            walk_predicted_count: 0,
            last_walk: None,
            revision: 0,
        }
    }

    /// Move the evidence to another projection revision. What was learned
    /// under the previous one is left behind, not carried over.
    fn set_revision(&mut self, revision: i64) {
        if self.revision != revision {
            self.revision = revision;
            self.rebuild_evidence();
        }
    }

    /// Expected next state for `action` from earlier outcomes only: the
    /// shrunk mean observed change, or persistence without enough evidence.
    fn predict_action(&self, action: &str, state: &Latent) -> (Latent, &'static str) {
        let total: u32 = self.actions.values().map(|a| a.n).sum();
        match self.actions.get(action) {
            Some(stats) if total >= ACTION_MIN_TRANSITIONS && stats.n > 0 => {
                let mut z = *state;
                let denom = stats.n as f64 + ACTION_SHRINK;
                for d in 0..LATENT_DIM {
                    z[d] += (stats.sum[d] / denom) as f32;
                }
                (z, "action_mean")
            }
            _ => (*state, "persistence"),
        }
    }

    /// Surprise of `error` against the other snapshots' residuals: robust
    /// z-score mapped to 0..1. `None` until there are enough of them.
    fn calibrate(&self, error: f32, own: uuid::Uuid) -> Option<f32> {
        let mut errors: Vec<f32> =
            self.residuals.iter().filter(|r| r.correlation_id != own).map(|r| r.prediction_error).collect();
        if errors.len() < CALIBRATION_MIN {
            return None;
        }
        let median = |v: &mut Vec<f32>| -> f32 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let m = v.len() / 2;
            if v.len() % 2 == 0 { (v[m - 1] + v[m]) / 2.0 } else { v[m] }
        };
        let centre = median(&mut errors);
        let mut deviations: Vec<f32> = errors.iter().map(|e| (e - centre).abs()).collect();
        let mad = median(&mut deviations);
        let robust = (error - centre) / (1.4826 * mad + 1e-6);
        Some(((robust - 1.0) / 3.0).clamp(0.0, 1.0))
    }

    /// Recompute every statistic from the executed window, in window order,
    /// over snapshots of the current projection revision only.
    /// `success: None` stays unscored. Bounded by [`LEDGER_CAP`].
    fn rebuild_evidence(&mut self) {
        self.action_cache = Arc::default();
        let State { entries, executed, actions, residuals, revision, .. } = self;
        actions.clear();
        residuals.clear();
        for (_, id) in executed.iter() {
            let Some(t) = entries.get(id) else { continue };
            if !has_evidence(t.status) || t.model_revision != *revision {
                continue;
            }
            if !actions.contains_key(&t.action) {
                actions.insert(t.action.clone(), ActionStats::new());
            }
            let Some(stats) = actions.get_mut(&t.action) else { continue };
            if let Some(observed) = &t.observed_next {
                let state = t.state();
                stats.n += 1;
                for d in 0..LATENT_DIM {
                    stats.sum[d] += observed[d] as f64 - state[d] as f64;
                }
                if let (Some(prediction_error), Some(baseline_error)) = (t.prediction_error, t.baseline_error) {
                    residuals.push(Residual {
                        correlation_id: t.correlation_id,
                        action: t.action.clone(),
                        prediction_error,
                        baseline_error,
                        surprise: t.surprise,
                        observed_at: t.observed_at.unwrap_or(0.0),
                    });
                }
            }
            if let Some(success) = t.success {
                stats.scored += 1;
                if success {
                    stats.successes += 1;
                }
            }
        }
        residuals.sort_by(|a, b| {
            micros(a.observed_at).cmp(&micros(b.observed_at)).then(a.correlation_id.cmp(&b.correlation_id))
        });
        let surplus = residuals.len().saturating_sub(RESIDUAL_CAP);
        residuals.drain(..surplus);
    }

    /// States of the latest decisions before the next one, oldest first (at
    /// most `HISTORY − 1`), read from the windows so a restart sees the same.
    /// Only the unbroken run of current-revision decisions counts: a state
    /// encoded by another projection is not a predecessor of the next one.
    fn recent_states(&self) -> Vec<Latent> {
        let need = HISTORY - 1;
        let mut keys: Vec<&OrderKey> =
            self.executed.iter().rev().take(need).chain(self.pending.iter().rev().take(need)).collect();
        keys.sort();
        let start = keys.len().saturating_sub(need);
        let mut states: Vec<Latent> = keys[start..]
            .iter()
            .rev()
            .filter_map(|key| self.entries.get(&key.1))
            .take_while(|t| t.model_revision == self.revision)
            .filter(|t| t.state().len() == LATENT_DIM)
            .map(|t| {
                let mut z = [0.0f32; LATENT_DIM];
                z.copy_from_slice(t.state());
                z
            })
            .collect();
        states.reverse();
        states
    }

    /// A strictly increasing decision time, in Unix seconds.
    fn next_decision_at(&mut self) -> f64 {
        self.clock = micros(now_secs()).max(self.clock + 1);
        self.clock as f64 / 1e6
    }

    /// Remove a snapshot from the ledger, to change and re-enter it.
    fn take(&mut self, id: uuid::Uuid) -> Option<Transition> {
        let t = self.entries.remove(&id)?;
        let key = order_key(&t);
        self.executed.remove(&key);
        self.pending.remove(&key);
        Some(t)
    }

    /// Enter or replace a snapshot and enforce both windows. True when
    /// evidence left the ledger, so the statistics must be rebuilt.
    fn insert(&mut self, t: Transition) -> bool {
        let id = t.correlation_id;
        let mut evidence_left = self.take(id).is_some_and(|old| has_evidence(old.status));
        let key = order_key(&t);
        self.clock = self.clock.max(key.0);
        if is_executed(t.status) {
            self.executed.insert(key);
        } else {
            self.pending.insert(key);
        }
        self.entries.insert(id, t);
        while self.executed.len() > LEDGER_CAP {
            let Some((_, old)) = self.executed.pop_first() else { break };
            self.issued.remove(&old);
            if let Some(gone) = self.entries.remove(&old) {
                evidence_left |= has_evidence(gone.status);
                self.counters.evicted += 1;
            }
        }
        while self.pending.len() > PENDING_CAP {
            let Some((_, old)) = self.pending.pop_first() else { break };
            self.issued.remove(&old);
            if self.entries.remove(&old).is_some() {
                self.counters.evicted += 1;
            }
        }
        evidence_left
    }
}

/// Earlier decision states reported as known latent regions.
const TRAJECTORY_REGIONS: usize = 32;

/// What the expression layer may read from the predictor: latent states of
/// one projection revision, and what was predicted and resolved around them.
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryObservation {
    /// Projection revision every latent here belongs to.
    pub revision: i64,
    /// Consecutive decision states, oldest first; the last is the current one.
    pub states: Vec<Latent>,
    /// State expected to follow the current one. `None` without evidence.
    pub predicted_next: Option<Latent>,
    /// Calibrated 0..1 error of the latest earlier prediction that has been
    /// resolved against an observation. `None` when none has.
    pub resolved_surprise: Option<f32>,
    /// Earlier decision states, newest first.
    pub known_regions: Vec<Latent>,
}

// ── Engine ─────────────────────────────────────────────────────────────────

/// One predictor for one persona namespace. Histories and models of
/// different namespaces never mix: each has its own engine.
pub struct Engine {
    mode: JepaMode,
    persona_key: String,
    model: RwLock<Arc<Model>>,
    state: Mutex<State>,
    store: OnceLock<Arc<dyn TransitionStore>>,
    embedder: RwLock<Embedder>,
    in_flight: AtomicUsize,
    /// Outcomes issued a revision whose result is not applied yet (embedding
    /// in progress). [`Engine::drain`] waits for this to reach zero.
    resolving: AtomicUsize,
    resolved: tokio::sync::Notify,
    /// Reconciliation passes at work ([`Engine::begin_reconciliation`]). One
    /// of them may be waiting for the outcome record with nothing resolving
    /// yet, so [`Engine::drain`] waits for this to reach zero as well.
    reconciling: AtomicUsize,
    /// Snapshots being handed to the store right now, and how many were ever
    /// handed over. Together they tell [`Engine::drain`] whether anything
    /// reached the store behind its flush marker.
    persisting: AtomicUsize,
    handed_over: AtomicUsize,
    /// At most one outcome embedding runs at a time, so the predictor never
    /// holds more than one inference worth of the shared embedder. Order of
    /// completion does not matter: revisions decide which outcome applies.
    embedding: tokio::sync::Mutex<()>,
    /// Set when something the durable history depends on could not be stored.
    degraded: AtomicBool,
    /// Identity of the graph the model was fitted on (diagnostics).
    graph_key: OnceLock<String>,
}

impl Engine {
    pub fn new(mode: JepaMode, persona_key: &str) -> Engine {
        // Background variant: never queues on the embedder in front of a
        // foreground caller.
        let embedder: Embedder = Arc::new(crate::embed::embed_text_background);
        Engine {
            mode,
            persona_key: persona_key.to_string(),
            model: RwLock::new(Arc::new(Model::empty())),
            state: Mutex::new(State::new()),
            store: OnceLock::new(),
            embedder: RwLock::new(embedder),
            in_flight: AtomicUsize::new(0),
            resolving: AtomicUsize::new(0),
            resolved: tokio::sync::Notify::new(),
            reconciling: AtomicUsize::new(0),
            persisting: AtomicUsize::new(0),
            handed_over: AtomicUsize::new(0),
            embedding: tokio::sync::Mutex::new(()),
            degraded: AtomicBool::new(false),
            graph_key: OnceLock::new(),
        }
    }

    pub fn mode(&self) -> JepaMode { self.mode }
    pub fn persona_key(&self) -> &str { &self.persona_key }

    /// Record the identity of the graph this engine's model belongs to (once).
    pub fn set_graph_key(&self, key: &str) {
        let _ = self.graph_key.set(key.to_string());
    }

    pub fn graph_key(&self) -> Option<&str> {
        self.graph_key.get().map(String::as_str)
    }

    /// The durable history is incomplete (for example the encoder checkpoint
    /// its rows refer to could not be stored).
    pub fn mark_degraded(&self) {
        self.degraded.store(true, Ordering::SeqCst);
    }

    pub fn is_degraded(&self) -> bool {
        self.degraded.load(Ordering::SeqCst)
    }

    /// Bring a fitted model into service: rehydrate the ledger, attach
    /// storage, and only then publish. No decision can be captured against
    /// the model before its history and its store are in place, so nothing is
    /// recorded without being persisted and restored rows never land behind
    /// newer ones. Returns how many rows were restored.
    pub fn boot(&self, model: Model, rows: Vec<Transition>, store: Option<Arc<dyn TransitionStore>>) -> usize {
        if self.mode == JepaMode::Off {
            return 0;
        }
        let restored = self.restore_as(model.revision(), rows);
        if let Some(store) = store {
            self.attach_store(store);
        }
        self.publish(model);
        restored
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The current model. Callers evaluate against this one snapshot.
    pub fn model(&self) -> Arc<Model> {
        self.model.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Publish a fitted model. Ignored when the mode is off.
    ///
    /// A model with another projection revision starts from no evidence:
    /// action statistics, calibration residuals and decision history of the
    /// previous revision are not comparable with its latents. The two locks
    /// are never held together; a decision or outcome that lands between
    /// them sees the revisions disagree and uses no evidence at all.
    pub fn publish(&self, model: Model) {
        if self.mode == JepaMode::Off {
            return;
        }
        let revision = model.revision();
        *self.model.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(model);
        self.lock().set_revision(revision);
    }

    /// Attach durable storage (once). Without it the ledger is in-memory only.
    pub fn attach_store(&self, store: Arc<dyn TransitionStore>) {
        let _ = self.store.set(store);
    }

    /// Replace the outcome embedder (tests, alternative encoders).
    pub fn set_embedder(&self, embedder: Embedder) {
        *self.embedder.write().unwrap_or_else(|e| e.into_inner()) = embedder;
    }

    pub fn note_storage_failure(&self) {
        self.lock().counters.storage_failures += 1;
    }

    /// A write was given up on after its retries.
    pub fn note_storage_abandoned(&self) {
        self.lock().counters.storage_abandoned += 1;
    }

    /// Outcomes whose embedding has not been applied yet.
    pub fn resolving(&self) -> usize {
        self.resolving.load(Ordering::SeqCst)
    }

    /// Reconciliation passes at work.
    pub fn reconciling(&self) -> usize {
        self.reconciling.load(Ordering::SeqCst)
    }

    /// Announce a reconciliation pass, for as long as the returned guard
    /// lives. Take it before the pass reads anything: between its read of the
    /// outcome record and the replay of what it found nothing is resolving,
    /// and only this tells [`Engine::drain`] that a row is still to come.
    pub fn begin_reconciliation(&self) -> Reconciliation<'_> {
        self.reconciling.fetch_add(1, Ordering::SeqCst);
        Reconciliation(self)
    }

    /// Nothing is producing a row: no outcome is being embedded, no
    /// reconciliation pass is at work, no snapshot is on its way to the store.
    fn quiescent(&self) -> bool {
        self.resolving() == 0 && self.reconciling() == 0 && self.persisting.load(Ordering::SeqCst) == 0
    }

    /// Wait (up to `budget`) until every producer of rows is done (outcomes
    /// being embedded, reconciliation passes and the embeddings they start)
    /// and the store has written all it accepted. For graceful shutdown.
    ///
    /// True only when that is so: nothing producing, and then either no store
    /// at all, or a store that took the flush marker and confirmed that
    /// nothing is left, retries included, with no row handed over behind that
    /// marker. A writer that is saturated, unresponsive or gone, a write that
    /// is still being retried, a write given up on while draining, and
    /// producers that do not come to rest within the budget all answer false.
    pub async fn drain(&self, budget: std::time::Duration) -> bool {
        let deadline = tokio::time::Instant::now() + budget;
        let abandoned = self.counters().storage_abandoned;
        loop {
            // First the producers: each of them still has a row to hand to
            // the store, so a flush marker taken before they finish proves
            // nothing. The count of rows handed over is read before the
            // check: a row counted by then is either seen on its way here, or
            // already with the store and so ahead of the marker.
            let handed_over = loop {
                let settled = self.resolved.notified();
                tokio::pin!(settled);
                settled.as_mut().enable();
                let handed_over = self.handed_over.load(Ordering::SeqCst);
                if self.quiescent() {
                    break handed_over;
                }
                let now = tokio::time::Instant::now();
                if now >= deadline {
                    return false;
                }
                // Woken when a producer finishes. A hand-over takes no time
                // and is simply looked at again.
                let again = (now + std::time::Duration::from_millis(5)).min(deadline);
                let _ = tokio::time::timeout_at(again, settled).await;
            };
            let Some(store) = self.store.get() else { return true };
            loop {
                match store.flush() {
                    Flush::Idle => break,
                    Flush::Closed => return false,
                    // No room for the marker: wait for capacity, within the budget.
                    Flush::Busy => {
                        let again = tokio::time::Instant::now() + std::time::Duration::from_millis(5);
                        if again >= deadline {
                            return false;
                        }
                        tokio::time::sleep_until(again).await;
                    }
                    Flush::Pending(done) => match tokio::time::timeout_at(deadline, done).await {
                        Ok(Ok(true)) => break,
                        _ => return false,
                    },
                }
            }
            // The marker vouches for what was handed over before it. If a
            // producer started meanwhile, or a row arrived behind the marker,
            // the answer is not in yet: wait and flush again.
            if self.quiescent() && self.handed_over.load(Ordering::SeqCst) == handed_over {
                return self.counters().storage_abandoned == abandoned;
            }
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::task::yield_now().await;
        }
    }

    pub fn counters(&self) -> Counters {
        self.lock().counters.clone()
    }

    /// A storage failure must never change what the caller does next.
    fn persist(&self, t: &Transition) {
        let Some(store) = self.store.get() else { return };
        // Announced before the hand-over and counted with it: see `drain`.
        self.persisting.fetch_add(1, Ordering::SeqCst);
        self.handed_over.fetch_add(1, Ordering::SeqCst);
        let saved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store.save(t)));
        self.persisting.fetch_sub(1, Ordering::SeqCst);
        if saved.is_err() {
            self.note_storage_failure();
        }
    }

    /// Record the surprise of a completed walk (diagnostics only).
    pub fn observe_walk(&self, path: &[i32]) -> Option<WalkSurprise> {
        if self.mode == JepaMode::Off {
            return None;
        }
        let surprise = self.model().walk_surprise(path)?;
        let mut st = self.lock();
        st.counters.walks_observed += 1;
        st.walk_control_sum += surprise.control as f64;
        if let Some(p) = surprise.predicted {
            st.walk_predicted_sum += p as f64;
            st.walk_predicted_count += 1;
        }
        st.last_walk = Some(surprise);
        Some(surprise)
    }

    /// Snapshot a decision before its command is dispatched: the state, and
    /// what is expected to follow. `None` when off, unfitted, or when the
    /// walk visited no node the model knows.
    pub fn capture(
        &self,
        correlation_id: uuid::Uuid,
        action: &str,
        domain: &str,
        path: &[i32],
        affect: Option<[f32; 3]>,
        goal_domain: Option<&str>,
    ) -> Option<PendingDecision> {
        if self.mode == JepaMode::Off {
            return None;
        }
        let model = self.model();
        if !model.is_fitted() {
            self.lock().counters.decisions_before_ready += 1;
            return None;
        }
        let Some(state) = model.encode_path(path) else {
            self.lock().counters.decisions_unencodable += 1;
            return None;
        };
        let walk = model.walk_surprise(path);
        let goal = goal_domain
            .and_then(|d| model.domain_centroid(d))
            .or_else(|| model.domain_centroid(domain));
        let shadow = goal
            .as_ref()
            .and_then(|g| model.rollout(&state, g, ROLLOUT_HORIZON, ROLLOUT_BEAM))
            .map(|r| {
                serde_json::json!({
                    "horizon": ROLLOUT_HORIZON,
                    "beam": ROLLOUT_BEAM,
                    "first_relation": model.relation_name(r.first_relation),
                    "score": r.score,
                    "evaluations": r.evaluations,
                })
            });

        let mut st = self.lock();
        // Evidence and history of another projection revision are not used.
        let current = st.revision == model.revision();
        let (predicted, predictor) = if current { st.predict_action(action, &state) } else { (state, "persistence") };
        // Older states first; missing ones repeat the oldest available.
        let prior = if current { st.recent_states() } else { Vec::new() };
        let need = HISTORY - 1;
        let have = prior.len().min(need);
        let mut state_history = Vec::with_capacity(HISTORY * LATENT_DIM);
        for i in 0..need {
            let block = if have == 0 {
                state
            } else if i >= need - have {
                prior[prior.len() - (need - i)]
            } else {
                prior[prior.len() - have]
            };
            state_history.extend_from_slice(&block);
        }
        state_history.extend_from_slice(&state);
        st.counters.decisions_captured += 1;
        let decision_at = st.next_decision_at();

        let t = Transition {
            persona_key: self.persona_key.clone(),
            correlation_id,
            decision_at,
            sent_at: None,
            observed_at: None,
            action: action.to_string(),
            domain: domain.to_string(),
            model_revision: model.revision(),
            encoder_version: ENCODER_VERSION,
            predictor: predictor.to_string(),
            state_history,
            history_len: (have + 1) as i16,
            affect: affect.map(|a| a.to_vec()),
            goal_vector: goal.map(|g| g.to_vec()),
            predicted_next: predicted.to_vec(),
            observed_next: None,
            prediction_error: None,
            baseline_error: None,
            surprise: None,
            walk_surprise: walk.and_then(|w| w.predicted),
            walk_control: walk.map(|w| w.control),
            success: None,
            status: TransitionStatus::Decided,
            outcome_revision: 0,
            lifecycle_revision: 0,
            shadow,
            graph_key: self.graph_key().unwrap_or_default().to_string(),
            outcome_fingerprint: None,
        };
        // Registered now, before the command can reach the gate: by the time
        // the gate accepts a callback for it, the snapshot is in the ledger
        // (see `mark_sent`, which the gate calls before it exposes the command
        // to callbacks). Nothing is stored until dispatch says what happened.
        if st.insert(t.clone()) {
            st.rebuild_evidence();
        }
        drop(st);
        Some(PendingDecision(t))
    }

    /// Record how dispatch of a captured decision went.
    ///
    /// The snapshot is already in the ledger. If the gate delivered the
    /// command it has been marked sent on the way, and a callback may even
    /// have resolved it: then dispatch has nothing to add and the snapshot is
    /// returned as it stands, never set back to `sent`.
    pub fn finish(&self, pending: PendingDecision, delivery: Delivery) -> Transition {
        let captured = pending.0;
        let id = captured.correlation_id;
        let mut st = self.lock();
        let mut t = match st.entries.get(&id) {
            Some(current) if current.status != TransitionStatus::Decided => return current.clone(),
            Some(_) => st.take(id).unwrap_or(captured),
            // Pushed out of the pending window while dispatch was under way.
            None => captured,
        };
        match delivery {
            Delivery::Sent => {
                t.status = TransitionStatus::Sent;
                t.sent_at = Some(now_secs());
                st.counters.sent += 1;
            }
            Delivery::Queued => {
                t.status = TransitionStatus::Decided;
                st.counters.proposed += 1;
            }
            Delivery::NotExecuted => {
                t.status = TransitionStatus::Excluded;
                st.counters.excluded += 1;
            }
        }
        t.lifecycle_revision += 1;
        if st.insert(t.clone()) {
            st.rebuild_evidence();
        }
        drop(st);
        self.persist(&t);
        t
    }

    /// A proposed command was approved and delivered. A snapshot older than
    /// [`STALE_SECS`] no longer describes the state it was executed in, so it
    /// is excluded instead.
    pub fn mark_sent(&self, correlation_id: uuid::Uuid) -> Option<Transition> {
        if self.mode == JepaMode::Off {
            return None;
        }
        let mut st = self.lock();
        if st.entries.get(&correlation_id)?.status != TransitionStatus::Decided {
            return None;
        }
        let mut t = st.take(correlation_id)?;
        let now = now_secs();
        if now - t.decision_at > STALE_SECS {
            t.status = TransitionStatus::Excluded;
            st.counters.stale_excluded += 1;
        } else {
            t.status = TransitionStatus::Sent;
            t.sent_at = Some(now);
            st.counters.sent += 1;
        }
        t.lifecycle_revision += 1;
        if st.insert(t.clone()) {
            st.rebuild_evidence();
        }
        drop(st);
        self.persist(&t);
        Some(t)
    }

    /// A proposed command was rejected: it never becomes a learning sample.
    pub fn mark_excluded(&self, correlation_id: uuid::Uuid) -> Option<Transition> {
        if self.mode == JepaMode::Off {
            return None;
        }
        let mut st = self.lock();
        if st.entries.get(&correlation_id)?.status != TransitionStatus::Decided {
            return None;
        }
        let mut t = st.take(correlation_id)?;
        t.status = TransitionStatus::Excluded;
        t.lifecycle_revision += 1;
        st.counters.excluded += 1;
        if st.insert(t.clone()) {
            st.rebuild_evidence();
        }
        drop(st);
        self.persist(&t);
        Some(t)
    }

    /// True when an outcome for this id could resolve a snapshot.
    pub fn awaiting(&self, correlation_id: uuid::Uuid) -> bool {
        self.lock().entries.get(&correlation_id).is_some_and(|t| is_executed(t.status))
    }

    /// Take the next outcome revision of a snapshot. Called synchronously, in
    /// authoritative callback order, before any embedding is scheduled: this
    /// is what fixes the order of callbacks, however long each takes to embed.
    ///
    /// With `basis` (reconciliation), the revision is only issued while the
    /// snapshot's latest revision is still the one the ticket saw: any live
    /// callback since then is newer than what reconciliation read.
    fn issue(&self, correlation_id: uuid::Uuid, basis: Option<i64>) -> Result<i64, Resolution> {
        if self.mode == JepaMode::Off {
            return Err(Resolution::Disabled);
        }
        let mut st = self.lock();
        let Some((status, applied)) = st.entries.get(&correlation_id).map(|t| (t.status, t.outcome_revision)) else {
            st.counters.outcomes_unmatched += 1;
            return Err(Resolution::Unmatched);
        };
        if !is_executed(status) {
            st.counters.outcomes_not_sent += 1;
            return Err(Resolution::NotSent);
        }
        let latest = st.issued.get(&correlation_id).copied().unwrap_or(0).max(applied);
        if basis.is_some_and(|seen| seen != latest) {
            st.counters.reconciliations_superseded += 1;
            return Err(Resolution::Superseded);
        }
        let revision = latest + 1;
        st.issued.insert(correlation_id, revision);
        Ok(revision)
    }

    /// Issue revision 1, and only revision 1: `None` for an unknown or
    /// unexecuted snapshot, and for one that has been resolved (or is being
    /// resolved) already. Check and issue happen under one lock.
    fn issue_first(&self, correlation_id: uuid::Uuid) -> Option<i64> {
        if self.mode == JepaMode::Off {
            return None;
        }
        let mut st = self.lock();
        let Some(t) = st.entries.get(&correlation_id) else {
            st.counters.outcomes_unmatched += 1;
            return None;
        };
        if !is_executed(t.status) {
            st.counters.outcomes_not_sent += 1;
            return None;
        }
        if t.outcome_revision > 0 || st.issued.contains_key(&correlation_id) {
            st.counters.walk_outcomes_ignored += 1;
            return None;
        }
        st.issued.insert(correlation_id, 1);
        Some(1)
    }

    /// True while `revision` is still the latest one issued for this snapshot.
    fn is_current(&self, correlation_id: uuid::Uuid, revision: i64) -> bool {
        self.lock().issued.get(&correlation_id).copied() == Some(revision)
    }

    /// Compare a snapshot's prediction with what was observed.
    ///
    /// `observed_embedding` is the raw embedding of the verified outcome; when
    /// it is missing or unusable the outcome is recorded without a residual.
    /// A repeated callback replaces the earlier evidence, so duplicates and
    /// corrections never count twice.
    pub fn resolve(
        &self,
        correlation_id: uuid::Uuid,
        observed_embedding: Option<&[f32]>,
        success: Option<bool>,
    ) -> Resolution {
        match self.issue(correlation_id, None) {
            Ok(revision) => self.apply(correlation_id, revision, observed_embedding, success, None),
            Err(unresolved) => unresolved,
        }
    }

    /// Apply the outcome that was issued `revision`, unless a newer callback
    /// for the same snapshot has been issued since: then this one is stale
    /// and is dropped, whichever finished embedding first.
    fn apply(
        &self,
        correlation_id: uuid::Uuid,
        revision: i64,
        observed_embedding: Option<&[f32]>,
        success: Option<bool>,
        fingerprint: Option<&str>,
    ) -> Resolution {
        let model = self.model();
        let mut st = self.lock();
        if st.issued.get(&correlation_id).copied() != Some(revision) {
            st.counters.outcomes_superseded += 1;
            return Resolution::Superseded;
        }
        st.issued.remove(&correlation_id);
        let Some(mut t) = st.take(correlation_id) else {
            st.counters.outcomes_unmatched += 1;
            return Resolution::Unmatched;
        };
        let first = t.outcome_revision == 0;
        // Latents of another encoder revision are not comparable, and a
        // residual that is not finite is not a residual.
        let observed = observed_embedding
            .filter(|_| t.model_revision == model.revision() && t.model_revision == st.revision)
            .and_then(|e| model.project(e))
            .and_then(|z| {
                let prediction_error = l2(&t.predicted_next, &z);
                let baseline_error = l2(t.state(), &z);
                (prediction_error.is_finite() && baseline_error.is_finite()).then_some((z, prediction_error, baseline_error))
            });
        match observed {
            Some((z, prediction_error, baseline_error)) => {
                t.baseline_error = Some(baseline_error);
                t.surprise = st.calibrate(prediction_error, correlation_id);
                t.prediction_error = Some(prediction_error);
                t.observed_next = Some(z.to_vec());
                t.status = TransitionStatus::Ready;
            }
            None => {
                t.observed_next = None;
                t.prediction_error = None;
                t.baseline_error = None;
                t.surprise = None;
                t.status = TransitionStatus::Observed;
                st.counters.observations_missing += 1;
            }
        }
        t.success = success;
        t.outcome_fingerprint = fingerprint.map(str::to_string);
        t.observed_at = Some(now_secs());
        t.outcome_revision = revision;
        t.lifecycle_revision += 1;
        if first {
            st.counters.outcomes_resolved += 1;
        } else {
            st.counters.outcomes_repeated += 1;
        }
        st.insert(t.clone());
        st.rebuild_evidence();
        drop(st);
        self.persist(&t);
        Resolution::Resolved {
            revision: t.outcome_revision,
            prediction_error: t.prediction_error,
            baseline_error: t.baseline_error,
        }
    }

    /// Embed outcome text on a blocking thread, one at a time. Skipped when
    /// the revision it is for has already been superseded.
    async fn embed(&self, correlation_id: uuid::Uuid, revision: i64, text: String) -> Option<Vec<f32>> {
        let _one = self.embedding.lock().await;
        if !self.is_current(correlation_id, revision) {
            return None;
        }
        let embedder = self.embedder.read().unwrap_or_else(|e| e.into_inner()).clone();
        tokio::task::spawn_blocking(move || embedder(&text)).await.ok().flatten()
    }

    /// Embed a listener's reply and project it into the current latent
    /// space, for outcome learning outside the transition ledger. Inference
    /// runs on a blocking thread, one at a time like every other embedding
    /// here. Returns the latent with the revision of the projection that
    /// produced it; `None` when the mode is off, nothing is fitted, or the
    /// text cannot be embedded. Reads the model; changes nothing.
    pub async fn project_text(&self, text: String) -> Option<(Latent, i64)> {
        if self.mode == JepaMode::Off || text.trim().is_empty() || !self.model().is_fitted() {
            return None;
        }
        let embedding = {
            let _one = self.embedding.lock().await;
            let embedder = self.embedder.read().unwrap_or_else(|e| e.into_inner()).clone();
            tokio::task::spawn_blocking(move || embedder(&text)).await.ok().flatten()?
        };
        // Projected with the model current after inference: the revision
        // returned is the one the latent belongs to.
        let model = self.model();
        let projection = model.projection()?;
        Some((projection.project(&embedding)?, projection.revision()))
    }

    /// Resolve from outcome text. Returns at once. See [`Engine::resolve_outcome`].
    pub fn resolve_text(self: &Arc<Self>, correlation_id: uuid::Uuid, text: String, success: Option<bool>) {
        let fingerprint = outcome_fingerprint(&text, None, success);
        self.resolve_outcome(correlation_id, VerifiedOutcome { text, success, fingerprint });
    }

    /// Resolve from a verified outcome. Returns at once.
    ///
    /// The revision is issued here, synchronously, so callbacks keep the order
    /// they were stored in. Embedding inference then runs on a blocking
    /// thread, off the caller's path. Without a runtime, or past the in-flight
    /// bound, the outcome is recorded without an observation, under the same
    /// revision rule: it supersedes every older callback still being embedded.
    pub fn resolve_outcome(self: &Arc<Self>, correlation_id: uuid::Uuid, outcome: VerifiedOutcome) {
        let Ok(revision) = self.issue(correlation_id, None) else { return };
        self.apply_outcome(correlation_id, revision, outcome);
    }

    /// A backend-driven walk (`POST /walk`) handed its recommended action to
    /// the caller under `trace_id`: snapshot the decision and enter it as
    /// executed, so the walk's outcome can resolve it. The snapshot lives in
    /// the same bounded windows as every motor decision ([`LEDGER_CAP`]).
    /// `None` when off, unfitted, or when the walk visited no known node.
    pub fn record_walk_dispatch(
        &self,
        trace_id: uuid::Uuid,
        action: &str,
        domain: &str,
        path: &[i32],
        affect: Option<[f32; 3]>,
    ) -> Option<Transition> {
        let pending = self.capture(trace_id, action, domain, path, affect, None)?;
        Some(self.finish(pending, Delivery::Sent))
    }

    /// Resolve the first verified outcome of a walk trace. Returns at once.
    ///
    /// Unlike motor callbacks, a walk outcome is never corrected: a repeated
    /// outcome for the same trace changes nothing, as in the durable receipt
    /// (`db::persist_wake_feedback`). A trace without a snapshot (unknown,
    /// evicted, or never captured) is never fabricated. `error_kind` (for
    /// example `audience_flat`) is kept with the outcome as its lesson, so it
    /// is part of both the observation and the fingerprint. Returns whether
    /// the outcome was taken.
    pub fn record_walk_resolved(
        self: &Arc<Self>,
        trace_id: uuid::Uuid,
        outcome: &str,
        error_kind: Option<&str>,
        success: bool,
    ) -> bool {
        let Some(revision) = self.issue_first(trace_id) else { return false };
        let lesson = error_kind.map(|kind| format!("error_kind: {kind}"));
        self.apply_outcome(trace_id, revision, VerifiedOutcome::new(outcome, lesson.as_deref(), Some(success)));
        true
    }

    /// Apply an outcome that was issued `revision`: embedded off the caller's
    /// path when a runtime is available, otherwise recorded without one.
    fn apply_outcome(self: &Arc<Self>, correlation_id: uuid::Uuid, revision: i64, outcome: VerifiedOutcome) {
        let VerifiedOutcome { text, success, fingerprint } = outcome;
        let runtime = tokio::runtime::Handle::try_current().ok().filter(|_| !text.trim().is_empty());
        let Some(runtime) = runtime else {
            self.apply(correlation_id, revision, None, success, Some(&fingerprint));
            return;
        };
        if self.in_flight.fetch_add(1, Ordering::SeqCst) >= MAX_IN_FLIGHT {
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            self.apply(correlation_id, revision, None, success, Some(&fingerprint));
            return;
        }
        // Counted before the task exists, so `drain` cannot miss it.
        self.resolving.fetch_add(1, Ordering::SeqCst);
        let engine = self.clone();
        runtime.spawn(async move {
            let _outstanding = Outstanding(&engine);
            let embedding = engine.embed(correlation_id, revision, text).await;
            engine.apply(correlation_id, revision, embedding.as_deref(), success, Some(&fingerprint));
            engine.in_flight.fetch_sub(1, Ordering::SeqCst);
        });
    }

    /// Executed snapshots as reconciliation tickets. Take them before the
    /// authoritative record is read: a ticket is what proves, afterwards, that
    /// no live callback overtook that read.
    pub fn reconcile_tickets(&self) -> Vec<ReconcileTicket> {
        let st = self.lock();
        st.executed
            .iter()
            .filter_map(|(_, id)| st.entries.get(id))
            .map(|t| ReconcileTicket {
                correlation_id: t.correlation_id,
                status: t.status,
                outcome_fingerprint: t.outcome_fingerprint.clone(),
                basis: st.issued.get(&t.correlation_id).copied().unwrap_or(0).max(t.outcome_revision),
            })
            .collect()
    }

    /// Apply an outcome read from the authoritative record after `ticket` was
    /// taken, awaited: outcomes are replayed one after another and none is
    /// dropped for load.
    ///
    /// The motor gate commits a callback before the predictor hears of it, so
    /// a record read after the ticket is at least as new as every callback the
    /// ticket had seen. A callback that arrives later is newer than the read:
    /// then the replay is stale and changes nothing ([`Resolution::Superseded`]),
    /// both when the callback came before this call and when it comes while
    /// the replay is still being embedded.
    pub async fn resolve_reconciled(&self, ticket: &ReconcileTicket, outcome: VerifiedOutcome) -> Resolution {
        let correlation_id = ticket.correlation_id;
        let revision = match self.issue(correlation_id, Some(ticket.basis)) {
            Ok(revision) => revision,
            Err(unresolved) => return unresolved,
        };
        self.resolving.fetch_add(1, Ordering::SeqCst);
        let _outstanding = Outstanding(self);
        let VerifiedOutcome { text, success, fingerprint } = outcome;
        let embedding = if text.trim().is_empty() { None } else { self.embed(correlation_id, revision, text).await };
        self.apply(correlation_id, revision, embedding.as_deref(), success, Some(&fingerprint))
    }

    /// Rehydrate the ledger and its statistics from stored rows. Rows of
    /// another namespace or encoder are ignored, both windows are enforced,
    /// and the statistics are computed from what remains. Nothing is replayed
    /// into affect: there is nothing here that could be.
    pub fn restore(&self, rows: Vec<Transition>) -> usize {
        if self.mode == JepaMode::Off {
            return 0;
        }
        self.restore_as(self.model().revision(), rows)
    }

    fn restore_as(&self, revision: i64, rows: Vec<Transition>) -> usize {
        let mut st = self.lock();
        let mut restored = 0;
        for t in rows {
            if t.persona_key != self.persona_key
                || t.graph_key != self.graph_key().unwrap_or_default()
                || t.encoder_version != ENCODER_VERSION
                || t.model_revision != revision
                || !t.well_formed()
                || st.entries.contains_key(&t.correlation_id)
            {
                continue;
            }
            st.insert(t);
            restored += 1;
        }
        st.rebuild_evidence();
        st.counters.restored += restored as u64;
        restored
    }

    /// A copy of the snapshot for `correlation_id`, if the ledger holds one.
    pub fn transition(&self, correlation_id: uuid::Uuid) -> Option<Transition> {
        self.lock().entries.get(&correlation_id).cloned()
    }

    /// Read-only view of the recent latent trajectory for the expression
    /// layer. Nothing is counted, stored or changed by asking.
    ///
    /// Every latent returned belongs to the current projection revision:
    /// states and known regions are the unbroken run of current-revision
    /// decisions ending at the latest one (read from the ledger, not from a
    /// stored history), and the prediction and the surprise come from
    /// evidence of that revision only. `None` when off, unfitted, with no
    /// decision captured yet, or when the latest decision was encoded by
    /// another revision: a refit invalidates the trajectory until new
    /// decisions arrive, and then it starts over from those.
    ///
    /// `resolved_surprise` is the calibrated surprise of the most recently
    /// observed outcome that has one (so at least [`CALIBRATION_MIN`] other
    /// residuals of this revision existed when it resolved). Equal
    /// observation times are ordered by correlation id.
    pub fn trajectory_observation(&self) -> Option<TrajectoryObservation> {
        if self.mode == JepaMode::Off {
            return None;
        }
        let revision = self.model().revision();
        let st = self.lock();
        if revision == 0 || st.revision != revision {
            return None;
        }
        let mut keys: Vec<&OrderKey> = st
            .executed
            .iter()
            .rev()
            .take(TRAJECTORY_REGIONS + 1)
            .chain(st.pending.iter().rev().take(TRAJECTORY_REGIONS + 1))
            .collect();
        keys.sort();
        let recent: Vec<&Transition> = keys
            .iter()
            .rev()
            .take(TRAJECTORY_REGIONS + 1)
            .filter_map(|key| st.entries.get(&key.1))
            .take_while(|t| t.model_revision == revision && t.state().len() == LATENT_DIM)
            .collect();
        let latest = *recent.first()?;
        let latent = |v: &[f32]| {
            let mut z = [0.0f32; LATENT_DIM];
            z.copy_from_slice(v);
            z
        };
        let states = recent.iter().take(HISTORY).rev().map(|t| latent(t.state())).collect();
        // Persistence is the fallback for missing evidence, not a prediction
        // of no movement: only a learned expectation is reported.
        let predicted_next = (latest.predictor == "action_mean" && latest.predicted_next.len() == LATENT_DIM)
            .then(|| latent(&latest.predicted_next));
        // The error of an earlier prediction against what was then observed.
        let resolved_surprise = st
            .entries
            .values()
            .filter(|t| {
                t.model_revision == revision
                    && has_evidence(t.status)
                    && t.observed_next.is_some()
                    && t.prediction_error.is_some()
                    && t.surprise.is_some()
            })
            .max_by(|a, b| {
                micros(a.observed_at.unwrap_or(0.0))
                    .cmp(&micros(b.observed_at.unwrap_or(0.0)))
                    .then(a.correlation_id.cmp(&b.correlation_id))
            })
            .and_then(|t| t.surprise);
        let known_regions = recent[1..].iter().map(|t| latent(t.state())).collect();
        Some(TrajectoryObservation { revision, states, predicted_next, resolved_surprise, known_regions })
    }

    pub fn ledger_len(&self) -> usize {
        self.lock().entries.len()
    }

    /// Predictor skill, baseline versus predictor MRR, and prediction-error
    /// residuals, for `GET /diverger`.
    pub fn diagnostics(&self) -> serde_json::Value {
        let model = self.model();
        let action = self.action_model(model.revision());
        let st = self.lock();
        let mut by_status: HashMap<&'static str, usize> = HashMap::new();
        for t in st.entries.values() {
            *by_status.entry(t.status.as_str()).or_insert(0) += 1;
        }
        let durability = if self.store.get().is_none() {
            "memory"
        } else if self.is_degraded() {
            "degraded"
        } else {
            "durable"
        };
        let n = st.residuals.len();
        let (mut model_sq, mut baseline_sq, mut model_sum, mut baseline_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for r in &st.residuals {
            model_sum += r.prediction_error as f64;
            baseline_sum += r.baseline_error as f64;
            model_sq += (r.prediction_error as f64).powi(2);
            baseline_sq += (r.baseline_error as f64).powi(2);
        }
        let average = |sum: f64| if n == 0 { None } else { Some(sum / n as f64) };
        let actions: serde_json::Map<String, serde_json::Value> = st
            .actions
            .iter()
            .map(|(action, a)| {
                (
                    action.clone(),
                    serde_json::json!({
                        "encoded_outcomes": a.n,
                        "scored": a.scored,
                        "successes": a.successes,
                        // Smoothed; an unscored outcome moves nothing.
                        "success_rate": (a.successes as f64 + 2.0) / (a.scored as f64 + 4.0),
                    }),
                )
            })
            .collect();
        let walks = st.counters.walks_observed;
        let residuals = serde_json::json!({
            "n": n,
            "mean_prediction_error": average(model_sum),
            "mean_baseline_error": average(baseline_sum),
            // 1 − MSE(model) / MSE(persistence); positive means the prediction helped.
            "skill_vs_persistence": if n == 0 || baseline_sq <= 0.0 { None } else { Some(1.0 - model_sq / baseline_sq) },
            "recent": st.residuals.iter().rev().take(10).collect::<Vec<_>>(),
        });
        serde_json::json!({
            "mode": self.mode,
            "effective_mode": self.mode.effective(model.skill.skilled),
            "persona_key": self.persona_key,
            "graph_key": self.graph_key(),
            "durable": durability == "durable",
            "durability": durability,
            // Two separate things are measured here. Neither is an
            // action-conditioned ridge model: this build does not have one.
            "scope": {
                "structural": "graph_edge_prediction",
                "motor": "persistence_or_action_mean",
                "action_conditioned_ridge": false,
            },
            // Structural prediction: translation/ridge on graph edges (`model.skill`).
            "structural": {
                "kind": model.kind(),
                "active": model.kind() != ModelKind::Copy,
                "skill": model.skill(),
            },
            // Motor instrumentation: what followed delivered commands.
            "motor": {
                "predictors": ["persistence", "action_mean"],
                "action_mlp": &*action,
                "effective_mode": self.mode.effective(model.skill.skilled && action.skilled),
                "action_mean_after": ACTION_MIN_TRANSITIONS,
                "evidence_window": {
                    "executed": st.executed.len(),
                    "executed_cap": LEDGER_CAP,
                    "pending": st.pending.len(),
                    "pending_cap": PENDING_CAP,
                },
                "residuals": residuals,
            },
            "model": model.diagnostics(),
            "walks": {
                "observed": walks,
                "mean_control_surprise": if walks == 0 { None } else { Some(st.walk_control_sum / walks as f64) },
                "mean_predicted_surprise": if st.walk_predicted_count == 0 { None }
                    else { Some(st.walk_predicted_sum / st.walk_predicted_count as f64) },
                "last": st.last_walk,
            },
            "transitions": {
                "ledger": st.entries.len(),
                "by_status": by_status,
                "counters": st.counters,
            },
            "residuals": residuals,
            "actions": actions,
        })
    }
}

/// One outcome on its way to being applied. Dropping it (also on a panic)
/// tells [`Engine::drain`].
struct Outstanding<'a>(&'a Engine);

impl Drop for Outstanding<'_> {
    fn drop(&mut self) {
        if self.0.resolving.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.0.resolved.notify_waiters();
        }
    }
}

/// A reconciliation pass at work ([`Engine::begin_reconciliation`]). Dropping
/// it (also when the pass fails, or is cancelled by its time limit) tells
/// [`Engine::drain`].
pub struct Reconciliation<'a>(&'a Engine);

impl Drop for Reconciliation<'_> {
    fn drop(&mut self) {
        if self.0.reconciling.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.0.resolved.notify_waiters();
        }
    }
}

// ── Process-wide engine and the hooks the rest of RGW calls ────────────────
//
// Every hook is a no-op until `install` ran with a mode other than `off`.

static ENGINE: OnceLock<Option<Arc<Engine>>> = OnceLock::new();

/// A second `install` asked for something other than what is installed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallConflict {
    pub installed_mode: JepaMode,
    pub installed_persona_key: Option<String>,
}

impl std::fmt::Display for InstallConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "a latent predictor is already installed for this process (mode {}, namespace {:?})",
            self.installed_mode.as_str(),
            self.installed_persona_key
        )
    }
}

impl std::error::Error for InstallConflict {}

/// Install the process-wide engine (once, from `api::serve`). `Ok(None)` when
/// off. The engine is bound to one mode and one namespace for the life of the
/// process: asking again for the same is harmless, asking for another is an
/// error rather than a silent reuse of the first.
pub fn install(mode: JepaMode, persona_key: &str) -> Result<Option<Arc<Engine>>, InstallConflict> {
    let installed = ENGINE
        .get_or_init(|| (mode != JepaMode::Off).then(|| Arc::new(Engine::new(mode, persona_key))))
        .clone();
    let compatible = match &installed {
        Some(engine) => engine.mode() == mode && engine.persona_key() == persona_key,
        None => mode == JepaMode::Off,
    };
    if compatible {
        Ok(installed)
    } else {
        Err(InstallConflict {
            installed_mode: installed.as_ref().map(|e| e.mode()).unwrap_or(JepaMode::Off),
            installed_persona_key: installed.as_ref().map(|e| e.persona_key().to_string()),
        })
    }
}

pub fn engine() -> Option<Arc<Engine>> {
    ENGINE.get().cloned().flatten()
}

/// The `jepa` block of `GET /diverger`.
pub fn diagnostics() -> serde_json::Value {
    match engine() {
        Some(e) => e.diagnostics(),
        None => serde_json::json!({ "mode": "off" }),
    }
}

/// Diverger: a spontaneous walk completed.
pub fn on_walk(path: &[i32]) {
    if let Some(e) = engine() {
        e.observe_walk(path);
    }
}

/// Diverger: a motor command is about to be dispatched for this walk.
pub fn capture(
    cmd: &crate::motor::MotorCommand,
    path: &[i32],
    affect: [f32; 3],
    goal_domain: Option<&str>,
) -> Option<PendingDecision> {
    engine()?.capture(cmd.correlation_id, &cmd.action, &cmd.domain, path, Some(affect), goal_domain)
}

/// Diverger: dispatch returned.
pub fn on_dispatch(pending: Option<PendingDecision>, outcome: &crate::motor::DispatchOutcome) {
    if let (Some(e), Some(pending)) = (engine(), pending) {
        e.finish(pending, Delivery::from(outcome));
    }
}

/// Motor gate: a command was delivered (directly, or on approval).
pub fn on_sent(correlation_id: uuid::Uuid) {
    if let Some(e) = engine() {
        e.mark_sent(correlation_id);
    }
}

/// Motor gate: a proposed command was rejected.
pub fn on_rejected(correlation_id: uuid::Uuid) {
    if let Some(e) = engine() {
        e.mark_excluded(correlation_id);
    }
}

/// Motor gate: a verified outcome was durably stored. Returns immediately.
///
/// The caller holds the motor gate's outcome writer, so calls arrive in the
/// order the callbacks were durably stored; the revision is taken before this
/// returns.
pub fn on_outcome(callback: &crate::motor::MotorOutcome) {
    if let Some(e) = engine() {
        let outcome = VerifiedOutcome::new(&callback.outcome, callback.lesson.as_deref(), callback.success);
        e.resolve_outcome(callback.correlation_id, outcome);
    }
}

/// `POST /walk`: a persistent walk returned `action` to the backend under its
/// eligibility trace. Called only for traces that can take feedback.
pub fn on_walk_dispatch(trace_id: uuid::Uuid, action: &str, domain: &str, path: &[i32], affect: [f32; 3]) {
    if let Some(e) = engine() {
        e.record_walk_dispatch(trace_id, action, domain, path, Some(affect));
    }
}

/// `POST /outcomes`: the first outcome of a walk trace was durably stored.
/// Returns immediately; a repeated outcome changes nothing.
pub(crate) fn on_walk_outcome(callback: &crate::consolidation::WalkCallback) {
    if let Some(e) = engine() {
        let kind = callback.error_kind.map(crate::consolidation::ErrorKind::as_str);
        e.record_walk_resolved(callback.id, &callback.outcome, kind, callback.success);
    }
}

/// The text of an outcome that gets embedded as the observation.
pub fn outcome_text(outcome: &str, lesson: Option<&str>) -> String {
    match lesson.map(str::trim).filter(|l| !l.is_empty()) {
        Some(lesson) => format!("{outcome}\n{lesson}"),
        None => outcome.to_string(),
    }
}

#[cfg(test)]
#[path = "predictor_tests.rs"]
mod tests;
