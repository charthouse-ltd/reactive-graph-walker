//! Latent next-embedding predictor (RGW-JEPA, PR 1). Observe-only.
//!
//! The encoder is frozen: existing memory embeddings are centred and reduced
//! to [`LATENT_DIM`] dimensions by a PCA projection. On top of that sits a
//! ladder of next-embedding predictors, trained at boot from the edge set
//! (every `(source, edge_type, target)` is a training triple, in both
//! directions):
//!
//!   copy (cosine nearest neighbour, the control) → translation → ridge
//!
//! The model gates itself. Leave-one-edge-out ranking (MRR) must beat the
//! cosine baseline on *this* graph, by a margin and beyond its own noise;
//! otherwise it reports no skill and predicts nothing ([`ModelKind::Copy`]).
//!
//! Around a motor decision the engine records what it expected before acting
//! (a decision snapshot) and, once a verified outcome arrives, the residual
//! between expectation and observation. Nothing here feeds back into the walk,
//! the motor policy or affect: `RGW_JEPA_MODE` is `off` (default) or `observe`.
//!
//! This module has no database code. Durable storage is an optional
//! [`TransitionStore`]; without one the ledger lives in memory.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use serde::Serialize;

// ── Named constants. Tuning happens here, with a test. ─────────────────────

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

const FEATURES_MAX: usize = LATENT_DIM + MAX_RELATIONS + 1;
/// Embeddings sampled to fit the projection, and power iterations run on them.
const PCA_SAMPLE_CAP: usize = 2048;
const PCA_ITERATIONS: usize = 8;
const PCA_SEED: u64 = 0x5EED_1A7E_17_u64;
/// Ridge strength relative to the mean diagonal of the normal matrix.
const RIDGE_RELATIVE_LAMBDA: f64 = 0.1;
/// Pseudo-count pulling a relation's displacement towards zero (the copy model).
const TRANSLATION_SHRINK: f64 = 2.0;
/// Leave-one-edge-out evaluation bounds.
const LOO_EDGE_CAP: usize = 256;
const RANK_CANDIDATE_CAP: usize = 2048;
/// Self-gate: below these there is not enough evidence to claim anything.
pub const GATE_MIN_NODES: usize = 8;
pub const GATE_MIN_QUERIES: usize = 20;
/// Self-gate: the predictor's MRR must exceed the cosine baseline by this
/// factor, and the mean per-query gain must exceed this many standard errors.
pub const GATE_RELATIVE_MARGIN: f32 = 1.10;
pub const GATE_Z: f32 = 3.0;
/// Path centroid: most recent distinct nodes, geometric recency weights.
const CENTROID_NODES: usize = 8;
const CENTROID_DECAY: f32 = 0.8;
/// Action-conditioned mean residual: pseudo-count and minimum evidence.
const ACTION_SHRINK: f64 = 20.0;
pub const ACTION_MIN_TRANSITIONS: u32 = 20;
/// Bounds of the in-memory ledger and residual window.
pub const LEDGER_CAP: usize = 2048;
const RESIDUAL_CAP: usize = 256;
const CALIBRATION_MIN: usize = 8;
/// A proposal approved later than this no longer matches its snapshot.
pub const STALE_SECS: f64 = 900.0;
/// Outcome resolutions (embedding inference) allowed in flight at once.
const MAX_IN_FLIGHT: usize = 8;

pub type Latent = [f32; LATENT_DIM];

// ── Small numeric helpers ──────────────────────────────────────────────────

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

/// Cosine similarity; 0 when either vector has no length.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let d = norm(a) * norm(b);
    if d <= 1e-12 { 0.0 } else { dot(a, b) / d }
}

fn l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt()
}

fn now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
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
}

impl JepaMode {
    pub fn from_env_value(v: Option<&str>) -> JepaMode {
        match v.unwrap_or("").trim().to_ascii_lowercase().as_str() {
            "observe" => JepaMode::Observe,
            "off" | "" => JepaMode::Off,
            other => {
                tracing::warn!("[jepa] unknown RGW_JEPA_MODE={:?}; using off (valid: off|observe)", other);
                JepaMode::Off
            }
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            JepaMode::Off => "off",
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

/// Modified Gram-Schmidt over the `k` rows of `q`. A row that is (numerically)
/// inside the span of the rows before it is zeroed. Returns the rank.
fn orthonormalize(q: &mut [f32], k: usize, dim: usize) -> usize {
    let mut rank = 0;
    for j in 0..k {
        let original = norm(&q[j * dim..(j + 1) * dim]);
        for i in 0..j {
            let (head, tail) = q.split_at_mut(j * dim);
            let qi = &head[i * dim..(i + 1) * dim];
            let qj = &mut tail[..dim];
            let proj = dot(qi, qj);
            if proj != 0.0 {
                for d in 0..dim {
                    qj[d] -= proj * qi[d];
                }
            }
        }
        let row = &mut q[j * dim..(j + 1) * dim];
        let residual = norm(row);
        if !residual.is_finite() || original <= 0.0 || residual <= 1e-5 * original {
            row.fill(0.0);
        } else {
            for v in row.iter_mut() {
                *v /= residual;
            }
            rank += 1;
        }
    }
    rank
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

        // Evenly spaced sample, centred.
        let stride = n.div_ceil(PCA_SAMPLE_CAP).max(1);
        let sample: Vec<&[f32]> = embeddings.iter().step_by(stride).copied().collect();
        let m = sample.len();
        if m < 2 {
            return None;
        }
        let mut x = vec![0.0f32; m * dim];
        for (i, e) in sample.iter().enumerate() {
            for d in 0..dim {
                x[i * dim + d] = e[d] - mean[d];
            }
        }

        // Orthogonal iteration on XᵀX, applied implicitly.
        let k = LATENT_DIM.min(m - 1).min(dim);
        let mut rng = SplitMix(PCA_SEED);
        let mut q: Vec<f32> = (0..k * dim).map(|_| rng.next_f32()).collect();
        orthonormalize(&mut q, k, dim);
        let mut y = vec![0.0f32; m * k];
        let mut z = vec![0.0f32; k * dim];
        let mut rank = 0;
        for _ in 0..PCA_ITERATIONS {
            for i in 0..m {
                let xi = &x[i * dim..(i + 1) * dim];
                for j in 0..k {
                    y[i * k + j] = dot(xi, &q[j * dim..(j + 1) * dim]);
                }
            }
            z.fill(0.0);
            for i in 0..m {
                let xi = &x[i * dim..(i + 1) * dim];
                for j in 0..k {
                    let w = y[i * k + j];
                    if w != 0.0 {
                        let zj = &mut z[j * dim..(j + 1) * dim];
                        for d in 0..dim {
                            zj[d] += w * xi[d];
                        }
                    }
                }
            }
            q.copy_from_slice(&z);
            rank = orthonormalize(&mut q, k, dim);
        }
        if rank == 0 {
            return None;
        }

        let mut basis = vec![0.0f32; LATENT_DIM * dim];
        basis[..k * dim].copy_from_slice(&q);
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
            || rank > LATENT_DIM
            || mean.len() != dim
            || basis.len() != LATENT_DIM * dim
            || !finite(&mean)
            || !finite(&basis)
        {
            return None;
        }
        Some(Projection { dim, rank, revision, fitted_nodes, mean, basis })
    }

    /// `None` for an embedding of the wrong width or with non-finite values.
    pub fn project(&self, embedding: &[f32]) -> Option<Latent> {
        if embedding.len() != self.dim || embedding.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut z = [0.0f32; LATENT_DIM];
        for (j, out) in z.iter_mut().enumerate() {
            let row = &self.basis[j * self.dim..(j + 1) * self.dim];
            let mut acc = 0.0f32;
            for d in 0..self.dim {
                acc += (embedding[d] - self.mean[d]) * row[d];
            }
            *out = acc;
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
#[derive(Debug, Clone)]
pub struct NodeInput {
    pub id: i32,
    pub domain: String,
    pub embedding: Vec<f32>,
}

/// A graph edge as the predictor sees it.
#[derive(Debug, Clone)]
pub struct EdgeInput {
    pub source: i32,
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
}

/// Leave-one-edge-out evidence for (or against) the predictor on one graph.
#[derive(Debug, Clone, Serialize)]
pub struct Skill {
    pub nodes: usize,
    pub edges: usize,
    pub relations: usize,
    /// Ranking queries evaluated (each held-out edge, in both directions).
    pub queries: usize,
    /// The control: the better of the two cosine nearest-neighbour baselines.
    pub baseline_mrr: f32,
    pub baseline_mrr_raw_cosine: f32,
    pub baseline_mrr_latent_cosine: f32,
    pub translation_mrr: f32,
    pub ridge_mrr: f32,
    /// MRR of the better of translation and ridge.
    pub predictor_mrr: f32,
    pub candidate: ModelKind,
    /// Mean per-query reciprocal-rank gain over the baseline, and its standard error.
    pub mean_rr_gain: f32,
    pub gain_stderr: f32,
    pub skilled: bool,
    pub reason: &'static str,
}

impl Skill {
    fn none(nodes: usize, edges: usize, relations: usize, reason: &'static str) -> Skill {
        Skill {
            nodes,
            edges,
            relations,
            queries: 0,
            baseline_mrr: 0.0,
            baseline_mrr_raw_cosine: 0.0,
            baseline_mrr_latent_cosine: 0.0,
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
    relations: usize,
    translation: Vec<Latent>,
    /// `LATENT_DIM × features`, row-major. Empty when ridge was not fitted.
    ridge: Vec<f32>,
    features: usize,
    kind: ModelKind,
    skill: Skill,
    fit_micros: u64,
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

/// Feature vector of a ridge sample: state, one-hot relation, bias.
fn features(z: &Latent, relation: usize, relations: usize, out: &mut [f64]) {
    for i in 0..LATENT_DIM {
        out[i] = z[i] as f64;
    }
    for r in 0..relations {
        out[LATENT_DIM + r] = 0.0;
    }
    out[LATENT_DIM + relation] = 1.0;
    out[LATENT_DIM + relations] = 1.0;
}

fn mean(v: &[f32]) -> f32 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 }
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
            relations: 0,
            translation: Vec::new(),
            ridge: Vec::new(),
            features: 0,
            kind: ModelKind::Copy,
            skill: Skill::none(0, 0, 0, "not_fitted"),
            fit_micros: 0,
        }
    }

    /// Fit from a graph. `projection`, when given and compatible, is reused so
    /// latents stay comparable across restarts; otherwise a new one is fitted.
    /// Always returns a model: without enough data it is gated to `Copy`.
    pub fn fit(nodes: &[NodeInput], edges: &[EdgeInput], projection: Option<Projection>) -> Model {
        let started = std::time::Instant::now();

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
            None => Projection::fit(&refs, now_secs() as i64),
        };
        let Some(projection) = projection else {
            let mut model = Model::empty();
            model.skill = Skill::none(valid.len(), edges.len(), 0, "insufficient_data");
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
        let mut triples: Vec<(usize, usize, usize)> = Vec::new();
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
            triples.push((s, t, slot));
            pairs.entry((e.source, e.target)).or_insert((2 * slot) as u16);
            pairs.entry((e.target, e.source)).or_insert((2 * slot + 1) as u16);
        }

        let mut model = Model {
            projection: Some(projection),
            ids,
            latents,
            index,
            domain_centroids,
            edge_types,
            pairs,
            relations,
            translation: vec![[0.0; LATENT_DIM]; relations],
            ridge: Vec::new(),
            features: LATENT_DIM + relations + 1,
            kind: ModelKind::Copy,
            skill: Skill::none(0, 0, 0, "insufficient_data"),
            fit_micros: 0,
        };
        model.train(&triples, &raw);
        model.fit_micros = started.elapsed().as_micros() as u64;
        model
    }

    /// Fit translation and ridge, evaluate both leave-one-edge-out against the
    /// cosine baselines, and keep the better one only if it clears the gate.
    fn train(&mut self, triples: &[(usize, usize, usize)], raw: &[&[f32]]) {
        let n = self.latents.len();
        let relations = self.relations;
        let p = self.features;
        self.skill = Skill::none(n, triples.len(), relations, "insufficient_data");
        if triples.is_empty() || relations == 0 || p > FEATURES_MAX {
            return;
        }

        let displacement = |from: usize, to: usize| -> [f64; LATENT_DIM] {
            let mut y = [0.0f64; LATENT_DIM];
            for d in 0..LATENT_DIM {
                y[d] = (self.latents[to][d] - self.latents[from][d]) as f64;
            }
            y
        };

        // Translation: per directed relation, the sum and count of displacements.
        let mut sums = vec![[0.0f64; LATENT_DIM]; relations];
        let mut counts = vec![0.0f64; relations];
        // Ridge: normal equations over both directions of every edge.
        let mut a = vec![0.0f64; p * p];
        let mut b = vec![0.0f64; p * LATENT_DIM];
        let mut phi = [0.0f64; FEATURES_MAX];
        // Known targets of (from, relation), for filtered ranking.
        let mut known: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        for &(s, t, slot) in triples {
            for (from, to, rel) in [(s, t, 2 * slot), (t, s, 2 * slot + 1)] {
                let y = displacement(from, to);
                for d in 0..LATENT_DIM {
                    sums[rel][d] += y[d];
                }
                counts[rel] += 1.0;
                features(&self.latents[from], rel, relations, &mut phi[..p]);
                for i in 0..p {
                    if phi[i] == 0.0 {
                        continue;
                    }
                    for j in 0..p {
                        a[i * p + j] += phi[i] * phi[j];
                    }
                    for d in 0..LATENT_DIM {
                        b[i * LATENT_DIM + d] += phi[i] * y[d];
                    }
                }
                known.entry((from, rel)).or_default().push(to);
            }
        }

        let trace: f64 = (0..p).map(|i| a[i * p + i]).sum();
        let lambda = (RIDGE_RELATIVE_LAMBDA * trace / p as f64).max(1e-6);
        for i in 0..p {
            a[i * p + i] += lambda;
        }
        // A⁻¹ and W = A⁻¹B (p × LATENT_DIM), when A factorises.
        let mut inverse = vec![0.0f64; p * p];
        let mut weights = vec![0.0f64; p * LATENT_DIM];
        let ridge_ok = cholesky(&mut a, p);
        if ridge_ok {
            let mut column = vec![0.0f64; p];
            for i in 0..p {
                column.fill(0.0);
                column[i] = 1.0;
                cholesky_solve(&a, p, &mut column);
                for k in 0..p {
                    inverse[k * p + i] = column[k];
                }
            }
            for i in 0..p {
                for k in 0..p {
                    let w = inverse[i * p + k];
                    if w == 0.0 {
                        continue;
                    }
                    for d in 0..LATENT_DIM {
                        weights[i * LATENT_DIM + d] += w * b[k * LATENT_DIM + d];
                    }
                }
            }
        }

        // ── Leave-one-edge-out ranking ──
        let raw_norms: Vec<f32> = raw.iter().map(|e| norm(e)).collect();
        let candidate_stride = n.div_ceil(RANK_CANDIDATE_CAP).max(1);
        let candidates: Vec<usize> = (0..n).step_by(candidate_stride).collect();
        let edge_stride = triples.len().div_ceil(LOO_EDGE_CAP).max(1);
        // Reciprocal ranks per query: raw cosine, latent cosine, translation, ridge.
        let mut rr: Vec<[f32; 4]> = Vec::new();
        let mut phi_f = [0.0f64; FEATURES_MAX];
        let mut phi_b = [0.0f64; FEATURES_MAX];
        let mut u_f = vec![0.0f64; p];
        let mut u_b = vec![0.0f64; p];

        for &(s, t, slot) in triples.iter().step_by(edge_stride) {
            let (rel_f, rel_b) = (2 * slot, 2 * slot + 1);
            let y_f = displacement(s, t);
            let y_b = displacement(t, s);

            // Translation with this edge's own displacement removed.
            let held_out = |rel: usize, y: &[f64; LATENT_DIM], from: usize| -> Latent {
                let mut z = self.latents[from];
                let denom = (counts[rel] - 1.0).max(0.0) + TRANSLATION_SHRINK;
                for d in 0..LATENT_DIM {
                    z[d] += ((sums[rel][d] - y[d]) / denom) as f32;
                }
                z
            };
            let translation_f = held_out(rel_f, &y_f, s);
            let translation_b = held_out(rel_b, &y_b, t);

            // Ridge with both samples of this edge removed, in closed form:
            // held-out residuals = (I − H_SS)⁻¹ · in-sample residuals.
            let mut ridge_f = self.latents[s];
            let mut ridge_b = self.latents[t];
            if ridge_ok {
                features(&self.latents[s], rel_f, relations, &mut phi_f[..p]);
                features(&self.latents[t], rel_b, relations, &mut phi_b[..p]);
                for i in 0..p {
                    let (mut acc_f, mut acc_b) = (0.0f64, 0.0f64);
                    for k in 0..p {
                        acc_f += inverse[i * p + k] * phi_f[k];
                        acc_b += inverse[i * p + k] * phi_b[k];
                    }
                    u_f[i] = acc_f;
                    u_b[i] = acc_b;
                }
                let (mut h_ff, mut h_fb, mut h_bb) = (0.0f64, 0.0f64, 0.0f64);
                for i in 0..p {
                    h_ff += phi_f[i] * u_f[i];
                    h_fb += phi_f[i] * u_b[i];
                    h_bb += phi_b[i] * u_b[i];
                }
                let det = (1.0 - h_ff) * (1.0 - h_bb) - h_fb * h_fb;
                if det.abs() > 1e-9 {
                    for d in 0..LATENT_DIM {
                        let (mut fit_f, mut fit_b) = (0.0f64, 0.0f64);
                        for i in 0..p {
                            fit_f += phi_f[i] * weights[i * LATENT_DIM + d];
                            fit_b += phi_b[i] * weights[i * LATENT_DIM + d];
                        }
                        let (e_f, e_b) = (y_f[d] - fit_f, y_b[d] - fit_b);
                        let loo_f = ((1.0 - h_bb) * e_f + h_fb * e_b) / det;
                        let loo_b = (h_fb * e_f + (1.0 - h_ff) * e_b) / det;
                        ridge_f[d] += (y_f[d] - loo_f) as f32;
                        ridge_b[d] += (y_b[d] - loo_b) as f32;
                    }
                }
            }

            for (from, to, rel, translated, regressed) in
                [(s, t, rel_f, translation_f, ridge_f), (t, s, rel_b, translation_b, ridge_b)]
            {
                let others = known.get(&(from, rel));
                let score = |c: usize| -> [f32; 4] {
                    let raw_denominator = raw_norms[from] * raw_norms[c];
                    [
                        if raw_denominator <= 1e-12 { 0.0 } else { dot(raw[from], raw[c]) / raw_denominator },
                        cosine(&self.latents[from], &self.latents[c]),
                        -l2(&translated, &self.latents[c]),
                        -l2(&regressed, &self.latents[c]),
                    ]
                };
                let target = score(to);
                let mut better = [0.0f32; 4];
                let mut ties = [0.0f32; 4];
                for &c in &candidates {
                    if c == from || c == to || others.is_some_and(|o| o.contains(&c)) {
                        continue;
                    }
                    let scored = score(c);
                    for k in 0..4 {
                        if scored[k] > target[k] {
                            better[k] += 1.0;
                        } else if scored[k] == target[k] {
                            ties[k] += 1.0;
                        }
                    }
                }
                let mut row = [0.0f32; 4];
                for k in 0..4 {
                    row[k] = 1.0 / (1.0 + better[k] + ties[k] / 2.0);
                }
                rr.push(row);
            }
        }

        // ── Gate ──
        let column = |k: usize| -> Vec<f32> { rr.iter().map(|r| r[k]).collect() };
        let (raw_rr, latent_rr, translation_rr, ridge_rr) = (column(0), column(1), column(2), column(3));
        let (raw_mrr, latent_mrr) = (mean(&raw_rr), mean(&latent_rr));
        let (translation_mrr, ridge_mrr) = (mean(&translation_rr), mean(&ridge_rr));
        let baseline = if raw_mrr >= latent_mrr { &raw_rr } else { &latent_rr };
        let (candidate, predicted) = if ridge_ok && ridge_mrr > translation_mrr {
            (ModelKind::Ridge, &ridge_rr)
        } else {
            (ModelKind::Translation, &translation_rr)
        };
        let gains: Vec<f32> = predicted.iter().zip(baseline.iter()).map(|(m, c)| m - c).collect();
        let queries = gains.len();
        let gain = mean(&gains);
        let stderr = if queries > 1 {
            let variance = gains.iter().map(|g| (g - gain) * (g - gain)).sum::<f32>() / (queries - 1) as f32;
            (variance / queries as f32).sqrt()
        } else {
            0.0
        };
        let baseline_mrr = raw_mrr.max(latent_mrr);
        let predictor_mrr = translation_mrr.max(if ridge_ok { ridge_mrr } else { 0.0 });
        let enough = n >= GATE_MIN_NODES && queries >= GATE_MIN_QUERIES;
        let skilled = enough
            && gain > 0.0
            && predictor_mrr >= baseline_mrr * GATE_RELATIVE_MARGIN
            && gain >= GATE_Z * stderr;
        self.skill = Skill {
            nodes: n,
            edges: triples.len(),
            relations,
            queries,
            baseline_mrr,
            baseline_mrr_raw_cosine: raw_mrr,
            baseline_mrr_latent_cosine: latent_mrr,
            translation_mrr,
            ridge_mrr: if ridge_ok { ridge_mrr } else { 0.0 },
            predictor_mrr,
            candidate,
            mean_rr_gain: gain,
            gain_stderr: stderr,
            skilled,
            reason: if !enough {
                "insufficient_data"
            } else if skilled {
                "beats_cosine_baseline"
            } else {
                "no_skill_over_cosine_baseline"
            },
        };
        if !skilled {
            return;
        }

        // Final weights from every edge.
        for rel in 0..relations {
            let denom = counts[rel] + TRANSLATION_SHRINK;
            for d in 0..LATENT_DIM {
                self.translation[rel][d] = (sums[rel][d] / denom) as f32;
            }
        }
        if ridge_ok {
            let mut ridge = vec![0.0f32; LATENT_DIM * p];
            for d in 0..LATENT_DIM {
                for i in 0..p {
                    ridge[d * p + i] = weights[i * LATENT_DIM + d] as f32;
                }
            }
            self.ridge = ridge;
        }
        self.kind = candidate;
    }

    /// One prediction step: the expected next latent after following
    /// `relation` from `z`. No allocation. `Copy` (gated) returns `z`.
    #[inline]
    pub fn predict(&self, z: &Latent, relation: usize) -> Latent {
        if relation >= self.relations {
            return *z;
        }
        let mut out = *z;
        match self.kind {
            ModelKind::Copy => {}
            ModelKind::Translation => {
                let t = &self.translation[relation];
                for d in 0..LATENT_DIM {
                    out[d] += t[d];
                }
            }
            ModelKind::Ridge => {
                let p = self.features;
                for d in 0..LATENT_DIM {
                    let row = &self.ridge[d * p..(d + 1) * p];
                    let mut acc = row[LATENT_DIM + relation] + row[p - 1];
                    for i in 0..LATENT_DIM {
                        acc += row[i] * z[i];
                    }
                    out[d] += acc;
                }
            }
        }
        out
    }

    /// Bounded beam rollout towards `goal`: every directed relation is tried
    /// at each step, the `beam` best partial trajectories survive. Shadow
    /// only: the result is recorded, never acted on. No allocation.
    /// `None` while the model is gated.
    pub fn rollout(&self, start: &Latent, goal: &Latent, horizon: usize, beam: usize) -> Option<Rollout> {
        if self.kind == ModelKind::Copy || self.relations == 0 {
            return None;
        }
        #[derive(Clone, Copy)]
        struct Item {
            z: Latent,
            score: f32,
            first: usize,
        }
        let horizon = horizon.clamp(1, MAX_HORIZON);
        let beam = beam.clamp(1, MAX_BEAM);
        let blank = Item { z: *start, score: 0.0, first: usize::MAX };
        let mut frontier = [blank; MAX_BEAM];
        let mut width = 1;
        let mut evaluations = 0u32;
        let mut discount = 1.0f32;
        for _ in 0..horizon {
            let mut next = [blank; MAX_BEAM];
            let mut next_width = 0;
            for item in frontier.iter().take(width) {
                for relation in 0..self.relations {
                    let z = self.predict(&item.z, relation);
                    evaluations += 1;
                    let candidate = Item {
                        z,
                        score: item.score + discount * cosine(&z, goal),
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
        let mut best = frontier[0];
        for item in frontier.iter().take(width).skip(1) {
            if item.score > best.score {
                best = *item;
            }
        }
        Some(Rollout { first_relation: best.first, score: best.score, end: best.z, evaluations })
    }

    /// Surprise of a walk, hop by hop. `None` when no hop has both ends known.
    pub fn walk_surprise(&self, path: &[i32]) -> Option<WalkSurprise> {
        let (mut hops, mut control, mut predicted) = (0usize, 0.0f32, 0.0f32);
        for w in path.windows(2) {
            let (Some(&a), Some(&b)) = (self.index.get(&w[0]), self.index.get(&w[1])) else { continue };
            if a == b {
                continue;
            }
            let (za, zb) = (&self.latents[a], &self.latents[b]);
            let distance = 1.0 - cosine(za, zb);
            control += distance;
            predicted += match self.pairs.get(&(w[0], w[1])) {
                Some(&relation) if self.kind != ModelKind::Copy => {
                    1.0 - cosine(&self.predict(za, relation as usize), zb)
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

    /// The same weights on another rung of the ladder, for benchmarks and
    /// ablations. `None` when the model is gated or that rung was not fitted.
    pub fn as_kind(&self, kind: ModelKind) -> Option<Model> {
        let available = match kind {
            ModelKind::Copy => true,
            ModelKind::Translation => self.kind != ModelKind::Copy,
            ModelKind::Ridge => self.kind != ModelKind::Copy && !self.ridge.is_empty(),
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
            "latent_rank": self.projection.as_ref().map(|p| p.rank()).unwrap_or(0),
            "embedding_dim": self.projection.as_ref().map(|p| p.dim()).unwrap_or(0),
            "kind": self.kind,
            "active": self.kind != ModelKind::Copy,
            "edge_types": self.edge_types,
            "fit_micros": self.fit_micros,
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
            nodes.push(NodeInput { id: id + offset, domain: domain.to_string(), embedding });
        }
        for (source, target, edge_type) in [(id, id + 1, "leads_to"), (id, id + 2, "contrasts"), (id + 1, id + 2, "refines")] {
            edges.push(EdgeInput { source, target, edge_type: edge_type.to_string() });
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
    /// Number of outcome callbacks applied; a correction replaces, never adds.
    pub outcome_revision: i64,
    /// Shadow rollout summary, when the model is active and a goal is known.
    pub shadow: Option<serde_json::Value>,
}

impl Transition {
    /// The decision state (last block of the history).
    pub fn state(&self) -> &[f32] {
        let start = self.state_history.len().saturating_sub(LATENT_DIM);
        &self.state_history[start..]
    }

    /// Row shape the sidecar table enforces.
    pub fn well_formed(&self) -> bool {
        let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
        self.state_history.len() == HISTORY * LATENT_DIM
            && self.predicted_next.len() == LATENT_DIM
            && self.observed_next.as_ref().is_none_or(|o| o.len() == LATENT_DIM && finite(o))
            && finite(&self.state_history)
            && finite(&self.predicted_next)
    }
}

/// Durable sink for transitions. Implementations must not block.
pub trait TransitionStore: Send + Sync {
    fn save(&self, transition: &Transition);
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
pub struct PendingDecision(Transition);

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
    pub sent: u64,
    pub proposed: u64,
    pub excluded: u64,
    pub stale_excluded: u64,
    pub outcomes_resolved: u64,
    pub outcomes_repeated: u64,
    pub outcomes_unmatched: u64,
    pub outcomes_not_sent: u64,
    pub observations_missing: u64,
    pub restored: u64,
    pub storage_failures: u64,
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

struct State {
    ledger: VecDeque<Transition>,
    /// Decision states before the next one, oldest first (at most `HISTORY − 1`).
    history: VecDeque<Latent>,
    actions: HashMap<String, ActionStats>,
    residuals: VecDeque<Residual>,
    counters: Counters,
    walk_control_sum: f64,
    walk_predicted_sum: f64,
    walk_predicted_count: u64,
    last_walk: Option<WalkSurprise>,
}

impl State {
    fn new() -> State {
        State {
            ledger: VecDeque::new(),
            history: VecDeque::new(),
            actions: HashMap::new(),
            residuals: VecDeque::new(),
            counters: Counters::default(),
            walk_control_sum: 0.0,
            walk_predicted_sum: 0.0,
            walk_predicted_count: 0,
            last_walk: None,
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

    /// Surprise of `error` against earlier residuals: robust z-score mapped
    /// to 0..1. `None` until there are enough of them.
    fn calibrate(&self, error: f32) -> Option<f32> {
        if self.residuals.len() < CALIBRATION_MIN {
            return None;
        }
        let median = |v: &mut Vec<f32>| -> f32 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let m = v.len() / 2;
            if v.len() % 2 == 0 { (v[m - 1] + v[m]) / 2.0 } else { v[m] }
        };
        let mut errors: Vec<f32> = self.residuals.iter().map(|r| r.prediction_error).collect();
        let centre = median(&mut errors);
        let mut deviations: Vec<f32> = errors.iter().map(|e| (e - centre).abs()).collect();
        let mad = median(&mut deviations);
        let robust = (error - centre) / (1.4826 * mad + 1e-6);
        Some(((robust - 1.0) / 3.0).clamp(0.0, 1.0))
    }

    /// Remove what `t` contributed as evidence (before a correction replaces it).
    fn retract(&mut self, t: &Transition) {
        let Some(stats) = self.actions.get_mut(&t.action) else { return };
        if let Some(observed) = &t.observed_next {
            let state = t.state();
            stats.n = stats.n.saturating_sub(1);
            for d in 0..LATENT_DIM {
                stats.sum[d] -= (observed[d] - state[d]) as f64;
            }
            self.residuals.retain(|r| r.correlation_id != t.correlation_id);
        }
        if let Some(success) = t.success {
            stats.scored = stats.scored.saturating_sub(1);
            if success {
                stats.successes = stats.successes.saturating_sub(1);
            }
        }
    }

    /// Add `t` as evidence. `success: None` stays unscored.
    fn apply(&mut self, t: &Transition) {
        let stats = self.actions.entry(t.action.clone()).or_insert_with(ActionStats::new);
        if let Some(observed) = &t.observed_next {
            let state = t.state();
            stats.n += 1;
            for d in 0..LATENT_DIM {
                stats.sum[d] += (observed[d] - state[d]) as f64;
            }
            if let (Some(prediction_error), Some(baseline_error)) = (t.prediction_error, t.baseline_error) {
                self.residuals.push_back(Residual {
                    correlation_id: t.correlation_id,
                    action: t.action.clone(),
                    prediction_error,
                    baseline_error,
                    surprise: t.surprise,
                    observed_at: t.observed_at.unwrap_or(0.0),
                });
                while self.residuals.len() > RESIDUAL_CAP {
                    self.residuals.pop_front();
                }
            }
        }
        if let Some(success) = t.success {
            stats.scored += 1;
            if success {
                stats.successes += 1;
            }
        }
    }

    fn remember_state(&mut self, state: &[f32]) {
        let mut z = [0.0f32; LATENT_DIM];
        z.copy_from_slice(&state[..LATENT_DIM]);
        self.history.push_back(z);
        while self.history.len() > HISTORY - 1 {
            self.history.pop_front();
        }
    }

    fn insert(&mut self, t: Transition) {
        self.ledger.retain(|x| x.correlation_id != t.correlation_id);
        self.ledger.push_back(t);
        while self.ledger.len() > LEDGER_CAP {
            self.ledger.pop_front();
        }
    }

    fn position(&self, id: uuid::Uuid) -> Option<usize> {
        self.ledger.iter().rposition(|t| t.correlation_id == id)
    }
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
    /// Outcomes are resolved one at a time, in arrival order.
    resolution_lock: tokio::sync::Mutex<()>,
}

impl Engine {
    pub fn new(mode: JepaMode, persona_key: &str) -> Engine {
        let embedder: Embedder = Arc::new(|text: &str| crate::embed::embed_text(text).ok());
        Engine {
            mode,
            persona_key: persona_key.to_string(),
            model: RwLock::new(Arc::new(Model::empty())),
            state: Mutex::new(State::new()),
            store: OnceLock::new(),
            embedder: RwLock::new(embedder),
            in_flight: AtomicUsize::new(0),
            resolution_lock: tokio::sync::Mutex::new(()),
        }
    }

    pub fn mode(&self) -> JepaMode { self.mode }
    pub fn persona_key(&self) -> &str { &self.persona_key }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The current model. Callers evaluate against this one snapshot.
    pub fn model(&self) -> Arc<Model> {
        self.model.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Publish a fitted model. Ignored when the mode is off.
    pub fn publish(&self, model: Model) {
        if self.mode == JepaMode::Off {
            return;
        }
        *self.model.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(model);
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

    pub fn counters(&self) -> Counters {
        self.lock().counters.clone()
    }

    /// A storage failure must never change what the caller does next.
    fn persist(&self, t: &Transition) {
        let Some(store) = self.store.get() else { return };
        let saved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store.save(t)));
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
        let (predicted, predictor) = st.predict_action(action, &state);
        // Older states first; missing ones repeat the oldest available.
        let prior: Vec<Latent> = st.history.iter().copied().collect();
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
        drop(st);

        Some(PendingDecision(Transition {
            persona_key: self.persona_key.clone(),
            correlation_id,
            decision_at: now_secs(),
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
            shadow,
        }))
    }

    /// Enter a captured decision into the ledger once dispatch has returned.
    pub fn finish(&self, pending: PendingDecision, delivery: Delivery) -> Transition {
        let mut t = pending.0;
        let mut st = self.lock();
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
        st.remember_state(t.state());
        st.insert(t.clone());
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
        let pos = st.position(correlation_id)?;
        if st.ledger[pos].status != TransitionStatus::Decided {
            return None;
        }
        let now = now_secs();
        if now - st.ledger[pos].decision_at > STALE_SECS {
            st.ledger[pos].status = TransitionStatus::Excluded;
            st.counters.stale_excluded += 1;
        } else {
            st.ledger[pos].status = TransitionStatus::Sent;
            st.ledger[pos].sent_at = Some(now);
            st.counters.sent += 1;
        }
        let t = st.ledger[pos].clone();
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
        let pos = st.position(correlation_id)?;
        if st.ledger[pos].status != TransitionStatus::Decided {
            return None;
        }
        st.ledger[pos].status = TransitionStatus::Excluded;
        st.counters.excluded += 1;
        let t = st.ledger[pos].clone();
        drop(st);
        self.persist(&t);
        Some(t)
    }

    /// True when an outcome for this id could resolve a snapshot.
    pub fn awaiting(&self, correlation_id: uuid::Uuid) -> bool {
        let st = self.lock();
        st.position(correlation_id).is_some_and(|pos| {
            matches!(
                st.ledger[pos].status,
                TransitionStatus::Sent | TransitionStatus::Observed | TransitionStatus::Ready
            )
        })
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
        if self.mode == JepaMode::Off {
            return Resolution::Disabled;
        }
        let model = self.model();
        let mut st = self.lock();
        let Some(pos) = st.position(correlation_id) else {
            st.counters.outcomes_unmatched += 1;
            return Resolution::Unmatched;
        };
        if !matches!(
            st.ledger[pos].status,
            TransitionStatus::Sent | TransitionStatus::Observed | TransitionStatus::Ready
        ) {
            st.counters.outcomes_not_sent += 1;
            return Resolution::NotSent;
        }
        let previous = st.ledger[pos].clone();
        st.retract(&previous);

        let mut t = previous;
        // Latents of another encoder revision are not comparable.
        let observed = observed_embedding
            .filter(|_| t.model_revision == model.revision())
            .and_then(|e| model.project(e));
        match observed {
            Some(z) => {
                let prediction_error = l2(&t.predicted_next, &z);
                t.baseline_error = Some(l2(t.state(), &z));
                t.surprise = st.calibrate(prediction_error);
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
        t.observed_at = Some(now_secs());
        t.outcome_revision += 1;
        if t.outcome_revision == 1 {
            st.counters.outcomes_resolved += 1;
        } else {
            st.counters.outcomes_repeated += 1;
        }
        st.apply(&t);
        st.ledger[pos] = t.clone();
        drop(st);
        self.persist(&t);
        Resolution::Resolved {
            revision: t.outcome_revision,
            prediction_error: t.prediction_error,
            baseline_error: t.baseline_error,
        }
    }

    /// Resolve from outcome text. Embedding inference runs on a blocking
    /// thread, off the caller's path; without a runtime, or past the
    /// in-flight bound, the outcome is recorded without an observation.
    pub fn resolve_text(self: &Arc<Self>, correlation_id: uuid::Uuid, text: String, success: Option<bool>) {
        if self.mode == JepaMode::Off {
            return;
        }
        let runtime = tokio::runtime::Handle::try_current().ok();
        let Some(runtime) = runtime.filter(|_| self.awaiting(correlation_id) && !text.trim().is_empty()) else {
            self.resolve(correlation_id, None, success);
            return;
        };
        if self.in_flight.fetch_add(1, Ordering::SeqCst) >= MAX_IN_FLIGHT {
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            self.resolve(correlation_id, None, success);
            return;
        }
        let engine = self.clone();
        runtime.spawn(async move {
            let _serial = engine.resolution_lock.lock().await;
            let embedder = engine.embedder.read().unwrap_or_else(|e| e.into_inner()).clone();
            let embedding = tokio::task::spawn_blocking(move || embedder(&text)).await.ok().flatten();
            engine.resolve(correlation_id, embedding.as_deref(), success);
            engine.in_flight.fetch_sub(1, Ordering::SeqCst);
        });
    }

    /// Rehydrate the ledger and its statistics from stored rows (oldest
    /// first). Rows of another namespace or encoder are ignored. Nothing is
    /// replayed into affect: there is nothing here that could be.
    pub fn restore(&self, rows: Vec<Transition>) -> usize {
        if self.mode == JepaMode::Off {
            return 0;
        }
        let revision = self.model().revision();
        let mut st = self.lock();
        let mut restored = 0;
        for t in rows {
            if t.persona_key != self.persona_key
                || t.encoder_version != ENCODER_VERSION
                || t.model_revision != revision
                || !t.well_formed()
                || st.position(t.correlation_id).is_some()
            {
                continue;
            }
            if matches!(t.status, TransitionStatus::Ready | TransitionStatus::Observed) {
                st.apply(&t);
            }
            st.remember_state(t.state());
            st.insert(t);
            restored += 1;
        }
        st.counters.restored += restored as u64;
        restored
    }

    /// A copy of the snapshot for `correlation_id`, if the ledger holds one.
    pub fn transition(&self, correlation_id: uuid::Uuid) -> Option<Transition> {
        let st = self.lock();
        st.position(correlation_id).map(|pos| st.ledger[pos].clone())
    }

    pub fn ledger_len(&self) -> usize {
        self.lock().ledger.len()
    }

    /// Predictor skill, baseline versus predictor MRR, and prediction-error
    /// residuals, for `GET /diverger`.
    pub fn diagnostics(&self) -> serde_json::Value {
        let model = self.model();
        let st = self.lock();
        let mut by_status: HashMap<&'static str, usize> = HashMap::new();
        for t in &st.ledger {
            *by_status.entry(t.status.as_str()).or_insert(0) += 1;
        }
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
        serde_json::json!({
            "mode": self.mode,
            "persona_key": self.persona_key,
            "durable": self.store.get().is_some(),
            "model": model.diagnostics(),
            "walks": {
                "observed": walks,
                "mean_control_surprise": if walks == 0 { None } else { Some(st.walk_control_sum / walks as f64) },
                "mean_predicted_surprise": if st.walk_predicted_count == 0 { None }
                    else { Some(st.walk_predicted_sum / st.walk_predicted_count as f64) },
                "last": st.last_walk,
            },
            "transitions": {
                "ledger": st.ledger.len(),
                "by_status": by_status,
                "counters": st.counters,
            },
            "residuals": {
                "n": n,
                "mean_prediction_error": average(model_sum),
                "mean_baseline_error": average(baseline_sum),
                // 1 − MSE(model) / MSE(persistence); positive means the prediction helped.
                "skill_vs_persistence": if n == 0 || baseline_sq <= 0.0 { None } else { Some(1.0 - model_sq / baseline_sq) },
                "recent": st.residuals.iter().rev().take(10).collect::<Vec<_>>(),
            },
            "actions": actions,
        })
    }
}

// ── Process-wide engine and the hooks the rest of RGW calls ────────────────
//
// Every hook is a no-op until `install` ran with a mode other than `off`.

static ENGINE: OnceLock<Option<Arc<Engine>>> = OnceLock::new();

/// Install the process-wide engine (once, from `api::serve`). `None` when off.
pub fn install(mode: JepaMode, persona_key: &str) -> Option<Arc<Engine>> {
    ENGINE
        .get_or_init(|| (mode != JepaMode::Off).then(|| Arc::new(Engine::new(mode, persona_key))))
        .clone()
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
pub fn on_outcome(callback: &crate::motor::MotorOutcome) {
    if let Some(e) = engine() {
        let text = match callback.lesson.as_deref().map(str::trim).filter(|l| !l.is_empty()) {
            Some(lesson) => format!("{}\n{}", callback.outcome, lesson),
            None => callback.outcome.clone(),
        };
        e.resolve_text(callback.correlation_id, text, callback.success);
    }
}

#[cfg(test)]
#[path = "predictor_tests.rs"]
mod tests;
