//! Temporary sandbox graph for dreams, counterfactuals and hypotheses.
//!
//! Speculation needs somewhere to live that is not memory. A dream that
//! finds a shortcut, a "what if this were resolved", a guessed cause: each is
//! staged here as a [`SandboxNode`] or [`SandboxEdge`] in the
//! [`TemporalEpoch::Hypothetical`] epoch, with a coherence, an optional
//! prediction error, and an expiry.
//!
//! The write boundary is structural. This module holds no database handle
//! and cannot reach one: it is plain data and pure functions. Persistence is
//! two RGW-owned sidecar tables (`rgw_world_sandbox_nodes`,
//! `rgw_world_sandbox_edges`, see `db.rs`), and only explicit admin
//! promotion can persist validated edges to memory.
//!
//! Staged entries leave in one of three ways:
//!
//! - [`SandboxGraph::prune_expired`] drops them when their time is up;
//! - [`SandboxGraph::validate_and_promote`] rejects them at wake-validation;
//! - or the same call promotes them and hands them back in a
//!   [`PromotionBatch`]. Promotion changes a status in the sandbox and
//!   nothing else. Whether a promoted edge ever becomes a permanent edge is
//!   the caller's explicit decision, made with the batch in hand.
//!
//! Everything is bounded: [`MAX_SANDBOX_NODES`], [`MAX_SANDBOX_EDGES`], and
//! a time to live of at most [`MAX_SANDBOX_TTL_SECS`].

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::reasoning::{
    CausalEdge, CausalRelation, ConflictKind, DeductionReport, FactNode, MAX_NODE_LABEL_CHARS, MAX_REASONING_EDGES, MAX_REASONING_NODES, NodeStatus,
    ReasoningGraph, TemporalEpoch, deduce,
};

pub const MAX_SANDBOX_NODES: usize = 512;
pub const MAX_SANDBOX_EDGES: usize = 1024;
pub const MAX_SANDBOX_RELATION_CHARS: usize = 64;
/// How long a staged entry lives when the caller does not say: one day.
pub const DEFAULT_SANDBOX_TTL_SECS: f64 = 86_400.0;
/// Longest time to live a caller may ask for: thirty days.
pub const MAX_SANDBOX_TTL_SECS: f64 = 30.0 * 86_400.0;
/// The relation a dream shortcut is staged under. It has no causal reading.
pub const DREAM_SHORTCUT_RELATION: &str = "dream_insight";

/// Reserved speculative labels cannot be submitted as permanent edges.
pub fn speculative_relation(relation: &str) -> bool {
    matches!(relation.trim().split(['_', '-', ':', ' ']).next().unwrap_or_default().to_ascii_lowercase().as_str(),
        "dream" | "hypothesis" | "hypothetical" | "counterfactual" | "speculative")
}

/// `RGW_SANDBOX_ENABLED`: on unless explicitly disabled. Off means
/// nothing is staged and no sidecar table is created.
pub fn enabled_from_env_value(value: Option<&str>) -> bool {
    !matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("0" | "false" | "off"))
}

/// The namespace sandbox rows are stored under, shared with the predictor.
pub fn persona_key_from_env() -> String {
    std::env::var("RGW_JEPA_PERSONA_KEY").ok().filter(|k| !k.trim().is_empty()).unwrap_or_else(crate::persona_id)
}

/// Where a speculative entry came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxOrigin {
    Dream,
    Counterfactual,
    Hypothesis,
}

impl SandboxOrigin {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dream => "dream",
            Self::Counterfactual => "counterfactual",
            Self::Hypothesis => "hypothesis",
        }
    }

    pub fn from_stored(text: &str) -> Option<SandboxOrigin> {
        match text {
            "dream" => Some(Self::Dream),
            "counterfactual" => Some(Self::Counterfactual),
            "hypothesis" => Some(Self::Hypothesis),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxStatus {
    #[default]
    Staged,
    Promoted,
    Expired,
    Rejected,
}

impl SandboxStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Staged => "staged",
            Self::Promoted => "promoted",
            Self::Expired => "expired",
            Self::Rejected => "rejected",
        }
    }

    pub fn from_stored(text: &str) -> Option<SandboxStatus> {
        match text {
            "staged" => Some(Self::Staged),
            "promoted" => Some(Self::Promoted),
            "expired" => Some(Self::Expired),
            "rejected" => Some(Self::Rejected),
            _ => None,
        }
    }
}

/// A speculative fact: a node that does not exist in memory, or a different
/// status imagined for one that does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SandboxNode {
    pub id: i64,
    pub origin: SandboxOrigin,
    /// `Hypothetical` until promoted, then `Present`.
    pub epoch: TemporalEpoch,
    /// The fact's node id: a memory node (a counterfactual about it) or an
    /// id that exists only here.
    pub node: i32,
    pub label: String,
    /// The status imagined for the node.
    pub assumed_status: NodeStatus,
    pub coherence: f32,
    pub prediction_error: Option<f32>,
    pub created_at_secs: f64,
    pub expires_at_secs: f64,
    pub status: SandboxStatus,
}

/// A speculative edge between two nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SandboxEdge {
    pub id: i64,
    pub origin: SandboxOrigin,
    /// `Hypothetical` until promoted, then `Present`.
    pub epoch: TemporalEpoch,
    pub source_node: i32,
    pub target_node: i32,
    /// An edge type. One of the seven causal names is validated as that
    /// relation; anything else is associative.
    pub relation: String,
    pub weight: f32,
    pub emotional_charge: f32,
    pub coherence: f32,
    pub prediction_error: Option<f32>,
    pub created_at_secs: f64,
    pub expires_at_secs: f64,
    pub status: SandboxStatus,
}

/// A node to stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeCandidate {
    pub origin: SandboxOrigin,
    pub node: i32,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub assumed_status: NodeStatus,
    pub coherence: f32,
    #[serde(default)]
    pub prediction_error: Option<f32>,
    /// Seconds to live; [`DEFAULT_SANDBOX_TTL_SECS`] when absent.
    #[serde(default)]
    pub ttl_secs: Option<f64>,
}

/// An edge to stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeCandidate {
    pub origin: SandboxOrigin,
    pub source_node: i32,
    pub target_node: i32,
    pub relation: String,
    pub coherence: f32,
    #[serde(default)]
    pub prediction_error: Option<f32>,
    #[serde(default)]
    pub ttl_secs: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    Node,
    Edge,
}

/// Why an entry was not staged, or stored state was not accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SandboxError {
    /// The cap is reached and every entry is still staged and alive.
    Full { entry: EntryKind, limit: usize },
    /// Coherence must be finite and within `0..=1`.
    InvalidCoherence,
    InvalidEdgeWeight,
    /// A prediction error must be finite and not negative.
    InvalidPredictionError,
    /// A time to live must be finite, positive and at most [`MAX_SANDBOX_TTL_SECS`].
    InvalidTtl,
    InvalidTime,
    IdExhausted,
    InvalidRelation { limit: usize },
    LabelTooLong { limit: usize },
    SelfEdge,
    /// Stored state names the same id twice.
    DuplicateId { id: i64 },
}

impl std::fmt::Display for SandboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Full { entry, limit } => write!(f, "the sandbox already holds {limit} live staged {entry:?} entries"),
            Self::InvalidEdgeWeight => write!(f, "weight must be within 0..=1 and emotional_charge must be finite"),
            Self::InvalidCoherence => write!(f, "coherence must be within 0..=1"),
            Self::InvalidPredictionError => write!(f, "prediction_error must be finite and not negative"),
            Self::InvalidTtl => write!(f, "ttl_secs must be positive and at most {MAX_SANDBOX_TTL_SECS}"),
            Self::IdExhausted => write!(f, "sandbox id range exhausted"),
            Self::InvalidTime => write!(f, "timestamps must be finite"),
            Self::InvalidRelation { limit } => write!(f, "relation needs 1..={limit} characters"),
            Self::LabelTooLong { limit } => write!(f, "label is longer than {limit} characters"),
            Self::SelfEdge => write!(f, "an edge cannot relate a node to itself"),
            Self::DuplicateId { id } => write!(f, "sandbox id {id} appears twice"),
        }
    }
}

impl std::error::Error for SandboxError {}

/// The bounds a staged entry has to meet at wake-validation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PromotionGate {
    /// Lowest coherence that may be promoted.
    pub min_coherence: f32,
    /// Highest latent prediction error that may be promoted. An entry with
    /// no recorded error (the predictor is off) is judged on coherence alone.
    pub max_prediction_error: f32,
}

impl Default for PromotionGate {
    fn default() -> Self {
        PromotionGate { min_coherence: 0.6, max_prediction_error: 0.5 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RejectionReason {
    LowCoherence { coherence: f32, min: f32 },
    HighPredictionError { prediction_error: f32, max: f32 },
    /// An endpoint is neither in the graph nor a promotable sandbox node.
    UnknownNode { node: i32 },
    /// The graph already has this exact edge.
    Redundant,
    /// Adding it would exceed a bound of the reasoning graph.
    GraphBound,
    /// With it, the deduction has a conflict it did not have before.
    IntroducesConflict { conflict: ConflictKind, nodes: Vec<i32> },
    /// An associative edge between two facts that actively contradict each other.
    ContradictoryEndpoints,
    /// The deduction with it could not be completed, so it cannot be cleared.
    IncompleteDeduction,
    /// A sandbox node one of whose edges was rejected for a conflict.
    ConflictingEdge { edge: i64 },
    /// An edge that needs a sandbox node which was rejected.
    RejectedNode { node: i32 },
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Rejection {
    pub entry: EntryKind,
    pub id: i64,
    pub reason: RejectionReason,
}

/// What one wake-validation decided. The promoted entries are handed to the
/// caller and nothing has been written anywhere on their behalf.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct PromotionBatch {
    pub nodes: Vec<SandboxNode>,
    pub edges: Vec<SandboxEdge>,
    pub rejected: Vec<Rejection>,
    /// Staged entries whose time ran out before they were validated.
    pub expired: usize,
    /// Staged entries left as they are: an endpoint was not among the
    /// observed nodes, so waking life has said nothing about them yet.
    pub deferred: usize,
    /// The deduction report was refused or truncated: nothing was judged.
    pub refused: bool,
    /// Inserted memory edges. Zero for previews and pure validation.
    pub host_writes: u32,
    pub llm_calls: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct SandboxCounts {
    pub nodes: usize,
    pub edges: usize,
    pub staged: usize,
    pub promoted: usize,
    pub rejected: usize,
    pub expired: usize,
}

/// The sandbox of one `(persona_key, graph_key)`.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct SandboxGraph {
    nodes: Vec<SandboxNode>,
    edges: Vec<SandboxEdge>,
    next_id: i64,
}

fn valid_scores(coherence: f32, prediction_error: Option<f32>) -> Result<(), SandboxError> {
    if !(coherence.is_finite() && (0.0..=1.0).contains(&coherence)) {
        return Err(SandboxError::InvalidCoherence);
    }
    if prediction_error.is_some_and(|e| !e.is_finite() || e < 0.0) {
        return Err(SandboxError::InvalidPredictionError);
    }
    Ok(())
}

fn valid_relation(relation: &str) -> Result<(), SandboxError> {
    let length = relation.chars().count();
    if length == 0 || length > MAX_SANDBOX_RELATION_CHARS || relation.trim() != relation {
        return Err(SandboxError::InvalidRelation { limit: MAX_SANDBOX_RELATION_CHARS });
    }
    Ok(())
}

fn expiry(now_secs: f64, ttl_secs: Option<f64>) -> Result<f64, SandboxError> {
    if !now_secs.is_finite() {
        return Err(SandboxError::InvalidTime);
    }
    let ttl = ttl_secs.unwrap_or(DEFAULT_SANDBOX_TTL_SECS);
    if !(ttl.is_finite() && ttl > 0.0 && ttl <= MAX_SANDBOX_TTL_SECS) {
        return Err(SandboxError::InvalidTtl);
    }
    if now_secs + ttl <= now_secs || !(now_secs + ttl).is_finite() {
        return Err(SandboxError::InvalidTtl);
    }
    Ok(now_secs + ttl)
}

/// Make room for one more entry: drop what has expired, then the oldest
/// entry that was already judged. A live staged entry is never dropped.
fn make_room<T>(
    entries: &mut Vec<T>,
    limit: usize,
    now_secs: f64,
    expires: impl Fn(&T) -> f64,
    status: impl Fn(&T) -> SandboxStatus,
    id: impl Fn(&T) -> i64,
) -> bool {
    if entries.len() < limit {
        return true;
    }
    entries.retain(|entry| expires(entry) > now_secs);
    if entries.len() < limit {
        return true;
    }
    let rank = |s: SandboxStatus| match s {
        SandboxStatus::Expired => 0,
        SandboxStatus::Rejected => 1,
        SandboxStatus::Promoted => 2,
        SandboxStatus::Staged => 3,
    };
    let oldest = entries.iter().enumerate().filter(|(_, entry)| status(entry) != SandboxStatus::Staged).min_by_key(|(_, entry)| (rank(status(entry)), id(entry)));
    match oldest.map(|(index, _)| index) {
        Some(index) => {
            entries.remove(index);
            true
        }
        None => false,
    }
}

impl SandboxGraph {
    pub fn new() -> SandboxGraph {
        SandboxGraph::default()
    }

    /// Rebuild a sandbox from stored rows. Fails closed: rows that break a
    /// bound are an error, never a partly loaded sandbox. Whatever epoch was
    /// stored, an entry that is not promoted is `Hypothetical`.
    pub fn from_parts(mut nodes: Vec<SandboxNode>, mut edges: Vec<SandboxEdge>) -> Result<SandboxGraph, SandboxError> {
        if nodes.len() > MAX_SANDBOX_NODES {
            return Err(SandboxError::Full { entry: EntryKind::Node, limit: MAX_SANDBOX_NODES });
        }
        if edges.len() > MAX_SANDBOX_EDGES {
            return Err(SandboxError::Full { entry: EntryKind::Edge, limit: MAX_SANDBOX_EDGES });
        }
        let epoch = |status: SandboxStatus| if status == SandboxStatus::Promoted { TemporalEpoch::Present } else { TemporalEpoch::Hypothetical };
        let mut ids = HashSet::new();
        for node in &mut nodes {
            valid_scores(node.coherence, node.prediction_error)?;
            if node.label.chars().count() > MAX_NODE_LABEL_CHARS {
                return Err(SandboxError::LabelTooLong { limit: MAX_NODE_LABEL_CHARS });
            }
            if !(node.created_at_secs.is_finite() && node.expires_at_secs.is_finite() && node.expires_at_secs > node.created_at_secs) {
                return Err(SandboxError::InvalidTime);
            }
            if node.id < 0 || !ids.insert(node.id) {
                return Err(SandboxError::DuplicateId { id: node.id });
            }
            node.epoch = epoch(node.status);
        }
        for edge in &mut edges {
            valid_scores(edge.coherence, edge.prediction_error)?;
            valid_relation(&edge.relation)?;
            if !(0.0..=1.0).contains(&edge.weight) || !edge.emotional_charge.is_finite() {
                return Err(SandboxError::InvalidEdgeWeight);
            }
            if edge.source_node == edge.target_node {
                return Err(SandboxError::SelfEdge);
            }
            if !(edge.created_at_secs.is_finite() && edge.expires_at_secs.is_finite() && edge.expires_at_secs > edge.created_at_secs) {
                return Err(SandboxError::InvalidTime);
            }
            if edge.id < 0 || !ids.insert(edge.id) {
                return Err(SandboxError::DuplicateId { id: edge.id });
            }
            edge.epoch = epoch(edge.status);
        }
        nodes.sort_by_key(|node| node.id);
        edges.sort_by_key(|edge| edge.id);
        let next_id = ids.iter().max().map_or(Ok(0), |id| id.checked_add(1).ok_or(SandboxError::IdExhausted))?;
        Ok(SandboxGraph { nodes, edges, next_id })
    }

    pub fn nodes(&self) -> &[SandboxNode] {
        &self.nodes
    }

    pub fn edges(&self) -> &[SandboxEdge] {
        &self.edges
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty() && self.edges.is_empty()
    }

    pub fn counts(&self) -> SandboxCounts {
        let mut counts = SandboxCounts { nodes: self.nodes.len(), edges: self.edges.len(), ..SandboxCounts::default() };
        for status in self.nodes.iter().map(|n| n.status).chain(self.edges.iter().map(|e| e.status)) {
            match status {
                SandboxStatus::Staged => counts.staged += 1,
                SandboxStatus::Promoted => counts.promoted += 1,
                SandboxStatus::Rejected => counts.rejected += 1,
                SandboxStatus::Expired => counts.expired += 1,
            }
        }
        counts
    }

    /// Stage a speculative node. Staging the same `(origin, node)` again
    /// while the first is alive refreshes it (staged) or returns the verdict
    /// already reached (promoted, rejected) instead of adding a copy.
    pub fn stage_node(&mut self, candidate: NodeCandidate, now_secs: f64) -> Result<i64, SandboxError> {
        valid_scores(candidate.coherence, candidate.prediction_error)?;
        if candidate.label.chars().count() > MAX_NODE_LABEL_CHARS {
            return Err(SandboxError::LabelTooLong { limit: MAX_NODE_LABEL_CHARS });
        }
        let expires_at_secs = expiry(now_secs, candidate.ttl_secs)?;
        if let Some(known) = self.nodes.iter_mut().find(|n| n.origin == candidate.origin && n.node == candidate.node && n.expires_at_secs > now_secs) {
            if known.status == SandboxStatus::Staged {
                known.coherence = known.coherence.max(candidate.coherence);
                known.prediction_error = candidate.prediction_error.or(known.prediction_error);
                known.expires_at_secs = known.expires_at_secs.max(expires_at_secs);
                known.assumed_status = candidate.assumed_status;
                known.label = candidate.label;
            }
            return Ok(known.id);
        }
        let next = self.next_id.checked_add(1).ok_or(SandboxError::IdExhausted)?;
        if !make_room(&mut self.nodes, MAX_SANDBOX_NODES, now_secs, |n| n.expires_at_secs, |n| n.status, |n| n.id) {
            return Err(SandboxError::Full { entry: EntryKind::Node, limit: MAX_SANDBOX_NODES });
        }
        let id = self.next_id;
        self.next_id = next;
        self.nodes.push(SandboxNode {
            id,
            origin: candidate.origin,
            epoch: TemporalEpoch::Hypothetical,
            node: candidate.node,
            label: candidate.label,
            assumed_status: candidate.assumed_status,
            coherence: candidate.coherence,
            prediction_error: candidate.prediction_error,
            created_at_secs: now_secs,
            expires_at_secs,
            status: SandboxStatus::Staged,
        });
        Ok(id)
    }

    /// Distill only into an independently verified dream pair. A prediction
    /// cannot create another edge or raise the measured coherence. Without a
    /// consistent arrival, preserve the ordinary unscored dream candidate.
    pub(crate) fn stage_verified_replay(
        &mut self, source_node: i32, target_node: i32, coherence: f32,
        paths: &[crate::predictor::PlannedTrajectory], now: f64,
    ) -> Result<i64, SandboxError> {
        let prediction_error = paths.iter().take(5)
            .filter(|p| (2..=5).contains(&p.hops.len()) && p.energy.total > 0.
                && p.energy.contradiction_penalty == 0.
                && p.hops.last().is_some_and(|h| h.node_id == target_node))
            .max_by(|a, b| a.energy.total.total_cmp(&b.energy.total))
            .map(|p| p.energy.mean_uncertainty);
        self.stage_weighted_edge(EdgeCandidate {
            origin: SandboxOrigin::Dream, source_node, target_node,
            relation: "analogous_to".into(), coherence, prediction_error, ttl_secs: None,
        }, now, 0.22, 0.0)
    }

    /// Stage a speculative edge. Deduplicated like [`Self::stage_node`], by
    /// `(origin, source_node, target_node, relation)`.
    pub fn stage_edge(&mut self, candidate: EdgeCandidate, now_secs: f64) -> Result<i64, SandboxError> {
        let weight = candidate.coherence.min(0.5);
        self.stage_weighted_edge(candidate, now_secs, weight, 0.0)
    }

    pub(crate) fn stage_weighted_edge(&mut self, candidate: EdgeCandidate, now_secs: f64, weight: f32, emotional_charge: f32) -> Result<i64, SandboxError> {
        valid_scores(candidate.coherence, candidate.prediction_error)?;
        if !(0.0..=1.0).contains(&weight) || !emotional_charge.is_finite() {
            return Err(SandboxError::InvalidEdgeWeight);
        }
        valid_relation(&candidate.relation)?;
        if candidate.source_node == candidate.target_node {
            return Err(SandboxError::SelfEdge);
        }
        let expires_at_secs = expiry(now_secs, candidate.ttl_secs)?;
        if let Some(known) = self.edges.iter_mut().find(|e| {
            e.origin == candidate.origin
                && e.source_node == candidate.source_node
                && e.target_node == candidate.target_node
                && e.relation == candidate.relation
                && e.expires_at_secs > now_secs
        }) {
            if known.status == SandboxStatus::Staged {
                known.coherence = known.coherence.max(candidate.coherence);
                known.prediction_error = candidate.prediction_error.or(known.prediction_error);
                known.expires_at_secs = known.expires_at_secs.max(expires_at_secs);
            }
            return Ok(known.id);
        }
        let next = self.next_id.checked_add(1).ok_or(SandboxError::IdExhausted)?;
        if !make_room(&mut self.edges, MAX_SANDBOX_EDGES, now_secs, |e| e.expires_at_secs, |e| e.status, |e| e.id) {
            return Err(SandboxError::Full { entry: EntryKind::Edge, limit: MAX_SANDBOX_EDGES });
        }
        let id = self.next_id;
        self.next_id = next;
        self.edges.push(SandboxEdge {
            id,
            origin: candidate.origin,
            epoch: TemporalEpoch::Hypothetical,
            source_node: candidate.source_node,
            target_node: candidate.target_node,
            relation: candidate.relation,
            weight,
            emotional_charge,
            coherence: candidate.coherence,
            prediction_error: candidate.prediction_error,
            created_at_secs: now_secs,
            expires_at_secs,
            status: SandboxStatus::Staged,
        });
        Ok(id)
    }

    /// Drop every entry whose time is up, whatever its status. Returns how
    /// many were dropped.
    pub fn prune_expired(&mut self, now_secs: f64) -> usize {
        if !now_secs.is_finite() {
            return 0;
        }
        let before = self.nodes.len() + self.edges.len();
        self.nodes.retain(|node| node.expires_at_secs > now_secs);
        self.edges.retain(|edge| edge.expires_at_secs > now_secs);
        before - self.nodes.len() - self.edges.len()
    }

    /// Only lived facts may authorize a permanent edge. Sandbox assumptions
    /// must neither supply missing endpoints nor override observed statuses.
    pub(crate) fn validate_lived_edges(&mut self, graph: &ReasoningGraph, observed: Option<&[i32]>, gate: &PromotionGate, now: f64) -> PromotionBatch {
        let report = deduce(graph);
        if !report.conflicts.is_empty() {
            return PromotionBatch { refused: true, ..Default::default() };
        }
        // A caller can tighten the live gate, never relax it.
        let defaults = PromotionGate::default();
        let gate = PromotionGate {
            min_coherence: gate.min_coherence.max(defaults.min_coherence),
            max_prediction_error: gate.max_prediction_error.min(defaults.max_prediction_error),
        };
        let nodes = std::mem::take(&mut self.nodes);
        let batch = self.validate_and_promote(graph, &report, observed, &gate, now);
        self.nodes = nodes;
        self.prune_expired(now);
        batch
    }

    /// Wake-validation. Judge every staged entry against what is actually
    /// known, and promote what survives.
    ///
    /// `graph` is the lived graph and `report` its deduction. An entry is
    /// tried by adding it to a copy of the graph *as if it were present* and
    /// deducing again:
    ///
    /// - it is **rejected** when it misses the `gate`, names a node nobody
    ///   knows, repeats an edge, or the deduction with it shows a
    ///   contradiction, temporal cycle or supersession cycle that the
    ///   deduction without it did not;
    /// - it is **deferred** (left staged) when `observed_nodes` is given and
    ///   does not include its nodes: nothing was observed about it yet;
    /// - otherwise it is **promoted**, and later entries are judged with it
    ///   in place.
    ///
    /// Entries are judged in id order, nodes before edges, so the result is
    /// deterministic. Expired entries are counted and dropped. If `report`
    /// is refused or truncated nothing is judged (`refused`).
    ///
    /// The return value is the only effect outside this sandbox: no memory
    /// table is written, here or by the caller's persistence of the sandbox.
    pub fn validate_and_promote(
        &mut self,
        graph: &ReasoningGraph,
        report: &DeductionReport,
        observed_nodes: Option<&[i32]>,
        gate: &PromotionGate,
        now_secs: f64,
    ) -> PromotionBatch {
        let mut batch = PromotionBatch::default();
        if !now_secs.is_finite() || valid_scores(gate.min_coherence, Some(gate.max_prediction_error)).is_err()
            || graph.nodes.iter().any(|n| n.epoch == TemporalEpoch::Hypothetical)
        {
            batch.refused = true;
            return batch;
        }
        for status in self
            .nodes
            .iter_mut()
            .map(|n| (&mut n.status, n.expires_at_secs))
            .chain(self.edges.iter_mut().map(|e| (&mut e.status, e.expires_at_secs)))
            .filter(|(status, expires)| **status == SandboxStatus::Staged && *expires <= now_secs)
            .map(|(status, _)| status)
        {
            *status = SandboxStatus::Expired;
            batch.expired += 1;
        }
        // The supplied report may predate the graph. Recompute the baseline.
        let lived = deduce(graph);
        if report.error.is_some() || report.truncated || lived.error.is_some() || lived.truncated {
            batch.refused = true;
            self.prune_expired(now_secs);
            return batch;
        }

        let baseline: HashSet<(ConflictKind, Vec<i32>)> = lived.conflicts.iter().map(|c| (c.kind, c.nodes.clone())).collect();
        let observed: Option<HashSet<i32>> = observed_nodes.map(|nodes| nodes.iter().copied().collect());
        let seen = |node: i32| observed.as_ref().is_none_or(|set| set.contains(&node));
        let within_gate = |coherence: f32, prediction_error: Option<f32>| {
            if coherence < gate.min_coherence || !coherence.is_finite() {
                return Err(RejectionReason::LowCoherence { coherence, min: gate.min_coherence });
            }
            match prediction_error {
                Some(error) if error > gate.max_prediction_error || !error.is_finite() => {
                    Err(RejectionReason::HighPredictionError { prediction_error: error, max: gate.max_prediction_error })
                }
                _ => Ok(()),
            }
        };
        // What the deduction with a candidate has that the one without did not.
        let new_conflict = |trial: &ReasoningGraph, ends: &[i32]| {
            let tried = deduce(trial);
            if tried.error.is_some() || tried.truncated {
                return Some(RejectionReason::IncompleteDeduction);
            }
            tried
                .conflicts
                .into_iter()
                .find(|c| !baseline.contains(&(c.kind, c.nodes.clone()))
                    || (!ends.is_empty() && ends.iter().all(|id| c.nodes.contains(id))))
                .map(|c| RejectionReason::IntroducesConflict { conflict: c.kind, nodes: c.nodes })
        };

        let mut trial = graph.clone();
        let mut known: HashSet<i32> = trial.nodes.iter().map(|node| node.id).collect();
        // Include prior promotions so splitting a cycle across requests
        // cannot bypass validation. Current lived observations take priority.
        let mut assumed = HashSet::new();
        for node in self.nodes.iter().filter(|n| n.status == SandboxStatus::Promoted && n.expires_at_secs > now_secs) {
            assumed.insert(node.node);
            if known.insert(node.node) {
                trial.nodes.push(FactNode {
                    id: node.node, label: node.label.clone(), status: node.assumed_status,
                    epoch: TemporalEpoch::Present, stored_at_secs: Some(node.created_at_secs),
                });
            } else if let Some(current) = trial.nodes.iter_mut().find(|n| n.id == node.node && n.status == NodeStatus::Unknown) {
                current.status = node.assumed_status;
            }
        }
        for edge in self.edges.iter().filter(|e| e.status == SandboxStatus::Promoted && e.expires_at_secs > now_secs) {
            if let Some(relation) = CausalRelation::from_edge_type(&edge.relation) {
                let prior = CausalEdge { from: edge.source_node, relation, to: edge.target_node };
                if !trial.edges.contains(&prior) {
                    trial.edges.push(prior);
                }
            }
        }
        if new_conflict(&trial, &[]).is_some() {
            batch.refused = true;
            self.prune_expired(now_secs);
            return batch;
        }
        let mut node_verdict: HashMap<usize, Result<(), RejectionReason>> = HashMap::new();
        // Sandbox-only nodes placed in the trial graph, and those left waiting.
        let mut placed: HashMap<i32, usize> = HashMap::new();
        let mut waiting: HashSet<i32> = HashSet::new();

        let mut order: Vec<usize> = (0..self.nodes.len()).filter(|i| self.nodes[*i].status == SandboxStatus::Staged).collect();
        order.sort_by_key(|i| self.nodes[*i].id);
        for index in order {
            let node = &self.nodes[index];
            if let Err(reason) = within_gate(node.coherence, node.prediction_error) {
                node_verdict.insert(index, Err(reason));
                continue;
            }
            if !seen(node.node) {
                waiting.insert(node.node);
                batch.deferred += 1;
                continue;
            }
            if !assumed.insert(node.node) {
                node_verdict.insert(index, Err(RejectionReason::Redundant));
                continue;
            }
            if let Some(position) = trial.nodes.iter().position(|n| n.id == node.node) {
                // A counterfactual about a known node: imagine its status.
                let lived = trial.nodes[position].status;
                trial.nodes[position].status = node.assumed_status;
                let verdict = new_conflict(&trial, &[node.node]).map_or(Ok(()), Err);
                if verdict.is_err() {
                    trial.nodes[position].status = lived;
                }
                node_verdict.insert(index, verdict);
            } else if trial.nodes.len() >= MAX_REASONING_NODES {
                node_verdict.insert(index, Err(RejectionReason::GraphBound));
            } else {
                trial.nodes.push(FactNode {
                    id: node.node,
                    label: node.label.clone(),
                    status: node.assumed_status,
                    epoch: TemporalEpoch::Present,
                    stored_at_secs: Some(node.created_at_secs),
                });
                known.insert(node.node);
                placed.insert(node.node, index);
                node_verdict.insert(index, Ok(()));
            }
        }

        let mut edge_verdict: Vec<(usize, Result<(), RejectionReason>)> = Vec::new();
        let mut order: Vec<usize> = (0..self.edges.len()).filter(|i| self.edges[*i].status == SandboxStatus::Staged).collect();
        order.sort_by_key(|i| self.edges[*i].id);
        for index in order {
            let edge = &self.edges[index];
            let ends = [edge.source_node, edge.target_node];
            if let Err(reason) = within_gate(edge.coherence, edge.prediction_error) {
                edge_verdict.push((index, Err(reason)));
                continue;
            }
            if let Some(node) = ends.into_iter().find(|node| !known.contains(node) && !waiting.contains(node)) {
                edge_verdict.push((index, Err(RejectionReason::UnknownNode { node })));
                continue;
            }
            if ends.iter().any(|node| !seen(*node) || waiting.contains(node)) {
                batch.deferred += 1;
                continue;
            }
            let verdict = match CausalRelation::from_edge_type(&edge.relation) {
                Some(relation) => {
                    let candidate = CausalEdge { from: edge.source_node, relation, to: edge.target_node };
                    if trial.edges.contains(&candidate) {
                        Err(RejectionReason::Redundant)
                    } else if relation == CausalRelation::Contradicts && ends.iter().all(|id|
                        lived.node(*id).is_some_and(|n| n.status == NodeStatus::ObservedActive && !n.superseded))
                    {
                        let mut nodes = ends.to_vec();
                        nodes.sort_unstable();
                        Err(RejectionReason::IntroducesConflict { conflict: ConflictKind::Contradiction, nodes })
                    } else if trial.edges.len() >= MAX_REASONING_EDGES {
                        Err(RejectionReason::GraphBound)
                    } else {
                        trial.edges.push(candidate);
                        match new_conflict(&trial, &ends) {
                            Some(reason) => {
                                trial.edges.pop();
                                Err(reason)
                            }
                            None => Ok(()),
                        }
                    }
                }
                // No causal reading: nothing to deduce, but two facts that
                // actively contradict each other are not associated.
                None if lived.conflicts.iter().any(|c| c.kind == ConflictKind::Contradiction && ends.iter().all(|node| c.nodes.contains(node))) => {
                    Err(RejectionReason::ContradictoryEndpoints)
                }
                None => Ok(()),
            };
            edge_verdict.push((index, verdict));
        }

        // A sandbox-only node falls with an edge of its own that raised a
        // conflict, and takes its other edges with it.
        let mut fallen: HashSet<i32> = HashSet::new();
        for (index, verdict) in &edge_verdict {
            if matches!(verdict, Err(RejectionReason::IntroducesConflict { .. })) {
                let edge = &self.edges[*index];
                for node in [edge.source_node, edge.target_node] {
                    if let Some(node_index) = placed.get(&node)
                        && fallen.insert(node)
                    {
                        node_verdict.insert(*node_index, Err(RejectionReason::ConflictingEdge { edge: edge.id }));
                    }
                }
            }
        }
        for (index, verdict) in &mut edge_verdict {
            let edge = &self.edges[*index];
            if verdict.is_ok()
                && let Some(node) = [edge.source_node, edge.target_node].into_iter().find(|node| fallen.contains(node))
            {
                *verdict = Err(RejectionReason::RejectedNode { node });
            }
        }

        if !fallen.is_empty() {
            trial.nodes.retain(|n| !fallen.contains(&n.id));
            trial.edges.retain(|e| !fallen.contains(&e.from) && !fallen.contains(&e.to));
            if new_conflict(&trial, &[]).is_some() {
                batch.refused = true;
                self.prune_expired(now_secs);
                return batch;
            }
        }
        let mut node_verdict: Vec<_> = node_verdict.into_iter().collect();
        node_verdict.sort_by_key(|(index, _)| self.nodes[*index].id);
        for (index, verdict) in node_verdict {
            let node = &mut self.nodes[index];
            match verdict {
                Ok(()) => {
                    node.status = SandboxStatus::Promoted;
                    node.epoch = TemporalEpoch::Present;
                    batch.nodes.push(node.clone());
                }
                Err(reason) => {
                    node.status = SandboxStatus::Rejected;
                    batch.rejected.push(Rejection { entry: EntryKind::Node, id: node.id, reason });
                }
            }
        }
        for (index, verdict) in edge_verdict {
            let edge = &mut self.edges[index];
            match verdict {
                Ok(()) => {
                    edge.status = SandboxStatus::Promoted;
                    edge.epoch = TemporalEpoch::Present;
                    batch.edges.push(edge.clone());
                }
                Err(reason) => {
                    edge.status = SandboxStatus::Rejected;
                    batch.rejected.push(Rejection { entry: EntryKind::Edge, id: edge.id, reason });
                }
            }
        }
        self.prune_expired(now_secs);
        batch
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning::{CausalRelation::*, NodeStatus::*, evaluate_graph};

    fn graph(nodes: &[(i32, NodeStatus)], edges: &[(i32, CausalRelation, i32)]) -> ReasoningGraph {
        ReasoningGraph {
            nodes: nodes.iter().map(|(id, status)| FactNode::new(*id, format!("fact {id}"), *status)).collect(),
            edges: edges.iter().map(|(from, relation, to)| CausalEdge { from: *from, relation: *relation, to: *to }).collect(),
        }
    }

    fn edge(origin: SandboxOrigin, source: i32, relation: &str, target: i32, coherence: f32) -> EdgeCandidate {
        EdgeCandidate { origin, source_node: source, target_node: target, relation: relation.into(), coherence, prediction_error: None, ttl_secs: None }
    }

    fn node(node: i32, status: NodeStatus) -> NodeCandidate {
        NodeCandidate { origin: SandboxOrigin::Hypothesis, node, label: format!("what if {node}"), assumed_status: status, coherence: 0.9, prediction_error: None, ttl_secs: None }
    }

    fn validate(sandbox: &mut SandboxGraph, g: &ReasoningGraph, observed: Option<&[i32]>, now: f64) -> PromotionBatch {
        sandbox.validate_and_promote(g, &evaluate_graph(g), observed, &PromotionGate::default(), now)
    }

    #[test]
    fn staging_is_validated_bounded_and_always_hypothetical() {
        let mut sandbox = SandboxGraph::new();
        let good = edge(SandboxOrigin::Dream, 1, DREAM_SHORTCUT_RELATION, 2, 0.8);
        for (bad, error) in [
            (EdgeCandidate { coherence: f32::NAN, ..good.clone() }, SandboxError::InvalidCoherence),
            (EdgeCandidate { coherence: 1.5, ..good.clone() }, SandboxError::InvalidCoherence),
            (EdgeCandidate { prediction_error: Some(-0.1), ..good.clone() }, SandboxError::InvalidPredictionError),
            (EdgeCandidate { prediction_error: Some(f32::INFINITY), ..good.clone() }, SandboxError::InvalidPredictionError),
            (EdgeCandidate { ttl_secs: Some(0.0), ..good.clone() }, SandboxError::InvalidTtl),
            (EdgeCandidate { ttl_secs: Some(MAX_SANDBOX_TTL_SECS + 1.0), ..good.clone() }, SandboxError::InvalidTtl),
            (EdgeCandidate { relation: String::new(), ..good.clone() }, SandboxError::InvalidRelation { limit: MAX_SANDBOX_RELATION_CHARS }),
            (EdgeCandidate { relation: "x".repeat(MAX_SANDBOX_RELATION_CHARS + 1), ..good.clone() }, SandboxError::InvalidRelation { limit: MAX_SANDBOX_RELATION_CHARS }),
            (EdgeCandidate { target_node: 1, ..good.clone() }, SandboxError::SelfEdge),
        ] {
            assert_eq!(sandbox.stage_edge(bad, 100.0), Err(error));
        }
        assert_eq!(sandbox.stage_edge(good.clone(), f64::NAN), Err(SandboxError::InvalidTime));
        assert_eq!(sandbox.stage_node(NodeCandidate { label: "x".repeat(MAX_NODE_LABEL_CHARS + 1), ..node(5, Unknown) }, 100.0), Err(SandboxError::LabelTooLong { limit: MAX_NODE_LABEL_CHARS }));
        assert!(sandbox.is_empty(), "a refused candidate leaves nothing behind");

        let id = sandbox.stage_edge(good.clone(), 100.0).unwrap();
        let staged = &sandbox.edges()[0];
        assert_eq!((staged.id, staged.epoch, staged.status), (id, TemporalEpoch::Hypothetical, SandboxStatus::Staged));
        assert_eq!((staged.created_at_secs, staged.expires_at_secs), (100.0, 100.0 + DEFAULT_SANDBOX_TTL_SECS));
        // The same proposal again refreshes the entry instead of copying it.
        assert_eq!(sandbox.stage_edge(EdgeCandidate { coherence: 0.95, ttl_secs: Some(10.0), ..good.clone() }, 200.0), Ok(id));
        assert_eq!(sandbox.edges().len(), 1);
        assert_eq!((sandbox.edges()[0].coherence, sandbox.edges()[0].expires_at_secs), (0.95, 100.0 + DEFAULT_SANDBOX_TTL_SECS));
        let node_id = sandbox.stage_node(node(7, ObservedActive), 100.0).unwrap();
        assert_eq!(sandbox.stage_node(node(7, Resolved), 150.0), Ok(node_id));
        assert_eq!((sandbox.nodes().len(), sandbox.nodes()[0].assumed_status, sandbox.nodes()[0].epoch), (1, Resolved, TemporalEpoch::Hypothetical));
        assert_ne!(node_id, id, "nodes and edges share one id space");
    }

    #[test]
    fn caps_hold_and_a_live_staged_entry_is_never_evicted() {
        let mut sandbox = SandboxGraph::new();
        for i in 0..MAX_SANDBOX_EDGES as i32 {
            sandbox.stage_edge(EdgeCandidate { ttl_secs: Some(if i == 0 { 10.0 } else { 1000.0 }), ..edge(SandboxOrigin::Dream, i, "similar", i + 1, 0.9) }, 0.0).unwrap();
        }
        let extra = edge(SandboxOrigin::Dream, -1, "similar", -2, 0.9);
        assert_eq!(sandbox.stage_edge(extra.clone(), 5.0), Err(SandboxError::Full { entry: EntryKind::Edge, limit: MAX_SANDBOX_EDGES }));
        assert_eq!(sandbox.edges().len(), MAX_SANDBOX_EDGES);
        // Once one entry has expired there is room again.
        assert!(sandbox.stage_edge(extra, 11.0).is_ok());
        assert_eq!(sandbox.edges().len(), MAX_SANDBOX_EDGES);
        assert!(sandbox.edges().iter().all(|e| e.source_node != 0));

        // A judged entry gives way to a new one; staged ones stay.
        let mut sandbox = SandboxGraph::new();
        for i in 0..MAX_SANDBOX_NODES as i32 {
            sandbox.stage_node(NodeCandidate { coherence: if i == 3 { 0.1 } else { 0.9 }, ..node(1000 + i, Unknown) }, 0.0).unwrap();
        }
        assert_eq!(sandbox.stage_node(node(1, Unknown), 1.0), Err(SandboxError::Full { entry: EntryKind::Node, limit: MAX_SANDBOX_NODES }));
        let g = graph(&[(1, Unknown)], &[]);
        let batch = validate(&mut sandbox, &g, Some(&[1003]), 1.0);
        assert_eq!((batch.rejected.len(), batch.deferred, batch.nodes.len()), (1, MAX_SANDBOX_NODES - 1, 0));
        assert!(sandbox.stage_node(node(1, Unknown), 1.0).is_ok());
        assert_eq!(sandbox.nodes().len(), MAX_SANDBOX_NODES);
        assert!(sandbox.nodes().iter().all(|n| n.node != 1003), "the rejected entry made room");
        assert!(SandboxGraph::from_parts(sandbox.nodes().to_vec(), Vec::new()).is_ok());
        let mut over = sandbox.nodes().to_vec();
        over.push(SandboxNode { id: i64::MAX, ..over[0].clone() });
        assert_eq!(SandboxGraph::from_parts(over, Vec::new()), Err(SandboxError::Full { entry: EntryKind::Node, limit: MAX_SANDBOX_NODES }));
    }

    #[test]
    fn expiry_prunes_by_time_and_validation_counts_what_ran_out() {
        let mut sandbox = SandboxGraph::new();
        sandbox.stage_edge(EdgeCandidate { ttl_secs: Some(10.0), ..edge(SandboxOrigin::Dream, 1, "similar", 2, 0.9) }, 0.0).unwrap();
        sandbox.stage_edge(EdgeCandidate { ttl_secs: Some(100.0), ..edge(SandboxOrigin::Dream, 2, "similar", 3, 0.9) }, 0.0).unwrap();
        sandbox.stage_node(NodeCandidate { ttl_secs: Some(10.0), ..node(9, Unknown) }, 0.0).unwrap();
        assert_eq!(sandbox.prune_expired(f64::NAN), 0);
        assert_eq!(sandbox.prune_expired(9.9), 0);
        let mut copy = sandbox.clone();
        assert_eq!(copy.prune_expired(10.0), 2, "an entry is gone at its expiry time");
        assert_eq!((copy.nodes().len(), copy.edges().len()), (0, 1));

        let g = graph(&[(1, Unknown), (2, Unknown), (3, Unknown)], &[]);
        let batch = validate(&mut sandbox, &g, None, 50.0);
        assert_eq!((batch.expired, batch.edges.len(), batch.rejected.len()), (2, 1, 0));
        assert_eq!(batch.edges[0].target_node, 3, "an expired entry is never promoted");
        assert_eq!(sandbox.counts(), SandboxCounts { nodes: 0, edges: 1, staged: 0, promoted: 1, rejected: 0, expired: 0 });
        assert_eq!(sandbox.prune_expired(100.0), 1, "a promoted entry leaves with its expiry too");
    }

    #[test]
    fn lived_gate_refuses_active_conflicts_and_never_uses_hypothetical_endpoints() {
        let mut sandbox = SandboxGraph::new();
        sandbox.stage_node(node(3, ObservedActive), 0.0).unwrap();
        sandbox.stage_edge(edge(SandboxOrigin::Dream, 1, "related", 3, 0.9), 0.0).unwrap();
        let facts = [(1, ObservedActive), (2, ObservedActive)];
        for edges in [vec![(1, Contradicts, 2)], vec![(1, HappenedBefore, 2), (2, HappenedBefore, 1)],
                      vec![(1, Supersedes, 2), (2, Supersedes, 1)]] {
            let batch = sandbox.validate_lived_edges(&graph(&facts, &edges), None, &PromotionGate::default(), 1.0);
            assert!(batch.refused && batch.edges.is_empty());
            assert_eq!(sandbox.counts().staged, 2);
        }
        let batch = sandbox.validate_lived_edges(&graph(&facts, &[]), None, &PromotionGate::default(), 1.0);
        assert!(matches!(batch.rejected[0].reason, RejectionReason::UnknownNode { node: 3 }));
        assert_eq!(sandbox.counts().promoted, 0);
    }

    #[test]
    fn wake_validation_promotes_what_holds_and_rejects_what_conflicts() {
        // Lived: 1 and 2 actively contradict; 3 happened before 4; 5 supersedes 6.
        let g = graph(
            &[(1, ObservedActive), (2, ObservedActive), (3, ObservedActive), (4, ObservedActive), (5, ObservedActive), (6, ObservedActive), (7, ObservedActive), (8, Unknown)],
            &[(1, Contradicts, 2), (3, HappenedBefore, 4), (5, Supersedes, 6)],
        );
        let before = evaluate_graph(&g);
        assert_eq!(before.conflicts.len(), 1, "the lived contradiction is the baseline");
        let mut sandbox = SandboxGraph::new();
        let d = SandboxOrigin::Dream;
        let ids: Vec<i64> = [
            edge(d, 3, DREAM_SHORTCUT_RELATION, 8, 0.9),                       // 0 distant shortcut: fine
            edge(d, 7, "contradicts", 3, 0.9),                                 // 1 a new active contradiction
            edge(d, 4, "happened_before", 3, 0.9),                             // 2 closes a temporal cycle
            edge(d, 6, "supersedes", 5, 0.9),                                  // 3 closes a supersession cycle
            edge(d, 1, DREAM_SHORTCUT_RELATION, 2, 0.9),                       // 4 associates two contradicting facts
            edge(d, 7, "causes", 8, 0.3),                                      // 5 incoherent
            EdgeCandidate { prediction_error: Some(0.9), ..edge(d, 7, "supports", 8, 0.9) }, // 6 too surprising
            edge(d, 7, "similar", 99, 0.9),                                    // 7 unknown node
            edge(d, 5, "supersedes", 6, 0.9),                                  // 8 already known
            edge(SandboxOrigin::Hypothesis, 7, "causes", 8, 0.9),              // 9 a valid causal hypothesis
            EdgeCandidate { prediction_error: Some(0.1), ..edge(SandboxOrigin::Counterfactual, 2, "contradicts", 1, 0.9) }, // 10 the lived conflict itself
        ]
        .into_iter()
        .map(|candidate| sandbox.stage_edge(candidate, 0.0).unwrap())
        .collect();

        let batch = sandbox.validate_and_promote(&g, &before, None, &PromotionGate::default(), 1.0);
        let promoted: Vec<i64> = batch.edges.iter().map(|e| e.id).collect();
        assert_eq!(promoted, [ids[0], ids[9]]);
        assert!(batch.edges.iter().all(|e| e.status == SandboxStatus::Promoted && e.epoch == TemporalEpoch::Present));
        let reasons: Vec<(i64, RejectionReason)> = batch.rejected.iter().map(|r| (r.id, r.reason.clone())).collect();
        assert_eq!(reasons, [
            (ids[1], RejectionReason::IntroducesConflict { conflict: ConflictKind::Contradiction, nodes: vec![3, 7] }),
            (ids[2], RejectionReason::IntroducesConflict { conflict: ConflictKind::TemporalCycle, nodes: vec![3, 4] }),
            (ids[3], RejectionReason::IntroducesConflict { conflict: ConflictKind::SupersessionCycle, nodes: vec![5, 6] }),
            (ids[4], RejectionReason::ContradictoryEndpoints),
            (ids[5], RejectionReason::LowCoherence { coherence: 0.3, min: 0.6 }),
            (ids[6], RejectionReason::HighPredictionError { prediction_error: 0.9, max: 0.5 }),
            (ids[7], RejectionReason::UnknownNode { node: 99 }),
            (ids[8], RejectionReason::Redundant),
            (ids[10], RejectionReason::IntroducesConflict { conflict: ConflictKind::Contradiction, nodes: vec![1, 2] }),
        ]);
        assert_eq!((batch.host_writes, batch.llm_calls, batch.expired, batch.deferred, batch.refused), (0, 0, 0, 0, false));
        assert_eq!(sandbox.counts(), SandboxCounts { nodes: 0, edges: 11, staged: 0, promoted: 2, rejected: 9, expired: 0 });
        assert!(sandbox.edges().iter().filter(|e| e.status == SandboxStatus::Rejected).all(|e| e.epoch == TemporalEpoch::Hypothetical));
        // The lived graph and its report are untouched, and a second pass has nothing left to judge.
        assert_eq!(evaluate_graph(&g), before);
        assert_eq!(validate(&mut sandbox, &g, None, 2.0), PromotionBatch::default());
        // A verdict is remembered: proposing the rejected dream again adds nothing.
        assert_eq!(sandbox.stage_edge(edge(d, 7, "contradicts", 3, 0.99), 3.0), Ok(ids[1]));
        assert_eq!(sandbox.edges().iter().find(|e| e.id == ids[1]).unwrap().status, SandboxStatus::Rejected);
    }

    #[test]
    fn hypothetical_nodes_are_tried_as_present_and_fall_with_their_conflicts() {
        // Lived past fact 1 (active). The sandbox imagines 50 and 51.
        let mut g = graph(&[(1, ObservedActive), (2, ObservedFailed), (3, Unknown)], &[(3, Requires, 2)]);
        g.nodes[0].epoch = TemporalEpoch::Past;
        let mut sandbox = SandboxGraph::new();
        let contradicting = sandbox.stage_node(node(50, ObservedActive), 0.0).unwrap();
        let harmless = sandbox.stage_node(node(51, ObservedActive), 0.0).unwrap();
        let clash = sandbox.stage_edge(edge(SandboxOrigin::Hypothesis, 50, "contradicts", 1, 0.9), 0.0).unwrap();
        let rider = sandbox.stage_edge(edge(SandboxOrigin::Hypothesis, 50, "similar", 3, 0.9), 0.0).unwrap();
        let fine = sandbox.stage_edge(edge(SandboxOrigin::Hypothesis, 51, "supports", 3, 0.9), 0.0).unwrap();
        // Counterfactual: imagine the failed prerequisite resolved.
        let repaired = sandbox.stage_node(NodeCandidate { origin: SandboxOrigin::Counterfactual, ..node(2, Resolved) }, 0.0).unwrap();

        // While it is only hypothetical, the same clash is silent against the past fact.
        let mut what_if = g.clone();
        what_if.nodes.push(FactNode { epoch: TemporalEpoch::Hypothetical, ..FactNode::new(50, "what if 50", ObservedActive) });
        what_if.edges.push(CausalEdge { from: 50, relation: Contradicts, to: 1 });
        assert!(evaluate_graph(&what_if).conflicts.is_empty());

        let batch = validate(&mut sandbox, &g, None, 1.0);
        assert_eq!(batch.nodes.iter().map(|n| n.id).collect::<Vec<_>>(), [harmless, repaired]);
        assert_eq!(batch.edges.iter().map(|e| e.id).collect::<Vec<_>>(), [fine]);
        let reasons: Vec<(EntryKind, i64, RejectionReason)> = batch.rejected.iter().map(|r| (r.entry, r.id, r.reason.clone())).collect();
        assert_eq!(reasons, [
            (EntryKind::Node, contradicting, RejectionReason::ConflictingEdge { edge: clash }),
            (EntryKind::Edge, clash, RejectionReason::IntroducesConflict { conflict: ConflictKind::Contradiction, nodes: vec![1, 50] }),
            (EntryKind::Edge, rider, RejectionReason::RejectedNode { node: 50 }),
        ]);
        assert!(batch.nodes.iter().all(|n| n.epoch == TemporalEpoch::Present));
        assert_eq!(g.nodes.len(), 3, "the lived graph never gains a sandbox node");
    }

    #[test]
    fn unobserved_entries_wait_and_an_incomplete_report_judges_nothing() {
        let active = graph(&[(1, ObservedActive), (2, ObservedActive)], &[]);
        let mut masked = SandboxGraph::new();
        masked.stage_node(node(1, Unknown), 0.0).unwrap();
        masked.stage_edge(edge(SandboxOrigin::Dream, 1, "contradicts", 2, 0.9), 0.0).unwrap();
        assert!(validate(&mut masked, &active, None, 1.0).edges.is_empty());
        let g = graph(&[(1, Unknown), (2, Unknown), (3, Unknown)], &[]);
        let mut sandbox = SandboxGraph::new();
        let seen = sandbox.stage_edge(edge(SandboxOrigin::Dream, 1, "similar", 2, 0.9), 0.0).unwrap();
        sandbox.stage_edge(edge(SandboxOrigin::Dream, 2, "similar", 3, 0.9), 0.0).unwrap();
        sandbox.stage_node(node(60, Unknown), 0.0).unwrap();
        sandbox.stage_edge(edge(SandboxOrigin::Hypothesis, 60, "similar", 1, 0.9), 0.0).unwrap();

        let cut = DeductionReport { truncated: true, ..DeductionReport::default() };
        let refused = sandbox.validate_and_promote(&g, &cut, None, &PromotionGate::default(), 1.0);
        assert!(refused.refused && refused.edges.is_empty() && refused.rejected.is_empty());
        assert_eq!(sandbox.counts().staged, 4, "fail closed: everything is still staged");

        let batch = validate(&mut sandbox, &g, Some(&[1, 2]), 1.0);
        assert_eq!(batch.edges.iter().map(|e| e.id).collect::<Vec<_>>(), [seen]);
        assert_eq!((batch.deferred, batch.rejected.len()), (3, 0), "the unobserved node holds its edge back with it");
        assert_eq!(sandbox.counts().staged, 3);
        // Observed later, they are judged then.
        let later = validate(&mut sandbox, &g, Some(&[1, 2, 3, 60]), 2.0);
        assert_eq!((later.nodes.len(), later.edges.len(), later.deferred), (1, 2, 0));

        for relation in ["happened_before", "supersedes"] {
            let mut split = SandboxGraph::new();
            split.stage_edge(edge(SandboxOrigin::Dream, 1, relation, 2, 0.9), 0.0).unwrap();
            let invalid = PromotionGate { min_coherence: f32::NAN, ..PromotionGate::default() };
            assert!(split.validate_and_promote(&g, &evaluate_graph(&g), None, &invalid, 1.0).refused);
            assert!(validate(&mut split, &g, None, f64::NAN).refused);
            assert_eq!(validate(&mut split, &g, None, 1.0).edges.len(), 1);
            split.stage_edge(edge(SandboxOrigin::Dream, 2, relation, 1, 0.9), 2.0).unwrap();
            assert_eq!(validate(&mut split, &g, None, 3.0).rejected.len(), 1);
        }

        // A custom gate is honoured.
        let mut strict = SandboxGraph::new();
        strict.stage_edge(edge(SandboxOrigin::Dream, 1, "similar", 2, 0.9), 0.0).unwrap();
        let gate = PromotionGate { min_coherence: 0.95, max_prediction_error: 0.5 };
        assert_eq!(strict.validate_and_promote(&g, &evaluate_graph(&g), None, &gate, 1.0).rejected.len(), 1);
    }

    #[test]
    fn stored_state_fails_closed_and_the_flag_defaults_to_on() {
        let mut sandbox = SandboxGraph::new();
        sandbox.stage_node(node(5, Unknown), 0.0).unwrap();
        sandbox.stage_edge(edge(SandboxOrigin::Dream, 1, "similar", 2, 0.9), 0.0).unwrap();
        let (nodes, edges) = (sandbox.nodes().to_vec(), sandbox.edges().to_vec());
        let restored = SandboxGraph::from_parts(nodes.clone(), edges.clone()).unwrap();
        assert_eq!(restored, sandbox);
        // A stored row cannot smuggle in authority: an unpromoted entry is hypothetical.
        let mut forged = edges.clone();
        forged[0].epoch = TemporalEpoch::Present;
        assert_eq!(SandboxGraph::from_parts(nodes.clone(), forged).unwrap().edges()[0].epoch, TemporalEpoch::Hypothetical);
        let mut twice = edges.clone();
        twice.push(twice[0].clone());
        assert_eq!(SandboxGraph::from_parts(nodes.clone(), twice), Err(SandboxError::DuplicateId { id: edges[0].id }));
        let mut bad = edges.clone();
        bad[0].coherence = f32::NAN;
        assert_eq!(SandboxGraph::from_parts(nodes.clone(), bad), Err(SandboxError::InvalidCoherence));
        let mut looped = edges;
        looped[0].target_node = looped[0].source_node;
        assert_eq!(SandboxGraph::from_parts(nodes, looped), Err(SandboxError::SelfEdge));

        assert!(enabled_from_env_value(None));
        for off in [Some("0"), Some("false"), Some(" OFF ")] {
            assert!(!enabled_from_env_value(off), "{off:?}");
        }
        for on in ["", "unknown", "1", "true", "TRUE", " on "] {
            assert!(enabled_from_env_value(Some(on)), "{on:?}");
        }
        for origin in [SandboxOrigin::Dream, SandboxOrigin::Counterfactual, SandboxOrigin::Hypothesis] {
            assert_eq!(SandboxOrigin::from_stored(origin.as_str()), Some(origin));
        }
        for status in [SandboxStatus::Staged, SandboxStatus::Promoted, SandboxStatus::Expired, SandboxStatus::Rejected] {
            assert_eq!(SandboxStatus::from_stored(status.as_str()), Some(status));
        }
        assert_eq!((SandboxOrigin::from_stored("memory"), SandboxStatus::from_stored("committed")), (None, None));
    }
}
