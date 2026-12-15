//! Typed causal reasoning and constrained goal planning. No language model.
//!
//! Two pure functions over caller-supplied data; nothing here touches the
//! database, the predictor sidecar or the self-model:
//!
//! - [`evaluate_graph`] runs a fixed set of deduction rules over a small typed
//!   graph of facts. Every deduced fact carries the proof chain that produced
//!   it: the nodes and edges it rests on, in order. Nothing is deduced that
//!   the graph does not support, and a consequence of an observed cause is a
//!   hypothesis, never an observation.
//! - [`plan_toward_goal`] ranks short action sequences by how far they move a
//!   latent state toward a goal. Symbolic legality is decided first: an action
//!   that is not approved, or whose prerequisites are failed or blocked, is
//!   removed before any distance is computed, with the proof that removed it.
//!
//! The rules (edges read `from relation to`):
//!
//! | Rule | Premise | Deduction |
//! |---|---|---|
//! | Supersession | `A supersedes B`, transitively | `B` is `superseded` |
//! | Prerequisite | `A requires B`, `B` observed failed or deduced blocked | `A` is `blocked` |
//! | Blocker | `C blocks A`, `C` observed active | `A` is `blocked` |
//! | Consequence | `A causes B`, `A` observed active and unblocked, `B` unknown | `B` is an `expected_hypothesis` |
//! | Contradiction | `A contradicts B`, both observed active and neither superseded | conflict |
//! | Temporal cycle | `happened_before` edges form a cycle | conflict |
//! | Supersession cycle | `supersedes` edges form a cycle | conflict |
//!
//! A stale node cannot block, fail a prerequisite or cause another fact.
//! Cycles and their descendants have no retirement authority.
//! Hypotheses are one hop deep: an expected fact causes nothing further.
//! `supports` is recorded and may be cited by a caller, but no rule fires on
//! it: support is not proof.
//!
//! Bounds are checked before any work. A graph has at most
//! [`MAX_REASONING_NODES`] nodes and [`MAX_REASONING_EDGES`] edges, and a
//! deduction chain is at most [`MAX_DEDUCTION_STEPS`] hops deep.

use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::expression::{Intent, MAX_SOURCE_NODES_PER_UTTERANCE, ResourceMetrics, Utterance};
use crate::predictor::Latent;

pub const MAX_REASONING_NODES: usize = 256;
pub const MAX_REASONING_EDGES: usize = 1024;
/// Longest deduction chain, in hops. A chain that would go deeper is cut and
/// the report says so (`truncated`).
pub const MAX_DEDUCTION_STEPS: usize = 64;
pub const MAX_NODE_LABEL_CHARS: usize = 120;

/// What was recorded about a fact. `Unknown` is the closed default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeStatus {
    ObservedActive,
    ObservedFailed,
    /// Settled: no longer active or failed. Blocks nothing and is not blocked.
    Resolved,
    #[default]
    Unknown,
}

impl NodeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ObservedActive => "observed_active",
            Self::ObservedFailed => "observed_failed",
            Self::Resolved => "resolved",
            Self::Unknown => "unknown",
        }
    }

    /// A stored status. Anything that is not one of the four names is
    /// `Unknown`, the closed default: an unreadable record observes nothing.
    pub fn from_stored(text: &str) -> NodeStatus {
        match text.trim().to_ascii_lowercase().as_str() {
            "observed_active" => Self::ObservedActive,
            "observed_failed" => Self::ObservedFailed,
            "resolved" => Self::Resolved,
            _ => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactNode {
    pub id: i32,
    /// Shown verbatim in clarifying questions. Never parsed.
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub status: NodeStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalRelation {
    Requires,
    Causes,
    Blocks,
    Supersedes,
    Contradicts,
    Supports,
    HappenedBefore,
}

impl CausalRelation {
    pub const ALL: [CausalRelation; 7] =
        [Self::Requires, Self::Causes, Self::Blocks, Self::Supersedes, Self::Contradicts, Self::Supports, Self::HappenedBefore];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Requires => "requires",
            Self::Causes => "causes",
            Self::Blocks => "blocks",
            Self::Supersedes => "supersedes",
            Self::Contradicts => "contradicts",
            Self::Supports => "supports",
            Self::HappenedBefore => "happened_before",
        }
    }

    /// The relation a stored graph edge type stands for. The table is the
    /// seven names above and nothing else (case and surrounding whitespace
    /// aside): an associative edge type such as `similar` or `mentions` has
    /// no causal reading and maps to `None`, never to a guess.
    pub fn from_edge_type(edge_type: &str) -> Option<CausalRelation> {
        let name = edge_type.trim().to_ascii_lowercase();
        Self::ALL.into_iter().find(|relation| relation.as_str() == name)
    }
}

/// `from relation to`: `from` requires `to`, `from` blocks `to`, `from`
/// supersedes `to` (the newer fact is `from`), `from` happened before `to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalEdge {
    pub from: i32,
    pub relation: CausalRelation,
    pub to: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReasoningGraph {
    #[serde(default)]
    pub nodes: Vec<FactNode>,
    #[serde(default)]
    pub edges: Vec<CausalEdge>,
}

/// Why a graph is not evaluated at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GraphError {
    TooManyNodes { limit: usize },
    TooManyEdges { limit: usize },
    DuplicateNode { node: i32 },
    LabelTooLong { node: i32, limit: usize },
    /// An edge names a node that is not in the graph.
    UnknownNode { edge: usize, node: i32 },
    SelfEdge { edge: usize },
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooManyNodes { limit } => write!(f, "more than {limit} nodes"),
            Self::TooManyEdges { limit } => write!(f, "more than {limit} edges"),
            Self::DuplicateNode { node } => write!(f, "node {node} appears twice"),
            Self::LabelTooLong { node, limit } => write!(f, "label of node {node} is longer than {limit} characters"),
            Self::UnknownNode { edge, node } => write!(f, "edge {edge} names node {node}, which is not in the graph"),
            Self::SelfEdge { edge } => write!(f, "edge {edge} relates a node to itself"),
        }
    }
}

impl ReasoningGraph {
    /// Sizes first, from lengths alone; then identity and references.
    pub fn validate(&self) -> Result<(), GraphError> {
        if self.nodes.len() > MAX_REASONING_NODES {
            return Err(GraphError::TooManyNodes { limit: MAX_REASONING_NODES });
        }
        if self.edges.len() > MAX_REASONING_EDGES {
            return Err(GraphError::TooManyEdges { limit: MAX_REASONING_EDGES });
        }
        let mut ids = HashSet::with_capacity(self.nodes.len());
        for node in &self.nodes {
            if !ids.insert(node.id) {
                return Err(GraphError::DuplicateNode { node: node.id });
            }
            if node.label.chars().count() > MAX_NODE_LABEL_CHARS {
                return Err(GraphError::LabelTooLong { node: node.id, limit: MAX_NODE_LABEL_CHARS });
            }
        }
        for (edge, e) in self.edges.iter().enumerate() {
            if let Some(node) = [e.from, e.to].into_iter().find(|id| !ids.contains(id)) {
                return Err(GraphError::UnknownNode { edge, node });
            }
            if e.from == e.to {
                return Err(GraphError::SelfEdge { edge });
            }
        }
        Ok(())
    }
}

// ── Deduction ──────────────────────────────────────────────────────────────

/// A fact that was deduced, never observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DerivedFact {
    Superseded,
    Blocked,
    /// Expected to follow from an observed cause. A hypothesis.
    ExpectedHypothesis,
}

/// One link of a proof chain. A chain cites only what is in the graph (nodes
/// with their recorded status, edges by position) and earlier deductions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "step", rename_all = "snake_case")]
pub enum ProofStep {
    /// A node and the status recorded for it.
    Node { node: i32, status: NodeStatus },
    /// The edge at position `edge` of the request.
    Edge { edge: usize, from: i32, relation: CausalRelation, to: i32 },
    /// A fact deduced earlier in the same chain.
    Derived { node: i32, fact: DerivedFact },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Deduction {
    pub node: i32,
    pub fact: DerivedFact,
    pub proof: Vec<ProofStep>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictKind {
    Contradiction,
    TemporalCycle,
    SupersessionCycle,
}

/// Something the graph cannot settle on its own. It is a question for the
/// listener, not a fact: `intent` is always [`Intent::Clarify`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Conflict {
    pub kind: ConflictKind,
    /// The nodes involved, ascending.
    pub nodes: Vec<i32>,
    pub proof: Vec<ProofStep>,
    pub intent: Intent,
    /// A clarifying question built from the node labels, verbatim.
    pub question: String,
}

impl Conflict {
    /// The question as an utterance for the expression pathway. It is not
    /// approved and has no listener scope: both stay the caller's decision,
    /// so a conflict can never speak a label on its own.
    pub fn utterance(&self, id: i64) -> Utterance {
        Utterance {
            id,
            source_nodes: self.nodes.iter().copied().take(MAX_SOURCE_NODES_PER_UTTERANCE).collect(),
            text: self.question.clone(),
            intent: self.intent,
            approved: false,
            listener_scope: String::new(),
        }
    }
}

/// Recorded status of one node and what was deduced about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct NodeState {
    pub id: i32,
    pub status: NodeStatus,
    pub superseded: bool,
    pub blocked: bool,
    pub expected: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct DeductionReport {
    /// Every node, ascending by id.
    pub nodes: Vec<NodeState>,
    /// Ascending by node, then fact.
    pub deductions: Vec<Deduction>,
    pub conflicts: Vec<Conflict>,
    /// A chain reached [`MAX_DEDUCTION_STEPS`] and was cut: deductions listed
    /// are sound, but more may hold.
    pub truncated: bool,
    /// Set when the graph was refused; nothing is deduced from such a graph.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<GraphError>,
}

impl DeductionReport {
    pub fn node(&self, id: i32) -> Option<&NodeState> {
        self.nodes.binary_search_by_key(&id, |n| n.id).ok().map(|i| &self.nodes[i])
    }

    /// The proof that `fact` holds of `node`, if it was deduced.
    pub fn proof(&self, node: i32, fact: DerivedFact) -> Option<&[ProofStep]> {
        self.deductions.binary_search_by_key(&(node, fact), |d| (d.node, d.fact)).ok().map(|i| self.deductions[i].proof.as_slice())
    }
}

fn edge_step(graph: &ReasoningGraph, edge: usize) -> ProofStep {
    let e = graph.edges[edge];
    ProofStep::Edge { edge, from: e.from, relation: e.relation, to: e.to }
}

/// Strongly connected components (Tarjan, iterative): a component number per node.
fn components(adjacency: &[Vec<(usize, usize)>]) -> Vec<usize> {
    const UNVISITED: usize = usize::MAX;
    let n = adjacency.len();
    let (mut index, mut low, mut component) = (vec![UNVISITED; n], vec![0usize; n], vec![UNVISITED; n]);
    let (mut on_stack, mut stack) = (vec![false; n], Vec::new());
    let (mut next_index, mut count) = (0usize, 0usize);
    for root in 0..n {
        if index[root] != UNVISITED {
            continue;
        }
        let mut work = vec![(root, 0usize)];
        while let Some(&(v, child)) = work.last() {
            if child == 0 {
                index[v] = next_index;
                low[v] = next_index;
                next_index += 1;
                stack.push(v);
                on_stack[v] = true;
            }
            if let Some(&(_, w)) = adjacency[v].get(child) {
                work.last_mut().expect("non-empty").1 += 1;
                if index[w] == UNVISITED {
                    work.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                work.pop();
                if let Some(&(parent, _)) = work.last() {
                    low[parent] = low[parent].min(low[v]);
                }
                if low[v] == index[v] {
                    while let Some(w) = stack.pop() {
                        on_stack[w] = false;
                        component[w] = count;
                        if w == v {
                            break;
                        }
                    }
                    count += 1;
                }
            }
        }
    }
    component
}

/// Cycles among the edges of one relation.
struct Cycles {
    /// Per cyclic component, ordered by lowest node id: its node positions
    /// (ascending by id) and one shortest cycle through the lowest of them,
    /// as edge positions in walking order.
    found: Vec<(Vec<usize>, Vec<usize>)>,
}

fn relation_cycles(graph: &ReasoningGraph, position: &HashMap<i32, usize>, relation: CausalRelation) -> Cycles {
    let n = graph.nodes.len();
    let mut adjacency: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (edge, e) in graph.edges.iter().enumerate() {
        if e.relation == relation {
            adjacency[position[&e.from]].push((edge, position[&e.to]));
        }
    }
    let component = components(&adjacency);
    let mut members: HashMap<usize, Vec<usize>> = HashMap::new();
    for (node, c) in component.iter().enumerate() {
        members.entry(*c).or_default().push(node);
    }
    let mut found = Vec::new();
    for (c, mut nodes) in members {
        if nodes.len() < 2 {
            continue;
        }
        nodes.sort_by_key(|i| graph.nodes[*i].id);
        // Breadth-first from the lowest node, inside the component, until an
        // edge leads back to it: the first one found closes a shortest cycle.
        let start = nodes[0];
        let mut parent: HashMap<usize, (usize, usize)> = HashMap::new();
        let mut queue = VecDeque::from([start]);
        let mut cycle = Vec::new();
        'search: while let Some(v) = queue.pop_front() {
            for &(edge, w) in &adjacency[v] {
                if component[w] != c {
                    continue;
                }
                if w == start {
                    cycle.push(edge);
                    let mut at = v;
                    while let Some(&(via, from)) = parent.get(&at) {
                        cycle.push(via);
                        at = from;
                    }
                    cycle.reverse();
                    break 'search;
                }
                if !parent.contains_key(&w) {
                    parent.insert(w, (edge, v));
                    queue.push_back(w);
                }
            }
        }
        found.push((nodes, cycle));
    }
    found.sort_by_key(|(nodes, _)| graph.nodes[nodes[0]].id);
    Cycles { found }
}

fn quoted(node: &FactNode) -> String {
    if node.label.trim().is_empty() { format!("fact {}", node.id) } else { format!("\"{}\"", node.label) }
}

fn conflict(graph: &ReasoningGraph, kind: ConflictKind, mut members: Vec<usize>, proof: Vec<ProofStep>) -> Conflict {
    members.sort_by_key(|i| graph.nodes[*i].id);
    let (a, b) = (quoted(&graph.nodes[members[0]]), quoted(&graph.nodes[members[1]]));
    let more = match members.len() - 2 {
        0 => String::new(),
        n => format!(" (and {n} more)"),
    };
    let question = match kind {
        ConflictKind::Contradiction => format!("I have two facts that contradict each other: {a} and {b}. Which one is correct?"),
        ConflictKind::TemporalCycle => format!("I have events recorded as each happening before the other: {a} and {b}{more}. Which came first?"),
        ConflictKind::SupersessionCycle => format!("I have facts recorded as each replacing the other: {a} and {b}{more}. Which one is current?"),
    };
    Conflict { kind, nodes: members.iter().map(|i| graph.nodes[*i].id).collect(), proof, intent: Intent::Clarify, question }
}

/// Apply the deduction rules. Deterministic: the same graph gives the same
/// report, proofs included. A graph that fails [`ReasoningGraph::validate`]
/// is not evaluated: the report carries the error and nothing else.
pub fn evaluate_graph(graph: &ReasoningGraph) -> DeductionReport {
    if let Err(error) = graph.validate() {
        return DeductionReport { error: Some(error), ..DeductionReport::default() };
    }
    let n = graph.nodes.len();
    let position: HashMap<i32, usize> = graph.nodes.iter().enumerate().map(|(i, node)| (node.id, i)).collect();
    let status = |i: usize| graph.nodes[i].status;
    let node_step = |i: usize| ProofStep::Node { node: graph.nodes[i].id, status: graph.nodes[i].status };
    let mut truncated = false;
    let mut conflicts = Vec::new();

    // Propagate uncertainty before selecting proofs, independent of edge order.
    let supersession = relation_cycles(graph, &position, CausalRelation::Supersedes);
    let mut successors = vec![Vec::new(); n];
    for e in &graph.edges {
        if e.relation == CausalRelation::Supersedes {
            successors[position[&e.from]].push(position[&e.to]);
        }
    }
    let mut uncertain = vec![false; n];
    let mut pending: Vec<_> = supersession.found.iter().flat_map(|(nodes, _)| nodes.iter().copied()).collect();
    while let Some(node) = pending.pop() {
        if !std::mem::replace(&mut uncertain[node], true) {
            pending.extend(&successors[node]);
        }
    }
    let mut superseded_via: Vec<Option<usize>> = vec![None; n];
    for (edge, e) in graph.edges.iter().enumerate() {
        let (from, to) = (position[&e.from], position[&e.to]);
        if e.relation == CausalRelation::Supersedes && !uncertain[from] && !uncertain[to] {
            superseded_via[to].get_or_insert(edge);
        }
    }
    let superseded = |i: usize| superseded_via[i].is_some();
    let mut superseded_proof: Vec<Option<Vec<ProofStep>>> = vec![None; n];
    for node in 0..n {
        // Follow the chain to the fact that is not itself superseded. Edges
        // between components form no cycle, so the walk ends.
        let (mut proof, mut at) = (Vec::new(), node);
        while let Some(edge) = superseded_via[at] {
            if proof.len() == MAX_DEDUCTION_STEPS {
                truncated = true;
                break;
            }
            proof.push(edge_step(graph, edge));
            at = position[&graph.edges[edge].from];
        }
        if !proof.is_empty() {
            superseded_proof[node] = Some(proof);
        }
    }

    // Blocked: seeds from observations, then along `requires`, breadth-first.
    let may_be_blocked = |i: usize| !superseded(i) && !matches!(status(i), NodeStatus::ObservedFailed | NodeStatus::Resolved);
    let mut dependents: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut blocked_proof: Vec<Option<Vec<ProofStep>>> = vec![None; n];
    let mut frontier = Vec::new();
    for (edge, e) in graph.edges.iter().enumerate() {
        let (from, to) = (position[&e.from], position[&e.to]);
        let (target, cause) = match e.relation {
            CausalRelation::Requires => {
                dependents[to].push((edge, from));
                (from, (status(to) == NodeStatus::ObservedFailed).then_some(to))
            }
            CausalRelation::Blocks => (to, (status(from) == NodeStatus::ObservedActive).then_some(from)),
            _ => continue,
        };
        if let Some(cause) = cause.filter(|c| !superseded(*c))
            && may_be_blocked(target)
            && blocked_proof[target].is_none()
        {
            blocked_proof[target] = Some(vec![node_step(cause), edge_step(graph, edge)]);
            frontier.push(target);
        }
    }
    let mut depth = 1;
    while !frontier.is_empty() {
        let mut next = Vec::new();
        for &via in &frontier {
            for &(edge, dependent) in &dependents[via] {
                if blocked_proof[dependent].is_some() || !may_be_blocked(dependent) {
                    continue;
                }
                if depth >= MAX_DEDUCTION_STEPS {
                    truncated = true;
                    continue;
                }
                let mut proof = blocked_proof[via].clone().expect("frontier nodes are blocked");
                proof.push(ProofStep::Derived { node: graph.nodes[via].id, fact: DerivedFact::Blocked });
                proof.push(edge_step(graph, edge));
                blocked_proof[dependent] = Some(proof);
                next.push(dependent);
            }
        }
        frontier = next;
        depth += 1;
    }

    // Consequences of observed causes, one hop, only for what is not yet observed.
    let mut expected_proof: Vec<Option<Vec<ProofStep>>> = vec![None; n];
    for (edge, e) in graph.edges.iter().enumerate() {
        let (from, to) = (position[&e.from], position[&e.to]);
        if e.relation == CausalRelation::Causes
            && status(from) == NodeStatus::ObservedActive
            && blocked_proof[from].is_none()
            && status(to) == NodeStatus::Unknown
            && !superseded(from)
            && !superseded(to)
            && expected_proof[to].is_none()
        {
            expected_proof[to] = Some(vec![node_step(from), edge_step(graph, edge)]);
        }
    }

    // Conflicts: unsettled contradictions, then cycles.
    let mut seen = HashSet::new();
    for (edge, e) in graph.edges.iter().enumerate() {
        let (from, to) = (position[&e.from], position[&e.to]);
        if e.relation == CausalRelation::Contradicts
            && status(from) == NodeStatus::ObservedActive
            && status(to) == NodeStatus::ObservedActive
            && !superseded(from)
            && !superseded(to)
            && seen.insert((from.min(to), from.max(to)))
        {
            conflicts.push(conflict(graph, ConflictKind::Contradiction, vec![from, to], vec![node_step(from), node_step(to), edge_step(graph, edge)]));
        }
    }
    let temporal = relation_cycles(graph, &position, CausalRelation::HappenedBefore);
    for (kind, cycles) in [(ConflictKind::SupersessionCycle, supersession.found), (ConflictKind::TemporalCycle, temporal.found)] {
        for (members, cycle) in cycles {
            let proof = cycle.into_iter().map(|edge| edge_step(graph, edge)).collect();
            conflicts.push(conflict(graph, kind, members, proof));
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|i| graph.nodes[*i].id);
    let mut report = DeductionReport { truncated, conflicts, ..DeductionReport::default() };
    for i in order {
        let id = graph.nodes[i].id;
        let facts = [
            (DerivedFact::Superseded, superseded_proof[i].take()),
            (DerivedFact::Blocked, blocked_proof[i].take()),
            (DerivedFact::ExpectedHypothesis, expected_proof[i].take()),
        ];
        report.nodes.push(NodeState {
            id,
            status: status(i),
            superseded: facts[0].1.is_some(),
            blocked: facts[1].1.is_some(),
            expected: facts[2].1.is_some(),
        });
        for (fact, proof) in facts {
            if let Some(proof) = proof {
                report.deductions.push(Deduction { node: id, fact, proof });
            }
        }
    }
    report
}

// ── Constrained goal planning ──────────────────────────────────────────────

pub const MAX_PLAN_ACTIONS: usize = 64;
pub const MAX_PLAN_HORIZON: usize = 3;
pub const MAX_BEAM_WIDTH: usize = 8;
pub const MAX_ACTION_ID_CHARS: usize = 64;
/// Most prerequisite plus forbidden nodes one action may name.
pub const MAX_ACTION_NODE_REFS: usize = 32;
/// A learned preference counts for at most this much per step, either way.
pub const MAX_PREFERENCE_UTILITY: f32 = 1.0;

/// Something that could be done next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanAction {
    pub action_id: String,
    /// Expected displacement of the latent state. Used unless a transition
    /// model answers for this action (see [`plan_with_model`]).
    #[serde(default)]
    pub delta: Latent,
    /// Nodes that must not be failed or blocked.
    #[serde(default)]
    pub requires: Vec<i32>,
    /// Nodes that must not be observed active.
    #[serde(default)]
    pub forbidden: Vec<i32>,
    /// Closed by default, like an utterance.
    #[serde(default)]
    pub approved: bool,
    /// Learned listener preference in `-1..=1`; `None` without evidence.
    #[serde(default)]
    pub utility: Option<f32>,
    /// The expression this action would render: the preference arm a missing
    /// `utility` is read from. `None` when the action expresses nothing.
    #[serde(default)]
    pub expression_id: Option<i64>,
    /// Directed relation of the latent transition model this action follows
    /// (an edge type, or `type~` against its direction). Without it, or
    /// without a skilled model, the action's effect is its `delta`.
    #[serde(default)]
    pub relation: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanConfig {
    /// Longest sequence considered, `1..=MAX_PLAN_HORIZON`.
    pub horizon: usize,
    /// Sequences kept per step, `1..=MAX_BEAM_WIDTH`.
    pub beam_width: usize,
    /// Weight of summed preference utility against distance reduction, `0..=1`.
    pub utility_weight: f32,
}

impl Default for PlanConfig {
    fn default() -> Self {
        PlanConfig { horizon: MAX_PLAN_HORIZON, beam_width: MAX_BEAM_WIDTH, utility_weight: 0.25 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PruneReason {
    NotApproved,
    PrerequisiteFailed { node: i32 },
    PrerequisiteBlocked { node: i32 },
    ForbiddenActive { node: i32 },
    /// The action names a node the graph does not contain.
    UnknownNode { node: i32 },
}

/// An action removed before ranking, with the proof that removed it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PrunedAction {
    pub action_id: String,
    pub reason: PruneReason,
    pub proof: Vec<ProofStep>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlanStep {
    pub action_id: String,
    /// Distance to the goal after this step.
    pub distance_after: f32,
    /// Clamped preference utility counted for this step (0 without evidence).
    pub utility: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RankedPlan {
    pub steps: Vec<PlanStep>,
    pub final_distance: f32,
    pub distance_reduction: f32,
    pub utility: f32,
    /// `distance_reduction + utility_weight * utility`.
    pub score: f32,
    /// Prerequisites the plan relies on that are not known to hold: their
    /// status is unknown, or the record of them is superseded. Ascending.
    pub assumptions: Vec<i32>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlanOutcome {
    /// The best legal sequence, when one scores above doing nothing.
    pub best: Option<RankedPlan>,
    /// Up to [`MAX_BEAM_WIDTH`] legal sequences, best first.
    pub ranked: Vec<RankedPlan>,
    pub pruned: Vec<PrunedAction>,
    pub initial_distance: f32,
    pub resources: ResourceMetrics,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanError {
    TooManyActions { limit: usize },
    InvalidActionId { index: usize },
    DuplicateActionId { action_id: String },
    TooManyNodeRefs { action_id: String, limit: usize },
    NonFiniteLatent,
    /// The deduction report was refused or cut short. Legality cannot be
    /// decided from it, so nothing is planned.
    IncompleteDeduction,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooManyActions { limit } => write!(f, "more than {limit} actions"),
            Self::InvalidActionId { index } => write!(f, "action {index} needs an action_id of 1..={MAX_ACTION_ID_CHARS} characters"),
            Self::DuplicateActionId { action_id } => write!(f, "action_id {action_id:?} appears twice"),
            Self::TooManyNodeRefs { action_id, limit } => write!(f, "action {action_id:?} names more than {limit} nodes"),
            Self::NonFiniteLatent => write!(f, "latent coordinates must be finite and within ±{MAX_LATENT_ABS}"),
            Self::IncompleteDeduction => write!(f, "the deduction report is incomplete"),
        }
    }
}

/// Coordinate limit shared by planning and outcome learning.
pub const MAX_LATENT_ABS: f32 = 1e6;

pub(crate) fn valid_latent(z: &Latent) -> bool {
    z.iter().all(|x| x.abs() <= MAX_LATENT_ABS)
}

pub(crate) fn distance(a: &Latent, b: &Latent) -> Option<f64> {
    let norm = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>().sqrt();
    (norm <= f32::MAX as f64).then_some(norm)
}

/// `Ok(assumptions)` when the action may be ranked, else why not.
fn legality(action: &PlanAction, report: &DeductionReport) -> Result<Vec<i32>, (PruneReason, Vec<ProofStep>)> {
    if !action.approved {
        return Err((PruneReason::NotApproved, Vec::new()));
    }
    let mut assumptions = Vec::new();
    for &node in &action.requires {
        let Some(state) = report.node(node) else {
            return Err((PruneReason::UnknownNode { node }, Vec::new()));
        };
        if let Some(proof) = report.proof(node, DerivedFact::Blocked) {
            let mut proof = proof.to_vec();
            proof.push(ProofStep::Derived { node, fact: DerivedFact::Blocked });
            return Err((PruneReason::PrerequisiteBlocked { node }, proof));
        }
        if state.status == NodeStatus::ObservedFailed && !state.superseded {
            return Err((PruneReason::PrerequisiteFailed { node }, vec![ProofStep::Node { node, status: state.status }]));
        }
        if state.status == NodeStatus::Unknown || state.superseded {
            assumptions.push(node);
        }
    }
    for &node in &action.forbidden {
        let Some(state) = report.node(node) else {
            return Err((PruneReason::UnknownNode { node }, Vec::new()));
        };
        if state.status == NodeStatus::ObservedActive && !state.superseded {
            return Err((PruneReason::ForbiddenActive { node }, vec![ProofStep::Node { node, status: state.status }]));
        }
    }
    Ok(assumptions)
}

/// Plan with each action's own `delta` as its effect.
pub fn plan_toward_goal(
    z_t: &Latent,
    z_goal: &Latent,
    actions: &[PlanAction],
    report: &DeductionReport,
    config: PlanConfig,
) -> Result<PlanOutcome, PlanError> {
    plan_with_model(z_t, z_goal, actions, report, config, &|_, _| None)
}

/// Plan with a transition model: `model(state, action)` is the predicted next
/// state, or `None` to fall back to `state + action.delta`. This is where an
/// action-conditioned predictor plugs in. The model is consulted only for
/// actions that survived symbolic pruning; it cannot make an illegal action
/// legal.
///
/// The initial state, the goal and every action's delta are checked up front
/// and refuse the whole request. A state reached *during the search* that
/// leaves `±MAX_LATENT_ABS` is another matter: the inputs were valid and one
/// branch overshot, so that branch is dropped and the search goes on.
///
/// Pruning is decided first, from `report` alone. Legal actions are then
/// searched with a beam of `config.beam_width` over sequences of up to
/// `config.horizon` distinct actions, scored by distance reduction toward
/// `z_goal` plus weighted, clamped preference utility. Ties go to the shorter
/// sequence, then to the lower `action_id`s in order.
pub fn plan_with_model(
    z_t: &Latent,
    z_goal: &Latent,
    actions: &[PlanAction],
    report: &DeductionReport,
    config: PlanConfig,
    model: &dyn Fn(&Latent, &PlanAction) -> Option<Latent>,
) -> Result<PlanOutcome, PlanError> {
    let started = std::time::Instant::now();
    if actions.len() > MAX_PLAN_ACTIONS {
        return Err(PlanError::TooManyActions { limit: MAX_PLAN_ACTIONS });
    }
    if report.error.is_some() || report.truncated {
        return Err(PlanError::IncompleteDeduction);
    }
    if !valid_latent(z_t) || !valid_latent(z_goal) || !actions.iter().all(|a| valid_latent(&a.delta)) {
        return Err(PlanError::NonFiniteLatent);
    }
    let mut ids = HashSet::new();
    for (index, action) in actions.iter().enumerate() {
        let length = action.action_id.chars().count();
        if length == 0 || length > MAX_ACTION_ID_CHARS {
            return Err(PlanError::InvalidActionId { index });
        }
        if !ids.insert(action.action_id.as_str()) {
            return Err(PlanError::DuplicateActionId { action_id: action.action_id.clone() });
        }
        if action.requires.len() + action.forbidden.len() > MAX_ACTION_NODE_REFS {
            return Err(PlanError::TooManyNodeRefs { action_id: action.action_id.clone(), limit: MAX_ACTION_NODE_REFS });
        }
    }

    // Symbolic legality, before any geometry. Both lists end up in action_id order.
    let mut order: Vec<&PlanAction> = actions.iter().collect();
    order.sort_by(|a, b| a.action_id.cmp(&b.action_id));
    let (mut legal, mut pruned) = (Vec::new(), Vec::new());
    for action in order {
        match legality(action, report) {
            Ok(assumptions) => legal.push((action, assumptions)),
            Err((reason, proof)) => pruned.push(PrunedAction { action_id: action.action_id.clone(), reason, proof }),
        }
    }

    struct Path {
        actions: Vec<usize>,
        state: Latent,
        distances: Vec<f64>,
        utility: f32,
        score: f64,
    }
    let initial_distance = distance(z_t, z_goal).ok_or(PlanError::NonFiniteLatent)?;
    let weight = if config.utility_weight.is_finite() { config.utility_weight.clamp(0.0, 1.0) } else { 0.0 };
    let utility = |action: &PlanAction| {
        action.utility.filter(|u| u.is_finite()).map_or(0.0, |u| u.clamp(-MAX_PREFERENCE_UTILITY, MAX_PREFERENCE_UTILITY))
    };
    let better = |a: &Path, b: &Path| {
        b.score.total_cmp(&a.score).then(a.actions.len().cmp(&b.actions.len())).then_with(|| a.actions.cmp(&b.actions))
    };
    let (horizon, width) = (config.horizon.clamp(1, MAX_PLAN_HORIZON), config.beam_width.clamp(1, MAX_BEAM_WIDTH));
    let mut beam = vec![Path { actions: Vec::new(), state: *z_t, distances: Vec::new(), utility: 0.0, score: 0.0 }];
    let mut kept: Vec<Path> = Vec::new();
    for _ in 0..horizon {
        let mut grown = Vec::new();
        for path in &beam {
            for (index, (action, _)) in legal.iter().enumerate() {
                if path.actions.contains(&index) {
                    continue;
                }
                let state = model(&path.state, action).filter(valid_latent).unwrap_or_else(|| {
                    let mut next = path.state;
                    next.iter_mut().zip(&action.delta).for_each(|(x, d)| *x += d);
                    next
                });
                // The inputs were valid and this one branch overshot: drop
                // the branch, keep the plan.
                if !valid_latent(&state) {
                    continue;
                }
                let Some(after) = distance(&state, z_goal) else { continue };
                let total = path.utility + utility(action);
                let mut actions = path.actions.clone();
                actions.push(index);
                let mut distances = path.distances.clone();
                distances.push(after);
                let score = initial_distance - after + weight as f64 * total as f64;
                if !score.is_finite() {
                    continue;
                }
                grown.push(Path { actions, state, distances, utility: total, score });
            }
        }
        grown.sort_by(better);
        grown.truncate(width);
        kept.append(&mut beam);
        beam = grown;
    }
    kept.append(&mut beam);
    kept.retain(|path| !path.actions.is_empty());
    kept.sort_by(better);
    kept.truncate(MAX_BEAM_WIDTH);

    let ranked: Vec<RankedPlan> = kept
        .into_iter()
        .map(|path| {
            let mut assumptions: Vec<i32> = path.actions.iter().flat_map(|i| legal[*i].1.iter().copied()).collect();
            assumptions.sort_unstable();
            assumptions.dedup();
            let final_distance = *path.distances.last().expect("kept paths have a step");
            RankedPlan {
                steps: path
                    .actions
                    .iter()
                    .zip(&path.distances)
                    .map(|(i, after)| PlanStep { action_id: legal[*i].0.action_id.clone(), distance_after: *after as f32, utility: utility(legal[*i].0) })
                    .collect(),
                final_distance: final_distance as f32,
                distance_reduction: (initial_distance - final_distance) as f32,
                utility: path.utility,
                score: path.score as f32,
                assumptions,
            }
        })
        .collect();
    Ok(PlanOutcome {
        best: ranked.first().filter(|plan| plan.score > 0.0).cloned(),
        ranked,
        pruned,
        initial_distance: initial_distance as f32,
        resources: ResourceMetrics::since(started, 0, 0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predictor::LATENT_DIM;
    use CausalRelation::*;
    use NodeStatus::*;

    fn graph(nodes: &[(i32, NodeStatus)], edges: &[(i32, CausalRelation, i32)]) -> ReasoningGraph {
        ReasoningGraph {
            nodes: nodes.iter().map(|(id, status)| FactNode { id: *id, label: format!("fact {id}"), status: *status }).collect(),
            edges: edges.iter().map(|(from, relation, to)| CausalEdge { from: *from, relation: *relation, to: *to }).collect(),
        }
    }

    fn node(node: i32, status: NodeStatus) -> ProofStep {
        ProofStep::Node { node, status }
    }

    fn edge(edge: usize, from: i32, relation: CausalRelation, to: i32) -> ProofStep {
        ProofStep::Edge { edge, from, relation, to }
    }

    fn facts(report: &DeductionReport) -> Vec<(i32, DerivedFact)> {
        report.deductions.iter().map(|d| (d.node, d.fact)).collect()
    }

    #[test]
    fn graphs_are_bounded_and_checked_before_any_deduction() {
        let many = |n: usize| (0..n as i32).map(|id| (id, Unknown)).collect::<Vec<_>>();
        assert!(graph(&many(MAX_REASONING_NODES), &[]).validate().is_ok());
        assert_eq!(graph(&many(MAX_REASONING_NODES + 1), &[]).validate(), Err(GraphError::TooManyNodes { limit: MAX_REASONING_NODES }));
        let edges = vec![(0, Supports, 1); MAX_REASONING_EDGES + 1];
        assert_eq!(graph(&many(2), &edges).validate(), Err(GraphError::TooManyEdges { limit: MAX_REASONING_EDGES }));
        assert!(graph(&many(2), &edges[..MAX_REASONING_EDGES]).validate().is_ok());
        assert_eq!(graph(&[(1, Unknown), (1, Unknown)], &[]).validate(), Err(GraphError::DuplicateNode { node: 1 }));
        assert_eq!(graph(&[(1, Unknown)], &[(1, Requires, 2)]).validate(), Err(GraphError::UnknownNode { edge: 0, node: 2 }));
        assert_eq!(graph(&[(1, Unknown)], &[(1, Requires, 1)]).validate(), Err(GraphError::SelfEdge { edge: 0 }));
        let mut long = graph(&[(1, Unknown)], &[]);
        long.nodes[0].label = "x".repeat(MAX_NODE_LABEL_CHARS + 1);
        assert_eq!(long.validate(), Err(GraphError::LabelTooLong { node: 1, limit: MAX_NODE_LABEL_CHARS }));

        // A refused graph deduces nothing, even where a rule would have fired.
        let refused = evaluate_graph(&graph(&[(1, ObservedFailed), (1, Unknown), (2, Unknown)], &[(2, Requires, 1)]));
        assert_eq!(refused.error, Some(GraphError::DuplicateNode { node: 1 }));
        assert!(refused.nodes.is_empty() && refused.deductions.is_empty() && refused.conflicts.is_empty());
    }

    #[test]
    fn failed_prerequisites_and_active_blockers_block_with_exact_proofs() {
        // 3 requires 2 requires 1 (failed); 9 (active) blocks 5; 6 requires 5.
        let g = graph(
            &[(1, ObservedFailed), (2, Unknown), (3, ObservedActive), (5, Unknown), (6, Unknown), (9, ObservedActive), (7, Unknown)],
            &[(2, Requires, 1), (3, Requires, 2), (9, Blocks, 5), (6, Requires, 5), (7, Supports, 1)],
        );
        let report = evaluate_graph(&g);
        assert_eq!(facts(&report), [(2, DerivedFact::Blocked), (3, DerivedFact::Blocked), (5, DerivedFact::Blocked), (6, DerivedFact::Blocked)]);
        assert_eq!(report.proof(2, DerivedFact::Blocked).unwrap(), [node(1, ObservedFailed), edge(0, 2, Requires, 1)]);
        assert_eq!(report.proof(3, DerivedFact::Blocked).unwrap(), [
            node(1, ObservedFailed),
            edge(0, 2, Requires, 1),
            ProofStep::Derived { node: 2, fact: DerivedFact::Blocked },
            edge(1, 3, Requires, 2),
        ]);
        assert_eq!(report.proof(6, DerivedFact::Blocked).unwrap(), [
            node(9, ObservedActive),
            edge(2, 9, Blocks, 5),
            ProofStep::Derived { node: 5, fact: DerivedFact::Blocked },
            edge(3, 6, Requires, 5),
        ]);
        // Every cited node and edge exists in the graph exactly as cited.
        for deduction in &report.deductions {
            for step in &deduction.proof {
                match *step {
                    ProofStep::Node { node, status } => assert!(g.nodes.iter().any(|n| n.id == node && n.status == status)),
                    ProofStep::Edge { edge, from, relation, to } => assert_eq!(g.edges[edge], CausalEdge { from, relation, to }),
                    ProofStep::Derived { node, fact } => assert!(report.proof(node, fact).is_some()),
                }
            }
        }
        let state = report.node(3).unwrap();
        assert!(state.blocked && state.status == ObservedActive, "the recorded status is kept beside the deduction");
        assert!(report.node(7).is_some_and(|n| !n.blocked && !n.expected), "supports deduces nothing");
        assert!(report.conflicts.is_empty() && !report.truncated && report.error.is_none());
        assert_eq!(report, evaluate_graph(&g), "deterministic");
    }

    #[test]
    fn nothing_is_deduced_without_an_observation_and_cycles_terminate() {
        // A requirement cycle with nothing failed: nobody is blocked.
        let idle = evaluate_graph(&graph(&[(1, Unknown), (2, Unknown), (3, Unknown)], &[(1, Requires, 2), (2, Requires, 3), (3, Requires, 1), (1, Blocks, 2)]));
        assert!(idle.deductions.is_empty() && idle.conflicts.is_empty());
        // The same cycle with one failed prerequisite: each member once.
        let looped = evaluate_graph(&graph(
            &[(0, ObservedFailed), (1, Unknown), (2, Unknown), (3, Unknown)],
            &[(1, Requires, 2), (2, Requires, 3), (3, Requires, 1), (3, Requires, 0)],
        ));
        assert_eq!(facts(&looped), [(1, DerivedFact::Blocked), (2, DerivedFact::Blocked), (3, DerivedFact::Blocked)]);
        assert_eq!(looped.proof(1, DerivedFact::Blocked).unwrap().len(), 6);
        // Resolved and failed nodes are not blocked, and a resolved blocker blocks nothing.
        let settled = evaluate_graph(&graph(
            &[(1, ObservedFailed), (2, Resolved), (3, ObservedFailed), (4, Resolved), (5, Unknown)],
            &[(2, Requires, 1), (3, Requires, 1), (4, Blocks, 5)],
        ));
        assert!(settled.deductions.is_empty());
    }

    #[test]
    fn consequences_are_hypotheses_one_hop_deep_and_never_overwrite_observations() {
        let report = evaluate_graph(&graph(
            &[(1, ObservedActive), (2, Unknown), (3, Unknown), (4, ObservedFailed), (5, Unknown), (6, Unknown), (7, Resolved)],
            &[(1, Causes, 2), (2, Causes, 3), (1, Causes, 4), (5, Causes, 6), (1, Causes, 7)],
        ));
        assert_eq!(facts(&report), [(2, DerivedFact::ExpectedHypothesis)]);
        assert_eq!(report.proof(2, DerivedFact::ExpectedHypothesis).unwrap(), [node(1, ObservedActive), edge(0, 1, Causes, 2)]);
        let expected = report.node(2).unwrap();
        assert!(expected.expected && expected.status == Unknown, "expected, still not observed");
        assert!(!report.node(3).unwrap().expected, "a hypothesis causes nothing further");
        assert!(!report.node(6).unwrap().expected, "an unobserved cause has no consequence");
        assert!(!report.node(4).unwrap().expected && !report.node(7).unwrap().expected, "observed nodes are left alone");
    }

    #[test]
    fn supersession_is_transitive_and_silences_the_stale_fact() {
        // 3 supersedes 2 supersedes 1. Stale 1 (failed) no longer blocks 5;
        // stale 2 (active) no longer blocks 6 or causes 7.
        let report = evaluate_graph(&graph(
            &[(1, ObservedFailed), (2, ObservedActive), (3, ObservedActive), (5, Unknown), (6, Unknown), (7, Unknown)],
            &[(2, Supersedes, 1), (3, Supersedes, 2), (5, Requires, 1), (2, Blocks, 6), (2, Causes, 7), (3, Contradicts, 1), (2, Contradicts, 1)],
        ));
        assert_eq!(facts(&report), [(1, DerivedFact::Superseded), (2, DerivedFact::Superseded)]);
        assert_eq!(report.proof(1, DerivedFact::Superseded).unwrap(), [edge(0, 2, Supersedes, 1), edge(1, 3, Supersedes, 2)]);
        assert_eq!(report.proof(2, DerivedFact::Superseded).unwrap(), [edge(1, 3, Supersedes, 2)]);
        assert!(report.conflicts.is_empty(), "a contradiction with a superseded fact is settled");
    }

    #[test]
    fn contradictions_need_two_active_endpoints() {
        for inactive in [ObservedFailed, Resolved, Unknown] {
            for pair in [(inactive, ObservedActive), (ObservedActive, inactive), (inactive, inactive)] {
                let report = evaluate_graph(&graph(&[(1, pair.0), (2, pair.1)], &[(1, Contradicts, 2)]));
                assert!(report.error.is_none() && report.conflicts.is_empty(), "{pair:?}");
            }
        }
    }

    #[test]
    fn a_blocked_observed_cause_predicts_nothing() {
        let report = evaluate_graph(&graph(
            &[(1, ObservedFailed), (2, ObservedActive), (3, Unknown)],
            &[(2, Causes, 3), (2, Requires, 1)],
        ));
        assert!(report.node(2).unwrap().blocked);
        assert!(report.proof(3, DerivedFact::ExpectedHypothesis).is_none());
    }

    #[test]
    fn unsettled_contradictions_and_cycles_become_clarifying_questions() {
        let mut g = graph(
            &[(41, ObservedActive), (87, ObservedActive), (1, Unknown), (2, Unknown), (3, Unknown), (8, Unknown), (9, Unknown)],
            &[
                (87, Contradicts, 41),
                (41, Contradicts, 87),
                (1, HappenedBefore, 2),
                (2, HappenedBefore, 3),
                (3, HappenedBefore, 1),
                (3, HappenedBefore, 8),
                (8, Supersedes, 9),
                (9, Supersedes, 8),
            ],
        );
        g.nodes[0].label = "The meeting is on Friday".into();
        g.nodes[1].label = "The meeting is on Monday".into();
        let report = evaluate_graph(&g);
        let kinds: Vec<_> = report.conflicts.iter().map(|c| (c.kind, c.nodes.clone())).collect();
        assert_eq!(kinds, [
            (ConflictKind::Contradiction, vec![41, 87]),
            (ConflictKind::SupersessionCycle, vec![8, 9]),
            (ConflictKind::TemporalCycle, vec![1, 2, 3]),
        ]);
        let contradiction = &report.conflicts[0];
        assert_eq!(contradiction.proof, [node(87, ObservedActive), node(41, ObservedActive), edge(0, 87, Contradicts, 41)]);
        assert_eq!(
            contradiction.question,
            "I have two facts that contradict each other: \"The meeting is on Friday\" and \"The meeting is on Monday\". Which one is correct?"
        );
        assert_eq!(report.conflicts[2].proof, [edge(2, 1, HappenedBefore, 2), edge(3, 2, HappenedBefore, 3), edge(4, 3, HappenedBefore, 1)]);
        assert_eq!(report.conflicts[1].proof, [edge(6, 8, Supersedes, 9), edge(7, 9, Supersedes, 8)]);
        assert!(report.deductions.is_empty(), "a supersession cycle supersedes nobody");
        for (id, conflict) in report.conflicts.iter().enumerate() {
            assert_eq!(conflict.intent, Intent::Clarify);
            let utterance = conflict.utterance(id as i64);
            assert_eq!((utterance.intent, utterance.source_nodes.as_slice()), (Intent::Clarify, conflict.nodes.as_slice()));
            assert!(!utterance.approved && !crate::expression::speakable(&utterance, ""), "never speakable until approved");
            assert!(utterance.text.chars().count() <= crate::expression::MAX_UTTERANCE_CHARS);
        }

        // Once one side supersedes the other the contradiction is settled.
        g.edges.push(CausalEdge { from: 87, relation: Supersedes, to: 41 });
        assert!(evaluate_graph(&g).conflicts.iter().all(|c| c.kind != ConflictKind::Contradiction));
    }

    #[test]
    fn deduction_depth_is_bounded_and_reported() {
        // A chain 0 <- 1 <- 2 ... : node k requires node k-1; node 0 failed.
        let chain = |length: i32| {
            let nodes: Vec<_> = (0..=length).map(|id| (id, if id == 0 { ObservedFailed } else { Unknown })).collect();
            let edges: Vec<_> = (1..=length).map(|id| (id, Requires, id - 1)).collect();
            evaluate_graph(&graph(&nodes, &edges))
        };
        let within = chain(MAX_DEDUCTION_STEPS as i32);
        assert!(!within.truncated && within.deductions.len() == MAX_DEDUCTION_STEPS);
        let beyond = chain(200);
        assert!(beyond.truncated && beyond.deductions.len() == MAX_DEDUCTION_STEPS);
        assert!(beyond.deductions.iter().all(|d| d.proof.len() <= 2 * MAX_DEDUCTION_STEPS));

        // Largest graph, densest cycle: finishes, and promptly.
        let nodes: Vec<_> = (0..MAX_REASONING_NODES as i32).map(|id| (id, if id == 0 { ObservedFailed } else { ObservedActive })).collect();
        let relations = [Requires, Supersedes, HappenedBefore, Contradicts];
        let edges: Vec<_> = (0..MAX_REASONING_EDGES as i32).map(|i| {
            let from = i % MAX_REASONING_NODES as i32;
            (from, relations[(i as usize / MAX_REASONING_NODES) % 4], (from + 1) % MAX_REASONING_NODES as i32)
        }).collect();
        let started = std::time::Instant::now();
        let dense = evaluate_graph(&graph(&nodes, &edges));
        assert!(dense.error.is_none() && started.elapsed() < std::time::Duration::from_secs(2));
        assert!(dense.conflicts.iter().any(|c| c.kind == ConflictKind::TemporalCycle && c.nodes.len() == MAX_REASONING_NODES));
    }

    fn latent(first: f32) -> Latent {
        let mut z = [0.0; LATENT_DIM];
        z[0] = first;
        z
    }

    fn action(id: &str, step: f32) -> PlanAction {
        PlanAction { action_id: id.into(), delta: latent(step), requires: vec![], forbidden: vec![], approved: true, utility: None, expression_id: None, relation: None }
    }

    #[test]
    fn unresolved_supersession_preserves_hard_constraints() {
        let nodes = [(1, ObservedActive), (2, ObservedActive), (3, ObservedActive), (4, ObservedActive), (5, Unknown), (6, ObservedActive)];
        for (extra, active) in [
            (vec![(1, Supersedes, 3)], 3),
            (vec![(3, Supersedes, 1)], 1),
            (vec![(6, Supersedes, 3), (1, Supersedes, 6)], 3),
        ] {
            let mut edges = vec![(1, Supersedes, 2), (2, Supersedes, 1), (active, Contradicts, 4), (active, Blocks, 5)];
            edges.extend(extra);
            let report = evaluate_graph(&graph(&nodes, &edges));
            assert!(!report.node(active).unwrap().superseded);
            assert!(report.node(5).unwrap().blocked);
            assert!(report.conflicts.iter().any(|c| c.kind == ConflictKind::Contradiction && c.nodes == [active, 4]));
            let forbidden = PlanAction { forbidden: vec![active], ..action("unsafe", 1.0) };
            let plan = plan_toward_goal(&latent(0.0), &latent(1.0), &[forbidden], &report, PlanConfig::default()).unwrap();
            assert!(plan.ranked.is_empty());
            assert_eq!(plan.pruned[0].reason, PruneReason::ForbiddenActive { node: active });
        }
        let report = evaluate_graph(&graph(&nodes, &[(1, Supersedes, 3), (3, Contradicts, 4)]));
        assert!(report.conflicts.is_empty(), "a third fact retired one endpoint");
    }

    #[test]
    fn illegal_actions_are_pruned_first_with_the_proof_that_removed_them() {
        // 2 requires 1 (failed) so 2 is blocked; 4 is active; 5 is unknown.
        let report = evaluate_graph(&graph(
            &[(1, ObservedFailed), (2, Unknown), (4, ObservedActive), (5, Unknown)],
            &[(2, Requires, 1)],
        ));
        let actions = vec![
            // The illegal ones would all reach the goal exactly.
            PlanAction { requires: vec![2], ..action("blocked", 10.0) },
            PlanAction { requires: vec![4, 1], ..action("failed", 10.0) },
            PlanAction { forbidden: vec![4], ..action("forbidden", 10.0) },
            PlanAction { approved: false, ..action("unapproved", 10.0) },
            PlanAction { requires: vec![99], ..action("unknown", 10.0) },
            PlanAction { requires: vec![4, 5], forbidden: vec![1, 2], ..action("repair", 6.0) },
            action("nudge", 1.0),
        ];
        let outcome = plan_toward_goal(&latent(0.0), &latent(10.0), &actions, &report, PlanConfig::default()).unwrap();
        let pruned: Vec<_> = outcome.pruned.iter().map(|p| (p.action_id.as_str(), p.reason)).collect();
        assert_eq!(pruned, [
            ("blocked", PruneReason::PrerequisiteBlocked { node: 2 }),
            ("failed", PruneReason::PrerequisiteFailed { node: 1 }),
            ("forbidden", PruneReason::ForbiddenActive { node: 4 }),
            ("unapproved", PruneReason::NotApproved),
            ("unknown", PruneReason::UnknownNode { node: 99 }),
        ]);
        assert_eq!(outcome.pruned[0].proof, [
            node(1, ObservedFailed),
            edge(0, 2, Requires, 1),
            ProofStep::Derived { node: 2, fact: DerivedFact::Blocked },
        ]);
        assert_eq!(outcome.pruned[1].proof, [node(1, ObservedFailed)]);
        assert_eq!(outcome.pruned[2].proof, [node(4, ObservedActive)]);

        let best = outcome.best.as_ref().unwrap();
        let steps: Vec<_> = best.steps.iter().map(|s| s.action_id.as_str()).collect();
        assert_eq!(steps, ["nudge", "repair"], "only legal actions, tie on score broken by action_id order");
        assert_eq!((outcome.initial_distance, best.final_distance, best.distance_reduction), (10.0, 3.0, 7.0));
        assert_eq!(best.assumptions, [5], "an unknown prerequisite is relied on, and said so");
        assert_eq!(outcome.resources.llm_calls, 0);
        for plan in &outcome.ranked {
            assert!(plan.steps.iter().all(|s| s.action_id == "repair" || s.action_id == "nudge"));
        }
    }

    #[test]
    fn beam_search_is_bounded_deterministic_and_weighs_bounded_preference() {
        let report = evaluate_graph(&ReasoningGraph::default());
        let goal = latent(3.0);
        // Three unit steps reach the goal; "overshoot" alone gets within 1.
        let mut actions = vec![action("c", 1.0), action("a", 1.0), action("b", 1.0), action("overshoot", 4.0), action("away", -2.0)];
        let outcome = plan_toward_goal(&latent(0.0), &goal, &actions, &report, PlanConfig::default()).unwrap();
        let ids = |plan: &RankedPlan| plan.steps.iter().map(|s| s.action_id.clone()).collect::<Vec<_>>();
        let best = outcome.best.clone().unwrap();
        assert_eq!((ids(&best), best.final_distance), (vec!["a".to_string(), "b".into(), "c".into()], 0.0));
        assert!(outcome.ranked.len() <= MAX_BEAM_WIDTH && outcome.ranked.windows(2).all(|w| w[0].score >= w[1].score));
        assert_eq!(outcome.ranked, plan_toward_goal(&latent(0.0), &goal, &actions, &report, PlanConfig::default()).unwrap().ranked);

        // Horizon 1: the single best step. Out-of-range settings are clamped.
        let short = PlanConfig { horizon: 1, ..PlanConfig::default() };
        let one = plan_toward_goal(&latent(0.0), &goal, &actions, &report, short).unwrap();
        assert_eq!(ids(one.best.as_ref().unwrap()), ["overshoot"]);
        let wild = PlanConfig { horizon: 99, beam_width: 0, utility_weight: f32::NAN };
        assert!(plan_toward_goal(&latent(0.0), &goal, &actions, &report, wild).unwrap().ranked.iter().all(|p| p.steps.len() <= MAX_PLAN_HORIZON));

        // Preference is clamped: a huge utility is worth at most the weight.
        actions[4].utility = Some(1e9);
        let preferred = plan_toward_goal(&latent(0.0), &goal, &actions, &report, short).unwrap();
        assert_eq!(ids(preferred.best.as_ref().unwrap()), ["overshoot"], "a liked step away from the goal does not win");
        assert!(preferred.ranked.iter().all(|p| p.utility <= MAX_PREFERENCE_UTILITY));
        actions[1].utility = Some(1.0);
        actions[3].utility = Some(-1.0);
        let weighted = PlanConfig { horizon: 1, utility_weight: 1.0, ..PlanConfig::default() };
        assert_eq!(ids(plan_toward_goal(&latent(0.0), &goal, &actions, &report, weighted).unwrap().best.as_ref().unwrap()), ["a"]);

        // Nothing legal improves on staying: no plan is recommended.
        let stay = plan_toward_goal(&goal, &goal, &[action("away", -2.0)], &report, PlanConfig::default()).unwrap();
        assert!(stay.best.is_none() && stay.ranked.len() == 1);
        assert!(plan_toward_goal(&goal, &goal, &[], &report, PlanConfig::default()).unwrap().ranked.is_empty());
    }

    #[test]
    fn a_transition_model_replaces_the_delta_but_never_legality() {
        let report = evaluate_graph(&graph(&[(1, ObservedFailed)], &[]));
        let actions = vec![action("real", 0.0), PlanAction { requires: vec![1], ..action("illegal", 0.0) }];
        let consulted = std::cell::RefCell::new(Vec::new());
        let model = |state: &Latent, action: &PlanAction| {
            consulted.borrow_mut().push(action.action_id.clone());
            let mut next = *state;
            next[0] += 5.0;
            Some(next)
        };
        let outcome = plan_with_model(&latent(0.0), &latent(5.0), &actions, &report, PlanConfig::default(), &model).unwrap();
        assert_eq!(outcome.best.unwrap().final_distance, 0.0);
        assert_eq!(*consulted.borrow(), ["real"], "the model is never asked about a pruned action");
        // A model that answers with garbage falls back to the delta.
        let broken = |_: &Latent, _: &PlanAction| Some([f32::NAN; LATENT_DIM]);
        let fallback = plan_with_model(&latent(0.0), &latent(5.0), &actions, &report, PlanConfig::default(), &broken).unwrap();
        assert_eq!(fallback.ranked[0].final_distance, 5.0);
    }

    #[test]
    fn a_branch_that_leaves_the_latent_range_is_skipped_and_the_plan_survives() {
        let report = evaluate_graph(&ReasoningGraph::default());
        // Each delta is valid on its own; "far" then "farther" is not.
        let actions = [action("far", MAX_LATENT_ABS), action("farther", MAX_LATENT_ABS), action("near", 1.0)];
        let outcome = plan_toward_goal(&latent(0.0), &latent(2.0), &actions, &report, PlanConfig::default()).unwrap();
        let ids = |plan: &RankedPlan| plan.steps.iter().map(|s| s.action_id.clone()).collect::<Vec<_>>();
        assert_eq!(ids(outcome.best.as_ref().unwrap()), ["near"]);
        assert!(!outcome.ranked.is_empty());
        for plan in &outcome.ranked {
            let ids = ids(plan);
            assert!(!(ids.contains(&"far".to_string()) && ids.contains(&"farther".to_string())), "{ids:?}");
            assert!(plan.final_distance.is_finite() && plan.score.is_finite());
        }
        // A model that overshoots on one action costs that branch only.
        let overshoot = |state: &Latent, action: &PlanAction| (action.action_id == "near").then(|| state.map(|x| x + 2.0 * MAX_LATENT_ABS));
        let fallback = plan_with_model(&latent(0.0), &latent(2.0), &actions, &report, PlanConfig::default(), &overshoot).unwrap();
        assert_eq!(ids(fallback.best.as_ref().unwrap()), ["near"], "an out-of-range prediction falls back to the delta");

        assert_eq!(CausalRelation::from_edge_type(" Happened_Before "), Some(HappenedBefore));
        for relation in CausalRelation::ALL {
            assert_eq!(CausalRelation::from_edge_type(relation.as_str()), Some(relation));
            assert_eq!(serde_json::to_value(relation).unwrap(), relation.as_str());
        }
        for associative in ["similar", "mentions", "", "cause", "requires "] {
            assert_eq!(CausalRelation::from_edge_type(associative).is_some(), associative == "requires ", "{associative:?}");
        }
        for status in [ObservedActive, ObservedFailed, Resolved, Unknown] {
            assert_eq!(NodeStatus::from_stored(status.as_str()), status);
        }
        assert_eq!(NodeStatus::from_stored("approved"), Unknown);
    }

    #[test]
    fn plan_requests_are_bounded_and_fail_closed_on_incomplete_deduction() {
        let report = evaluate_graph(&ReasoningGraph::default());
        let plan = |z: &Latent, actions: &[PlanAction], report: &DeductionReport| {
            plan_toward_goal(z, &latent(1.0), actions, report, PlanConfig::default()).map(|_| ())
        };
        let many: Vec<_> = (0..=MAX_PLAN_ACTIONS).map(|i| action(&format!("a{i}"), 0.1)).collect();
        assert_eq!(plan(&latent(0.0), &many, &report), Err(PlanError::TooManyActions { limit: MAX_PLAN_ACTIONS }));
        assert!(plan(&latent(0.0), &many[..MAX_PLAN_ACTIONS], &report).is_ok());
        assert_eq!(plan(&latent(0.0), &[action("", 1.0)], &report), Err(PlanError::InvalidActionId { index: 0 }));
        assert_eq!(plan(&latent(0.0), &[action(&"x".repeat(MAX_ACTION_ID_CHARS + 1), 1.0)], &report), Err(PlanError::InvalidActionId { index: 0 }));
        assert_eq!(plan(&latent(0.0), &[action("a", 1.0), action("a", 2.0)], &report), Err(PlanError::DuplicateActionId { action_id: "a".into() }));
        let greedy = PlanAction { requires: vec![1; MAX_ACTION_NODE_REFS + 1], ..action("a", 1.0) };
        assert_eq!(plan(&latent(0.0), &[greedy], &report), Err(PlanError::TooManyNodeRefs { action_id: "a".into(), limit: MAX_ACTION_NODE_REFS }));
        assert_eq!(plan(&[1e38; LATENT_DIM], &[], &report), Err(PlanError::NonFiniteLatent));
        assert_eq!(plan(&latent(f32::NAN), &[], &report), Err(PlanError::NonFiniteLatent));
        assert_eq!(plan(&latent(0.0), &[action("a", f32::INFINITY)], &report), Err(PlanError::NonFiniteLatent));

        let refused = evaluate_graph(&graph(&[(1, Unknown), (1, Unknown)], &[]));
        assert_eq!(plan(&latent(0.0), &[action("a", 1.0)], &refused), Err(PlanError::IncompleteDeduction));
        let cut = DeductionReport { truncated: true, ..DeductionReport::default() };
        assert_eq!(plan(&latent(0.0), &[action("a", 1.0)], &cut), Err(PlanError::IncompleteDeduction));
    }
}
