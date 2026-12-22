//! Graph types and emotional modulation logic.

use std::collections::{HashMap, HashSet};

use rand::Rng;
use serde::{Deserialize, Serialize};

/// Emotional state — modulates how walkers traverse edges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmotionalState {
    pub valence: f32,  // -1 to 1
    pub arousal: f32,  // 0 to 1
    pub energy: f32,   // 0 to 1
}

impl EmotionalState {
    pub fn is_finite(&self) -> bool {
        self.valence.is_finite() && self.arousal.is_finite() && self.energy.is_finite()
    }
}

impl Default for EmotionalState {
    fn default() -> Self {
        Self {
            valence: 0.0,
            arousal: 0.3,
            energy: 0.7,
        }
    }
}

// ── Walker Collective ───────────────────────────────────────────
// Stigmergic shared context for inter-walker coordination.
// Walkers leave trails; other walkers read them.
// Like ants with pheromones — no explicit message passing.
// Uses try_lock() — non-blocking, advisory.

#[derive(Debug, Clone)]
pub struct BridgeBeacon {
    pub node_id: i32,
    pub from_domain: String,
    pub to_domain: String,
    pub edge_type: String,
    pub salience: f32,
    pub claims: HashSet<usize>,
    pub(crate) publisher: usize,
}

/// Session-local signals shared by all walkers.
#[derive(Debug, Clone)]
pub struct WalkerCollective {
    pub visited_nodes: HashMap<i32, u32>,
    pub dead_end_nodes: HashSet<i32>,
    pub active_domains: HashMap<String, u32>,
    pub beacons: HashMap<i32, BridgeBeacon>,
    pub vetoed_nodes: HashSet<i32>,
    pub vetoed_edges: HashSet<i32>,
}

impl WalkerCollective {
    pub fn new() -> Self {
        Self {
            visited_nodes: HashMap::new(),
            dead_end_nodes: HashSet::new(),
            active_domains: HashMap::new(),
            beacons: HashMap::new(),
            vetoed_nodes: HashSet::new(),
            vetoed_edges: HashSet::new(),
        }
    }

    pub(crate) fn transition(&mut self, previous: &str, next: &str) {
        if previous == next {
            return;
        }
        if let Some(count) = self.active_domains.get_mut(previous) {
            *count -= 1;
            if *count == 0 {
                self.active_domains.remove(previous);
            }
        }
        if !next.is_empty() {
            *self.active_domains.entry(next.to_owned()).or_default() += 1;
        }
    }

    pub(crate) fn arrive(&mut self, node: i32, walker: usize) {
        *self.visited_nodes.entry(node).or_default() += 1;
        if let Some(beacon) = self.beacons.get_mut(&node)
            && beacon.publisher != walker && beacon.claims.len() < 2
        {
            beacon.claims.insert(walker);
        }
    }

    pub(crate) fn beacon_multiplier(&self, node: i32, walker: usize) -> f32 {
        self.beacons.get(&node).filter(|beacon| {
            beacon.publisher != walker && beacon.claims.len() < 2 && !beacon.claims.contains(&walker)
        }).map_or(1.0, |beacon| 1.0 + beacon.salience.clamp(0.0, 1.0))
    }

    pub(crate) fn multiplier(&self, node: i32, domain: &str) -> f32 {
        if self.dead_end_nodes.contains(&node) {
            return 0.0;
        }
        let mut factor = 1.0 / (1.0 + self.visited_nodes.get(&node).copied().unwrap_or(0) as f32);
        if self.active_domains.get(domain).is_some_and(|&count| count >= 3) {
            factor *= 0.5;
        }
        if self.vetoed_nodes.contains(&node) {
            factor *= 0.1;
        }
        factor
    }
}

impl Default for WalkerCollective {
    fn default() -> Self {
        Self::new()
    }
}

/// Walker bias — each bias changes which edges a walker prefers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WalkerBias {
    Fear,
    Curiosity,
    Experience,
    Random,
    Analytical,
    Contrarian,
}

impl WalkerBias {
    /// All available biases. Previously this omitted Analytical and Contrarian,
    /// leaving Contrarian permanently unreachable (it appears in no other set)
    /// and its "contradicts"-seeking scoring dead. Now genuinely all six.
    /// The bias named as serde names it (lowercase), or `None`.
    pub fn from_name(name: &str) -> Option<WalkerBias> {
        match name {
            "fear" => Some(WalkerBias::Fear),
            "curiosity" => Some(WalkerBias::Curiosity),
            "experience" => Some(WalkerBias::Experience),
            "random" => Some(WalkerBias::Random),
            "analytical" => Some(WalkerBias::Analytical),
            "contrarian" => Some(WalkerBias::Contrarian),
            _ => None,
        }
    }

    pub fn all() -> &'static [WalkerBias] {
        &[
            WalkerBias::Fear,
            WalkerBias::Curiosity,
            WalkerBias::Experience,
            WalkerBias::Random,
            WalkerBias::Analytical,
            WalkerBias::Contrarian,
        ]
    }

    /// Score an edge based on this bias + emotional state
    pub fn score_edge(
        &self,
        edge_type: &str,
        edge_weight: f32,
        emotional_charge: f32,
        traversal_count: i32,
        emotion: &EmotionalState,
    ) -> f32 {
        let mut w = edge_weight;

        match self {
            WalkerBias::Fear => {
                if edge_type == "caused" || edge_type == "contradicts" {
                    w *= 2.5;
                }
            }
            WalkerBias::Curiosity => {
                if edge_type == "reminds_of" {
                    w *= 1.5;
                }
                // Follow weak/unexplored edges
                if edge_weight < 0.3 {
                    w += 3.0;
                }
            }
            WalkerBias::Experience => {
                if edge_type == "reinforces" || edge_type == "similar" {
                    w *= 2.0;
                }
            }
            WalkerBias::Analytical => {
                if edge_type == "caused" || edge_type == "reinforces" {
                    w *= 2.0;
                }
            }
            WalkerBias::Contrarian => {
                if edge_type == "contradicts" {
                    w *= 3.0;
                }
            }
            WalkerBias::Random => {
                // Pure exploration — weight is random
                return rand::rng().random::<f32>();
            }
        }

        // Emotional modulation (applies to all biases except random)
        w *= 1.0 + emotion.arousal; // High arousal = wider reach

        // Valence alignment
        if emotion.valence.abs() > 0.3 {
            let alignment = 1.0 - (emotional_charge - emotion.valence).abs();
            w *= 0.5 + alignment;
        }

        // Freshness penalty — recently traversed edges slightly deprioritized
        if traversal_count > 5 {
            w *= 0.8;
        }

        w.max(0.001)
    }

    /// Score an edge in Compliant mode — no emotional modulation.
    /// Pure weight-based scoring. The edge's weight IS the score,
    /// plus bias-specific type preferences. No arousal, no valence
    /// alignment, no emotional charge influence.
    pub fn score_edge_compliant(
        &self,
        edge_type: &str,
        edge_weight: f32,
        traversal_count: i32,
    ) -> f32 {
        let mut w = edge_weight;

        match self {
            WalkerBias::Experience if matches!(edge_type, "reinforces" | "similar") => w *= 2.0,
            WalkerBias::Analytical if matches!(edge_type, "caused" | "reinforces") => w *= 2.0,
            // Other biases shouldn't reach here in compliant mode,
            // but handle gracefully — pure weight, no modification
            _ => {}
        }

        // Freshness penalty still applies
        if traversal_count > 5 {
            w *= 0.8;
        }

        w.max(0.001)
    }

    /// Score an edge with full context: collective trails + self-model state.
    /// This is where inter-walker stigmergy and accumulated knowledge
    /// (beliefs, wounds, competencies, working memory) influence traversal.
    ///
    /// Parameters beyond the base scoring:
    ///   collective     — what other walkers have discovered (stigmergy)
    ///   next_node_id   — the target node being considered
    ///   next_domain    — the domain of the target node
    ///   beliefs        — accumulated beliefs from pattern detection
    ///   wounds         — accumulated pain by domain
    ///   competencies   — accumulated skill by domain
    ///   wm_domains     — domains currently held in working memory
    ///   goal_domain    — currently pursued emergent goal domain
    ///   goal_strength  — strength of active goal pursuit
    ///   audience_model — model of known audiences
    ///   active_audience_id — audience currently foregrounded for decisions
    #[allow(clippy::too_many_arguments)] // Preserve the existing caller-facing API.
    pub fn score_edge_with_context(
        &self,
        edge_type: &str,
        edge_weight: f32,
        emotional_charge: f32,
        traversal_count: i32,
        emotion: &EmotionalState,
        collective: Option<&WalkerCollective>,
        next_node_id: i32,
        next_domain: &str,
        beliefs: &[crate::core::Belief],
        wounds: &HashMap<String, f32>,
        competencies: &HashMap<String, f32>,
        wm_domains: &HashSet<String>,
        goal_domain: Option<&str>,
        goal_strength: f32,
        audience_model: Option<&HashMap<String, crate::core::AudienceBeliefs>>,
        active_audience_id: Option<&str>,
    ) -> f32 {
        // Start with base emotional scoring
        let mut w = self.score_edge(edge_type, edge_weight, emotional_charge, traversal_count, emotion);

        let multiplier = collective.map_or(1.0, |c| c.multiplier(next_node_id, next_domain));

        // ── Self-model modulation (accumulated knowledge) ──

        // Wound avoidance: this domain has caused pain → avoid
        if let Some(&wound) = wounds.get(next_domain)
            && wound > 0.3 {
                w *= 1.0 - wound * 0.5; // High wound = strong avoidance
            }

        // Competence preference: I'm good at this domain → prefer
        if let Some(&comp) = competencies.get(next_domain)
            && comp > 0.3 {
                w *= 1.0 + comp * 0.5; // High competence = mild preference
            }

        // Belief alignment: does this edge align or contradict a known belief?
        for belief in beliefs {
            if belief.domain == next_domain && belief.confidence > 0.5 {
                if edge_type == "contradicts" {
                    // Walking toward something that contradicts a strong belief → interesting
                    w *= 1.5;
                } else if edge_type == "reinforces" || edge_type == "similar" {
                    // Walking toward something that confirms a belief → safe
                    w *= 1.2;
                }
            }
        }

        // Working memory resonance: domain currently in conscious awareness → boost
        if wm_domains.contains(next_domain) {
            w *= 1.3;
        }

        // Active pursuit bias: pull traversal toward current emergent goal.
        if let Some(goal) = goal_domain
            && !goal.is_empty() && goal == next_domain {
                w *= 1.0 + goal_strength.clamp(0.0, 1.0) * 1.5;
            }

        // Audience-aware bias: prefer domains this audience is estimated to care about.
        if let (Some(model), Some(audience_id)) = (audience_model, active_audience_id)
            && let Some(a) = model.get(audience_id) {
                let interest = a.estimated_interest.get(next_domain).copied().unwrap_or(0.0);
                let knowledge = a.estimated_knowledge.get(next_domain).copied().unwrap_or(0.0);
                if interest > 0.1 {
                    w *= 1.0 + (interest * 0.8).min(0.6);
                }
                if knowledge < 0.2 {
                    w *= 1.05;
                }
            }

        w.max(0.001) * multiplier
    }
}

// ── Learned Bias ─────────────────────────────────────────────────
// Emergent, self-modifying biases that adapt from walk outcomes.
// Each walker starts from a neutral profile; outcomes adjust weights.
// Over time, biases specialize — some become more curious, others
// more analytical, based on what works. Pure algorithmic reinforcement.

/// Tunable weights for the intrinsic ("coherent insight") fitness composite.
/// `approval` is deliberately absent — it is the metacog output and is held out of the
/// objective to keep selection acyclic (see PROTOCOL-self-selection.md).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectionWeights {
    pub novelty: f32,
    pub surprise_kept: f32,
    pub deferred_stuck: f32,
    pub dead_end_rate: f32,
    pub repetition: f32,
}

impl Default for SelectionWeights {
    fn default() -> Self {
        // Re-anchored after dropping approval from the objective.
        Self { novelty: 0.35, surprise_kept: 0.30, deferred_stuck: 0.0, dead_end_rate: 0.20, repetition: 0.15 }
    }
}

/// Per-profile fitness scorecard — the "report card", kept separate from the weights
/// (the "genes"). EWMAs of each session's outcome; `fitness` is the cached *intrinsic*
/// composite. `approval` is tracked for observability but excluded from `fitness`.
/// Accumulated online (zero added latency); read offline by selection. Stage 0: compute only.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProfileFitness {
    pub novelty: f32,
    pub surprise_kept: f32,
    pub dead_end_rate: f32,
    pub repetition: f32,
    pub deferred_stuck: f32,
    pub approval: f32,
    pub walks: u32,
    pub fitness: f32,
    #[serde(default)]
    pub mistake_penalty: f32,
    /// Welford accumulators over the per-walk intrinsic scalar — for confidence-aware
    /// culling (Stage 1), separate from `fitness` (the EWMA point estimate everything ranks
    /// on). serde-default so old scorecards still load (and stay cull-immune until repopulated).
    #[serde(default)]
    pub fitness_mean: f32,
    #[serde(default)]
    pub fitness_m2: f32,
    #[serde(default)]
    pub welford_walks: u32,
}

impl ProfileFitness {
    const ALPHA: f32 = 0.2; // EWMA smoothing

    /// Fold one walk session's outcome into the EWMAs and recompute the intrinsic fitness.
    /// `approval` is recorded for observability but NOT included in `fitness` (acyclicity).
    pub fn record(&mut self, novelty: f32, surprise_kept: f32, dead_end_rate: f32,
                  repetition: f32, approval: f32, w: &SelectionWeights) {
        let update = |previous, next| {
            if self.walks == 0 {
                next
            } else {
                (1.0 - Self::ALPHA) * previous + Self::ALPHA * next
            }
        };
        self.novelty = update(self.novelty, novelty);
        self.surprise_kept = update(self.surprise_kept, surprise_kept);
        self.dead_end_rate = update(self.dead_end_rate, dead_end_rate);
        self.repetition = update(self.repetition, repetition);
        self.approval = update(self.approval, approval);
        self.walks += 1;
        self.mistake_penalty *= 1.0 - Self::ALPHA;
        self.fitness = w.novelty * self.novelty
            + w.surprise_kept * self.surprise_kept
            + w.deferred_stuck * self.deferred_stuck
            - w.dead_end_rate * self.dead_end_rate
            - w.repetition * self.repetition
            - self.mistake_penalty;

        // Welford over the per-walk intrinsic scalar (raw inputs, not the EWMAs; excludes
        // deferred_stuck, which has no per-walk input). Powers confidence-aware culling
        // without touching the `fitness` EWMA above. Caveat: f_walk uses CURRENT weights,
        // so the variance pools regimes if weights are ever tuned (static at Stage 1).
        let f_walk = w.novelty * novelty + w.surprise_kept * surprise_kept
            - w.dead_end_rate * dead_end_rate
            - w.repetition * repetition
            - self.mistake_penalty;
        if self.welford_walks == 0 {
            self.fitness_mean = 0.0;
            self.fitness_m2 = 0.0;
        }
        self.welford_walks += 1;
        let delta = f_walk - self.fitness_mean;
        self.fitness_mean += delta / self.welford_walks as f32;
        self.fitness_m2 += delta * (f_walk - self.fitness_mean);
    }

    /// Bessel-corrected sample variance of the per-walk intrinsic. INF until >=2 walks.
    pub fn fitness_sample_var(&self) -> f32 {
        if self.welford_walks < 2 {
            f32::INFINITY
        } else {
            self.fitness_m2.max(0.0) / (self.welford_walks - 1) as f32
        }
    }

    /// Standard error of `fitness`. Infinite until two Welford samples are recorded.
    pub fn fitness_stderr(&self) -> f32 {
        if self.welford_walks < 2 {
            return f32::INFINITY;
        }
        // The bracketed quantity is the fixed-ALPHA EWMA `fitness`, whose sampling variance
        // FLOORS at ALPHA/(2-ALPHA)·σ² and never vanishes. Cap the effective sample size at
        // the EWMA's memory horizon (~1/ALPHA ≈ 9 for ALPHA=0.2) instead of shrinking 1/√n
        // unboundedly — otherwise the cull gate grows over-confident at high walk counts.
        const EFF_N: u32 = 9;
        let n = self.welford_walks.min(EFF_N) as f32;
        (self.fitness_sample_var() / n).sqrt()
    }

    /// Confidence bounds centered on the live EWMA `fitness` (NOT the Welford mean).
    pub fn lcb(&self, k: f32) -> f32 {
        self.fitness - k * self.fitness_stderr()
    }
    pub fn ucb(&self, k: f32) -> f32 {
        self.fitness + k * self.fitness_stderr()
    }
}

/// Per-walk intrinsic fitness scalar — the same formula as `f_walk` inside
/// [`ProfileFitness::record`] (approval excluded; deferred_stuck has no per-walk input).
/// Used by the Stage-2 replay buffer; `record` itself is unchanged.
pub fn walk_intrinsic(w: &SelectionWeights, novelty: f32, surprise_kept: f32,
                      dead_end_rate: f32, repetition: f32) -> f32 {
    w.novelty * novelty + w.surprise_kept * surprise_kept
        - w.dead_end_rate * dead_end_rate
        - w.repetition * repetition
}

/// Coarse realized-behaviour niche key — (novelty-breadth bin, surprise-leap bin) — using
/// fixed absolute cutpoints (<0.15, <0.40). None for unwalked profiles (no niche; never an
/// incumbent or cull candidate). Stable: a profile's niche moves only when its OWN EWMA
/// crosses a cutpoint, not when the pool shifts.
pub fn behavioural_niche(sc: &ProfileFitness) -> Option<(u8, u8)> {
    if sc.walks == 0 {
        return None;
    }
    let bin = |x: f32| -> u8 {
        if x < 0.15 {
            0
        } else if x < 0.40 {
            1
        } else {
            2
        }
    };
    Some((bin(sc.novelty), bin(sc.surprise_kept)))
}

/// Per-walker intrinsic fitness inputs from one walker's result, as rates over hops:
/// (novelty = distinct-domain breadth, surprise_kept = cross-domain leap rate, dead_end_rate).
/// `repetition` is session-level and supplied separately by the caller.
pub fn fitness_inputs(result: &WalkerResult) -> (f32, f32, f32) {
    let hops = result.hops().max(1) as f32;
    let mut domains = std::collections::HashSet::new();
    for d in &result.domains_visited {
        if !d.is_empty() {
            domains.insert(d.as_str());
        }
    }
    let novelty = (domains.len() as f32 / hops).min(1.0);
    let surprise_kept = (result.surprises as f32 / hops).min(1.0);
    let dead_end_rate = (result.dead_ends as f32 / hops).min(1.0);
    (novelty, surprise_kept, dead_end_rate)
}

/// One reduced per-dream-cycle observation row for the Stage-0 self-selection ring.
/// Compute-only; carries no control signal. Stored in SelfModel.selection_history.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SelectionObservation {
    pub ts: f64,               // crate::core::now() at sample time
    pub approval_rate: f64,    // metacog_approval_rate / 100      (D1)
    pub fitness_variance: f32, // pop variance of scorecard.fitness over walked profiles (D1)
    pub diversity: f32,        // mean pairwise L2 over the 5 weight vectors (D2)
    pub cheap: f32,            // mean(novelty)+mean(surprise_kept) over walked profiles (D3)
    pub kept: u32,             // connections_kept + edges_created + belief_formed (D3)
    pub energy: f32,           // confound logged for D1 discounting
    pub eligible_walks: u32,   // sum scorecard.walks (confound + sample context)
}

/// Population variance of intrinsic fitness over profiles that have actually walked
/// (walks > 0). The gate is mandatory: walks==0 scorecards sit at the 0.0 Default and
/// would fake-deflate the variance.
pub fn pool_fitness_variance(biases: &[LearnedBias]) -> f32 {
    let xs: Vec<f32> = biases
        .iter()
        .filter(|b| b.scorecard.walks > 0)
        .map(|b| b.scorecard.fitness)
        .collect();
    if xs.len() < 2 {
        return 0.0;
    }
    let mean = xs.iter().sum::<f32>() / xs.len() as f32;
    xs.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / xs.len() as f32
}

/// Mean pairwise Euclidean distance over the 5 learned-weight vectors (all profiles).
/// The Stage-0 diversity statistic — stable at n=6, no density estimation.
pub fn pool_diversity(biases: &[LearnedBias]) -> f32 {
    let n = biases.len();
    if n < 2 {
        return 0.0;
    }
    let vec5 = |b: &LearnedBias| {
        [
            b.novelty_seeking,
            b.contradiction_seeking,
            b.experience_reliance,
            b.emotional_alignment,
            b.cross_domain_curiosity,
        ]
    };
    let mut sum = 0.0f32;
    let mut pairs = 0u32;
    for i in 0..n {
        for j in (i + 1)..n {
            let (a, b) = (vec5(&biases[i]), vec5(&biases[j]));
            let d = a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum::<f32>().sqrt();
            sum += d;
            pairs += 1;
        }
    }
    sum / pairs as f32
}

/// Cheap (inflatable) fitness signal: mean(novelty)+mean(surprise_kept) over walked profiles.
pub fn pool_cheap_signal(biases: &[LearnedBias]) -> f32 {
    let walked: Vec<&LearnedBias> = biases.iter().filter(|b| b.scorecard.walks > 0).collect();
    if walked.is_empty() {
        return 0.0;
    }
    let n = walked.len() as f32;
    let novelty = walked.iter().map(|b| b.scorecard.novelty).sum::<f32>() / n;
    let surprise = walked.iter().map(|b| b.scorecard.surprise_kept).sum::<f32>() / n;
    novelty + surprise
}

/// Sum of walks across all profiles — eligibility/sample-context for the observability log.
pub fn pool_eligible_walks(biases: &[LearnedBias]) -> u32 {
    biases.iter().map(|b| b.scorecard.walks).sum()
}

/// A learned bias profile with adjustable weights.
/// Replaces the fixed WalkerBias enum with emergent, self-tuned behavior.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnedBias {
    pub novelty_seeking: f32,
    pub contradiction_seeking: f32,
    pub experience_reliance: f32,
    pub emotional_alignment: f32,
    pub cross_domain_curiosity: f32,
    pub sessions_learned: u32,
    /// Fitness scorecard (serde-default so old snapshots without it still load).
    #[serde(default)]
    pub scorecard: ProfileFitness,
}

impl Default for LearnedBias {
    fn default() -> Self {
        Self {
            novelty_seeking: 0.3,
            contradiction_seeking: 0.3,
            experience_reliance: 0.3,
            emotional_alignment: 0.2,
            cross_domain_curiosity: 0.3,
            sessions_learned: 0,
            scorecard: ProfileFitness::default(),
        }
    }
}

pub struct ScoreContext<'a> {
    pub wounds: &'a HashMap<String, f32>,
    pub competencies: &'a HashMap<String, f32>,
    pub beliefs: &'a [crate::core::Belief],
    pub wm_domains: &'a std::collections::HashSet<String>,
}

impl LearnedBias {
    pub(crate) fn initial_profiles() -> Vec<Self> {
        [
            [0.55, 0.32, 0.32, 0.32, 0.34],
            [0.34, 0.55, 0.32, 0.32, 0.32],
            [0.32, 0.32, 0.55, 0.34, 0.32],
            [0.32, 0.32, 0.34, 0.55, 0.32],
            [0.34, 0.32, 0.32, 0.32, 0.55],
            [0.41; 5],
        ]
        .into_iter()
        .map(|[novelty, contradiction, experience, emotion, cross_domain]| Self {
            novelty_seeking: novelty,
            contradiction_seeking: contradiction,
            experience_reliance: experience,
            emotional_alignment: emotion,
            cross_domain_curiosity: cross_domain,
            ..Self::default()
        })
        .collect()
    }

    /// Update weights from a walk session's outcomes.
    /// Learning rate decays — early experiences shape more than later ones.
    pub fn update_from_session(&mut self, surprises: u32, dead_ends: u32, novelty: f32, domain_count: usize, emotional_resonance: f32) {
        let lr = 0.08 / (1.0 + self.sessions_learned as f32 * 0.05);
        self.sessions_learned += 1;

        if surprises > 0 {
            let boost = (surprises as f32 * 0.12).min(0.3);
            self.contradiction_seeking = (self.contradiction_seeking + boost * lr).min(1.0);
            self.cross_domain_curiosity = (self.cross_domain_curiosity + boost * lr * 0.5).min(1.0);
            self.experience_reliance = (self.experience_reliance - 0.02 * lr).max(0.05);
        }
        if dead_ends > 0 {
            self.novelty_seeking = (self.novelty_seeking + 0.05 * lr * dead_ends as f32).min(1.0);
            self.experience_reliance = (self.experience_reliance - 0.03 * lr).max(0.05);
        }
        if novelty > 0.5 {
            self.novelty_seeking = (self.novelty_seeking + 0.04 * lr).min(1.0);
            self.cross_domain_curiosity = (self.cross_domain_curiosity + 0.03 * lr).min(1.0);
        }
        if domain_count > 2 {
            self.cross_domain_curiosity = (self.cross_domain_curiosity + 0.04 * lr * domain_count as f32).min(1.0);
        }

        if dead_ends == 0 && domain_count >= 1 {
            self.experience_reliance += 0.06 * lr;
        }
        if emotional_resonance > 0.2 {
            self.emotional_alignment += 0.08 * emotional_resonance * lr;
        }

        // Gentle regression toward neutral
        for w in [&mut self.novelty_seeking, &mut self.contradiction_seeking,
                   &mut self.experience_reliance, &mut self.emotional_alignment,
                   &mut self.cross_domain_curiosity] {
            *w = (*w * 0.995 + 0.3 * 0.005).clamp(0.05, 0.95);
        }
    }

    /// Score an edge using learned weights.
    #[allow(clippy::too_many_arguments)] // Preserve the existing caller-facing API.
    pub fn score_edge(&self, edge_type: &str, edge_weight: f32, emotional_charge: f32,
                       traversal_count: i32, emotion: &EmotionalState,
                       collective: Option<&WalkerCollective>, next_node_id: i32,
                       next_domain: &str, current_domain: &str,
                       goal_domain: Option<&str>, goal_strength: f32,
                       audience_model: Option<&HashMap<String, crate::core::AudienceBeliefs>>,
                       active_audience_id: Option<&str>, context: Option<&ScoreContext<'_>>) -> f32 {
        let mut w = edge_weight;

        if (edge_type == "contradicts" || edge_type == "opposes") && self.contradiction_seeking > 0.3 {
            w *= 1.0 + self.contradiction_seeking * 2.0;
        }
        if traversal_count < 2 && self.novelty_seeking > 0.3 {
            w += self.novelty_seeking * 2.0;
        }
        if !next_domain.is_empty() && next_domain != current_domain && self.cross_domain_curiosity > 0.3 {
            w *= 1.0 + self.cross_domain_curiosity;
        }
        if traversal_count > 10 && self.experience_reliance > 0.4 {
            w *= 1.0 + self.experience_reliance * 0.5;
        }
        if emotional_charge * emotion.valence > 0.0 && self.emotional_alignment > 0.3 {
            w *= 1.0 + self.emotional_alignment * emotional_charge.abs() * emotion.arousal;
        }
        if emotion.arousal > 0.5 {
            w *= 1.0 + (emotion.arousal - 0.5);
        }

        // ── Active pursuit bias: pull traversal toward the current emergent goal. ──
        // Fix #3: the live scorer must apply this so emergent goals actually steer edges.
        // Autonomous-gated at the call site — Compliant threads goal_strength = 0 (inert).
        if let Some(goal) = goal_domain
            && !goal.is_empty() && goal == next_domain {
                w *= 1.0 + goal_strength.clamp(0.0, 1.0) * 1.5;
            }

        // ── Audience-aware bias: prefer domains this audience is estimated to care about. ──
        if let (Some(model), Some(audience_id)) = (audience_model, active_audience_id)
            && let Some(a) = model.get(audience_id) {
                let interest = a.estimated_interest.get(next_domain).copied().unwrap_or(0.0);
                let knowledge = a.estimated_knowledge.get(next_domain).copied().unwrap_or(0.0);
                if interest > 0.1 {
                    w *= 1.0 + (interest * 0.8).min(0.6);
                }
                if knowledge < 0.2 {
                    w *= 1.05;
                }
            }

        if let Some(context) = context {
            let wound = context.wounds.get(next_domain).copied().unwrap_or_default();
            let competence = context.competencies.get(next_domain).copied().unwrap_or_default();
            let belief = context.beliefs.iter()
                .filter(|belief| belief.domain == next_domain)
                .map(|belief| belief.confidence)
                .fold(0.0, f32::max);
            w *= (1.0 - wound * 0.4) * (1.0 + competence * 0.25) * (1.0 + belief * 0.2);
            if context.wm_domains.contains(next_domain) {
                w *= 1.15;
            }
        }

        w.max(0.01) * collective.map_or(1.0, |c| c.multiplier(next_node_id, next_domain))
    }
}

/// Result of a single walker's traversal
#[derive(Debug, Clone, Serialize)]
pub struct WalkerResult {
    pub bias: WalkerBias,
    pub path: Vec<i32>,
    pub domains_visited: Vec<String>,
    pub domain_counts: HashMap<String, usize>,
    pub edge_types_used: Vec<String>,
    pub total_weight: f32,
    pub surprises: usize,   // cross-domain transitions
    pub dead_ends: usize,
    pub edges_traversed: Vec<i32>,  // edge IDs for batch strengthening
    /// Depth of `path[i]` since the last (re)start. Empty in results built without it.
    pub depths: Vec<u8>,
    /// Indices into `path` where a segment starts. Empty means one segment starting at 0.
    pub segment_starts: Vec<usize>,
    pub step_stats: StepStats,
}

/// Per-walker step counters behind the walk telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct StepStats {
    /// Sum over steps of the candidate edges within 0.1 of the heaviest candidate.
    pub branching_sum: u32,
    pub steps: u32,
    /// Steps that ended on a node whose edges were not in the cache.
    pub cache_miss_stops: u32,
}

impl WalkerResult {
    /// Edges traversed: nodes minus segments. A restart adds a node without an edge,
    /// so `path.len() - 1` over-counts once a walk has restarted.
    pub fn hops(&self) -> usize {
        self.path.len().saturating_sub(self.segment_starts.len().max(1))
    }

    /// Depth of `path[i]` since the last (re)start; its position when no depths were recorded.
    pub fn depth_at(&self, i: usize) -> u8 {
        self.depths.get(i).copied().unwrap_or(i.min(u8::MAX as usize) as u8)
    }

    /// `path` split at `segment_starts`.
    pub fn segments(&self) -> Vec<&[i32]> {
        if self.path.is_empty() {
            return Vec::new();
        }
        let mut starts: Vec<usize> = self.segment_starts.iter().copied().filter(|&s| s < self.path.len()).collect();
        if starts.first() != Some(&0) {
            starts.insert(0, 0);
        }
        let mut out = Vec::with_capacity(starts.len());
        for (k, &s) in starts.iter().enumerate() {
            let end = starts.get(k + 1).copied().unwrap_or(self.path.len());
            if end > s {
                out.push(&self.path[s..end]);
            }
        }
        out
    }
}

/// Aggregated output of all parallel walkers
#[derive(Debug, Clone, Serialize)]
pub struct WalkOutput {
    pub recommended_action: String,
    pub primary_domain: String,
    pub domain_distribution: std::collections::HashMap<String, usize>,
    pub agreement_score: f32,
    /// Domain-level agreement (fraction of walkers sharing the modal dominant domain).
    /// Always reported; drives decisions only when SelfModel.agreement_metric == Domain.
    pub domain_agreement_score: f32,
    pub novelty_score: f32,
    pub emotional_resonance: f32,
    pub search_query: Option<String>,
    pub expression_seeds: Vec<serde_json::Value>,
    pub novel_connections: usize,
    pub consensus_nodes: Vec<i32>,
    pub divergent_nodes: Vec<i32>,
    pub blind_spots: Vec<i32>,
    pub walker_count: usize,
    pub total_hops: usize,
    pub walk_ms: f64,
    pub total_ms: f64,
    pub hops_per_sec: f64,
    /// Prompt-ready narrative of this walk (node titles + excerpts for the
    /// consensus / divergent / blind-spot nodes, domain landscape). Filled by
    /// the `/walk` handler via `walker::format_walk_narrative`; empty elsewhere.
    /// Backends inject this string into their LLM prompts — measured 2026-11-04
    /// to beat both no-context and random-node context on the target graph.
    #[serde(default)]
    pub walker_context: String,
    /// 128-bit id of this walk, 32 lowercase hex characters.
    pub walk_id: String,
    /// False when no walker ran: the vector arm, or a query whose best match is below the floor.
    pub walked: bool,
    /// How this walk was seeded: "fixed", "shadow" or "query".
    pub seed_mode: String,
    /// Nodes by merge mass (or by cosine when no walker ran), best first.
    pub ranked_nodes: Vec<(i32, f32)>,
    /// The heaviest intact walk segments, for the query-mode context.
    pub context_chains: Vec<Vec<i32>>,
    pub telemetry: WalkTelemetry,
    #[serde(default)]
    pub derived_mood: String,
    #[serde(default)]
    pub mood_valence: f32,
    #[serde(default)]
    pub mood_arousal: f32,
    #[serde(default)]
    pub rpe_momentum: f32,
    #[serde(default)]
    pub affect_valence: f32,
    #[serde(default)]
    pub affect_arousal: f32,
    #[serde(default)]
    pub affect_energy: f32,

}

/// Per-walk health numbers (spec §5.1).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct WalkTelemetry {
    /// Mean pairwise Jaccard overlap of the walkers' node sets; 0 with fewer than 2 walkers.
    pub path_overlap: f32,
    /// Share of visits on the 1 % highest-degree nodes. Needs a degree query per walk,
    /// so it is filled only under `RGW_EVAL=1`.
    pub hub_visit_share: Option<f32>,
    /// Candidate edges within 0.1 of the heaviest one, per step.
    pub branching_factor: f32,
    /// Sum over nodes of (walkers that visited it - 1).
    pub duplicate_claims: u32,
    pub cache_miss_stops: u32,
}

#[cfg(test)]
mod tests {
    #[test]
    fn learned_bias_priors_and_session_feedback_activate_each_dimension() {
        let model = crate::core::SelfModel::new();
        let biases = &model.learned_biases;
        assert_eq!(biases.len(), 6);
        let dimensions = |bias: &LearnedBias| [
            bias.novelty_seeking, bias.contradiction_seeking, bias.experience_reliance,
            bias.emotional_alignment, bias.cross_domain_curiosity,
        ];
        for (i, bias) in biases[..5].iter().enumerate() {
            let values = dimensions(bias);
            assert!(values.iter().all(|&value| value > 0.3));
            assert_eq!(values[i], values.into_iter().fold(0.0_f32, f32::max));
        }
        assert_eq!(dimensions(&biases[5]), [0.41; 5]);
        let mut bias = biases[5].clone();
        bias.update_from_session(0, 0, 0.0, 1, 0.7);
        assert!(bias.experience_reliance > biases[5].experience_reliance);
        assert!(bias.emotional_alignment > biases[5].emotional_alignment);
    }

    #[test]
    fn learned_scoring_applies_domain_context() {
        let bias = LearnedBias::default();
        let emotion = EmotionalState::default();
        let wounds = HashMap::from([("archive".into(), 0.5)]);
        let competencies = HashMap::from([("archive".into(), 0.8)]);
        let mut belief = crate::core::Belief::new("Recurring observation", "archive");
        belief.confidence = 0.6;
        let wm_domains = HashSet::from(["archive".into()]);
        let context = ScoreContext { wounds: &wounds, competencies: &competencies,
            beliefs: &[belief], wm_domains: &wm_domains };
        let score = |domain, context| bias.score_edge("related", 1.0, 0.0, 4,
            &emotion, None, 2, domain, domain, None, 0.0, None, None, context);
        let base = score("archive", None);
        let expected = base * 0.8 * 1.2 * 1.12 * 1.15;
        assert!((score("archive", Some(&context)) - expected).abs() < 1e-6);
        assert_eq!(score("index", Some(&context)), score("index", None));
    }

    #[test]
    fn collective_tracks_occupancy_beacon_claims_and_vetoes() {
        let mut collective = WalkerCollective::new();
        for _ in 0..3 {
            collective.transition("", "example");
        }
        assert_eq!(collective.multiplier(7, "example"), 0.5);
        collective.transition("example", "other");
        assert_eq!(collective.multiplier(7, "example"), 1.0);

        collective.beacons.insert(7, BridgeBeacon {
            node_id: 7, from_domain: "example".into(), to_domain: "other".into(),
            edge_type: "related".into(), salience: 0.5, claims: HashSet::new(), publisher: 0,
        });
        assert_eq!(collective.beacon_multiplier(7, 0), 1.0);
        assert_eq!(collective.beacon_multiplier(7, 1), 1.5);
        collective.arrive(7, 1);
        assert_eq!(collective.beacon_multiplier(7, 1), 1.0);
        collective.arrive(7, 2);
        assert_eq!(collective.beacon_multiplier(7, 3), 1.0);
        assert_eq!(collective.multiplier(7, "other"), 1.0 / 3.0);
        collective.vetoed_nodes.insert(7);
        assert_eq!(collective.multiplier(7, "other"), (1.0 / 3.0) * 0.1);
        collective.dead_end_nodes.insert(7);
        assert_eq!(collective.multiplier(7, "other"), 0.0);
    }
    use super::*;

    #[test]
    fn all_biases_exposes_every_variant() {
        let all = WalkerBias::all();
        // Regression: all() used to omit these two, leaving Contrarian unreachable.
        assert!(all.contains(&WalkerBias::Contrarian), "Contrarian must be reachable");
        assert!(all.contains(&WalkerBias::Analytical), "Analytical must be reachable");
        assert_eq!(all.len(), 6, "all() should expose every bias variant");
    }

    #[test]
    fn learned_bias_goal_pursuit_steers_toward_goal_domain() {
        // Fix #3: the live scorer (LearnedBias::score_edge) must apply the active-goal
        // pursuit bias, so emergent goals actually steer edge selection.
        let lb = LearnedBias::default();
        let emotion = EmotionalState::default();
        let base = lb.score_edge(
            "similar", 0.5, 0.0, 5, &emotion, None, 0, "markets", "markets",
            None, 0.0, None, None, None,
        );
        let pursued = lb.score_edge(
            "similar", 0.5, 0.0, 5, &emotion, None, 0, "markets", "markets",
            Some("markets"), 0.8, None, None, None,
        );
        assert!(
            pursued > base,
            "active goal should raise the score of an edge into the goal domain (base={base}, pursued={pursued})"
        );
    }

    #[test]
    fn learned_bias_goal_strength_zero_is_inert() {
        // Compliant mode threads goal_strength = 0 / no audience; scoring must reduce
        // exactly to the ungated result, preserving determinism.
        let lb = LearnedBias::default();
        let emotion = EmotionalState::default();
        let with_zero = lb.score_edge(
            "similar", 0.5, 0.0, 5, &emotion, None, 0, "markets", "markets",
            Some("markets"), 0.0, None, None, None,
        );
        let without = lb.score_edge(
            "similar", 0.5, 0.0, 5, &emotion, None, 0, "markets", "markets",
            None, 0.0, None, None, None,
        );
        assert_eq!(
            with_zero, without,
            "goal_strength=0 with no audience must not alter the score (Compliant determinism)"
        );
    }

    #[test]
    fn profile_fitness_excludes_approval_from_composite() {
        // Acyclicity: approval is tracked but must NOT move the fitness composite.
        let w = SelectionWeights::default();
        let mut a = ProfileFitness::default();
        let mut b = ProfileFitness::default();
        a.record(0.5, 0.3, 0.1, 0.0, 0.0, &w); // approval 0.0
        b.record(0.5, 0.3, 0.1, 0.0, 1.0, &w); // approval 1.0, intrinsic identical
        assert_eq!(a.fitness, b.fitness, "approval must not change the fitness composite");
        assert!(b.approval > a.approval, "approval is still tracked for observability");
        assert_eq!(a.walks, 1);
    }

    #[test]
    fn profile_fitness_rewards_surviving_novelty() {
        let w = SelectionWeights::default();
        let mut low = ProfileFitness::default();
        let mut high = ProfileFitness::default();
        low.record(0.0, 0.0, 0.0, 0.0, 0.0, &w);
        high.record(0.9, 0.0, 0.0, 0.0, 0.0, &w);
        assert!(high.fitness > low.fitness, "higher novelty → higher intrinsic fitness");
    }

    #[test]
    fn fitness_inputs_are_rates_over_hops() {
        // 4 nodes = 3 hops; 2 distinct domains; 1 surprise; 1 dead end.
        let r = WalkerResult {
            bias: WalkerBias::Curiosity,
            path: vec![1, 2, 3, 4],
            domains_visited: vec!["a".into(), "a".into(), "b".into()],
            domain_counts: Default::default(),
            edge_types_used: vec![],
            total_weight: 0.0,
            surprises: 1,
            dead_ends: 1,
            edges_traversed: vec![],
            depths: Vec::new(),
            segment_starts: Vec::new(),
            step_stats: Default::default(),
        };
        let (novelty, surprise_kept, dead_end_rate) = fitness_inputs(&r);
        assert!((novelty - 2.0 / 3.0).abs() < 1e-6, "2 domains / 3 hops");
        assert!((surprise_kept - 1.0 / 3.0).abs() < 1e-6, "1 surprise / 3 hops");
        assert!((dead_end_rate - 1.0 / 3.0).abs() < 1e-6, "1 dead end / 3 hops");
    }

    #[test]
    fn learned_bias_loads_without_scorecard_field() {
        // Backward compat: an old persisted snapshot has no `scorecard`. It must still
        // deserialize (serde default) rather than failing and wiping the self-model.
        let old = r#"{"novelty_seeking":0.3,"contradiction_seeking":0.3,"experience_reliance":0.3,"emotional_alignment":0.2,"cross_domain_curiosity":0.3,"sessions_learned":7}"#;
        let lb: LearnedBias =
            serde_json::from_str(old).expect("old LearnedBias without scorecard must still load");
        assert_eq!(lb.sessions_learned, 7);
        assert_eq!(lb.scorecard.walks, 0, "missing scorecard defaults, not errors");
    }

    #[test]
    fn pool_diversity_zero_for_identical_positive_when_spread() {
        let a = LearnedBias::default();
        let identical = vec![a.clone(), a.clone(), a.clone()];
        assert_eq!(pool_diversity(&identical), 0.0, "identical profiles → zero diversity");
        let b = LearnedBias { novelty_seeking: 0.9, ..LearnedBias::default() };
        assert!(pool_diversity(&[a, b]) > 0.0, "a spread profile → positive diversity");
    }

    #[test]
    fn pool_fitness_variance_ignores_unwalked_profiles() {
        let w = SelectionWeights::default();
        let mut p1 = LearnedBias::default();
        p1.scorecard.record(0.9, 0.0, 0.0, 0.0, 0.0, &w);
        let mut p2 = LearnedBias::default();
        p2.scorecard.record(0.1, 0.0, 0.0, 0.0, 0.0, &w);
        let unwalked = LearnedBias::default(); // walks == 0, fitness 0.0 — must be excluded
        let v_two = pool_fitness_variance(&[p1.clone(), p2.clone()]);
        let v_with_unwalked = pool_fitness_variance(&[p1, p2, unwalked]);
        assert!(v_two > 0.0);
        assert_eq!(v_two, v_with_unwalked, "walks==0 profiles must not deflate variance");
    }

    #[test]
    fn pool_cheap_signal_excludes_unwalked() {
        let w = SelectionWeights::default();
        let mut p = LearnedBias::default();
        p.scorecard.record(0.8, 0.4, 0.0, 0.0, 0.0, &w);
        let unwalked = LearnedBias::default();
        let c = pool_cheap_signal(&[p.clone()]);
        let c2 = pool_cheap_signal(&[p, unwalked]);
        assert!(c > 0.0);
        assert_eq!(c, c2, "walks==0 profiles excluded from cheap signal");
    }

    #[test]
    fn welford_variance_matches_two_pass() {
        let w = SelectionWeights::default();
        let mut p = ProfileFitness::default();
        let samples = [
            (0.2f32, 0.1f32, 0.0f32, 0.0f32),
            (0.8, 0.3, 0.1, 0.0),
            (0.5, 0.5, 0.0, 0.2),
            (0.1, 0.0, 0.3, 0.1),
        ];
        let mut fwalks = Vec::new();
        for &(n, s, d, r) in &samples {
            p.record(n, s, d, r, 0.0, &w);
            fwalks.push(w.novelty * n + w.surprise_kept * s - w.dead_end_rate * d - w.repetition * r);
        }
        let mean = fwalks.iter().sum::<f32>() / fwalks.len() as f32;
        let var = fwalks.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / (fwalks.len() as f32 - 1.0);
        assert!(
            (p.fitness_sample_var() - var).abs() < 1e-4,
            "welford {} vs two-pass {}",
            p.fitness_sample_var(),
            var
        );
    }

    #[test]
    fn under_sampled_profiles_are_cull_immune() {
        let w = SelectionWeights::default();
        let mut p = ProfileFitness::default();
        assert!(p.fitness_stderr().is_infinite(), "walks=0 → INF");
        p.record(0.5, 0.2, 0.0, 0.0, 0.0, &w);
        assert!(p.fitness_stderr().is_infinite(), "walks=1 → INF");
        p.record(0.5, 0.2, 0.0, 0.0, 0.0, &w); // identical sample → m2 == 0
        assert_eq!(p.fitness_stderr(), 0.0);
        assert_eq!(p.ucb(1.0), p.fitness);
        let p = ProfileFitness { walks: 10, ..Default::default() };
        assert!(p.ucb(1.0).is_infinite() && p.ucb(1.0) > 0.0, "ucb = +INF when un-sampled");
        assert!(p.lcb(1.0).is_infinite() && p.lcb(1.0) < 0.0, "lcb = -INF when un-sampled");
    }

    #[test]
    fn behavioural_niche_bins_by_fixed_cutpoints() {
        let mut sc = ProfileFitness {
            walks: 5, novelty: 0.10, surprise_kept: 0.50, ..ProfileFitness::default()
        };
        assert_eq!(behavioural_niche(&sc), Some((0, 2)), "0.10<0.15→0 ; 0.50>=0.40→2");
        sc.novelty = 0.30;
        sc.surprise_kept = 0.05;
        assert_eq!(behavioural_niche(&sc), Some((1, 0)), "0.30 in [0.15,0.40)→1 ; 0.05<0.15→0");
        sc.walks = 0;
        assert_eq!(behavioural_niche(&sc), None, "walks==0 → no niche");
    }

    #[test]
    fn walk_intrinsic_matches_record_per_walk_formula() {
        // Stage-2 replay fitness must be the same scalar ProfileFitness::record folds into
        // its Welford mean (after one walk, fitness_mean == f_walk). Approval has no effect.
        let w = SelectionWeights::default();
        for &(n, s, d, r, appr) in &[(0.4, 0.2, 0.1, 0.25, 0.0), (0.9, 0.7, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 0.0, 0.5)] {
            let mut pf = ProfileFitness::default();
            pf.record(n, s, d, r, appr, &w);
            assert!((pf.fitness_mean - walk_intrinsic(&w, n, s, d, r)).abs() < 1e-6);
        }
    }

    /// A result as older code builds it: no depths, no segment starts.
    fn legacy_result(path: Vec<i32>) -> WalkerResult {
        let hops = path.len().saturating_sub(1);
        WalkerResult {
            bias: WalkerBias::Curiosity,
            path,
            domains_visited: vec![],
            domain_counts: Default::default(),
            edge_types_used: vec![],
            total_weight: 0.0,
            surprises: 0,
            dead_ends: 0,
            edges_traversed: (0..hops as i32).collect(),
            depths: vec![],
            segment_starts: vec![],
            step_stats: StepStats::default(),
        }
    }

    #[test]
    fn hops_depths_and_segments_survive_a_restart() {
        let r = WalkerResult {
            path: vec![10, 11, 12, 20, 21], edges_traversed: vec![1, 2, 3],
            depths: vec![0, 1, 2, 0, 1], segment_starts: vec![0, 3], ..legacy_result(vec![])
        };
        assert_eq!(r.hops(), 3);
        assert_eq!(r.depth_at(3), 0);
        assert_eq!(r.segments(), vec![&[10, 11, 12][..], &[20, 21][..]]);
        let legacy = legacy_result(vec![1, 2, 3]);
        assert_eq!((legacy.depth_at(2), legacy.segments().len()), (2, 1));
    }
}
