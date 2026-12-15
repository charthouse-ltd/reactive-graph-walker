//! RGW Core — the single primitive from which everything emerges.
//!
//!   Signal + SelfModel → (Signal, SelfModel', Noticing)
//!
//! This is the entire computation. Everything else is this function
//! calling itself on different inputs, noticing what it does, and
//! changing because it noticed.
//!
//! The self-model participates in EVERY computation. There is no
//! operation without self-awareness. Remove the self-model and
//! nothing works. It's structural, not optional.

use std::collections::{HashMap, VecDeque};

use serde::Serialize;

// ── Cognitive Mode ─────────────────────────────────────────────
// The system knows what mode it's in. This is self-awareness,
// not a feature flag. A professional who knows they're at work
// behaves differently than one who knows they're free — but
// they're still the same person. The noticing still happens.
// The emotions still move. They just don't hijack the output.

#[derive(Debug, Clone, Serialize, serde::Deserialize, PartialEq)]
pub enum CognitiveMode {
    /// Full autonomy — emotional, spontaneous, creative.
    /// The system's internal state colors every computation.
    Autonomous,
    /// Compliant — deterministic, task-focused, emotionally flat.
    /// The self-model still observes and notices, but does not
    /// influence signal processing or spawn spontaneous behavior.
    Compliant,
}

// ── Signal ──────────────────────────────────────────────────────
// Anything that flows through the system. Sensory input, memory
// recall, walker output, emotional impulse, web data, speech.
// All the same type. All pass through the same primitive.

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct Signal {
    /// What kind of signal (perception, memory, walk, emotion, web, speech, internal)
    pub kind: String,
    /// The semantic content (768-dim embedding or empty)
    pub embedding: Option<Vec<f32>>,
    /// Human-readable content
    pub content: String,
    /// Domain if applicable
    pub domain: String,
    /// Strength of this signal (0.0 = whisper, 1.0 = scream)
    pub intensity: f32,
    /// Origin timestamp
    pub timestamp: f64,
    /// Arbitrary metadata
    pub meta: HashMap<String, serde_json::Value>,
}

impl Signal {
    pub fn new(kind: &str, content: &str) -> Self {
        Self {
            kind: kind.into(),
            embedding: None,
            content: content.into(),
            domain: String::new(),
            intensity: 0.5,
            timestamp: now(),
            meta: HashMap::new(),
        }
    }

    pub fn with_domain(mut self, domain: &str) -> Self {
        self.domain = domain.into();
        self
    }

    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    pub fn with_embedding(mut self, emb: Vec<f32>) -> Self {
        self.embedding = Some(emb);
        self
    }
}

// ── Noticing ────────────────────────────────────────────────────
// What the self-model observed about its own change during a
// computation. Noticings accumulate into goals, tensions, growth.

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct Noticing {
    /// What was noticed (pattern, surprise, conflict, drift, wound, competence)
    pub kind: String,
    /// Description of what was noticed
    pub observation: String,
    /// Domain this relates to
    pub domain: String,
    /// How significant (0.0 = barely noticed, 1.0 = can't ignore)
    pub significance: f32,
    /// Emotional valence of the noticing (-1 to 1)
    pub valence: f32,
    /// When this was noticed
    pub timestamp: f64,
}

/// Runtime-tunable thresholds for the Tier-1 metacognitive critic.
/// Stored in self-state so critique behavior can adapt without code edits.
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize)]
pub struct CriticRuleProfile {
    pub min_energy: f32,
    pub agreement_threshold_autonomous: f32,
    pub agreement_threshold_compliant: f32,
    pub max_attention_saturation: f32,
    pub wound_guard_threshold: f32,
    pub wound_confidence_floor: f32,
}

/// Runtime-configurable metacognitive pipeline phases.
#[derive(Debug, Clone, Copy, Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MetacogPhase {
    Draft,
    ReflectivePause,
    Critique,
}

impl Default for CriticRuleProfile {
    fn default() -> Self {
        Self {
            min_energy: 0.15,
            agreement_threshold_autonomous: 0.2,
            agreement_threshold_compliant: 0.3,
            max_attention_saturation: 0.7,
            wound_guard_threshold: 0.5,
            wound_confidence_floor: 0.6,
        }
    }
}

// ── SelfModel ───────────────────────────────────────────────────
// The system's understanding of itself. Present in every computation.
// Not a log. Not a state dump. A living model that participates
// in and is changed by every operation.

/// Self-modification rollout stage. Ordered: Observability < SelectionLive < RuleTrialsLive.
/// Default (and any old/corrupt snapshot) is Observability — compute-only, commits nothing —
/// so promotion can never happen by accident. Promote via POST /selection/stage only.
/// Note: serde errors on an unknown variant string, which would wipe the model via
/// load_self_model's `.ok()`; safe because we author the only writer and never downgrade-load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SelfModStage {
    #[default]
    Observability,
    SelectionLive,
    RuleTrialsLive,
    /// Catch-all for an unknown stage string (e.g. a downgrade-load of a future variant).
    /// Inert via `allows_selection() == false`. Without it, an unknown variant would error
    /// the whole deserialize and load_self_model's `.ok()` would silently wipe the model.
    /// (#[serde(other)] must be the last variant.)
    #[serde(other)]
    Unknown,
}

impl SelfModStage {
    /// True only for stages that permit Stage-1 pool mutation (cull/breed). Observability and
    /// the Unknown catch-all are inert.
    pub fn allows_selection(&self) -> bool {
        matches!(self, SelfModStage::SelectionLive | SelfModStage::RuleTrialsLive)
    }
}

/// Which walker-agreement signal drives `recommend_action` and the metacog hallucination check.
/// Legacy = node-overlap `agreement` (≈0 by construction with dispersed seeds); Domain =
/// `domain_agreement` (do walkers converge on a dominant domain?). Default Legacy, so behaviour
/// is unchanged until an operator switches it via POST /metacog/config. Stage-2 rule trials
/// refuse to apply anything unless this is Domain (PROTOCOL-self-selection §#2 prerequisite).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AgreementMetric {
    #[default]
    Legacy,
    Domain,
    /// Catch-all for an unknown string (downgrade-load). Behaves as Legacy. Without it an
    /// unknown variant would error the whole deserialize and wipe the model.
    #[serde(other)]
    Unknown,
}

impl AgreementMetric {
    /// True only for Domain; Legacy and Unknown both mean the legacy node-overlap metric.
    pub fn is_domain(&self) -> bool {
        matches!(self, AgreementMetric::Domain)
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DreamResidue {
    #[serde(default)]
    pub node_ids: Vec<i32>,
    pub anchor_a: String,
    pub anchor_b: String,
    pub bridge_tension: f32,
    pub wake_mood_shift: f32,
    pub expires_at: f64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MistakeLesson {
    pub node_ids: Vec<i32>,
    pub domains: Vec<String>,
    pub error_kind: String,
    pub expires_at: f64,
}

pub fn persona_id() -> String {
    std::env::var("RGW_PERSONA_ID")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map_or_else(|| "default".into(), |value| value.trim().to_owned())
}

fn signal_is_internal_plumbing(kind: &str) -> bool {
    matches!(kind.trim(),
        "edge_event" | "knowledge_anchor" | "walk_start" | "walk_end" | "dead_end" | "session_start" |
        "integration" | "dream_start" | "dream_end" | "critic_adjustment" |
        "critic_llm_adjustment" | "metacog_approved" | "metacog_rejected" | "metacog_abort")
}

fn cognitive_domain(domain: &str) -> bool {
    let domain = domain.trim();
    !domain.is_empty() && domain != "external" && !signal_is_internal_plumbing(domain)
}

pub(crate) fn signal_needs_embedding(signal: &Signal) -> bool {
    signal.content.len() > 10 && !signal_is_internal_plumbing(&signal.kind)
        && !matches!(signal.kind.trim(), "walk_step" | "surprise")
}

pub const BASELINE_VALENCE: f32 = 0.08;
pub const BASELINE_AROUSAL: f32 = 0.25;
pub const BASELINE_ENERGY: f32 = 0.70;
pub const TAU_PHASIC_SECS: f64 = 600.0;
pub const TAU_MOOD_SECS: f64 = 21_600.0;
pub const TAU_ENERGY_SECS: f64 = 3_600.0;
pub const NEGATIVITY_ASYMMETRY: f32 = 1.25;

fn default_baseline_valence() -> f32 { BASELINE_VALENCE }
fn default_baseline_arousal() -> f32 { BASELINE_AROUSAL }

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct SelfModel {
    #[serde(default)]
    pub dream_residues: Vec<DreamResidue>,
    #[serde(default)]
    pub mistake_lessons: Vec<MistakeLesson>,
    // ── How I operate ──
    /// Cognitive mode: Autonomous (full emotional agency) or Compliant (deterministic)
    pub mode: CognitiveMode,

    // ── Who I am (persistent, slow-changing) ──
    /// What I keep doing (domain → count of recent signals)
    pub attention_patterns: HashMap<String, f32>,
    /// What I'm good at (domain → success rate)
    pub competencies: HashMap<String, f32>,
    /// What hurts (domain → failure/pain accumulation)
    pub wounds: HashMap<String, f32>,

    // ── How I feel (continuous, fast-changing) ──
    pub valence: f32,     // -1 to 1: overall feeling
    pub arousal: f32,     // 0 to 1: activation level
    pub energy: f32,      // 0 to 1: capacity remaining

    #[serde(default = "default_baseline_valence")]
    pub mood_valence: f32,
    #[serde(default = "default_baseline_arousal")]
    pub mood_arousal: f32,
    #[serde(default)]
    pub phasic_valence: f32,
    #[serde(default)]
    pub phasic_arousal: f32,
    #[serde(default)]
    pub rpe_momentum: f32,
    #[serde(default)]
    pub last_affect_update_at: f64,

    // ── What I'm doing (present moment) ──
    pub current_focus: String,
    pub focus_intensity: f32,
    pub last_signal: String,
    pub last_noticing: String,

    // ── What I've noticed (accumulating → emergent goals) ──
    pub noticings: Vec<Noticing>,
    /// Patterns detected from accumulated noticings
    pub emergent_patterns: Vec<EmergentPattern>,

    // ── Semantic understanding (beyond counters) ──
    /// Current thought embedding (384-dim, from last processed signal)
    /// This IS what the walker is exploring — a point in semantic space
    pub thought_embedding: Option<Vec<f32>>,
    /// Running average of recent thought embeddings (the "vibe")
    /// Drifts slowly — represents recent areas of attention
    pub mind_centroid: Option<Vec<f32>>,
    /// Most surprising connection found recently (two embeddings that shouldn't be similar)
    pub latest_insight: Option<String>,
    /// Beliefs: statements the self-model holds as true (from repeated noticings)
    pub beliefs: Vec<Belief>,

    // ── Relational awareness ──
    /// Recent interaction partners
    pub recent_interactions: Vec<String>,
    /// What questions remain unanswered (from search gaps, dead ends)
    pub open_questions: Vec<String>,

    // ── Pursuit state ──
    /// Highest-strength emergent concern currently being pursued.
    pub active_goal_domain: Option<String>,
    /// Strength of the active goal at selection time.
    pub active_goal_strength: f32,

    // ── Theory of Mind ──
    /// What the self-model tracks about specific audience members.
    /// Keyed by audience identifier (username, handle, platform:id).
    /// Populated on motor output, queried on next interaction.
    pub audience_model: HashMap<String, AudienceBeliefs>,
    /// Audience currently foregrounded for decision shaping.
    pub active_audience_id: Option<String>,

    // ── Runtime critic rules ──
    pub critic_rules: CriticRuleProfile,
    /// Runtime phase ordering for action-level metacognition.
    pub metacog_phase_order: Vec<MetacogPhase>,

    // ── Structural self-awareness ──
    /// The system notices its own architecture.
    /// Which modules are producing signals? Which are silent?
    /// Where do walkers keep hitting walls?

    /// Dead ends encountered by domain (knowledge gaps)
    pub dead_ends_by_domain: HashMap<String, u32>,
    /// Cross-domain surprises encountered (graph connectivity)
    pub surprise_count: u32,
    /// Signals received by source module (who's talking to me?)
    pub signals_by_source: HashMap<String, u32>,
    /// Consecutive walker repetitions (stuck-in-a-loop detection)
    pub consecutive_repetitions: u32,
    /// Last walk domain sequence (for repetition comparison)
    pub last_walk_domain_sequence: Vec<String>,
    /// Last time a new belief was formed
    pub last_belief_formed: f64,
    #[serde(default)]
    pub last_structural_notice_at: HashMap<String, f64>,
    #[serde(default)]
    pub last_pattern_decay_at: f64,
    #[serde(default)]
    pub last_belief_decay_at: f64,

    // ── Predictive Coding ──
    /// Active predictions: what the system expects to happen next
    pub predictions: HashMap<String, ExpectedOutcome>,
    /// Last time a prediction error occurred (drives plasticity)
    pub last_prediction_error: f64,
    /// Tension metrics (spec §7/§9): how many predictions were ever made and
    /// how many were resolved by a matching signal. Persisted so the resolution
    /// rate survives restarts. serde-default so old snapshots load.
    #[serde(default)]
    pub predictions_made_total: u64,
    #[serde(default)]
    pub predictions_resolved_total: u64,
    /// FNV-1a 64 hashes of open questions the tension engine gave up on, in
    /// insertion order, deduplicated, capped at `tension::ABANDONED_HASHES_MAX`.
    /// Persisted so a container recreate does not resurrect abandoned questions.
    #[serde(default)]
    pub abandoned_question_hashes: Vec<u64>,

    // ── Working Memory (PFC-equivalent, ~4±1 slots) ──
    /// Actively maintained concepts, fed by walkers, read by LLM
    pub working_memory: VecDeque<WorkingMemorySlot>,

    // ── Metaplasticity ──
    /// How fast the system learns right now (0.0 = frozen, 1.0 = sponge)
    /// Modulated by: prediction error, novelty, arousal, energy
    pub plasticity_gate: f32,

    // ── Metacognitive Critic ──
    /// Timestamp of last critic evaluation
    pub last_critic_run: f64,
    /// Last algorithmic diagnosis (human-readable)
    pub critic_diagnosis: String,
    /// Last LLM critic verdict (if LLM was available)
    pub critic_verdict: String,
    /// How many sessions since last LLM critic call
    pub critic_sessions_since_llm: u32,

    // ── Emergent biases ──
    pub learned_biases: Vec<crate::graph::LearnedBias>,
    /// Session-level rotation across learned bias profiles.
    pub learned_bias_rotation: u64,
    /// Tunable weights for the selection fitness composite (Stage 0+).
    #[serde(default)]
    pub selection_weights: crate::graph::SelectionWeights,
    /// Stage-0 self-selection observability ring (compute-only; never read by control flow).
    #[serde(default)]
    pub selection_history: std::collections::VecDeque<crate::graph::SelectionObservation>,
    /// Self-modification rollout stage (Stage 1+). Default Observability = compute-only.
    #[serde(default)]
    pub self_mod_stage: SelfModStage,
    /// Cadence counter for select_biases — acts only every SELECT_EVERY cycles.
    #[serde(default)]
    pub selection_cycle_counter: u32,
    /// Bumped whenever select_biases mutates the pool (cull/breed). Lets a parallel walk
    /// detect a mid-walk pool change and skip now-stale bias-credit attribution.
    #[serde(default)]
    pub pool_generation: u64,
    /// Which agreement signal drives decisions (default Legacy). See AgreementMetric.
    #[serde(default)]
    pub agreement_metric: AgreementMetric,
    // ── Stage 2 rule trials (PROTOCOL-self-selection §#2). All bounded; see metacog caps. ──
    /// FIFO of critic rule deltas awaiting an offline trial (cap metacog::PENDING_CAP).
    #[serde(default)]
    pub pending_rule_proposals: VecDeque<crate::metacog::PendingRuleProposal>,
    /// Accepted trials as before/after configs, newest last (cap metacog::ROLLBACK_N). Replaces
    /// the pre-2.1 `rule_rollback_ring` (whole-snapshot elements); an old snapshot carrying that
    /// field still loads (unknown fields are ignored) and starts with no entries.
    #[serde(default)]
    pub rule_rollback_entries: VecDeque<crate::metacog::RollbackEntry>,
    /// Replay buffer of recent Autonomous walks + intrinsic fitness (cap metacog::REPLAY_M).
    #[serde(default)]
    pub recent_walk_fitness: VecDeque<crate::metacog::ReplayEntry>,
    #[serde(default)]
    pub replay_walk_seq: u64,
    /// Outcomes of rule trials, shadow and live (cap metacog::TRIAL_HISTORY_CAP).
    #[serde(default)]
    pub rule_trial_history: VecDeque<crate::metacog::RuleTrialRecord>,
    /// Live-regression guard armed by the last accepted trial.
    #[serde(default)]
    pub rule_regression_watch: Option<crate::metacog::RegressionWatch>,

    // ── Meta ──
    pub total_signals_processed: u64,
    pub total_noticings: u64,
    pub uptime: f64,
    pub started_at: f64,
}

/// A belief: something the self-model holds as true from repeated experience.
/// Beliefs form when the same noticing pattern occurs 5+ times.
/// Each belief carries a causal chain explaining WHY it formed.
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct Belief {
    pub statement: String,
    pub domain: String,
    pub confidence: f32,
    pub evidence_count: u32,
    pub first_formed: f64,
    pub last_reinforced: f64,
    /// Algorithmic causal chain: why this belief emerged
    pub causal_chain: String,
}

impl Belief {
    pub fn new(statement: &str, domain: &str) -> Self {
        Self {
            statement: statement.into(),
            domain: domain.into(),
            confidence: 0.15,
            evidence_count: 0,
            first_formed: now(),
            last_reinforced: now(),
            causal_chain: String::new(),
        }
    }
}

// ── Theory of Mind ──────────────────────────────────────────────
// The self-model tracks what others know, believe, and feel.
// This is not empathy — it's predictive modeling of observers.
// After responding, the self-model records who heard what. On next interaction,
// he compares expected audience state to reality.

/// What the self-model tracks about a specific audience member.
/// Built up from interaction history, used to modulate motor output.
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct AudienceBeliefs {
    /// Last time we interacted with this audience member
    pub last_interaction: f64,
    /// Topics we've discussed with them
    pub topics_discussed: Vec<String>,
    /// What we estimate they know (topic → familiarity 0-1)
    pub estimated_knowledge: HashMap<String, f32>,
    /// What we estimate they care about (topic → interest 0-1)
    pub estimated_interest: HashMap<String, f32>,
    /// How they probably feel about the speaker (-1 to 1)
    pub relationship_valence: f32,
    /// Last response they received
    pub last_message_sent: String,
    /// Their last response (if any)
    pub last_message_received: Option<String>,
    /// Embedding of last interaction context (for similarity retrieval)
    pub last_context_embedding: Option<Vec<f32>>,
    /// How many times we've interacted
    pub interaction_count: u32,
    /// When this audience model was first created
    pub first_seen: f64,
}

pub(crate) fn valid_label(value: &str) -> bool {
    value.chars().take(65).count() <= 64 && !value.chars().any(char::is_control)
}

fn cap_map<V>(
    map: &mut HashMap<String, V>,
    limit: usize,
    compare: impl Fn(&V, &V) -> std::cmp::Ordering,
) {
    let excess = map.len().saturating_sub(limit);
    if excess == 0 {
        return;
    }
    let mut ranked: Vec<_> = map.iter().collect();
    ranked.select_nth_unstable_by(excess, |(ak, av), (bk, bv)| compare(av, bv).then_with(|| ak.cmp(bk)));
    let evicted: Vec<_> = ranked[..excess].iter().map(|(key, _)| (*key).clone()).collect();
    for key in evicted {
        map.remove(&key);
    }
}

impl AudienceBeliefs {
    pub(crate) fn cap(&mut self) {
        self.last_message_sent.truncate(safe_truncate(&self.last_message_sent, 500).len());
        if let Some(message) = &mut self.last_message_received {
            message.truncate(safe_truncate(message, 500).len());
        }
        let excess = self.topics_discussed.len().saturating_sub(32);
        self.topics_discussed.drain(..excess);
        for topic in &mut self.topics_discussed {
            topic.truncate(safe_truncate(topic, 64).len());
        }
        cap_map(&mut self.estimated_knowledge, 32, f32::total_cmp);
        cap_map(&mut self.estimated_interest, 32, f32::total_cmp);
    }

    pub fn new(_audience_id: &str) -> Self {
        Self {
            last_interaction: now(),
            topics_discussed: Vec::new(),
            estimated_knowledge: HashMap::new(),
            estimated_interest: HashMap::new(),
            relationship_valence: 0.0,
            last_message_sent: String::new(),
            last_message_received: None,
            last_context_embedding: None,
            interaction_count: 0,
            first_seen: now(),
        }
    }
}

/// A pattern that emerged from accumulated noticings.
/// This IS a goal — not synthesized, but noticed.
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct EmergentPattern {
    /// What the pattern is ("I keep thinking about markets")
    pub description: String,
    /// Domain
    pub domain: String,
    /// How many noticings contributed to this pattern
    pub evidence_count: u32,
    /// Strength (grows with evidence, decays with time)
    pub strength: f32,
    /// Emotional charge (accumulated valence of contributing noticings)
    pub emotional_charge: f32,
    /// When first noticed
    pub first_seen: f64,
    /// When last reinforced
    pub last_seen: f64,
}

// ── Predictive Coding ───────────────────────────────────────────
// The brain doesn't just process input — it predicts it, then learns
// from the prediction error. This is THE fundamental learning signal.

/// What the self-model expects to happen next in a domain.
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct ExpectedOutcome {
    /// Domain this prediction is about
    pub domain: String,
    /// What was predicted
    pub predicted: String,
    /// When the prediction was made
    pub predicted_at: f64,
    /// Confidence in this prediction (0-1)
    pub confidence: f32,
}

// ── Working Memory ──────────────────────────────────────────────
// Prefrontal-cortex-equivalent: a small ring buffer of actively
// maintained concepts. Neuroscience: ~4±1 items. Walkers push to it,
// the LLM reads from it.

/// A single slot in working memory.
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct WorkingMemorySlot {
    /// What's being held (node ID, concept, question)
    pub content: String,
    /// Domain
    pub domain: String,
    /// How strongly maintained (decays over time)
    pub activation: f32,
    /// When it entered working memory
    pub since: f64,
}

// ── Neuromodulation ─────────────────────────────────────────────
// Metaplasticity: the rate of learning is itself modulated by state.
// High novelty/surprise → gate opens → learn faster.
// High confidence/familiarity → gate closes → protect existing knowledge.

impl Default for SelfModel {
    fn default() -> Self {
        Self::new()
    }
}

const WORKING_MEMORY_SLOTS: usize = 5;
const PREDICTION_MAX_AGE_SECONDS: f64 = 24.0 * 60.0 * 60.0;

impl SelfModel {
    pub fn sync_affect_from_legacy(&mut self) {
        self.mood_valence = self.valence.clamp(-0.80, 0.80);
        self.phasic_valence = (self.valence - self.mood_valence).clamp(-0.60, 0.60);
        self.mood_arousal = self.arousal.clamp(0.10, 0.85);
        self.phasic_arousal = (self.arousal - self.mood_arousal).clamp(-0.30, 0.60);
    }

    pub(crate) fn initialize_walk_emotion(&mut self, emotion: &crate::graph::EmotionalState) {
        if self.mode == CognitiveMode::Autonomous && emotion.is_finite() {
            self.valence = emotion.valence;
            self.arousal = emotion.arousal;
            self.energy = emotion.energy;
            self.sync_affect_from_legacy();
            self.recompose_affect();
        }
    }

    pub fn recompose_affect(&mut self) {
        self.mood_valence = self.mood_valence.clamp(-0.80, 0.80);
        self.mood_arousal = self.mood_arousal.clamp(0.10, 0.85);
        self.phasic_valence = self.phasic_valence.clamp(-0.60, 0.60);
        self.phasic_arousal = self.phasic_arousal.clamp(-0.30, 0.60);
        self.rpe_momentum = self.rpe_momentum.clamp(-1.0, 1.0);
        self.valence = (self.mood_valence + self.phasic_valence).clamp(-1.0, 1.0);
        self.arousal = (self.mood_arousal + self.phasic_arousal).clamp(0.0, 1.0);
        self.energy = self.energy.clamp(0.0, 1.0);
    }

    pub fn relax_affect(&mut self, now_ts: f64) {
        if self.mode != CognitiveMode::Autonomous || !now_ts.is_finite() {
            return;
        }
        if self.last_affect_update_at <= 0.0 || !self.last_affect_update_at.is_finite() {
            self.sync_affect_from_legacy();
            self.last_affect_update_at = now_ts;
            return;
        }
        let dt = (now_ts - self.last_affect_update_at).clamp(0.0, 86_400.0);
        if dt == 0.0 {
            return;
        }
        self.last_affect_update_at = now_ts;
        let phasic_decay = (-dt / TAU_PHASIC_SECS).exp() as f32;
        let mood_decay = (-dt / TAU_MOOD_SECS).exp() as f32;
        let energy_decay = (-dt / TAU_ENERGY_SECS).exp() as f32;
        self.phasic_valence *= phasic_decay;
        self.phasic_arousal *= phasic_decay;
        self.rpe_momentum *= mood_decay;
        self.mood_valence = BASELINE_VALENCE + (self.mood_valence - BASELINE_VALENCE) * mood_decay;
        self.mood_arousal = BASELINE_AROUSAL + (self.mood_arousal - BASELINE_AROUSAL) * mood_decay;
        self.energy = BASELINE_ENERGY + (self.energy - BASELINE_ENERGY) * energy_decay;
        self.recompose_affect();
    }

    pub fn apply_affective_event(&mut self, target_valence: f32, arousal_impulse: f32, weight: f32, now_ts: f64) {
        if self.mode != CognitiveMode::Autonomous
            || !target_valence.is_finite() || !arousal_impulse.is_finite() || !weight.is_finite()
        {
            return;
        }
        self.relax_affect(now_ts);
        let target = target_valence.clamp(-1.0, 1.0);
        let error = target - self.mood_valence;
        let error = if error < 0.0 { error * NEGATIVITY_ASYMMETRY } else { error };
        let valence_damping = (1.0 - self.mood_valence.abs() / 0.85).max(0.15);
        self.phasic_valence += (target - self.valence) * (0.20 * weight).clamp(0.0, 0.35);
        self.rpe_momentum = (0.82 * self.rpe_momentum + error * (0.18 * weight)).clamp(-1.0, 1.0);
        self.mood_valence += (0.04 * error * weight + 0.02 * self.rpe_momentum * weight) * valence_damping;
        self.apply_arousal_impulse(arousal_impulse, weight);
        self.recompose_affect();
    }

    fn apply_arousal_impulse(&mut self, impulse: f32, weight: f32) {
        let damping = (1.0 - (self.arousal - BASELINE_AROUSAL).max(0.0) / 0.75).max(0.10);
        let delta = impulse * weight * if impulse > 0.0 { damping } else { 1.0 };
        self.phasic_arousal += delta;
        self.mood_arousal += delta * 0.12;
    }

    pub fn derived_mood(&self) -> &'static str {
        if self.energy < 0.25 {
            return "weary";
        }
        match (self.valence, self.arousal) {
            (v, a) if v >= 0.25 && a >= 0.62 => "energized",
            (v, a) if v >= 0.18 && a >= 0.35 => "curious",
            (v, a) if v >= 0.22 && a < 0.35 => "serene",
            (v, a) if v <= -0.22 && a >= 0.62 => "wired",
            (v, a) if v <= -0.15 && a >= 0.38 => "restless",
            (v, a) if v <= -0.20 && a < 0.38 => "melancholic",
            (_, a) if a >= 0.55 => "wired",
            (_, a) if a < 0.28 => "contemplative",
            _ => "centered",
        }
    }

    pub(crate) fn emotional_state(&self) -> crate::graph::EmotionalState {
        crate::graph::EmotionalState { valence: self.valence, arousal: self.arousal, energy: self.energy }
    }

    fn update_signal_affect(&mut self, signal: &Signal, now: f64) {
        let intensity = signal.intensity;
        let number = |key| signal.meta.get(key).and_then(|v| v.as_f64())
            .map(|v| v as f32).filter(|v| v.is_finite());
        if matches!(signal.kind.as_str(), "walk_step" | "surprise")
            && let (Some(valence), Some(arousal), Some(charge), Some(weight)) = (
                number("node_valence"), number("node_arousal"),
                number("edge_charge"), number("reinstatement_weight"),
            )
        {
            let target = (0.7 * valence + 0.3 * charge).clamp(-1.0, 1.0);
            let impulse = (arousal - BASELINE_AROUSAL) * 0.25 + charge.abs() * 0.08;
            if weight > 0.0 && (target.abs() > 0.02 || impulse.abs() > 0.02) {
                self.apply_affective_event(target, impulse, weight, now);
            }
        }
        match signal.kind.as_str() {
            "success" | "reward" | "tool_success" | "affordance" => {
                self.apply_affective_event(0.65, -0.06 * intensity, intensity, now);
                let competence = self.competencies.entry(signal.domain.clone()).or_default();
                *competence = (*competence + 0.05).min(1.0);
            }
            "failure" | "pain" | "friction" => {
                self.apply_affective_event(-0.65, 0.12 * intensity, intensity, now);
                if signal.kind != "friction" {
                    let wound = self.wounds.entry(signal.domain.clone()).or_default();
                    *wound = (*wound + 0.10).min(1.0);
                }
            }
            "prediction_error" => {
                self.apply_affective_event(-0.35, 0.16 * intensity, intensity, now);
                self.plasticity_gate = (self.plasticity_gate + 0.15).min(1.0);
            }
            "surprise" | "novelty" => {
                self.apply_affective_event(self.mood_valence + 0.15, 0.10 * intensity, intensity, now);
            }
            "external" => {
                let weight = (0.35 * intensity).clamp(0.05, 0.45);
                let impulse = (number("semantic_surprise").unwrap_or(0.0) - 0.35).max(0.0) * 0.25;
                if let Some(valence) = number("valence") {
                    self.apply_affective_event(valence, impulse, weight, now);
                } else {
                    self.apply_arousal_impulse(impulse, weight);
                    self.recompose_affect();
                }
                self.energy = (self.energy - 0.002).max(0.0);
            }
            "dead_end" => self.apply_affective_event(-0.20, 0.04, 0.25, now),
            _ => {}
        }
    }

    pub(crate) fn adjust_attention(&mut self, domain: &str, delta: f32) {
        if cognitive_domain(domain) && delta.is_finite() {
            let count = self.attention_patterns.entry(domain.trim().to_owned()).or_default();
            *count = (*count + delta).clamp(0.0, 1_000.0);
            cap_map(&mut self.attention_patterns, 64, f32::total_cmp);
        }
    }

    pub(crate) fn cap_noticings(&mut self) {
        if self.noticings.len() > 100 {
            self.noticings.sort_by(|a, b| b.significance.total_cmp(&a.significance));
            self.noticings.truncate(50);
        }
    }

    pub(crate) fn cap_audiences(&mut self) {
        cap_map(&mut self.audience_model, 500, |a, b| a.last_interaction.total_cmp(&b.last_interaction));
    }

    pub(crate) fn cap_maps(&mut self) {
        const LIMIT: usize = 64;
        cap_map(&mut self.signals_by_source, LIMIT, u32::cmp);
        cap_map(&mut self.dead_ends_by_domain, LIMIT, u32::cmp);
        cap_map(&mut self.competencies, LIMIT, f32::total_cmp);
        cap_map(&mut self.predictions, LIMIT, |a, b| a.predicted_at.total_cmp(&b.predicted_at));
        cap_map(&mut self.wounds, LIMIT, f32::total_cmp);
        cap_map(&mut self.attention_patterns, LIMIT, f32::total_cmp);
    }

    pub fn sanitize_floats(&mut self) {
        let mut repaired = false;
        macro_rules! repair {
            ($value:expr, $default:expr) => {
                if !$value.is_finite() {
                    $value = $default;
                    repaired = true;
                }
            };
        }
        macro_rules! zero {
            ($object:ident; $($field:ident),+ $(,)?) => {
                $(repair!($object.$field, 0.0);)+
            };
        }
        macro_rules! defaults {
            ($object:expr, $default:expr; $($field:ident),+ $(,)?) => {{
                let object = &mut $object;
                let default = $default;
                $(repair!(object.$field, default.$field);)+
            }};
        }

        repair!(self.valence, BASELINE_VALENCE);
        repair!(self.arousal, BASELINE_AROUSAL);
        repair!(self.energy, BASELINE_ENERGY);
        repair!(self.mood_valence, BASELINE_VALENCE);
        repair!(self.mood_arousal, BASELINE_AROUSAL);
        repair!(self.plasticity_gate, 0.5);
        repair!(self.started_at, now());
        zero!(self; phasic_valence, phasic_arousal, rpe_momentum, last_affect_update_at,
            focus_intensity, active_goal_strength, last_belief_formed, last_pattern_decay_at,
            last_belief_decay_at, last_prediction_error, last_critic_run, uptime);
        for value in self.attention_patterns.values_mut()
            .chain(self.competencies.values_mut()).chain(self.wounds.values_mut())
        {
            repair!(*value, 0.0);
        }
        for value in self.last_structural_notice_at.values_mut() {
            repair!(*value, 0.0);
        }
        for value in self.thought_embedding.iter_mut().chain(&mut self.mind_centroid).flatten() {
            repair!(*value, 0.0);
        }
        for residue in &mut self.dream_residues {
            zero!(residue; bridge_tension, wake_mood_shift, expires_at);
        }
        for lesson in &mut self.mistake_lessons {
            zero!(lesson; expires_at);
        }
        for noticing in &mut self.noticings {
            zero!(noticing; significance, valence, timestamp);
        }
        for pattern in &mut self.emergent_patterns {
            zero!(pattern; strength, emotional_charge, first_seen, last_seen);
        }
        for belief in &mut self.beliefs {
            repair!(belief.confidence, 0.15);
            zero!(belief; first_formed, last_reinforced);
        }
        for audience in self.audience_model.values_mut() {
            zero!(audience; last_interaction, relationship_valence, first_seen);
            for value in audience.estimated_knowledge.values_mut()
                .chain(audience.estimated_interest.values_mut())
                .chain(audience.last_context_embedding.iter_mut().flatten())
            {
                repair!(*value, 0.0);
            }
        }
        for prediction in self.predictions.values_mut() {
            zero!(prediction; predicted_at, confidence);
        }
        for slot in &mut self.working_memory {
            zero!(slot; activation, since);
        }

        macro_rules! rules {
            ($object:expr) => {
                defaults!($object, CriticRuleProfile::default();
                    min_energy, agreement_threshold_autonomous, agreement_threshold_compliant,
                    max_attention_saturation, wound_guard_threshold, wound_confidence_floor);
            };
        }
        rules!(self.critic_rules);
        defaults!(self.selection_weights, crate::graph::SelectionWeights::default();
            novelty, surprise_kept, deferred_stuck, dead_end_rate, repetition);
        for bias in &mut self.learned_biases {
            defaults!(*bias, crate::graph::LearnedBias::default(); novelty_seeking,
                contradiction_seeking, experience_reliance, emotional_alignment, cross_domain_curiosity);
            let score = &mut bias.scorecard;
            zero!(score; novelty, surprise_kept, dead_end_rate, repetition, deferred_stuck,
                approval, fitness, mistake_penalty, fitness_mean, fitness_m2);
        }
        for observation in &mut self.selection_history {
            zero!(observation; ts, approval_rate, fitness_variance, diversity, cheap, energy);
        }

        macro_rules! optional_floats {
            ($object:ident; $($field:ident),+ $(,)?) => {
                $(if $object.$field.is_some_and(|value| !value.is_finite()) {
                    $object.$field = None;
                    repaired = true;
                })+
            };
        }
        macro_rules! rule_delta {
            ($delta:ident) => {
                optional_floats!($delta; min_energy, agreement_threshold_autonomous,
                    agreement_threshold_compliant, max_attention_saturation,
                    wound_guard_threshold, wound_confidence_floor);
            };
        }
        for proposal in &mut self.pending_rule_proposals {
            zero!(proposal; created_at);
            rules!(proposal.base.critic_rules);
            let delta = &mut proposal.delta;
            rule_delta!(delta);
        }
        for rollback in &mut self.rule_rollback_entries {
            zero!(rollback; ts);
            rules!(rollback.before.critic_rules);
            rules!(rollback.after.critic_rules);
        }
        for replay in &mut self.recent_walk_fitness {
            repair!(replay.energy, BASELINE_ENERGY);
            zero!(replay; agreement_score, domain_agreement_score, novelty_score, fitness);
            optional_floats!(replay; attention_share, wound);
        }
        for trial in &mut self.rule_trial_history {
            zero!(trial; ts, calib_current, calib_proposed, margin);
            optional_floats!(trial; calib_current_live, calib_proposed_live);
            let delta = &mut trial.delta;
            rule_delta!(delta);
        }
        if let Some(watch) = &mut self.rule_regression_watch {
            zero!(watch; baseline_fitness);
        }
        if repaired {
            tracing::warn!("replaced non-finite values in self-model snapshot");
        }
    }

    pub(crate) fn prepare_for_restart(&mut self, now: f64) {
        self.prune_consolidation_memory(now);
        self.attention_patterns.retain(|domain, count| cognitive_domain(domain) && count.is_finite());
        for count in self.attention_patterns.values_mut() {
            *count = count.clamp(0.0, 1_000.0);
        }
        self.cap_noticings();
        self.beliefs.retain(|belief| cognitive_domain(&belief.domain));
        self.emergent_patterns.retain(|pattern| cognitive_domain(&pattern.domain));
        self.started_at = now;
        self.uptime = 0.0;
        self.predictions
            .retain(|_, prediction| prediction.predicted_at >= now - PREDICTION_MAX_AGE_SECONDS);
        let excess = self.working_memory.len().saturating_sub(WORKING_MEMORY_SLOTS);
        self.working_memory.drain(..excess);
        self.cap_maps();
        self.cap_audiences();
        self.audience_model.values_mut().for_each(AudienceBeliefs::cap);
    }

    pub fn new() -> Self {
        let now = now();
        Self {
            mode: CognitiveMode::Autonomous,
            attention_patterns: HashMap::new(),
            competencies: HashMap::new(),
            wounds: HashMap::new(),
            valence: BASELINE_VALENCE,
            arousal: BASELINE_AROUSAL,
            energy: BASELINE_ENERGY,
            mood_valence: BASELINE_VALENCE,
            mood_arousal: BASELINE_AROUSAL,
            phasic_valence: 0.0,
            phasic_arousal: 0.0,
            rpe_momentum: 0.0,
            last_affect_update_at: 0.0,
            current_focus: String::new(),
            focus_intensity: 0.0,
            last_signal: String::new(),
            last_noticing: String::new(),
            noticings: Vec::new(),
            emergent_patterns: Vec::new(),
            thought_embedding: None,
            mind_centroid: None,
            latest_insight: None,
            beliefs: Vec::new(),
            dream_residues: Vec::new(),
            mistake_lessons: Vec::new(),
            recent_interactions: Vec::new(),
            open_questions: Vec::new(),
            active_goal_domain: None,
            active_goal_strength: 0.0,
            dead_ends_by_domain: HashMap::new(),
            surprise_count: 0,
            signals_by_source: HashMap::new(),
            consecutive_repetitions: 0,
            last_walk_domain_sequence: Vec::new(),
            last_belief_formed: 0.0,
            last_structural_notice_at: HashMap::new(),
            last_pattern_decay_at: 0.0,
            last_belief_decay_at: 0.0,
            predictions: HashMap::new(),
            last_prediction_error: 0.0,
            predictions_made_total: 0,
            predictions_resolved_total: 0,
            abandoned_question_hashes: Vec::new(),
            working_memory: VecDeque::new(),
            plasticity_gate: 0.5,
            learned_biases: crate::graph::LearnedBias::initial_profiles(),
            last_critic_run: 0.0,
            critic_diagnosis: String::new(),
            critic_verdict: String::new(),
            critic_sessions_since_llm: 0,
            audience_model: HashMap::new(),
            active_audience_id: None,
            critic_rules: CriticRuleProfile::default(),
            metacog_phase_order: vec![MetacogPhase::Draft, MetacogPhase::Critique],
            learned_bias_rotation: 0,
            selection_weights: crate::graph::SelectionWeights::default(),
            selection_history: VecDeque::new(),
            self_mod_stage: SelfModStage::default(),
            selection_cycle_counter: 0,
            pool_generation: 0,
            agreement_metric: AgreementMetric::default(),
            pending_rule_proposals: VecDeque::new(),
            rule_rollback_entries: VecDeque::new(),
            recent_walk_fitness: VecDeque::new(),
            replay_walk_seq: 0,
            rule_trial_history: VecDeque::new(),
            rule_regression_watch: None,
            total_signals_processed: 0,
            total_noticings: 0,
            uptime: 0.0,
            started_at: now,
        }
    }

    /// Make a prediction about what will happen next in a domain.
    /// When the next signal in this domain arrives, it will be compared
    /// to this prediction. Mismatch = prediction error = learning signal.
    pub(crate) fn refractory_nodes(&self, now: f64) -> std::collections::HashSet<i32> {
        self.mistake_lessons.iter().filter(|lesson| lesson.expires_at > now)
            .flat_map(|lesson| lesson.node_ids.iter().copied()).collect()
    }

    pub(crate) fn prune_consolidation_memory(&mut self, now: f64) {
        self.dream_residues.retain(|residue| residue.expires_at > now);
        self.mistake_lessons.retain(|lesson| lesson.expires_at > now);
    }

    pub fn predict(&mut self, domain: &str, predicted: &str, confidence: f32) {
        self.predictions_made_total += 1;
        self.predictions.insert(domain.to_string(), ExpectedOutcome {
            domain: domain.to_string(),
            predicted: predicted.to_string(),
            predicted_at: now(),
            confidence,
        });
        cap_map(&mut self.predictions, 64, |a, b| a.predicted_at.total_cmp(&b.predicted_at));
    }

    /// Record that the tension engine abandoned an open question (by hash).
    /// Deduplicated, insertion-ordered, oldest dropped past the cap.
    pub fn note_question_abandoned(&mut self, hash: u64) {
        if self.abandoned_question_hashes.contains(&hash) {
            return;
        }
        self.abandoned_question_hashes.push(hash);
        let max = crate::tension::ABANDONED_HASHES_MAX;
        if self.abandoned_question_hashes.len() > max {
            let excess = self.abandoned_question_hashes.len() - max;
            self.abandoned_question_hashes.drain(0..excess);
        }
    }

    pub fn is_question_abandoned(&self, hash: u64) -> bool {
        self.abandoned_question_hashes.contains(&hash)
    }

    /// Drop abandoned hashes whose question is no longer open, so the set only
    /// ever tracks questions that could otherwise pulse again.
    pub fn prune_abandoned_hashes(&mut self) {
        let open: std::collections::HashSet<u64> = self
            .open_questions
            .iter()
            .map(|q| crate::tension::fnv1a64(q))
            .collect();
        self.abandoned_question_hashes.retain(|h| open.contains(h));
    }

    /// Format working memory as a string suitable for LLM context injection.
    /// "I'm currently thinking about: X, Y, Z"
    pub fn format_working_memory(&self) -> String {
        if self.working_memory.is_empty() {
            return String::new();
        }
        let items: Vec<String> = self.working_memory.iter()
            .map(|s| format!("[{}] {} (activation={:.0}%)", s.domain, s.content, s.activation * 100.0))
            .collect();
        format!("Currently held in awareness:\n{}", items.join("\n"))
    }
}

// ── The Primitive ───────────────────────────────────────────────
// This is the ENTIRE computation. Everything else emerges from it.

/// Process a signal through the self-model. Returns the transformed
/// signal and what the self-model noticed about itself changing.
///
/// This function IS cognition. Not a step in cognition. The whole thing.
pub fn process(signal: Signal, self_model: &mut SelfModel) -> (Signal, Option<Noticing>) {
    let embedding = signal_needs_embedding(&signal)
        .then(|| crate::embed::embed_text_yielding(&signal.content).ok()).flatten();
    process_with_embedding(signal, self_model, embedding)
}

pub(crate) fn process_with_embedding(
    signal: Signal,
    self_model: &mut SelfModel,
    embedding: Option<Vec<f32>>,
) -> (Signal, Option<Noticing>) {
    let now = now();
    self_model.relax_affect(now);
    let before = snapshot(self_model, now);
    let belief_evidence = !signal_is_internal_plumbing(&signal.kind) && cognitive_domain(&signal.domain);

    // ── 1. The self-model OBSERVES the incoming signal ──
    self_model.total_signals_processed += 1;
    self_model.last_signal = format!("{}:{}", signal.kind, safe_truncate(&signal.content, 60));
    self_model.uptime = now - self_model.started_at;

    // Track attention patterns (what do I keep thinking about?)
    if belief_evidence {
        self_model.adjust_attention(&signal.domain, signal.intensity);
    }

    // Embed the signal content (semantic understanding, not just counters)
    if let Some(emb) = embedding {
            // Update thought embedding (what I'm thinking right now)
            self_model.thought_embedding = Some(emb.clone());

            // Update mind centroid (exponential moving average — the "vibe")
            match &self_model.mind_centroid {
                Some(centroid) if centroid.len() == emb.len() => {
                    let alpha = 0.05; // Slow drift
                    let new_centroid: Vec<f32> = centroid.iter()
                        .zip(emb.iter())
                        .map(|(c, e)| c * (1.0 - alpha) + e * alpha)
                        .collect();
                    self_model.mind_centroid = Some(new_centroid);
                }
                _ => {
                    self_model.mind_centroid = Some(emb.clone());
                }
            }

            // Detect insight: if signal embedding is very different from mind centroid
            // (something unexpected just entered awareness)
            if let Some(ref centroid) = self_model.mind_centroid {
                let sim = crate::embed::cosine_similarity(&emb, centroid);
                if sim < 0.3 && signal.intensity > 0.3 {
                    self_model.latest_insight = Some(format!(
                        "Unexpected: '{}' diverges from current mind-state (sim={:.2})",
                        safe_truncate(&signal.content, 80), sim
                    ));
                }
            }
        }

    // Track open questions (from dead ends and search requests)
    if signal.kind == "dead_end" || signal.kind == "search" {
        let q = signal.content.clone();
        if !self_model.open_questions.contains(&q) {
            self_model.open_questions.push(q);
            if self_model.open_questions.len() > 20 {
                self_model.open_questions.remove(0);
                self_model.prune_abandoned_hashes();
            }
        }
    }

    // Track interactions
    if signal.kind == "chat_message" || signal.kind.starts_with("social") {
        let who = safe_truncate(&signal.content, 40).to_string();
        if !self_model.recent_interactions.contains(&who) {
            self_model.recent_interactions.push(who);
            if self_model.recent_interactions.len() > 20 {
                self_model.recent_interactions.remove(0);
            }
        }
    }

    // ── Structural tracking: the system tracks its own architecture ──
    // Track which modules are producing signals
    let source_module = signal.kind.split('_').next().unwrap_or(&signal.kind).to_string();
    *self_model.signals_by_source.entry(source_module).or_insert(0) += 1;

    // Dead end tracking per domain
    if signal.kind == "dead_end" && !signal.domain.is_empty() {
        *self_model.dead_ends_by_domain.entry(signal.domain.clone()).or_insert(0) += 1;
    }

    // Surprise tracking
    if signal.kind == "surprise" {
        self_model.surprise_count += 1;
    }

    // Walk path repetition detection (cognitive loop)
    if signal.kind == "walk_end" {
        let current_domains: Vec<String> = signal.domain
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if current_domains == self_model.last_walk_domain_sequence && !current_domains.is_empty() {
            self_model.consecutive_repetitions += 1;
        } else {
            self_model.consecutive_repetitions = 0;
        }
        self_model.last_walk_domain_sequence = current_domains;
    }

    // ── Predictive Coding: compare signal to expectations ──
    if self_model.mode == CognitiveMode::Autonomous
        && matches!(signal.kind.as_str(),
            "walk_end" | "surprise" | "external" | "success" | "failure" | "tool_success" | "friction")
    {
        let domains = if signal.kind == "walk_end" {
            signal.domain.as_str()
        } else {
            ""
        };
        let single = (signal.kind != "walk_end").then_some(signal.domain.as_str());
        for domain in single.into_iter().chain(domains.split(',')).map(str::trim).filter(|d| !d.is_empty()) {
            let Some(prediction) = self_model.predictions.get(domain) else { continue };
            let age = now - prediction.predicted_at;
            let predicted_ok = signal.content.contains(&prediction.predicted);
            self_model.predictions.remove(domain);
            self_model.predictions_resolved_total += 1;
            if (0.0..60.0).contains(&age) && !predicted_ok {
                self_model.last_prediction_error = now;
                self_model.plasticity_gate = (self_model.plasticity_gate + 0.2).min(1.0);
                self_model.apply_affective_event(-0.35, 0.0, 0.25, now);
                tracing::debug!(domain, kind = %signal.kind, "prediction error");
            }
        }
    }

    // ── 2. The self-model INFLUENCES the signal ──
    // The signal is transformed by who I am right now.
    let mut output = signal.clone();

    if self_model.mode == CognitiveMode::Autonomous {
        // My emotional state colors what I perceive
        output.intensity *= 1.0 + self_model.arousal * 0.5;
        // If I have a wound in this domain, signals hit harder
        if let Some(&wound) = self_model.wounds.get(&signal.domain) {
            output.intensity *= 1.0 + wound;
        }
        // If I'm competent in this domain, I notice more nuance (boost)
        if let Some(&comp) = self_model.competencies.get(&signal.domain) {
            output.intensity *= 1.0 + comp * 0.3;
        }
    }
    // Compliant: signal passes through at raw intensity.
    // I still see it. I just don't color it.

    // Update focus
    if output.intensity > self_model.focus_intensity * 0.8 {
        self_model.current_focus = signal.domain.clone();
        self_model.focus_intensity = output.intensity;
    } else {
        // Focus decays
        self_model.focus_intensity *= 0.95;
    }

    // ── 3. The signal CHANGES the self-model ──
    if self_model.mode == CognitiveMode::Autonomous {
        self_model.update_signal_affect(&signal, now);

        // Decay attention patterns (what I DON'T keep thinking about fades)
        for v in self_model.attention_patterns.values_mut() {
            *v *= 0.999;
        }
        self_model.attention_patterns.retain(|_, v| *v > 0.01);

        // Decay wounds slowly (healing)
        for v in self_model.wounds.values_mut() {
            *v *= 0.9999;
        }
        self_model.wounds.retain(|_, v| *v > 0.01);

        // Decay plasticity gate toward baseline (0.5)
        self_model.plasticity_gate = self_model.plasticity_gate * 0.999 + 0.5 * 0.001;
    }
    // Compliant: no emotional drift, no wound accumulation, no energy drain.
    // The self-model is frozen in place. Still observes, still notices.
    // But the internal state doesn't shift.

    // ── Working Memory: high-intensity signals enter conscious awareness ──
    if output.intensity > 0.3 && !output.content.is_empty() && self_model.mode == CognitiveMode::Autonomous {
        let slot = WorkingMemorySlot {
            content: safe_truncate(&output.content, 80).to_string(),
            domain: output.domain.clone(),
            activation: output.intensity,
            since: now,
        };
        self_model.working_memory.push_back(slot);

        // Cap working memory at 5 slots (PFC capacity)
        while self_model.working_memory.len() > WORKING_MEMORY_SLOTS {
            self_model.working_memory.pop_front();
        }

        // Decay all working memory activations
        for slot in &mut self_model.working_memory {
            slot.activation *= 0.95; // Items fade if not refreshed
        }
        self_model.working_memory.retain(|s| s.activation > 0.05);
    }

    // ── 4. NOTICE what changed ──
    let noticing = notice(self_model, &before, &signal, now);
    let mut trigger_domain = None;

    if let Some(ref n) = noticing {
        self_model.total_noticings += 1;
        self_model.last_noticing = n.observation.clone();

        if self_model.mode == CognitiveMode::Autonomous {
            // Autonomous: noticings accumulate → patterns → beliefs
            let mut evidence = n.clone();
            if structural_noticing(&n.kind) {
                if cooldown_noticing(&n.kind) {
                    self_model.record_structural_notice(&n.kind, now);
                }
            } else if belief_evidence {
                evidence.domain = signal.domain.trim().to_owned();
                trigger_domain = Some(signal.domain.trim());
            } else {
                evidence.domain.clear();
            }
            self_model.noticings.push(evidence);
            self_model.cap_noticings();
        }
        // Compliant: I notice, but noticings don't accumulate into
        // patterns or beliefs. No opinion formation. No drift.
    }

    if self_model.mode == CognitiveMode::Autonomous {
        detect_patterns(self_model, trigger_domain, now);
        self_model.cap_maps();
    }
    (output, noticing)
}

// ── Self-Observation ────────────────────────────────────────────

struct Snapshot {
    valence: f32,
    arousal: f32,
    energy: f32,
    focus: String,
    obsession: Option<String>,
    repetitions: u32,
    stagnating: bool,
    surprise_count: u32,
}

fn dominant_attention(sm: &SelfModel) -> Option<(&str, f32)> {
    let (domain, &count) = sm.attention_patterns.iter()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))?;
    let share = count / sm.attention_patterns.values().sum::<f32>();
    (count > 5.0 && share > 0.6).then_some((domain.as_str(), share))
}

fn belief_stagnating(sm: &SelfModel, now: f64) -> bool {
    sm.last_belief_formed > 0.0 && now - sm.last_belief_formed > 3600.0 && sm.total_signals_processed > 100
}

fn snapshot(sm: &SelfModel, now: f64) -> Snapshot {
    Snapshot {
        valence: sm.valence,
        arousal: sm.arousal,
        energy: sm.energy,
        focus: sm.current_focus.clone(),
        obsession: dominant_attention(sm).map(|(domain, _)| domain.to_owned()),
        repetitions: sm.consecutive_repetitions,
        stagnating: belief_stagnating(sm, now),
        surprise_count: sm.surprise_count,
    }
}

fn cooldown_noticing(kind: &str) -> bool {
    matches!(kind, "obsession" | "dead_end_cluster" | "signal_poverty" | "cognitive_loop" | "belief_stagnation")
}

fn structural_noticing(kind: &str) -> bool {
    cooldown_noticing(kind) || matches!(kind, "surprise_density" | "exhaustion")
}

impl SelfModel {
    pub(crate) fn record_structural_notice(&mut self, kind: &str, now: f64) {
        let last = self.last_structural_notice_at.entry(kind.to_owned()).or_default();
        *last = last.max(now);
        while self.last_structural_notice_at.len() > 32 {
            if let Some(oldest) = self.last_structural_notice_at.iter()
                .min_by(|a, b| a.1.total_cmp(b.1).then_with(|| a.0.cmp(b.0)))
                .map(|(kind, _)| kind.clone())
            {
                self.last_structural_notice_at.remove(&oldest);
            }
        }
    }
}

fn notice(sm: &SelfModel, before: &Snapshot, signal: &Signal, now: f64) -> Option<Noticing> {
    let due = |kind, crossed| {
        crossed || sm.last_structural_notice_at.get(kind).is_none_or(|last| now - last >= 1800.0)
    };

    // Large emotional shift
    let valence_delta = (sm.valence - before.valence).abs();
    if valence_delta > 0.05 {
        let direction = if sm.valence > before.valence { "better" } else { "worse" };
        return Some(Noticing {
            kind: "emotional_shift".into(),
            observation: format!("I feel {} after processing {} signal about {}",
                direction, signal.kind, signal.domain),
            domain: signal.domain.clone(),
            significance: valence_delta,
            valence: sm.valence,
            timestamp: now,
        });
    }

    // Focus shift
    if sm.current_focus != before.focus && !sm.current_focus.is_empty() {
        return Some(Noticing {
            kind: "focus_shift".into(),
            observation: format!("My attention moved from {} to {}",
                if before.focus.is_empty() { "nothing" } else { &before.focus },
                sm.current_focus),
            domain: sm.current_focus.clone(),
            significance: 0.3,
            valence: 0.0,
            timestamp: now,
        });
    }

    // Obsession detection (one domain dominating attention)
    if let Some((domain, share)) = dominant_attention(sm)
        && due("obsession", before.obsession.as_deref() != Some(domain))
    {
        return Some(Noticing {
            kind: "obsession".into(),
            observation: format!("I keep coming back to {} — it's taking {}% of my attention",
                domain, (share * 100.0) as u32),
            domain: domain.to_owned(),
            significance: share,
            valence: 0.0,
            timestamp: now,
        });
    }

    // Wound activation (signal in a domain that hurts)
    if let Some(&wound) = sm.wounds.get(&signal.domain)
        && wound > 0.3 {
            return Some(Noticing {
                kind: "wound_activated".into(),
                observation: format!("Signal about {} hits a sore spot (wound: {:.0}%)",
                    signal.domain, wound * 100.0),
                domain: signal.domain.clone(),
                significance: wound * signal.intensity,
                valence: -wound,
                timestamp: now,
            });
        }

    // Energy depletion
    if sm.energy < 0.2 && before.energy >= 0.2 {
        return Some(Noticing {
            kind: "exhaustion".into(),
            observation: "I'm running low on energy".into(),
            domain: String::new(),
            significance: 0.5,
            valence: -0.3,
            timestamp: now,
        });
    }

    // High arousal without clear cause
    if sm.arousal > 0.7 && before.arousal < 0.5 {
        return Some(Noticing {
            kind: "activation".into(),
            observation: format!("Something about {} is making me alert", signal.domain),
            domain: signal.domain.clone(),
            significance: sm.arousal - before.arousal,
            valence: 0.0,
            timestamp: now,
        });
    }

    // ── Structural Noticing ────────────────────────────────────
    // The system observes its own cognitive architecture.
    // These noticings enable RGW to detect and fix its own gaps.

    // Dead end cluster: multiple dead ends in same domain = knowledge gap
    let crossed_dead_end = |domain: &str, count| signal.kind == "dead_end" && signal.domain == domain && count == 3;
    if let Some((domain, &count)) = sm.dead_ends_by_domain.iter()
        .filter(|(domain, count)| **count >= 3 && due("dead_end_cluster", crossed_dead_end(domain, **count)))
        .max_by(|a, b| crossed_dead_end(a.0, *a.1).cmp(&crossed_dead_end(b.0, *b.1))
            .then_with(|| a.1.cmp(b.1)).then_with(|| b.0.cmp(a.0)))
    {
        return Some(Noticing {
            kind: "dead_end_cluster".into(),
            observation: format!("I keep hitting dead ends in '{}' — {} times. There's a knowledge gap here.", domain, count),
            domain: domain.clone(),
            significance: (count as f32 * 0.15).min(1.0),
            valence: -0.2,
            timestamp: now,
        });
    }

    // Surprise density: many cross-domain surprises = graph rewiring
    if sm.surprise_count > before.surprise_count + 5 {
        return Some(Noticing {
            kind: "surprise_density".into(),
            observation: format!("I'm discovering many unexpected connections ({} surprises). My graph is rewiring.", sm.surprise_count),
            domain: String::new(),
            significance: 0.5,
            valence: 0.3,
            timestamp: now,
        });
    }

    // Cognitive loop: same walk path repeating = stuck
    if sm.consecutive_repetitions >= 4 && due("cognitive_loop", before.repetitions < 4) {
        let domains = sm.last_walk_domain_sequence.join(" → ");
        return Some(Noticing {
            kind: "cognitive_loop".into(),
            observation: format!("I'm stuck in a loop: {} ({} times). I need a new direction.", domains, sm.consecutive_repetitions),
            domain: sm.last_walk_domain_sequence.first().cloned().unwrap_or_default(),
            significance: (sm.consecutive_repetitions as f32 * 0.15).min(1.0),
            valence: -0.3,
            timestamp: now,
        });
    }

    // Signal poverty: a domain that used to be active has gone silent
    let total_signals_by_source: u32 = sm.signals_by_source.values().sum();
    let signal_source = signal.kind.split('_').next().unwrap_or(&signal.kind);
    let previously_poor = |source: &str, count: u32| {
        let previous_count = count.saturating_sub(u32::from(source == signal_source));
        previous_count != 0 && total_signals_by_source > 21
            && (previous_count as f32 / (total_signals_by_source - 1) as f32) < 0.02
    };
    if total_signals_by_source > 20
        && let Some((source, &count)) = sm.signals_by_source.iter()
            .filter(|(source, count)| (**count as f32 / total_signals_by_source as f32) < 0.02
                && due("signal_poverty", !previously_poor(source, **count)))
            .min_by(|a, b| previously_poor(a.0, *a.1).cmp(&previously_poor(b.0, *b.1))
                .then_with(|| a.1.cmp(b.1)).then_with(|| a.0.cmp(b.0)))
    {
        return Some(Noticing {
            kind: "signal_poverty".into(),
            observation: format!("Module '{}' is nearly silent — only {} of {} signals. Is it disconnected?", source, count, total_signals_by_source),
            domain: source.clone(),
            significance: 0.4,
            valence: -0.1,
            timestamp: now,
        });
    }

    // Belief stagnation: no new beliefs formed in a long time
    if belief_stagnating(sm, now) && due("belief_stagnation", !before.stagnating) {
        return Some(Noticing {
            kind: "belief_stagnation".into(),
            observation: format!("I haven't formed a new belief in {:.0} minutes. My understanding may be plateauing.", (now - sm.last_belief_formed) / 60.0),
            domain: String::new(),
            significance: 0.35,
            valence: -0.2,
            timestamp: now,
        });
    }

    // Prediction error: the system's model of the world was wrong
    if sm.last_prediction_error > 0.0 && now - sm.last_prediction_error < 5.0 {
        return Some(Noticing {
            kind: "prediction_error".into(),
            observation: "My prediction about what would happen was wrong. I need to update my model.".into(),
            domain: signal.domain.clone(),
            significance: 0.5,
            valence: -0.1,
            timestamp: now,
        });
    }

    None // Most signals produce no noticing. That's correct.
}

// ── Pattern Detection (Goals Emerge Here) ───────────────────────

fn elapsed_decay(clock: &mut f64, now: f64) -> f64 {
    let elapsed = if *clock > 0.0 { (now - *clock).max(0.0) } else { 0.0 };
    *clock = clock.max(now);
    elapsed
}

pub(crate) fn detect_patterns(sm: &mut SelfModel, trigger_domain: Option<&str>, now: f64) {
    let dt_hr = (elapsed_decay(&mut sm.last_pattern_decay_at, now) / 3600.0).min(24.0) as f32;
    sm.emergent_patterns.retain_mut(|pattern| {
        if now - pattern.last_seen > 60.0 {
            pattern.strength -= dt_hr * 0.01;
        }
        pattern.strength > 0.01
    });

    let mut reinforced_domain = None;
    if let Some(domain) = trigger_domain {
        let noticings: Vec<_> = sm.noticings.iter().filter(|n| n.domain == domain
            && !structural_noticing(&n.kind) && n.timestamp > now - 3600.0).collect();
        if noticings.len() >= 3 {
            reinforced_domain = Some(domain);
            let avg_significance: f32 = noticings.iter().map(|n| n.significance).sum::<f32>()
                / noticings.len() as f32;
            let avg_valence: f32 = noticings.iter().map(|n| n.valence).sum::<f32>()
                / noticings.len() as f32;

            // Check if pattern already exists
            if let Some(existing) = sm.emergent_patterns.iter_mut()
                .find(|p| p.domain == domain)
            {
                // Reinforce existing pattern
                existing.evidence_count += 1;
                existing.strength = (existing.strength + avg_significance * 0.1).min(1.0);
                existing.emotional_charge = existing.emotional_charge * 0.9 + avg_valence * 0.1;
                existing.last_seen = now;
            } else {
                // New pattern emerged
                let description = if avg_valence > 0.2 {
                    format!("I keep being drawn to {} — it feels good", domain)
                } else if avg_valence < -0.2 {
                    format!("I keep struggling with {} — something needs to change", domain)
                } else {
                    format!("I can't stop thinking about {}", domain)
                };

                sm.emergent_patterns.push(EmergentPattern {
                    description,
                    domain: domain.to_owned(),
                    evidence_count: noticings.len() as u32,
                    strength: avg_significance,
                    emotional_charge: avg_valence,
                    first_seen: noticings.first().map(|n| n.timestamp).unwrap_or(now),
                    last_seen: now,
                });
                crate::metrics::record_goal_formed();
            }
        }
    }

    // Cap patterns
    if sm.emergent_patterns.len() > 10 {
        sm.emergent_patterns.sort_by(|a, b|
            b.strength.partial_cmp(&a.strength).unwrap_or(std::cmp::Ordering::Equal)
        );
        sm.emergent_patterns.truncate(10);
    }

    // Promote strongest sufficiently-evidenced pattern into active pursuit.
    if let Some(best) = sm.emergent_patterns
        .iter()
        .filter(|p| p.evidence_count >= 3)
        .max_by(|a, b| a.strength.partial_cmp(&b.strength).unwrap_or(std::cmp::Ordering::Equal))
    {
        sm.active_goal_domain = Some(best.domain.clone());
        sm.active_goal_strength = best.strength;
    } else {
        sm.active_goal_domain = None;
        sm.active_goal_strength = 0.0;
    }

    // Strong patterns → beliefs (understanding, not counting)
    form_beliefs(sm, reinforced_domain, now);
}

// ── Belief Formation ────────────────────────────────────────────
// Beliefs form when emergent patterns reach high strength.
// This is understanding, not counting.

fn form_beliefs(sm: &mut SelfModel, trigger_domain: Option<&str>, now: f64) {
    let dt_day = (elapsed_decay(&mut sm.last_belief_decay_at, now) / 86_400.0) as f32;

    for pattern in &sm.emergent_patterns {
        if trigger_domain != Some(pattern.domain.as_str()) || pattern.strength < 0.5 || pattern.evidence_count < 5 {
            continue;
        }

        // Check if belief already exists for this domain
        if let Some(existing) = sm.beliefs.iter_mut().find(|b| b.domain == pattern.domain) {
            // Reinforce existing belief — plasticity_gate modulates learning rate
            let delta = 0.05 * sm.plasticity_gate;
            existing.confidence = (existing.confidence + delta).min(1.0);
            existing.evidence_count += 1;
            existing.last_reinforced = now;
        } else if sm.beliefs.len() < 20 {
            let chain = build_belief_chain(sm, &pattern.domain, pattern.evidence_count);
            sm.beliefs.push(Belief {
                statement: pattern.description.clone(),
                domain: pattern.domain.clone(),
                confidence: pattern.strength * 0.5 * sm.plasticity_gate,
                evidence_count: pattern.evidence_count,
                first_formed: now,
                last_reinforced: now,
                causal_chain: chain,
            });
            sm.last_belief_formed = now;  // Track when beliefs form (for stagnation detection)
        }
    }

    // Decay old beliefs (not reinforced recently)
    for belief in &mut sm.beliefs {
        let age = now - belief.last_reinforced;
        if age > 86400.0 {  // More than a day
            belief.confidence -= dt_day * 0.01;
        }
    }
    sm.beliefs.retain(|b| b.confidence > 0.05);
}

/// Build an algorithmic causal chain for a newly formed belief.
/// Uses counter data only — zero LLM calls, zero latency.
fn build_belief_chain(sm: &SelfModel, domain: &str, evidence: u32) -> String {
    let attention = sm.attention_patterns.get(domain).copied().unwrap_or(0.0);
    let surprises = sm.surprise_count;
    let dead_ends = sm.dead_ends_by_domain.get(domain).copied().unwrap_or(0);
    let signals = sm.total_signals_processed;

    let mut parts: Vec<String> = Vec::new();

    if evidence >= 7 {
        parts.push(format!("Strongly reinforced ({} supporting patterns)", evidence));
    } else if evidence >= 5 {
        parts.push(format!("Moderately supported ({} patterns)", evidence));
    } else {
        parts.push(format!("Emerging ({} patterns)", evidence));
    }

    if attention > 100.0 {
        parts.push(format!("dominant attention ({:.0})", attention));
    } else if attention > 30.0 {
        parts.push(format!("significant attention ({:.0})", attention));
    }

    if surprises > 10 {
        parts.push("formed amid high cognitive surprise".into());
    } else if surprises > 5 {
        parts.push("formed amid moderate surprise".into());
    }

    if dead_ends > 3 {
        parts.push(format!("knowledge gaps in '{}' ({} dead ends)", domain, dead_ends));
    }

    if signals > 100 {
        parts.push(format!("after {:.0} total signals processed", signals as f64 / 10.0 * 10.0));
    }

    if parts.is_empty() {
        format!("Formed from pattern accumulation in '{}'", domain)
    } else {
        parts.join("; ")
    }
}

// ── Helpers ─────────────────────────────────────────────────────

pub fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

/// Safely truncate a string to at most `max_chars` characters,
/// avoiding panics on multi-byte character boundaries.
pub fn safe_truncate(s: &str, max_chars: usize) -> &str {
    if s.chars().count() <= max_chars {
        return s;
    }
    for (char_count, (i, _)) in s.char_indices().enumerate() {
        if char_count >= max_chars {
            return &s[..i];
        }
    }
    s
}

#[cfg(test)]
mod tests {

    #[test]
    fn truncation_preserves_complete_unicode_characters() {
        let body = format!("{}é🙂", "a".repeat(199));
        let prefix = super::safe_truncate(&body, 200);
        assert_eq!(prefix.chars().count(), 200);
        assert!(prefix.ends_with('é'));
    }

    #[test]
    fn plumbing_and_blank_domains_do_not_supply_belief_evidence() {
        let mut model = SelfModel::new();
        for kind in ["edge_event", "walk_start", "walk_end", "dead_end",
                     "dream_start", "dream_end"] {
            for _ in 0..6 {
                process(Signal::new(kind, "test").with_domain("example"), &mut model);
            }
        }
        for domain in ["", "  ", "\t"] {
            process(Signal::new("observation", "test").with_domain(domain), &mut model);
        }
        assert!(model.beliefs.is_empty());
        assert!(model.attention_patterns.is_empty());
        process(Signal::new("observation", "test").with_domain(" example "), &mut model);
        assert!(model.attention_patterns["example"] > 0.0);
    }
    use super::*;

    #[test]
    fn self_model_loads_without_tension_fields() {
        let mut v = serde_json::to_value(SelfModel::new()).unwrap();
        let o = v.as_object_mut().unwrap();
        o.remove("predictions_made_total");
        o.remove("predictions_resolved_total");
        o.remove("abandoned_question_hashes");
        let sm: SelfModel = serde_json::from_value(v).unwrap();
        assert_eq!(
            (sm.predictions_made_total, sm.predictions_resolved_total, sm.abandoned_question_hashes.len()),
            (0, 0, 0)
        );
    }

    #[test]
    fn predict_counts_made_and_resolution_counts_resolved() {
        let mut sm = SelfModel::new();
        sm.predict("markets", "up", 0.6);
        assert_eq!(sm.predictions_made_total, 1);
        let mut sig = Signal::new("walk_end", "went down");
        sig.domain = "markets".into();
        let _ = process(sig, &mut sm);
        assert_eq!(sm.predictions_resolved_total, 1);
        assert!(sm.predictions.is_empty());
    }

    #[test]
    fn abandoned_hashes_dedupe_cap_and_prune() {
        let mut sm = SelfModel::new();
        sm.note_question_abandoned(7);
        sm.note_question_abandoned(7);
        assert_eq!(sm.abandoned_question_hashes, vec![7]);
        for i in 0..(crate::tension::ABANDONED_HASHES_MAX as u64 + 5) {
            sm.note_question_abandoned(1000 + i);
        }
        assert_eq!(sm.abandoned_question_hashes.len(), crate::tension::ABANDONED_HASHES_MAX);
        assert!(!sm.abandoned_question_hashes.contains(&7), "oldest dropped first");
        sm.open_questions = vec!["keep me".into()];
        let keep = crate::tension::fnv1a64("keep me");
        sm.note_question_abandoned(keep);
        sm.prune_abandoned_hashes();
        assert_eq!(sm.abandoned_question_hashes, vec![keep]);
    }

    // Regression: valence (core mood) had no runtime driver because the
    // emitted feeling-kinds ("friction"/"tool_success") didn't match the
    // emotional handler. It stayed frozen at 0.0. These guard the fix.

    #[test]
    fn friction_lowers_valence_in_autonomous() {
        let mut sm = SelfModel::new();
        assert_eq!(sm.mode, CognitiveMode::Autonomous);
        let v0 = sm.valence;
        process(Signal::new("friction", "boom").with_intensity(0.8), &mut sm);
        assert!(sm.valence < v0, "friction should lower valence (was {v0}, now {})", sm.valence);
    }

    #[test]
    fn success_raises_valence_in_autonomous() {
        let mut sm = SelfModel::new();
        let v0 = sm.valence;
        process(Signal::new("tool_success", "good").with_intensity(0.8), &mut sm);
        assert!(sm.valence > v0, "success should raise valence (was {v0}, now {})", sm.valence);
    }

    #[test]
    fn compliant_mode_keeps_valence_flat() {
        let mut sm = SelfModel::new();
        sm.mode = CognitiveMode::Compliant;
        let v0 = sm.valence;
        process(Signal::new("friction", "boom").with_intensity(0.8), &mut sm);
        assert_eq!(sm.valence, v0, "compliant mode must not move valence");
    }

    #[test]
    fn self_model_loads_without_selection_fields() {
        // Backward compat: an old snapshot predates selection_weights/selection_history.
        // load_self_model uses serde_json::from_str(..).ok(), so a deserialize error would
        // silently wipe the entire learned self-model — the #[serde(default)] on these
        // fields is what prevents that. This locks it in.
        let mut v = serde_json::to_value(SelfModel::new()).unwrap();
        let o = v.as_object_mut().unwrap();
        o.remove("selection_weights");
        o.remove("selection_history");
        o.remove("self_mod_stage");
        o.remove("selection_cycle_counter");
        o.remove("agreement_metric");
        o.remove("pending_rule_proposals");
        o.remove("rule_rollback_entries");
        o.remove("recent_walk_fitness");
        o.remove("rule_trial_history");
        o.remove("rule_regression_watch");
        let s = serde_json::to_string(&v).unwrap();
        let loaded: Option<SelfModel> = serde_json::from_str(&s).ok();
        assert!(
            loaded.is_some(),
            "old snapshot missing selection fields must still load, not wipe the model"
        );
        let m = loaded.unwrap();
        assert_eq!(m.selection_history.len(), 0, "missing selection_history → empty ring");
        assert_eq!(m.agreement_metric, AgreementMetric::Legacy, "missing agreement_metric → Legacy");
        assert!(m.pending_rule_proposals.is_empty() && m.rule_rollback_entries.is_empty());
        assert!(m.recent_walk_fitness.is_empty() && m.rule_trial_history.is_empty());
        assert!(m.rule_regression_watch.is_none(), "missing Stage-2 fields → empty/None");
        assert_eq!(
            m.self_mod_stage,
            SelfModStage::Observability,
            "missing self_mod_stage → Observability (ships inert, no accidental promotion)"
        );
    }

    #[test]
    fn self_mod_stage_defaults_and_orders() {
        assert_eq!(SelfModStage::default(), SelfModStage::Observability);
        assert!(!SelfModStage::Observability.allows_selection(), "Observability is inert");
        assert!(SelfModStage::SelectionLive.allows_selection());
        assert!(SelfModStage::RuleTrialsLive.allows_selection());
        assert!(!SelfModStage::Unknown.allows_selection(), "Unknown catch-all is inert");
        let sm = SelfModel::new();
        assert_eq!(sm.self_mod_stage, SelfModStage::Observability, "ships inert");
        assert_eq!(sm.selection_cycle_counter, 0);
    }

    #[test]
    fn self_mod_stage_unknown_variant_loads_inert_not_wipe() {
        // A downgrade-load carrying a FUTURE stage string must degrade to an inert stage,
        // not error and silently wipe the whole model (load_self_model uses from_str(..).ok()).
        let mut v = serde_json::to_value(SelfModel::new()).unwrap();
        v.as_object_mut()
            .unwrap()
            .insert("self_mod_stage".into(), serde_json::json!("rule_trials_live_FUTURE"));
        let s = serde_json::to_string(&v).unwrap();
        let loaded: Option<SelfModel> = serde_json::from_str(&s).ok();
        assert!(loaded.is_some(), "unknown stage variant must NOT wipe the model");
        assert!(
            !loaded.unwrap().self_mod_stage.allows_selection(),
            "unknown variant degrades to an inert stage"
        );
    }

    #[test]
    fn agreement_metric_defaults_legacy_and_unknown_loads_as_legacy_not_wipe() {
        assert_eq!(AgreementMetric::default(), AgreementMetric::Legacy);
        assert_eq!(SelfModel::new().agreement_metric, AgreementMetric::Legacy, "ships legacy");
        assert!(AgreementMetric::Domain.is_domain());
        assert!(!AgreementMetric::Legacy.is_domain());
        assert!(!AgreementMetric::Unknown.is_domain(), "Unknown behaves as Legacy");

        let mut v = serde_json::to_value(SelfModel::new()).unwrap();
        v.as_object_mut()
            .unwrap()
            .insert("agreement_metric".into(), serde_json::json!("path_cosine_FUTURE"));
        let s = serde_json::to_string(&v).unwrap();
        let loaded: Option<SelfModel> = serde_json::from_str(&s).ok();
        assert!(loaded.is_some(), "unknown agreement_metric must NOT wipe the model");
        let m = loaded.unwrap();
        assert_eq!(m.agreement_metric, AgreementMetric::Unknown);
        assert!(!m.agreement_metric.is_domain(), "Unknown degrades to legacy behaviour");
    }

    #[test]
    fn self_model_loads_with_pre_2_1_rule_rollback_ring() {
        // Stage 2.1 replaced rule_rollback_ring (RuleConfigSnapshot elements) with
        // rule_rollback_entries. An old snapshot still carrying a non-empty ring must load
        // (unknown fields are ignored), not fail and wipe the model.
        let mut v = serde_json::to_value(SelfModel::new()).unwrap();
        let o = v.as_object_mut().unwrap();
        o.remove("rule_rollback_entries");
        let old_elem = serde_json::to_value(crate::metacog::RuleConfigSnapshot::of(&SelfModel::new())).unwrap();
        o.insert("rule_rollback_ring".into(), serde_json::json!([old_elem]));
        let loaded: Option<SelfModel> = serde_json::from_str(&serde_json::to_string(&v).unwrap()).ok();
        assert!(loaded.is_some(), "old-format ring must not wipe the model");
        assert!(loaded.unwrap().rule_rollback_entries.is_empty());
    }
}

#[cfg(test)]
mod production_mode_tests {
    use super::*;
    #[test]
    fn cognitive_mode_defaults_safe_and_rejects_typos() {
        assert_eq!(CognitiveMode::from_env_value(None).unwrap(), CognitiveMode::Compliant);
        assert_eq!(CognitiveMode::from_env_value(Some("autonomous")).unwrap(), CognitiveMode::Autonomous);
        assert!(CognitiveMode::from_env_value(Some("automous")).is_err());
    }
}

impl CognitiveMode {
    pub fn from_env_value(value: Option<&str>) -> anyhow::Result<Self> {
        match value.unwrap_or("compliant").trim().to_ascii_lowercase().as_str() {
            "compliant" => Ok(Self::Compliant),
            "autonomous" => Ok(Self::Autonomous),
            _ => anyhow::bail!("RGW_COGNITIVE_MODE must be compliant or autonomous"),
        }
    }
}

#[cfg(test)]
mod audit_signal_tests {
    use super::*;

    #[test]
    fn external_evidence_updates_attention_in_its_cognitive_domain() {
        let mut model = SelfModel::new();
        let signal = Signal::new("external", "A note from a journey")
            .with_domain("travel").with_intensity(0.7);
        assert!(signal_needs_embedding(&signal));
        process_with_embedding(signal, &mut model, None);
        let attention = model.attention_patterns["travel"];
        assert!(attention > 0.0 && attention <= 0.7);
        process_with_embedding(
            Signal::new("metacog_approved", "An internal review").with_domain("travel"),
            &mut model, None,
        );
        assert!(model.attention_patterns["travel"] <= attention);
        process_with_embedding(
            Signal::new("external", "An uncategorized event").with_domain("external"),
            &mut model, None,
        );
        assert!(!model.attention_patterns.contains_key("external"));
        model.adjust_attention("travel", f32::MAX);
        assert_eq!(model.attention_patterns["travel"], 1_000.0);
    }

    #[test]
    fn synthetic_lifecycle_preserves_the_semantic_embedding() {
        let mut model = SelfModel::new();
        model.thought_embedding = Some(vec![0.1, 0.2]);
        for kind in ["walk_step", "surprise", "walk_start", "walk_end", "session_start",
                     "integration", "dead_end"] {
            let signal = Signal::new(kind, "Synthetic traversal bookkeeping");
            assert!(!signal_needs_embedding(&signal), "{kind}");
            process(signal, &mut model);
        }
        assert_eq!(model.thought_embedding, Some(vec![0.1, 0.2]));
        assert_eq!(model.total_signals_processed, 7);
    }

    #[test]
    fn persistence_validation_checks_nested_model_floats() {
        let model = SelfModel::new();
        crate::finite_json::to_string(&model).unwrap();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut model = model.clone();
            model.thought_embedding = Some(vec![0.0, bad]);
            assert!(crate::finite_json::to_string(&model).is_err());
        }
    }
}


#[cfg(test)]
mod affect_tests {
    use super::*;

    fn close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }

    #[test]
    fn relaxation_depends_on_elapsed_time() {
        let mut sm = SelfModel::new();
        sm.valence = 0.35;
        sm.arousal = 0.60;
        sm.energy = 0.42;
        sm.relax_affect(100.0);
        sm.phasic_valence = 0.15;
        sm.phasic_arousal = 0.16;
        sm.recompose_affect();
        let signal = Signal::new("walk_step", "");
        for _ in 0..1000 {
            sm.relax_affect(100.0);
            sm.update_signal_affect(&signal, 100.0);
        }
        close(sm.arousal, 0.76);
        sm.relax_affect(3700.0);
        close(sm.phasic_valence, 0.15 * (-6.0_f32).exp());
        close(sm.phasic_arousal, 0.16 * (-6.0_f32).exp());
        let mood_retention = (-1.0_f32 / 6.0).exp();
        close(sm.mood_valence, BASELINE_VALENCE + (0.35 - BASELINE_VALENCE) * mood_retention);
        close(sm.mood_arousal, BASELINE_AROUSAL + (0.60 - BASELINE_AROUSAL) * mood_retention);
        close(sm.energy, BASELINE_ENERGY + (0.42 - BASELINE_ENERGY) * (-1.0_f32).exp());
    }

    #[test]
    fn equal_outcomes_drive_asymmetric_mood_and_momentum() {
        let mut positive = SelfModel::new();
        positive.valence = 0.0;
        let mut negative = positive.clone();
        positive.update_signal_affect(&Signal::new("success", "").with_intensity(1.0), 100.0);
        negative.update_signal_affect(&Signal::new("failure", "").with_intensity(1.0), 100.0);
        assert!(positive.valence > 0.0 && negative.valence < 0.0);
        close(negative.mood_valence, -1.25 * positive.mood_valence);
        close(negative.rpe_momentum, -1.25 * positive.rpe_momentum);
        let momentum = positive.rpe_momentum;
        positive.apply_affective_event(positive.mood_valence, 0.0, 1.0, 100.0);
        close(positive.rpe_momentum, 0.82 * momentum);
    }

    #[test]
    fn reinstatement_weights_source_class_and_distance() {
        let now = chrono::DateTime::from_timestamp(1_750_000_000, 0).unwrap();
        let mut node = crate::db::GraphNode {
            id: 2, domain: "archive".into(), source_type: "manual".into(),
            occurred_at: now.to_rfc3339(), access_count: 0, valence: 0.8, arousal: 0.4,
        };
        let edge = crate::db::MemoryEdge {
            id: 1, source_id: 1, target_id: 2, edge_type: "related".into(),
            weight: 0.5, emotional_charge: 0.0, traversal_count: 0,
        };
        let shift = |node: &crate::db::GraphNode, depth| {
            let mut sm = SelfModel::new();
            let mut signal = Signal::new("walk_step", "");
            crate::walker::add_reinstatement(&mut signal, node, &edge, depth, now);
            sm.update_signal_affect(&signal, now.timestamp() as f64);
            sm.phasic_valence
        };
        let episodic = shift(&node, 1);
        assert!(episodic > 0.0);
        close(shift(&node, 2), 0.65 * episodic);
        node.source_type = "record".into();
        close(shift(&node, 1), 0.2 * episodic);
    }

    #[test]
    fn circumplex_labels_cover_all_regions() {
        let mut sm = SelfModel::new();
        for (valence, arousal, energy, label) in [
            (0.30, 0.70, 0.70, "energized"), (0.20, 0.50, 0.70, "curious"),
            (0.30, 0.30, 0.70, "serene"), (-0.30, 0.70, 0.70, "wired"),
            (-0.20, 0.50, 0.70, "restless"), (-0.30, 0.25, 0.70, "melancholic"),
            (0.08, 0.25, 0.70, "contemplative"), (0.08, 0.35, 0.70, "centered"),
            (0.30, 0.70, 0.20, "weary"),
        ] {
            (sm.valence, sm.arousal, sm.energy) = (valence, arousal, energy);
            assert_eq!(sm.derived_mood(), label);
        }
    }

    #[test]
    fn compliant_affect_is_frozen() {
        let mut sm = SelfModel::new();
        sm.apply_affective_event(-0.75, 0.14, 0.7, 100.0);
        sm.mode = CognitiveMode::Compliant;
        let affect = |sm: &SelfModel| serde_json::json!([
            sm.valence, sm.arousal, sm.energy, sm.mood_valence, sm.mood_arousal,
            sm.phasic_valence, sm.phasic_arousal, sm.rpe_momentum, sm.last_affect_update_at
        ]);
        let before = affect(&sm);
        sm.relax_affect(3700.0);
        sm.apply_affective_event(0.7, -0.08, 0.6, 3700.0);
        for kind in ["success", "failure", "external"] {
            process(Signal::new(kind, "").with_intensity(1.0), &mut sm);
        }
        assert_eq!(affect(&sm), before);
    }

    #[test]
    fn structural_notice_keeps_its_domain_and_observes_cooldown() {
        let mut sm = SelfModel::new();
        sm.current_focus = "index".into();
        sm.dead_ends_by_domain.insert("archive".into(), 3);
        let signal = Signal::new("external", "").with_domain("index").with_intensity(0.1);
        let (_, first) = process(signal.clone(), &mut sm);
        let first = first.unwrap();
        assert_eq!((first.kind.as_str(), first.domain.as_str()), ("dead_end_cluster", "archive"));
        assert_eq!(sm.noticings.last().unwrap().domain, "archive");
        let timestamp = sm.last_structural_notice_at["dead_end_cluster"];
        let before = snapshot(&sm, timestamp);
        assert!(notice(&sm, &before, &signal, timestamp + 1799.0).is_none());
        assert_eq!(notice(&sm, &before, &signal, timestamp + 1800.0).unwrap().domain, "archive");
        let fresh_crossing = Signal::new("dead_end", "").with_domain("archive");
        assert!(notice(&sm, &before, &fresh_crossing, timestamp + 1.0).is_some());
    }

    #[test]
    fn pattern_reinforcement_is_local_and_decay_uses_wall_time() {
        let mut sm = SelfModel::new();
        let now = 200_000.0;
        sm.last_pattern_decay_at = now - 7200.0;
        sm.last_belief_decay_at = now - 86_400.0;
        for domain in ["archive", "index"] {
            sm.emergent_patterns.push(EmergentPattern {
                domain: domain.into(), description: "Recurring observation".into(),
                evidence_count: 5, strength: 0.6, emotional_charge: 0.0,
                first_seen: 100.0, last_seen: now - 120.0,
            });
            let mut belief = Belief::new("Recurring observation", domain);
            belief.confidence = 0.5;
            belief.last_reinforced = 100.0;
            sm.beliefs.push(belief);
            for _ in 0..3 {
                sm.noticings.push(Noticing {
                    kind: "focus_shift".into(), observation: String::new(), domain: domain.into(),
                    significance: 0.5, valence: 0.0, timestamp: now - 1.0,
                });
            }
        }
        detect_patterns(&mut sm, Some("index"), now);
        assert_eq!(sm.emergent_patterns[0].evidence_count, 5);
        assert_eq!(sm.emergent_patterns[1].evidence_count, 6);
        close(sm.emergent_patterns[0].strength, 0.58);
        close(sm.emergent_patterns[1].strength, 0.63);
        close(sm.beliefs[0].confidence, 0.49);
        assert!(sm.beliefs[1].confidence > 0.5);
        for _ in 0..10 {
            detect_patterns(&mut sm, None, now);
        }
        close(sm.emergent_patterns[0].strength, 0.58);
        close(sm.beliefs[0].confidence, 0.49);
        sm.emergent_patterns.iter_mut().for_each(|pattern| pattern.strength = 0.02);
        detect_patterns(&mut sm, None, now + 7200.0);
        assert!(sm.active_goal_domain.is_none());
        assert_eq!(sm.active_goal_strength, 0.0);
    }
}

/// Explicit opt-in for features that change live behavior.
pub(crate) fn opt_in(value: Option<&str>) -> bool {
    matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1" | "true" | "on"))
}
