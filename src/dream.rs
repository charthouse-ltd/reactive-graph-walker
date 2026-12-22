//! Circadian consolidation, with read-only REM traversal between two write passes.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use chrono::{Local, TimeZone};
use sqlx::PgPool;

use crate::branching::{self, Phase};
use crate::core::{self, DreamResidue, SelfModel};
use crate::db;
use crate::edge_cache::EdgeCache;
use crate::graph::WalkerBias;

/// Dream session configuration
#[derive(Debug, Clone)]
pub struct DreamConfig {
    /// Number of dream walks per session
    pub n_walks: usize,
    /// Steps per dream walk (longer = deeper exploration)
    pub steps: usize,
    /// Noise magnitude injected into edge weights (0.0-0.5)
    pub noise_magnitude: f32,
    /// Minimum coherence for a dream connection to be kept
    pub coherence_threshold: f32,
    /// Maximum new edges created per dream session
    pub max_new_edges: usize,
}

impl Default for DreamConfig {
    fn default() -> Self {
        Self {
            n_walks: 24,
            steps: 8,
            noise_magnitude: 0.15,    // 15% perturbation
            coherence_threshold: 0.30,
            max_new_edges: 4,
        }
    }
}

/// Result of a dream session
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct DreamReport {
    pub walks_completed: usize,
    pub connections_found: usize,
    pub connections_kept: usize,
    pub edges_created: usize,
    pub insights: Vec<DreamInsight>,
    pub elapsed_ms: f64,
}

/// A single insight from dreaming
#[derive(Debug, Clone, serde::Serialize)]
pub struct DreamInsight {
    pub source_domain: String,
    pub target_domain: String,
    pub description: String,
    pub coherence: f32,
    pub novelty: f32,
}

/// Run one motor-disconnected sleep cycle.
pub async fn dream(
    pool: &PgPool,
    self_model: &Arc<tokio::sync::Mutex<SelfModel>>,
    motor_gate: &crate::motor::MotorGate,
    config: DreamConfig,
) -> DreamReport {
    let start = Instant::now();
    let _cycle = motor_gate.sleep_cycle.lock().await;
    let mut report = match consolidate(pool, self_model, motor_gate, config).await {
        Ok(report) => report,
        Err(error) => {
            tracing::error!(%error, "sleep consolidation failed");
            DreamReport::default()
        }
    };
    report.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    report
}

struct Candidate {
    a: i32,
    b: i32,
    from_domain: String,
    to_domain: String,
    salience: f32,
}

fn graph_distances(start: i32, adjacency: &HashMap<i32, HashSet<i32>>) -> HashMap<i32, usize> {
    let mut distances = HashMap::from([(start, 0)]);
    let mut queue = VecDeque::from([start]);
    while let Some(node) = queue.pop_front() {
        let depth = distances[&node] + 1;
        for &neighbor in adjacency.get(&node).into_iter().flatten() {
            if let std::collections::hash_map::Entry::Vacant(entry) = distances.entry(neighbor) {
                entry.insert(depth);
                queue.push_back(neighbor);
            }
        }
    }
    distances
}

fn settle_wake_affect(sm: &mut SelfModel, now: f64) -> f32 {
    sm.relax_affect(now);
    let previous_arousal = sm.arousal;
    sm.arousal = sm.arousal * 0.6 + 0.30 * 0.4;
    sm.phasic_arousal *= 0.25;
    sm.mood_arousal = (sm.arousal - sm.phasic_arousal).clamp(0.10, 0.85);
    sm.rpe_momentum *= 0.50;
    sm.phasic_valence *= 0.25;
    sm.mood_valence = core::BASELINE_VALENCE + (sm.mood_valence - core::BASELINE_VALENCE) * 0.70;
    sm.valence = (sm.mood_valence + sm.phasic_valence).clamp(-1.0, 1.0);
    sm.energy = (sm.energy + (0.80 - sm.energy) * 0.60).clamp(0.0, 1.0);
    sm.last_affect_update_at = now;
    sm.prune_consolidation_memory(now);
    sm.arousal - previous_arousal
}

async fn consolidate(
    pool: &PgPool,
    self_model: &Arc<tokio::sync::Mutex<SelfModel>>,
    motor_gate: &crate::motor::MotorGate,
    config: DreamConfig,
) -> Result<DreamReport, sqlx::Error> {
    if self_model.lock().await.mode != core::CognitiveMode::Autonomous {
        return Ok(DreamReport::default());
    }
    db::sleep_homeostasis(pool).await?;
    let (base, wake_mood_shift) = {
        let mut sm = self_model.lock().await;
        if sm.mode == core::CognitiveMode::Compliant {
            return Ok(DreamReport::default());
        }
        let shift = settle_wake_affect(&mut sm, core::now());
        (sm.clone(), shift)
    };
    motor_gate.restore_outcomes(pool).await;
    let memory = motor_gate.consolidate_episodes();
    let mut seeds = Vec::new();
    for domain in outcome_context_domains(&memory) {
        seeds.extend(db::top_nodes_in_domain(pool, &domain, 1).await?);
    }
    for node in db::seed_nodes(pool, 48).await? {
        if !seeds.contains(&node) {
            seeds.push(node);
        }
    }
    let refractory = base.refractory_nodes(core::now());
    seeds.retain(|id| !refractory.contains(id));
    if seeds.is_empty() || config.n_walks == 0 {
        return Ok(DreamReport::default());
    }

    let phase = Phase::Rem { noise: config.noise_magnitude.clamp(0.0, 0.5) };
    let cache = EdgeCache::with_lazy_budget(pool.clone(), phase.lazy_loads());
    cache.preload_radius(&seeds[..seeds.len().min(24)]).await?;
    let biases = [WalkerBias::Curiosity, WalkerBias::Random, WalkerBias::Experience];
    let roots: Vec<_> = (0..config.n_walks.min(24))
        .map(|index| (seeds[index % seeds.len()], biases[index % biases.len()], None)).collect();
    let seed = if crate::seeding::deterministic_env() { 0 } else { rand::random() };
    let session = branching::traverse(&cache, &roots, config.steps, &base, phase, seed, None).await?;

    let now = chrono::Utc::now();
    let replayed_nodes: HashSet<_> = session.trails.iter().flat_map(|trail| trail.result.path.iter().copied()).collect();
    let replayed: HashSet<_> = replayed_nodes.iter().filter_map(|&node| cache.get_domain(node)).collect();
    let degrees = db::node_degrees(pool, &replayed_nodes.into_iter().collect::<Vec<_>>()).await?;
    let adjacency = cache.adjacency();
    let mut distances = HashMap::new();
    let mut pairs = BTreeMap::<(i32, i32), Candidate>::new();
    for trail in &session.trails {
        for segment in trail.result.segments() {
            for (i, &id) in segment.iter().enumerate() {
                let Some(a) = cache.node(id) else { continue };
                for (j, &other) in segment.iter().enumerate().skip(i + 1) {
                    let Some(b) = cache.node(other) else { continue };
                    if a.domain.is_empty() || b.domain.is_empty() || a.domain == b.domain || id == other {
                        continue;
                    }
                    let dormant = |node: &db::GraphNode| {
                        node.access_count <= 2 || node.age_days(now).is_some_and(|days| days > 30)
                    };
                    let dormancy_bonus = 1.0 + 0.5 * (u8::from(dormant(&a)) + u8::from(dormant(&b))) as f32;
                    let tension = |domain: &str| base.wounds.get(domain).copied().unwrap_or(0.0)
                        + base.predictions.get(domain).map_or(0.0, |p| p.confidence);
                    let tension_alignment = 1.0 + (tension(&a.domain) + tension(&b.domain)).clamp(0.0, 2.0);
                    let hub_popularity = ((degrees.get(&id).copied().unwrap_or(0) + degrees.get(&other).copied().unwrap_or(0)) as f32).ln_1p();
                    let distance = distances.entry(id).or_insert_with(|| graph_distances(id, &adjacency))
                        .get(&other).copied().unwrap_or(j - i);
                    let salience = distance as f32 * dormancy_bonus * tension_alignment / (1.0 + hub_popularity);
                    let key = (id.min(other), id.max(other));
                    if pairs.get(&key).is_none_or(|candidate| candidate.salience < salience) {
                        let (from, to) = if id < other { (&a, &b) } else { (&b, &a) };
                        pairs.insert(key, Candidate { a: key.0, b: key.1,
                            from_domain: from.domain.clone(), to_domain: to.domain.clone(), salience });
                    }
                }
            }
        }
    }
    let mut report = DreamReport {
        walks_completed: session.trails.len(), connections_found: pairs.len(), ..Default::default()
    };
    let mut candidates: Vec<_> = pairs.into_values().collect();
    candidates.sort_by(|a, b| b.salience.total_cmp(&a.salience).then((a.a, a.b).cmp(&(b.a, b.b))));
    candidates.truncate(10);

    let mut verified = Vec::new();
    for candidate in &candidates {
        let Some(cosine) = db::dream_verification(pool, candidate.a, candidate.b).await? else { continue };
        if !(config.coherence_threshold.clamp(0.30, 0.88)..=0.88).contains(&cosine) {
            continue;
        }
        report.insights.push(DreamInsight {
            source_domain: candidate.from_domain.clone(), target_domain: candidate.to_domain.clone(),
            description: format!("Metaphorical link between {} and {}", candidate.from_domain, candidate.to_domain),
            coherence: cosine, novelty: candidate.salience / (1.0 + candidate.salience),
        });
        verified.push(candidate);
    }
    report.connections_kept = report.insights.len();

    let ids: Vec<_> = verified.iter().take(2).flat_map(|c| [c.a, c.b]).collect();
    let texts = if ids.is_empty() { HashMap::new() } else { db::node_texts(pool, &ids).await? };
    let anchor = |id| {
        texts.get(&id).map(|t| {
            let label = if t.title.trim().is_empty() { &t.excerpt } else { &t.title };
            format!("{}{}", t.header(now), crate::walker::neutralise(label))
        })
    };
    let verified_pairs: Vec<_> = verified.iter().map(|c| (c.a, c.b)).collect();
    if self_model.lock().await.mode != core::CognitiveMode::Autonomous {
        return Ok(report);
    }
    report.edges_created = db::persist_dream_bridges(pool, &verified_pairs, config.max_new_edges.min(4)).await?;

    let now = core::now();
    let residues: Vec<_> = verified.into_iter().take(2).filter_map(|c| Some(DreamResidue {
        node_ids: vec![c.a, c.b],
        anchor_a: anchor(c.a)?, anchor_b: anchor(c.b)?, bridge_tension: c.salience,
        wake_mood_shift, expires_at: now + 86_400.0,
    })).collect();
    let mut sm = self_model.lock().await;
    if sm.mode == core::CognitiveMode::Autonomous {
        for domain in replayed {
            if let Some(wound) = sm.wounds.get_mut(&domain) {
                *wound *= 0.95;
            }
        }
        if residues.is_empty() {
            sm.prune_consolidation_memory(now);
        } else {
            sm.dream_residues = residues;
        }
    }
    Ok(report)
}

/// Prefer domains with consolidated evidence, then recent verified attempts.
/// Unscored attempts stay context only; they never count towards a lesson.
fn outcome_context_domains(memory: &crate::episodic::EpisodicMemory) -> Vec<String> {
    let mut domains = Vec::new();
    for domain in memory.lessons.iter().map(|l| &l.domain)
        .chain(memory.episodes.iter().rev().map(|e| &e.domain)) {
        if !domain.is_empty() && !domains.contains(domain) { domains.push(domain.clone()); }
        if domains.len() == 5 { break; }
    }
    domains
}

// ── Internal types ──────────────────────────────────────────────

#[cfg(test)]
#[derive(Debug, Clone)]
struct DreamConnection {
    source_node: i32,
    target_node: i32,
    source_domain: String,
    target_domain: String,
}

/// Find cross-domain hops in one dream walk.
///
/// `node_path` starts with the seed; `domains_path[i]` is the domain of
/// `node_path[i + 1]` (invariant: `domains_path.len() == node_path.len() - 1`).
/// A hop from `node_path[i + 1]` to `node_path[i + 2]` is cross-domain when both
/// domains are known (non-empty) and differ.
#[cfg(test)]
fn cross_domain_connections(
    node_path: &[i32],
    domains_path: &[String],
    _walk_weight: f32,
) -> Vec<DreamConnection> {
    let mut out = Vec::new();
    for i in 0..domains_path.len().saturating_sub(1) {
        let (src, tgt) = (&domains_path[i], &domains_path[i + 1]);
        if src.is_empty() || tgt.is_empty() || src == tgt {
            continue;
        }
        let (Some(&source_node), Some(&target_node)) = (node_path.get(i + 1), node_path.get(i + 2)) else {
            continue;
        };
        out.push(DreamConnection {
            source_node,
            target_node,
            source_domain: src.clone(),
            target_domain: tgt.clone(),
        });
    }
    out
}

const SELECTION_RING_CAP: usize = 24;
const SELECTION_N_MIN: usize = 16;

/// Spearman rank correlation. Returns None if n < 3 or either series is (near-)constant
/// (a flat series makes the correlation numerically undefined — guard, don't divide).
fn spearman(a: &[f64], b: &[f64]) -> Option<f32> {
    let n = a.len();
    if n < 3 || b.len() != n {
        return None;
    }
    // Average-rank assignment (ties → mean rank), 1-based.
    let ranks = |xs: &[f64]| -> Vec<f64> {
        let mut idx: Vec<usize> = (0..xs.len()).collect();
        idx.sort_by(|&i, &j| xs[i].partial_cmp(&xs[j]).unwrap_or(std::cmp::Ordering::Equal));
        let mut r = vec![0.0f64; xs.len()];
        let mut k = 0;
        while k < idx.len() {
            let mut l = k;
            while l + 1 < idx.len() && xs[idx[l + 1]] == xs[idx[k]] {
                l += 1;
            }
            let avg = (k + l) as f64 / 2.0 + 1.0;
            for m in k..=l {
                r[idx[m]] = avg;
            }
            k = l + 1;
        }
        r
    };
    let (ra, rb) = (ranks(a), ranks(b));
    let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
    let (ma, mb) = (mean(&ra), mean(&rb));
    let (mut num, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let (x, y) = (ra[i] - ma, rb[i] - mb);
        num += x * y;
        da += x * x;
        db += y * y;
    }
    if da < 1e-9 || db < 1e-9 {
        return None; // a (near-)constant series → correlation undefined
    }
    Some((num / (da.sqrt() * db.sqrt())) as f32)
}

/// Stage-0 self-selection observability: COMPUTE three failure-mode detectors and LOG them.
/// Mutates NOTHING except the bounded `sm.selection_history` ring — no cull/breed/rule-apply,
/// no record(), no graph or DB writes. Reads system approval via crate::metrics::snapshot().
/// Called once per dream cycle; the loop's Compliant guard short-circuits before here, so this
/// runs Autonomous-only. Thresholds are observation-window SEEDS to retune from logs — Stage 0
/// gates nothing, and each line names its dominant false-positive so a reader can discount it.
pub fn selection_observe(sm: &mut SelfModel, report: &DreamReport) {
    let now = core::now();
    let prev_ts = sm.selection_history.back().map(|o| o.ts);
    let belief_formed = match prev_ts {
        Some(p) if sm.last_belief_formed > p => 1u32,
        _ => 0,
    };

    let approval_rate = crate::metrics::snapshot().metacog_approval_rate / 100.0;
    let fitness_variance = crate::graph::pool_fitness_variance(&sm.learned_biases);
    let diversity = crate::graph::pool_diversity(&sm.learned_biases);
    let cheap = crate::graph::pool_cheap_signal(&sm.learned_biases);
    let kept = report.edges_created as u32 + belief_formed;
    let energy = sm.energy;
    let eligible_walks = crate::graph::pool_eligible_walks(&sm.learned_biases);

    sm.selection_history.push_back(crate::graph::SelectionObservation {
        ts: now,
        approval_rate,
        fitness_variance,
        diversity,
        cheap,
        kept,
        energy,
        eligible_walks,
    });
    while sm.selection_history.len() > SELECTION_RING_CAP {
        sm.selection_history.pop_front();
    }

    let n = sm.selection_history.len();
    if n < SELECTION_N_MIN {
        tracing::info!(
            "[selection-observe] warming up (n={}/{}) | diversity={:.3} cheap={:.3} kept={} approval={:.2} energy={:.2} eligible_walks={}",
            n, SELECTION_N_MIN, diversity, cheap, kept, approval_rate, energy, eligible_walks
        );
        return;
    }

    // ── D1: co-adaptation canary — do approval-rate and pool fitness-variance co-move? ──
    let approvals: Vec<f64> = sm.selection_history.iter().map(|o| o.approval_rate).collect();
    let variances: Vec<f64> = sm.selection_history.iter().map(|o| o.fitness_variance as f64).collect();
    match spearman(&approvals, &variances) {
        Some(rho) => {
            let band = if rho.abs() >= 0.6 { "WARN" } else if rho.abs() >= 0.4 { "WATCH" } else { "ok" };
            tracing::info!(
                "[selection-observe] D1 co-adaptation rho={:.2} [{}] (approval<->fitness-variance; confound: shared warm-up/energy — discount if both rising) energy={:.2} eligible_walks={}",
                rho, band, energy, eligible_walks
            );
        }
        None => tracing::info!("[selection-observe] D1 co-adaptation: insufficient variation, rho undefined"),
    }

    // ── D2: monoculture — relative diversity trend vs the pool's own peak ──
    let d_peak = sm.selection_history.iter().map(|o| o.diversity).fold(0.0f32, f32::max);
    let total_sessions: u32 = sm.learned_biases.iter().map(|b| b.sessions_learned).sum();
    let differentiated = d_peak > 0.05 && total_sessions >= 3 * sm.learned_biases.len() as u32;
    if !differentiated {
        tracing::info!(
            "[selection-observe] D2 monoculture: pool not yet differentiated (D_peak={:.3}, sessions={}), baseline forming",
            d_peak, total_sessions
        );
    } else {
        let ratio = diversity / d_peak;
        let band = if diversity < 0.5 * d_peak && diversity < 0.05 {
            "WARN"
        } else if ratio < 0.6 {
            "WATCH"
        } else {
            "ok"
        };
        tracing::info!("[selection-observe] D2 monoculture diversity={:.3} D/peak={:.2} [{}]", diversity, ratio, band);
    }

    // ── D3: proxy-gaming — cheap signal inflating without kept structure ──
    let cheaps: Vec<f64> = sm.selection_history.iter().map(|o| o.cheap as f64).collect();
    let kepts: Vec<f64> = sm.selection_history.iter().map(|o| o.kept as f64).collect();
    let sum_kept: u32 = sm.selection_history.iter().map(|o| o.kept).sum();
    let mean_cheap: f32 = sm.selection_history.iter().map(|o| o.cheap).sum::<f32>() / n as f32;
    let g = mean_cheap / (1.0 + sum_kept as f32);
    let mut sorted: Vec<f32> = sm.selection_history.iter().map(|o| o.cheap).collect();
    sorted.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let top_tercile = sorted[(sorted.len() * 2 / 3).min(sorted.len() - 1)];
    let corr = spearman(&cheaps, &kepts);
    let band = if mean_cheap >= top_tercile && sum_kept == 0 { "WATCH" } else { "ok" };
    tracing::info!(
        "[selection-observe] D3 proxy-gaming G={:.3} cheap_mean={:.3} sum_kept={} rho(cheap,kept)={} [{}] (confound: deferred-reward exploration latency)",
        g, mean_cheap, sum_kept,
        corr.map(|r| format!("{:.2}", r)).unwrap_or_else(|| "n/a".into()),
        band
    );
}

/// Run scheduled sleep at the next local 03:30 each day.
pub fn start_dream_loop(
    pool: PgPool,
    self_model: Arc<tokio::sync::Mutex<SelfModel>>,
    motor_gate: Arc<crate::motor::MotorGate>,
) {
    tokio::spawn(async move {
        let mut last_dream_date = None;
        loop {
            let now = Local::now();
            let next = (0..=2).filter_map(|days| {
                let date = now.date_naive() + chrono::Days::new(days);
                Local.from_local_datetime(&date.and_hms_opt(3, 30, 0)?).earliest()
            }).find(|date| *date > now);
            let delay = next.and_then(|date| (date - now).to_std().ok()).unwrap_or(std::time::Duration::from_secs(3600));
            tokio::time::sleep(delay).await;
            let woke = Local::now();
            let date = woke.date_naive();
            if next.is_none_or(|target| woke < target)
                || last_dream_date.is_some_and(|last| date <= last)
            {
                tokio::time::sleep(std::time::Duration::from_secs(60)).await;
                continue;
            }
            last_dream_date = Some(date);
            let report = dream(&pool, &self_model, &motor_gate, DreamConfig::default()).await;
            let mut sm = self_model.lock().await;
            if sm.mode == core::CognitiveMode::Autonomous {
                selection_observe(&mut sm, &report);
                crate::metacog::select_biases(&mut sm);
                crate::metacog::trial_pending_rules(&mut sm);
                crate::metacog::check_rule_regression(&mut sm);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_settles_affect_after_idle_decay() {
        let mut idle = SelfModel::new();
        idle.mode = core::CognitiveMode::Autonomous;
        let start = 1_000.0;
        idle.apply_affective_event(-0.9, 0.4, 1.0, start);
        let mut immediate = idle.clone();
        settle_wake_affect(&mut immediate, start);

        let wake = start + 3_600.0;
        let mut expected = idle.clone();
        expected.relax_affect(wake);
        let expected_arousal = expected.arousal * 0.6 + 0.30 * 0.4;
        let expected_valence = core::BASELINE_VALENCE
            + (expected.mood_valence - core::BASELINE_VALENCE) * 0.70
            + expected.phasic_valence * 0.25;
        let shift = settle_wake_affect(&mut idle, wake);
        assert_eq!(idle.last_affect_update_at, wake);
        assert!((idle.arousal - expected_arousal).abs() < 1e-6);
        assert!((idle.valence - expected_valence).abs() < 1e-6);
        assert!((shift - (expected_arousal - expected.arousal)).abs() < 1e-6);
        assert!(idle.arousal < immediate.arousal);
        assert!(idle.valence > immediate.valence);
    }

    fn doms(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn pairs(c: &[DreamConnection]) -> Vec<(i32, i32, String, String)> {
        c.iter()
            .map(|c| (c.source_node, c.target_node, c.source_domain.clone(), c.target_domain.clone()))
            .collect()
    }

    #[test]
    fn dream_context_uses_lessons_and_verified_attempts_without_scoring_skips() {
        let mut memory = crate::episodic::EpisodicMemory::new();
        for (id, domain, success) in [("1", "science", Some(false)), ("2", "science", Some(false)),
            ("3", "science", Some(false)), ("4", "travel", None)] {
            memory.record(crate::episodic::Episode {
                source_ref: id.into(), timestamp: id.parse().unwrap(), stimulus: String::new(),
                domain: domain.into(), walker_summary: String::new(), critique: String::new(),
                action: "search".into(), outcome: "reported".into(), success,
                lesson: String::new(), valence: 0.0, arousal: 0.0, energy: 0.0,
            });
        }
        memory.consolidate();
        assert_eq!(outcome_context_domains(&memory), vec!["science", "travel"]);
        assert_eq!(memory.lessons.len(), 1);
        assert_eq!(memory.lessons[0].evidence_count, 3);
    }

    #[test]
    fn cross_domain_uses_hop_aligned_nodes() {
        // Old code joined 10->20 (index one short); the a->b hop is 20->30.
        let c = cross_domain_connections(&[10, 20, 30, 40], &doms(&["a", "b", "b"]), 0.3);
        assert_eq!(pairs(&c), vec![(20, 30, "a".into(), "b".into())]);
    }

    #[test]
    fn cross_domain_repeated_domains_map_to_each_hop() {
        let c = cross_domain_connections(&[1, 2, 3, 4, 5], &doms(&["a", "b", "a", "b"]), 0.3);
        assert_eq!(
            pairs(&c),
            vec![
                (2, 3, "a".into(), "b".into()),
                (3, 4, "b".into(), "a".into()),
                (4, 5, "a".into(), "b".into()),
            ]
        );
    }

    #[test]
    fn cross_domain_skips_failed_lookup_gap() {
        let c = cross_domain_connections(&[1, 2, 3, 4], &doms(&["a", "", "b"]), 0.3);
        assert!(c.is_empty());
    }

    #[test]
    fn cross_domain_seed_only_is_empty() {
        assert!(cross_domain_connections(&[7], &[], 0.3).is_empty());
    }

    #[test]
    fn cross_domain_edges_join_adjacent_nodes() {
        let path = [5, 9, 2, 8, 4, 6];
        let c = cross_domain_connections(&path, &doms(&["x", "y", "x", "z", "z"]), 0.3);
        assert!(!c.is_empty());
        for conn in &c {
            assert!(
                path.windows(2).any(|w| w[0] == conn.source_node && w[1] == conn.target_node),
                "edge {}->{} is not a hop in the walk",
                conn.source_node,
                conn.target_node
            );
        }
    }

    #[test]
    fn spearman_monotonic_anti_and_flat() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let mono = vec![2.0, 4.0, 6.0, 8.0, 10.0];
        let anti = vec![5.0, 4.0, 3.0, 2.0, 1.0];
        let flat = vec![3.0, 3.0, 3.0, 3.0, 3.0];
        assert!((spearman(&a, &mono).unwrap() - 1.0).abs() < 1e-6, "monotone → +1");
        assert!((spearman(&a, &anti).unwrap() + 1.0).abs() < 1e-6, "reversed → -1");
        assert!(spearman(&a, &flat).is_none(), "flat series → undefined");
        assert!(spearman(&a[..2], &mono[..2]).is_none(), "n<3 → none");
    }

    #[test]
    fn selection_observe_mutates_only_the_ring() {
        // Commit-nothing invariant: after observe, the ENTIRE model except the ring is
        // byte-identical (learned_biases, selection_weights, critic_rules, metacog_phase_order,
        // everything); only selection_history grows by one.
        let mut sm = crate::core::SelfModel::new();
        let report = DreamReport {
            walks_completed: 3,
            connections_found: 2,
            connections_kept: 1,
            edges_created: 1,
            insights: Vec::new(),
            elapsed_ms: 0.0,
        };
        // Serialize the whole model with the ring blanked, so the diff covers every field
        // except the one sanctioned mutation.
        let model_minus_ring = |m: &crate::core::SelfModel| {
            let mut c = m.clone();
            c.selection_history.clear();
            serde_json::to_string(&c).unwrap()
        };
        let before = model_minus_ring(&sm);
        let hist_before = sm.selection_history.len();

        selection_observe(&mut sm, &report);

        assert_eq!(
            model_minus_ring(&sm),
            before,
            "selection_observe must mutate nothing but selection_history"
        );
        assert_eq!(sm.selection_history.len(), hist_before + 1, "only the ring grows");
    }
}
