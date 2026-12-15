//! Circadian consolidation with read-only REM traversal and staged proposals.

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
    /// Maximum proposals per dream selection pass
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
    pub weights_downscaled: i64,
    pub swr_replay_candidates: usize,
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
    let sandbox = crate::sandbox::enabled_from_env_value(std::env::var("RGW_SANDBOX_ENABLED").ok().as_deref());
    dream_with_sandbox(pool, self_model, motor_gate, config, sandbox).await
}

pub async fn dream_with_sandbox(
    pool: &PgPool,
    self_model: &Arc<tokio::sync::Mutex<SelfModel>>,
    motor_gate: &crate::motor::MotorGate,
    config: DreamConfig,
    sandbox: bool,
) -> DreamReport {
    let start = Instant::now();
    let _cycle = motor_gate.sleep_cycle.lock().await;
    if self_model.lock().await.mode != core::CognitiveMode::Autonomous {
        return DreamReport::default();
    }
    let weights_downscaled = if sandbox {
        0
    } else {
        match db::prune_edges(pool, SWS_DOWNSCALE_RATE, MIN_WEIGHT_FLOOR).await {
            Ok((count, _)) => count,
            Err(error) => {
                tracing::warn!(%error, "sleep downscaling skipped");
                0
            }
        }
    };
    let swr_replay_candidates = sleep_replay_count(pool).await;

    let mut report = match consolidate(pool, self_model, motor_gate, config, sandbox).await {
        Ok(report) => report,
        Err(error) => {
            tracing::error!(%error, "sleep consolidation failed");
            DreamReport::default()
        }
    };
    report.weights_downscaled = weights_downscaled;
    report.swr_replay_candidates = swr_replay_candidates;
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
    sandbox: bool,
) -> Result<DreamReport, sqlx::Error> {
    if self_model.lock().await.mode != core::CognitiveMode::Autonomous {
        return Ok(DreamReport::default());
    }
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
    let mut session = branching::traverse(&cache, &roots, config.steps, &base, phase, seed, None).await?;

    let mut report = if sandbox {
        // A shortcut depends on the entire path, including intermediate nodes.
        let ids: Vec<_> = session.trails.iter().flat_map(|t| t.result.path.iter().copied()).collect();
        let owned = db::dream_nodes(pool, &ids).await?;
        session.trails.retain(|t| t.result.path.iter().all(|id| owned.contains(id)));
        stage_rem_shortcuts(pool, self_model, &session, &cache, &config, roots.len()).await?
    } else {
        DreamReport { walks_completed: session.trails.len(), ..Default::default() }
    };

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
    report.connections_found += pairs.len();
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
        verified.push((candidate, cosine));
    }
    report.connections_kept = report.insights.len();

    let ids: Vec<_> = verified.iter().take(2).flat_map(|(c, _)| [c.a, c.b]).collect();
    let texts = if ids.is_empty() { HashMap::new() } else { db::node_texts(pool, &ids).await? };
    let anchor = |id| {
        texts.get(&id).map(|t| {
            let label = if t.title.trim().is_empty() { &t.excerpt } else { &t.title };
            format!("{}{}", t.header(now), crate::walker::neutralise(label))
        })
    };
    if self_model.lock().await.mode != core::CognitiveMode::Autonomous {
        return Ok(report);
    }
    if sandbox && !verified.is_empty() && config.max_new_edges > 0 {
        let scope = crate::predictor::GraphScope::from_env_value(std::env::var("RGW_JEPA_GRAPH_PERSONA").ok().as_deref());
        let key = db::predictor_graph_key(pool, &scope).await?;
        let planner = crate::predictor::engine()
            .filter(|e| e.mode() == crate::predictor::JepaMode::Plan && e.graph_key() == Some(key.as_str()))
            .map(|e| e.model()).filter(|m| m.skill().skilled);
        let mut replay = Vec::new();
        for &(pair, coherence) in verified.iter().take(config.max_new_edges.min(4)) {
            let paths = if let Some(model) = &planner {
                let seeds = model.plan_seeds(pair.a, pair.b);
                match db::load_reasoning_graph_for_nodes(pool, &crate::api::persona_key(), &seeds, 2).await {
                    Ok(loaded) if !loaded.truncated => model.plan_trajectory(pair.a, pair.b, 3, 3, None, &loaded.graph),
                    _ => Vec::new(),
                }
            } else { Vec::new() };
            replay.push((pair.a, pair.b, coherence, paths));
        }
        if self_model.lock().await.mode != core::CognitiveMode::Autonomous { return Ok(report); }
        db::update_sandbox(pool, &crate::api::persona_key(), &key, |graph| {
            for (a, b, coherence, paths) in replay {
                graph.stage_verified_replay(a, b, coherence, &paths, core::now())?;
            }
            Ok::<_, crate::sandbox::SandboxError>(())
        }).await?.map_err(|error| sqlx::Error::Decode(Box::new(error)))?;
    }

    let now = core::now();
    let residues: Vec<_> = verified.into_iter().take(2).filter_map(|(c, _)| Some(DreamResidue {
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

/// Branches from the same root share evidence. Count one vote per root and
/// ordered domain pair, and never infer a shortcut across a restart.
async fn stage_rem_shortcuts(
    pool: &PgPool,
    self_model: &Arc<tokio::sync::Mutex<SelfModel>>,
    session: &branching::Session,
    cache: &EdgeCache,
    config: &DreamConfig,
    roots: usize,
) -> Result<DreamReport, sqlx::Error> {
    let mut votes = BTreeMap::new();
    for trail in &session.trails {
        let mut hops = trail.hops.iter();
        for segment in trail.result.segments() {
            let domains: Vec<_> = segment.iter().map(|&id| cache.get_domain(id).unwrap_or_default()).collect();
            let weights: Vec<_> = hops.by_ref().take(segment.len() - 1).map(|hop| {
                cache.try_get(hop.from).iter().find(|edge| edge.id == hop.edge_id).map_or(0.0, |edge| edge.weight)
            }).collect();
            for connection in long_range_shortcuts(segment, &domains[1..], &weights, &domains[0]) {
                let key = (trail.root_lineage_id, connection.source_domain.clone(), connection.target_domain.clone());
                let best = votes.entry(key).or_insert_with(|| connection.clone());
                if connection.walk_weight > best.walk_weight {
                    *best = connection;
                }
            }
        }
    }
    let connections: Vec<_> = votes.into_values().collect();
    let knowledge = db::all_knowledge_domains(pool).await.unwrap_or_default();
    let kept = select_shortcuts(&connections, roots, &knowledge, config.coherence_threshold, config.max_new_edges);
    let insights = kept.iter().map(|shortcut| DreamInsight {
        source_domain: shortcut.connection.source_domain.clone(),
        target_domain: shortcut.connection.target_domain.clone(),
        description: format!("Dream shortcut confirmed by {} independent walks", shortcut.votes),
        coherence: shortcut.coherence,
        novelty: 1.0 - shortcut.coherence,
    }).collect();
    let candidates = dream_candidates(&kept);
    if !candidates.is_empty() && self_model.lock().await.mode == core::CognitiveMode::Autonomous {
        let scope = crate::predictor::GraphScope::from_env_value(std::env::var("RGW_JEPA_GRAPH_PERSONA").ok().as_deref());
        let graph_key = db::predictor_graph_key(pool, &scope).await?;
        let count = db::update_sandbox(pool, &crate::api::persona_key(), &graph_key, |graph| {
            stage_dream_candidates(graph, candidates, core::now())
        }).await?;
        tracing::info!(count, "staged dream shortcuts for wake validation");
    }
    Ok(DreamReport {
        walks_completed: session.trails.len(), connections_found: connections.len(),
        connections_kept: kept.len(), insights, ..Default::default()
    })
}

async fn sleep_replay_count(pool: &PgPool) -> usize {
    let Some(engine) = crate::predictor::engine() else { return 0 };
    let Some(key) = engine.graph_key() else { return 0 };
    let model = engine.model();
    if !model.is_fitted() { return 0; }
    let rows = match db::recent_world_transitions(
        pool, engine.persona_key(), key, model.revision(), MAX_SWR_REPLAY as i64,
    ).await {
        Ok(rows) => rows,
        Err(error) => {
            tracing::warn!(%error, "sleep replay skipped");
            return 0;
        }
    };
    let candidates: Vec<_> = rows.iter().map(ReplayCandidate::from_transition).collect();
    prioritize_swr_replay(&candidates, MAX_SWR_REPLAY).len()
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

#[derive(Debug, Clone)]
struct DreamConnection {
    source_node: i32,
    target_node: i32,
    source_domain: String,
    target_domain: String,
    walk_weight: f32,
    #[allow(dead_code)] // Retain walk provenance in the debug representation.
    via_noise: bool,
}

/// Find the genuine long-range shortcuts in one dream walk: pairs of
/// distinct nodes at least two hops apart whose domains are known and differ,
/// and which the walk never joined in a single hop.
///
/// A hop the walk took is an edge that already exists, so proposing it again
/// adds nothing, even when a domain lookup failed on that hop.
///
/// Positions follow the walk: `node_path[0]` is the seed (its domain is
/// `seed_domain`), `domains_path[i]` is the domain of `node_path[i + 1]`, and
/// `hop_weights[i]` is the stored weight of the hop from `node_path[i]`.
///
/// At most one connection is returned per ordered domain pair, so one walk
/// casts one vote for it: the pair whose connecting path is strongest (mean
/// hop weight), then the one furthest apart, then the earliest. Its
/// `walk_weight` is that mean hop weight.
fn long_range_shortcuts(node_path: &[i32], domains_path: &[String], hop_weights: &[f32], seed_domain: &str) -> Vec<DreamConnection> {
    let n = node_path.len().min(domains_path.len() + 1);
    let domain = |i: usize| if i == 0 { seed_domain } else { domains_path[i - 1].as_str() };
    let unordered = |a: i32, b: i32| (a.min(b), a.max(b));
    let already: std::collections::HashSet<_> = node_path.windows(2).map(|pair| unordered(pair[0], pair[1])).collect();
    let path_strength = |i: usize, k: usize| match hop_weights.get(i..k) {
        Some(hops) if !hops.is_empty() => {
            let mean = (hops.iter().copied().filter(|w| w.is_finite()).map(f64::from).sum::<f64>() / hops.len() as f64) as f32;
            mean.max(0.0)
        }
        _ => 0.0,
    };
    // (strength, span, connection), best per ordered domain pair, in walk order.
    let mut best: Vec<(f32, usize, DreamConnection)> = Vec::new();
    for i in 0..n {
        for k in i + 2..n {
            let (source_node, target_node) = (node_path[i], node_path[k]);
            let (src, tgt) = (domain(i), domain(k));
            if source_node == target_node || src.is_empty() || tgt.is_empty() || src == tgt || already.contains(&unordered(source_node, target_node)) {
                continue;
            }
            let (strength, span) = (path_strength(i, k), k - i);
            let connection =
                DreamConnection { source_node, target_node, source_domain: src.to_owned(), target_domain: tgt.to_owned(), walk_weight: strength, via_noise: true };
            match best.iter_mut().find(|(_, _, c)| c.source_domain == src && c.target_domain == tgt) {
                Some(slot) if strength > slot.0 || (strength == slot.0 && span > slot.1) => *slot = (strength, span, connection),
                Some(_) => {}
                None => best.push((strength, span, connection)),
            }
        }
    }
    best.into_iter().map(|(_, _, connection)| connection).collect()
}

/// A connection the dream keeps, with the evidence for it.
#[derive(Debug, Clone)]
struct KeptShortcut {
    connection: DreamConnection,
    coherence: f32,
    votes: usize,
}

/// Vote on the connections of all walks and keep the coherent ones.
///
/// Connections are grouped by ordered domain pair; each walk contributes at
/// most one per pair, so the count is the number of independent walks that
/// found it. Coherence is `votes / n_walks * 10`, capped at 1, plus 0.25 for
/// a pair anchored in verified knowledge. Pairs at or above `threshold` are
/// kept, most coherent first (ties: by domain names), at most `max` of them.
/// The connection that stands for a pair is its strongest one (highest
/// `walk_weight`; ties: the lowest node ids), never simply the first seen.
fn select_shortcuts(
    connections: &[DreamConnection],
    n_walks: usize,
    knowledge_domains: &std::collections::HashSet<String>,
    threshold: f32,
    max: usize,
) -> Vec<KeptShortcut> {
    let mut groups: HashMap<(&str, &str), Vec<&DreamConnection>> = HashMap::new();
    for conn in connections {
        groups.entry((conn.source_domain.as_str(), conn.target_domain.as_str())).or_default().push(conn);
    }
    let mut kept: Vec<KeptShortcut> = groups
        .into_iter()
        .filter_map(|((src, tgt), conns)| {
            let votes = conns.len();
            let mut coherence = (votes as f32 / n_walks.max(1) as f32 * 10.0).min(1.0);
            if knowledge_domains.contains(src) || knowledge_domains.contains(tgt) {
                coherence = (coherence + 0.25).min(1.0);
            }
            let best = conns
                .into_iter()
                .min_by(|a, b| b.walk_weight.total_cmp(&a.walk_weight).then((a.source_node, a.target_node).cmp(&(b.source_node, b.target_node))))?;
            (coherence >= threshold).then(|| KeptShortcut { connection: best.clone(), coherence, votes })
        })
        .collect();
    kept.sort_by(|a, b| {
        b.coherence
            .total_cmp(&a.coherence)
            .then_with(|| (&a.connection.source_domain, &a.connection.target_domain).cmp(&(&b.connection.source_domain, &b.connection.target_domain)))
    });
    kept.truncate(max);
    kept
}

/// The kept connections as sandbox candidates: hypothetical `dream_insight`
/// edges with the coherence the vote gave them.
fn dream_candidates(kept: &[KeptShortcut]) -> Vec<crate::sandbox::EdgeCandidate> {
    kept.iter()
        .map(|shortcut| crate::sandbox::EdgeCandidate {
            origin: crate::sandbox::SandboxOrigin::Dream,
            source_node: shortcut.connection.source_node,
            target_node: shortcut.connection.target_node,
            relation: crate::sandbox::DREAM_SHORTCUT_RELATION.to_owned(),
            coherence: shortcut.coherence.clamp(0.0, 1.0),
            prediction_error: None,
            ttl_secs: None,
        })
        .collect()
}

/// Stage dream candidates in a sandbox. Returns how many were accepted; one
/// the sandbox refuses (full, invalid) is skipped, never written elsewhere.
pub fn stage_dream_candidates(sandbox: &mut crate::sandbox::SandboxGraph, candidates: Vec<crate::sandbox::EdgeCandidate>, now_secs: f64) -> usize {
    candidates.into_iter().filter(|candidate| candidate.origin == crate::sandbox::SandboxOrigin::Dream).filter_map(|candidate| sandbox.stage_edge(candidate, now_secs).ok()).count()
}

// ── Slow-wave sleep: synaptic homeostasis ───────────────────────

/// No weight is ever scaled below this. An edge at the floor is faint, not gone.
pub const MIN_WEIGHT_FLOOR: f32 = 0.05;
/// Share of the distance to the floor an unreinforced edge loses per sleep cycle.
pub const SWS_DOWNSCALE_RATE: f32 = 0.05;
/// Largest share one cycle may take, whatever rate is asked for.
pub const MAX_SWS_DOWNSCALE_RATE: f32 = 0.5;

/// Weight of one edge after a slow-wave sleep cycle.
///
/// Waking strengthens what it uses and nothing ever weakens, so a long-lived
/// graph drifts toward every edge being strong, which is the same as none
/// being. Sleep renormalises: an edge that was not reinforced since the last
/// cycle moves `rate` of the way toward [`MIN_WEIGHT_FLOOR`]; a reinforced
/// edge keeps its weight. Relative order among stale edges is preserved.
///
/// The result is finite and never below the floor. Nothing is
/// deleted by this function or by anything that calls it.
pub fn synaptic_homeostasis_weight(weight: f32, reinforced: bool, rate: f32) -> f32 {
    if !weight.is_finite() {
        return MIN_WEIGHT_FLOOR;
    }
    let weight = weight.clamp(MIN_WEIGHT_FLOOR, 1.0);
    if reinforced || weight <= MIN_WEIGHT_FLOOR {
        return weight;
    }
    let rate = if rate.is_finite() { rate.clamp(0.0, MAX_SWS_DOWNSCALE_RATE) } else { 0.0 };
    (MIN_WEIGHT_FLOOR + (weight - MIN_WEIGHT_FLOOR) * (1.0 - rate)).max(MIN_WEIGHT_FLOOR)
}

/// An edge as slow-wave sleep sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SleepEdge {
    pub id: i32,
    pub weight: f32,
    /// Traversed or strengthened since the last sleep cycle.
    pub reinforced: bool,
}

/// One slow-wave cycle over a set of edges: the weight change of every stale
/// edge, as `(edge id, delta)` with `delta < 0`, in input order. Reinforced
/// edges and edges at the floor are absent. Pure: it computes the deltas and
/// applies nothing; the number of edges never changes.
pub fn downscale_stale_weights(edges: &[SleepEdge], rate: f32) -> Vec<(i32, f32)> {
    edges
        .iter()
        .filter_map(|edge| {
            if edge.reinforced || !(MIN_WEIGHT_FLOOR..=1.0).contains(&edge.weight) { return None; }
            let delta = synaptic_homeostasis_weight(edge.weight, edge.reinforced, rate) - edge.weight;
            (delta.is_finite() && delta < 0.0).then_some((edge.id, delta))
        })
        .collect()
}

// ── Sharp-wave ripples: what to replay ──────────────────────────

/// Most episodes one replay queue holds.
pub const MAX_SWR_REPLAY: usize = 64;

/// A resolved decision that could be replayed offline.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayCandidate {
    pub correlation_id: uuid::Uuid,
    /// When the decision was taken, Unix seconds.
    pub decision_at: f64,
    /// `‖predicted − observed‖`; `None` while there is no outcome to replay.
    pub prediction_error: Option<f32>,
    /// The same residual for predicting "no change".
    pub baseline_error: Option<f32>,
    /// Calibrated surprise in `0..=1`, when recorded.
    pub surprise: Option<f32>,
}

impl ReplayCandidate {
    /// A recorded world-model transition (`rgw_world_transitions`) as a candidate.
    pub fn from_transition(transition: &crate::predictor::Transition) -> ReplayCandidate {
        ReplayCandidate {
            correlation_id: transition.correlation_id,
            decision_at: transition.decision_at,
            prediction_error: transition.prediction_error,
            baseline_error: transition.baseline_error,
            surprise: transition.surprise,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ReplayPriority {
    pub correlation_id: uuid::Uuid,
    /// How unexpected the outcome was, `0..=1`.
    pub surprise: f32,
    /// How much better than "no change" the prediction was, squashed to `0..1`.
    pub learning_progress: f32,
    /// The mean of the two.
    pub priority: f32,
}

/// Rank resolved episodes for offline replay during sleep, most worth
/// replaying first: those that surprised, and those where the model is
/// visibly getting somewhere (it beat the "no change" baseline). An episode
/// that is merely noisy (a large error the model did not improve on) ranks on
/// surprise alone and gains nothing from the error's size.
///
/// Episodes without an observed prediction error are left out: there is
/// nothing to replay. Ties go to the more recent decision, then the lower id.
/// At most `limit` (and [`MAX_SWR_REPLAY`]) are returned. Reads only.
pub fn prioritize_swr_replay(candidates: &[ReplayCandidate], limit: usize) -> Vec<ReplayPriority> {
    let unit = |x: f32| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 };
    let squash = |x: f32| if x.is_finite() && x > 0.0 { x / (1.0 + x) } else { 0.0 };
    let mut ranked: Vec<(ReplayPriority, f64)> = candidates
        .iter()
        .filter_map(|candidate| {
            let error = candidate.prediction_error.filter(|e| e.is_finite() && *e >= 0.0)?;
            let surprise = candidate.surprise.map_or_else(|| squash(error), unit);
            let learning_progress = candidate.baseline_error.map_or(0.0, |baseline| squash(baseline - error));
            let priority = 0.5 * surprise + 0.5 * learning_progress;
            let recency = if candidate.decision_at.is_finite() { candidate.decision_at } else { f64::NEG_INFINITY };
            Some((ReplayPriority { correlation_id: candidate.correlation_id, surprise, learning_progress, priority }, recency))
        })
        .collect();
    ranked.sort_by(|(a, at_a), (b, at_b)| b.priority.total_cmp(&a.priority).then(at_b.total_cmp(at_a)).then(a.correlation_id.cmp(&b.correlation_id)));
    ranked.truncate(limit.min(MAX_SWR_REPLAY));
    ranked.into_iter().map(|(priority, _)| priority).collect()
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
            walk_weight: _walk_weight,
            via_noise: true,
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
    brain: Arc<crate::api::BrainState>,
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
            let energy = self_model.lock().await.energy;
            let report = dream_with_sandbox(&pool, &self_model, &motor_gate, DreamConfig::default(), brain.sandbox_enabled()).await;
            let mut sm = self_model.lock().await;
            if sm.mode == core::CognitiveMode::Autonomous {
                selection_observe(&mut sm, &report);
                crate::metacog::select_biases(&mut sm);
                crate::metacog::trial_pending_rules(&mut sm);
                crate::metacog::check_rule_regression(&mut sm);
            }
            drop(sm);
            if !brain.sandbox_enabled() && energy < 0.3 && core::opt_in(std::env::var("RGW_ENABLE_AUTO_PRUNE").ok().as_deref())
                && self_model.lock().await.mode == core::CognitiveMode::Autonomous
                && let Err(error) = db::prune_nodes(&pool, 0.1, 7).await
            {
                tracing::warn!(%error, "sleep node decay skipped");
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

    fn conn(source: i32, target: i32, src: &str, tgt: &str, weight: f32) -> DreamConnection {
        DreamConnection { source_node: source, target_node: target, source_domain: src.into(), target_domain: tgt.into(), walk_weight: weight, via_noise: true }
    }

    #[test]
    fn shortcuts_join_distant_cross_domain_nodes_never_a_hop_the_walk_took() {
        // The walk hopped 20 -> 30 across domains: that edge exists. The
        // shortcut is the pair two hops apart.
        let c = long_range_shortcuts(&[10, 20, 30, 40], &doms(&["a", "b", "b"]), &[0.2, 0.4, 0.6], "");
        assert_eq!(pairs(&c), vec![(20, 40, "a".into(), "b".into())]);
        assert!((c[0].walk_weight - 0.5).abs() < 1e-6, "strength is the mean weight of the hops in between");

        // With a known seed domain the seed anchors shortcuts too: of 10 -> 30
        // (0.3) and 10 -> 40 (0.4) the stronger path stands for the pair.
        let c = long_range_shortcuts(&[10, 20, 30, 40], &doms(&["a", "b", "b"]), &[0.2, 0.4, 0.6], "s");
        assert_eq!(pairs(&c), vec![(10, 40, "s".into(), "b".into()), (20, 40, "a".into(), "b".into())]);
        // Equal strength: the pair further apart.
        let c = long_range_shortcuts(&[10, 20, 30, 40], &doms(&["s", "b", "b"]), &[0.5, 0.5, 0.5], "s");
        assert_eq!(pairs(&c), vec![(10, 40, "s".into(), "b".into())]);

        // Nothing two hops apart, an unknown domain, one domain, a walk that
        // returns to where it was: no shortcut.
        assert!(long_range_shortcuts(&[7], &[], &[], "a").is_empty());
        assert!(long_range_shortcuts(&[1, 2], &doms(&["b"]), &[0.5], "a").is_empty());
        assert!(long_range_shortcuts(&[1, 2, 3, 4], &doms(&["a", "", "a"]), &[0.5; 3], "").is_empty());
        assert!(long_range_shortcuts(&[1, 2, 3, 4], &doms(&["a", "a", "a"]), &[0.5; 3], "a").is_empty());
        assert!(long_range_shortcuts(&[1, 2, 1], &doms(&["b", "a"]), &[0.5; 2], "a").is_empty(), "a node is not a shortcut to itself");
        // 1 -> 2 -> 3 -> 2: the walk crossed 2 <-> 3 in one hop, so 2..3 is not proposed again.
        let back = long_range_shortcuts(&[1, 2, 3, 2], &doms(&["a", "b", "a"]), &[0.5; 3], "");
        assert!(back.is_empty(), "{:?}", pairs(&back));
        // The seed's own first hop is an existing edge as well.
        let seeded = long_range_shortcuts(&[1, 2, 3, 2, 1], &doms(&["b", "b", "b", "a"]), &[0.5; 4], "a");
        assert!(seeded.iter().all(|c| (c.source_node.min(c.target_node), c.source_node.max(c.target_node)) != (1, 2)), "{:?}", pairs(&seeded));
        assert!(long_range_shortcuts(&[9, 1, 2, 3, 1], &doms(&["", "b", "b", "a"]), &[0.5; 4], "")
            .iter().all(|c| (c.source_node, c.target_node) != (2, 1)));
        assert!(long_range_shortcuts(&[1, 2, 3], &doms(&["a", "b"]), &[f32::MAX; 2], "a")[0].walk_weight.is_finite());
        // Missing hop weights still give a shortcut, with no strength to speak of.
        assert_eq!(long_range_shortcuts(&[1, 2, 3], &doms(&["a", "b"]), &[], "s")[0].walk_weight, 0.0);
    }

    #[test]
    fn shortcuts_are_always_distant_distinct_and_cross_domain() {
        let names = ["x", "y", "z", ""];
        for salt in 0..200usize {
            let len = 2 + salt % 8;
            let path: Vec<i32> = (0..len).map(|i| ((salt * 7 + i * (3 + salt % 5)) % 6) as i32).collect();
            let domains: Vec<String> = (1..len).map(|i| names[(salt + i * (1 + salt % 3)) % 4].to_string()).collect();
            let weights: Vec<f32> = (1..len).map(|i| ((salt + i) % 10) as f32 / 10.0).collect();
            let seed_domain = names[salt % 4];
            let domain_of = |at: usize| if at == 0 { seed_domain } else { domains[at - 1].as_str() };
            let found = long_range_shortcuts(&path, &domains, &weights, seed_domain);
            let mut seen_pairs = std::collections::HashSet::new();
            for c in &found {
                assert_ne!(c.source_node, c.target_node);
                assert!(!c.source_domain.is_empty() && !c.target_domain.is_empty() && c.source_domain != c.target_domain);
                assert!(c.walk_weight.is_finite() && c.walk_weight >= 0.0);
                assert!(seen_pairs.insert((c.source_domain.clone(), c.target_domain.clone())), "one vote per domain pair per walk");
                // Some two positions at least two hops apart carry exactly this pair and these domains.
                assert!((0..len).any(|i| (i + 2..len).any(|k| path[i] == c.source_node
                    && path[k] == c.target_node
                    && domain_of(i) == c.source_domain
                    && domain_of(k) == c.target_domain)));
                // And no cross-domain hop of the walk joins them.
                assert!(!cross_domain_connections(&path, &domains, 0.0).iter().any(|hop| {
                    (hop.source_node, hop.target_node) == (c.source_node, c.target_node) || (hop.target_node, hop.source_node) == (c.source_node, c.target_node)
                }), "salt {salt}: {:?}", pairs(&found));
            }
        }
    }

    #[test]
    fn the_strongest_connection_stands_for_a_domain_pair_and_selection_is_ordered() {
        let knowledge: std::collections::HashSet<String> = ["facts".to_string()].into_iter().collect();
        let connections = vec![
            conn(9, 8, "a", "b", 0.1), // first seen, weakest
            conn(5, 6, "a", "b", 0.7),
            conn(1, 2, "a", "b", 0.7), // as strong: lower node ids
            conn(3, 4, "c", "d", 0.9),
            conn(3, 4, "c", "d", 0.9),
            conn(7, 8, "facts", "z", 0.2),
            conn(1, 9, "m", "n", 0.5),
        ];
        // 20 walks: 3 votes -> 1.0 (capped), 2 -> 1.0, 1 -> 0.5 (+0.25 when anchored in knowledge).
        let kept = select_shortcuts(&connections, 20, &knowledge, 0.6, 10);
        let summary: Vec<_> = kept.iter().map(|k| (k.connection.source_node, k.connection.target_node, k.votes, k.coherence)).collect();
        assert_eq!(summary, [(1, 2, 3, 1.0), (3, 4, 2, 1.0), (7, 8, 1, 0.75)]);
        assert!(kept.iter().all(|k| k.connection.source_domain != "m"), "one vote without an anchor is below the threshold");
        // Bounded, and the same whatever order the walks reported in.
        let mut reversed = connections.clone();
        reversed.reverse();
        let again = select_shortcuts(&reversed, 20, &knowledge, 0.6, 10);
        assert_eq!(again.iter().map(|k| (k.connection.source_node, k.connection.target_node)).collect::<Vec<_>>(), [(1, 2), (3, 4), (7, 8)]);
        assert_eq!(select_shortcuts(&connections, 20, &knowledge, 0.6, 2).len(), 2);
        assert!(select_shortcuts(&connections, 20, &knowledge, 0.6, 0).is_empty() && select_shortcuts(&[], 0, &knowledge, 0.0, 5).is_empty());
    }

    #[test]
    fn dream_candidates_are_staged_as_hypothetical_sandbox_edges() {
        use crate::reasoning::TemporalEpoch;
        use crate::sandbox::{DREAM_SHORTCUT_RELATION, SandboxGraph, SandboxOrigin, SandboxStatus};
        let kept = vec![
            KeptShortcut { connection: conn(1, 2, "a", "b", 0.4), coherence: 0.8, votes: 4 },
            KeptShortcut { connection: conn(3, 4, "c", "d", 0.9), coherence: 7.0, votes: 9 },
        ];
        let candidates = dream_candidates(&kept);
        assert!(candidates.iter().all(|c| c.origin == SandboxOrigin::Dream && c.relation == DREAM_SHORTCUT_RELATION && c.prediction_error.is_none()));
        assert_eq!(candidates[1].coherence, 1.0, "coherence is clamped to what the sandbox accepts");

        let mut sandbox = SandboxGraph::new();
        assert_eq!(stage_dream_candidates(&mut sandbox, candidates.clone(), 100.0), 2);
        assert!(sandbox.edges().iter().all(|e| e.epoch == TemporalEpoch::Hypothetical && e.status == SandboxStatus::Staged && e.origin == SandboxOrigin::Dream));
        assert_eq!(sandbox.edges().iter().map(|e| (e.source_node, e.target_node)).collect::<Vec<_>>(), [(1, 2), (3, 4)]);
        // The same dream again adds nothing; another origin is not a dream.
        assert_eq!(stage_dream_candidates(&mut sandbox, candidates.clone(), 200.0), 2);
        assert_eq!(sandbox.edges().len(), 2);
        let mut foreign = candidates;
        foreign[0].origin = SandboxOrigin::Hypothesis;
        foreign[1].source_node = foreign[1].target_node;
        assert_eq!(stage_dream_candidates(&mut sandbox, foreign, 300.0), 0, "a refused candidate is skipped, not written elsewhere");
        assert_eq!(sandbox.edges().len(), 2);
    }

    #[test]
    fn slow_wave_downscaling_fades_stale_edges_toward_a_floor_and_deletes_nothing() {
        // Reinforced: untouched. Stale: a step toward the floor.
        assert_eq!(synaptic_homeostasis_weight(0.8, true, SWS_DOWNSCALE_RATE), 0.8);
        let once = synaptic_homeostasis_weight(0.8, false, SWS_DOWNSCALE_RATE);
        assert!((once - (MIN_WEIGHT_FLOOR + 0.75 * 0.95)).abs() < 1e-6);
        // Many nights: monotone, order-preserving, and never below the floor.
        let (mut strong, mut weak) = (0.9f32, 0.3f32);
        for _ in 0..2000 {
            let (s, w) = (synaptic_homeostasis_weight(strong, false, SWS_DOWNSCALE_RATE), synaptic_homeostasis_weight(weak, false, SWS_DOWNSCALE_RATE));
            assert!(s <= strong && w <= weak && s >= w && w >= MIN_WEIGHT_FLOOR);
            (strong, weak) = (s, w);
        }
        assert!(strong >= MIN_WEIGHT_FLOOR && strong - MIN_WEIGHT_FLOOR < 1e-3 && strong > 0.0);
        // Sub-floor inputs become the floor; garbage becomes the floor; the rate is bounded.
        for (weight, rate, expected) in [
            (MIN_WEIGHT_FLOOR, 0.5, MIN_WEIGHT_FLOOR),
            (0.01, 0.5, MIN_WEIGHT_FLOOR),
            (-3.0, 0.5, MIN_WEIGHT_FLOOR),
            (f32::NAN, 0.5, MIN_WEIGHT_FLOOR),
            (f32::INFINITY, 0.5, MIN_WEIGHT_FLOOR),
            (0.85, f32::NAN, 0.85),
            (0.85, -1.0, 0.85),
            (0.85, 99.0, MIN_WEIGHT_FLOOR + 0.8 * (1.0 - MAX_SWS_DOWNSCALE_RATE)),
        ] {
            let out = synaptic_homeostasis_weight(weight, false, rate);
            assert!((out - expected).abs() < 1e-6 && out.is_finite(), "{weight} {rate} -> {out}");
        }

        let edges = [
            SleepEdge { id: 1, weight: 0.8, reinforced: false },
            SleepEdge { id: 2, weight: 0.8, reinforced: true },
            SleepEdge { id: 3, weight: MIN_WEIGHT_FLOOR, reinforced: false },
            SleepEdge { id: 4, weight: 0.2, reinforced: false },
            SleepEdge { id: 5, weight: f32::NAN, reinforced: false },
        ];
        let deltas = downscale_stale_weights(&edges, SWS_DOWNSCALE_RATE);
        assert_eq!(deltas.iter().map(|(id, _)| *id).collect::<Vec<_>>(), [1, 4], "only stale edges above the floor change");
        for (id, delta) in &deltas {
            let before = edges.iter().find(|e| e.id == *id).unwrap().weight;
            assert!(*delta < 0.0 && before + delta >= MIN_WEIGHT_FLOOR, "no edge is driven to zero, none is removed");
        }
        assert_eq!(deltas, downscale_stale_weights(&edges, SWS_DOWNSCALE_RATE), "deterministic");
        assert!(downscale_stale_weights(&edges, 0.0).is_empty() && downscale_stale_weights(&[], 0.5).is_empty());
    }

    #[test]
    fn swr_replay_ranks_by_surprise_and_learning_progress_not_by_noise() {
        let candidate = |id: u128, at: f64, error: Option<f32>, baseline: Option<f32>, surprise: Option<f32>| ReplayCandidate {
            correlation_id: uuid::Uuid::from_u128(id),
            decision_at: at,
            prediction_error: error,
            baseline_error: baseline,
            surprise,
        };
        let candidates = vec![
            candidate(1, 10.0, Some(0.2), Some(1.2), Some(0.9)), // surprising and learned from
            candidate(2, 20.0, Some(0.2), Some(0.2), Some(0.9)), // surprising, no better than baseline
            candidate(3, 30.0, Some(5.0), Some(5.0), Some(0.1)), // large error, calm, nothing learned: noise
            candidate(4, 40.0, None, Some(1.0), Some(1.0)),      // unresolved: nothing to replay
            candidate(5, 50.0, Some(0.5), Some(1.5), None),      // no calibrated surprise: the error stands in
            candidate(6, 60.0, Some(f32::NAN), None, None),
            candidate(7, 15.0, Some(0.2), Some(0.2), Some(0.9)), // ties with 2, older
        ];
        let ranked = prioritize_swr_replay(&candidates, 10);
        let ids: Vec<u128> = ranked.iter().map(|r| r.correlation_id.as_u128()).collect();
        assert_eq!(ids, [1, 2, 7, 5, 3]);
        assert!((ranked[0].priority - 0.5 * (0.9 + 0.5)).abs() < 1e-6 && ranked[0].learning_progress == 0.5);
        assert_eq!((ranked[1].learning_progress, ranked[4].learning_progress), (0.0, 0.0));
        assert!((ranked[3].surprise - 0.5 / 1.5).abs() < 1e-6);
        assert!(ranked.iter().all(|r| r.priority.is_finite() && (0.0..=1.0).contains(&r.priority)));
        assert!(ranked.windows(2).all(|w| w[0].priority >= w[1].priority));
        assert_eq!(prioritize_swr_replay(&candidates, 2).len(), 2);
        assert!(prioritize_swr_replay(&candidates, 0).is_empty() && prioritize_swr_replay(&[], 5).is_empty());
        let many: Vec<_> = (0..200).map(|i| candidate(i, i as f64, Some(0.5), None, Some(0.5))).collect();
        let capped = prioritize_swr_replay(&many, usize::MAX);
        assert_eq!((capped.len(), capped[0].correlation_id.as_u128()), (MAX_SWR_REPLAY, 199), "bounded, most recent first on a tie");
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
            weights_downscaled: 0,
            swr_replay_candidates: 0,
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
