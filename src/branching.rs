//! Bounded, round-robin traversal for autonomous wake and REM sessions.

use std::collections::{BTreeMap, HashSet, VecDeque};

use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::{
    core::{self, CognitiveMode, SelfModel, Signal},
    db::MemoryEdge,
    edge_cache::EdgeCache,
    graph::{BridgeBeacon, WalkerBias, WalkerCollective, WalkerResult},
    seeding::SeedPlan,
};

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Phase {
    Wake,
    Rem { noise: f32 },
}

impl Phase {
    pub fn limits(self) -> (usize, usize, u8) {
        match self {
            Self::Wake => (12, 48, 2),
            Self::Rem { .. } => (128, 600, 3),
        }
    }

    pub fn lazy_loads(self) -> usize {
        match self {
            Self::Wake => 12,
            Self::Rem { .. } => 64,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Hop {
    pub edge_id: i32,
    pub from: i32,
    pub to: i32,
    pub domain: String,
    pub cross_domain: bool,
    pub grounded: bool,
    pub edge_type: String,
    pub profile: Option<usize>,
}

pub(crate) struct Trail {
    pub root_lineage_id: usize,
    pub hops: Vec<Hop>,
    pub result: WalkerResult,
    pub model: SelfModel,
}

pub(crate) struct Session {
    pub pool_generation: u64,
    pub trails: Vec<Trail>,
    pub collective: WalkerCollective,
}

impl Session {
    pub fn grounded_consensus_edges(&self, refractory: &HashSet<i32>) -> Vec<i32> {
        let mut support: BTreeMap<i32, HashSet<usize>> = BTreeMap::new();
        for trail in &self.trails {
            for hop in &trail.hops {
                if hop.grounded
                    && !refractory.contains(&hop.from)
                    && !refractory.contains(&hop.to)
                    && !self.collective.vetoed_edges.contains(&hop.edge_id)
                    && !self.collective.vetoed_nodes.contains(&hop.from)
                    && !self.collective.vetoed_nodes.contains(&hop.to)
                {
                    support
                        .entry(hop.edge_id)
                        .or_default()
                        .insert(trail.root_lineage_id);
                }
            }
        }
        support
            .into_iter()
            .filter_map(|(id, roots)| (roots.len() >= 2).then_some(id))
            .collect()
    }
}

struct Scout {
    id: usize,
    root_lineage_id: usize,
    generation: u8,
    seed: u64,
    rng: StdRng,
    profile: Option<usize>,
    champion_profile: Option<usize>,
    remaining: usize,
    first_step_reserved: bool,
    step: usize,
    domain: String,
    hops: Vec<Hop>,
    result: WalkerResult,
    model: SelfModel,
}

impl Scout {
    fn new(
        id: usize,
        start: (i32, WalkerBias, Option<usize>),
        seed: u64,
        remaining: usize,
        domain: String,
        model: &SelfModel,
    ) -> Self {
        let (node, bias, profile) = start;
        Self {
            id,
            root_lineage_id: id,
            generation: 0,
            seed,
            rng: StdRng::seed_from_u64(seed),
            profile,
            champion_profile: profile,
            remaining,
            first_step_reserved: false,
            step: 0,
            domain,
            hops: Vec::new(),
            model: model.clone(),
            result: WalkerResult {
                bias,
                path: vec![node],
                domains_visited: Vec::new(),
                domain_counts: Default::default(),
                edge_types_used: Vec::new(),
                total_weight: 0.0,
                surprises: 0,
                dead_ends: 0,
                edges_traversed: Vec::new(),
                depths: vec![0],
                segment_starts: vec![0],
                step_stats: Default::default(),
            },
        }
    }

    fn restart(
        &mut self,
        plan: &crate::seeding::SeedPlan,
        cache: &EdgeCache,
        collective: &mut WalkerCollective,
        refractory: &HashSet<i32>,
    ) -> bool {
        let Some(node) = crate::walker::restart_at_seed(&mut self.result, plan, &mut self.rng, refractory) else {
            return false;
        };
        let domain = cache.get_domain(node).unwrap_or_default();
        collective.transition(&self.domain, &domain);
        collective.arrive(node, self.root_lineage_id);
        self.domain = domain;
        true
    }

    fn finish(self, collective: &mut WalkerCollective) -> Trail {
        collective.transition(&self.domain, "");
        Trail {
            root_lineage_id: self.root_lineage_id,
            hops: self.hops,
            result: self.result,
            model: self.model,
        }
    }
}

pub(crate) fn child_seed(parent: u64, step: usize, slot: usize) -> u64 {
    crate::walker::walker_rng_seed(crate::walker::walker_rng_seed(parent, step), slot)
}

fn destination(edge: &MemoryEdge, current: i32) -> i32 {
    if edge.source_id == current {
        edge.target_id
    } else {
        edge.source_id
    }
}

pub(crate) fn temporal_conflict(
    edge: &MemoryEdge,
    from: Option<&crate::db::GraphNode>,
    to: &crate::db::GraphNode,
) -> bool {
    edge.edge_type == "happened_before"
        && from
            .and_then(|node| node.occurred_at())
            .zip(to.occurred_at())
            .is_some_and(|(a, b)| {
                if to.id == edge.target_id {
                    a > b
                } else {
                    a < b
                }
            })
}

pub(crate) async fn traverse(
    cache: &EdgeCache,
    roots: &[(i32, WalkerBias, Option<usize>)],
    steps: usize,
    base: &SelfModel,
    phase: Phase,
    base_seed: u64,
    plan: Option<&SeedPlan>,
) -> Result<Session, sqlx::Error> {
    let (max_walkers, max_steps, max_generation) = phase.limits();
    let mut collective = WalkerCollective::new();
    let mut queue = VecDeque::new();
    let mut finished = BTreeMap::new();
    let refractory_nodes = base.refractory_nodes(core::now());
    for (id, &start) in roots.iter().take(max_walkers).enumerate() {
        let node = start.0;
        if refractory_nodes.contains(&node) {
            continue;
        }
        let domain = cache.get_domain(node).unwrap_or_default();
        collective.transition("", &domain);
        collective.arrive(node, id);
        queue.push_back(Scout::new(
            id,
            start,
            crate::walker::walker_rng_seed(base_seed, id),
            steps,
            domain,
            base,
        ));
    }
    let root_count = roots.len().min(max_walkers);
    let mut next_id = root_count;
    let mut spawned_nodes = HashSet::new();
    let mut budget = max_steps;
    let now = chrono::Utc::now();


    while let Some(mut scout) = queue.pop_front() {
        if scout.remaining == 0 || (budget == 0 && !scout.first_step_reserved) {
            finished.insert(scout.id, scout.finish(&mut collective));
            continue;
        }
        scout.remaining -= 1;
        scout.step += 1;
        if !std::mem::take(&mut scout.first_step_reserved) {
            budget -= 1;
        }
        let current = *scout.result.path.last().expect("scout has a start node");
        let root_plan = plan.filter(|_| scout.generation == 0 && scout.remaining > 0);
        if let Some(plan) = root_plan
            && scout.step > 1
            && scout.rng.random::<f32>() < crate::seeding::RESTART_PROB
            && scout.restart(plan, cache, &mut collective, &refractory_nodes)
        {
            queue.push_back(scout);
            continue;
        }
        let loaded = !refractory_nodes.contains(&current) && cache.load_lazy(current).await?;
        let edges = if loaded { cache.try_get(current) } else { Vec::new() };
        if edges.is_empty() {
            if loaded {
                collective.dead_end_nodes.insert(current);
                scout.result.dead_ends += 1;
                if phase == Phase::Wake {
                    crate::walker::record_dead_end(&mut scout.model, current, &scout.domain);
                }
            } else {
                scout.result.step_stats.cache_miss_stops += 1;
            }
            if root_plan.is_some_and(|plan| scout.restart(plan, cache, &mut collective, &refractory_nodes)) {
                queue.push_back(scout);
            } else {
                finished.insert(scout.id, scout.finish(&mut collective));
            }
            continue;
        }

        let emotion = &scout.model.emotional_state();
        let wm_domains = scout.model.working_memory.iter().map(|slot| slot.domain.clone()).collect();
        let bias = scout.result.bias;
        let learned = scout.profile.and_then(|idx| base.learned_biases.get(idx));
        let mut scores = Vec::with_capacity(edges.len());
        let heaviest = edges.iter().map(|edge| edge.weight).fold(0.0, f32::max);
        scout.result.step_stats.steps += 1;
        scout.result.step_stats.branching_sum += edges
            .iter()
            .filter(|edge| edge.weight >= (heaviest - 0.1).max(0.0))
            .count() as u32;

        let from = cache.node(current);
        for edge in &edges {
            let node = destination(edge, current);
            if refractory_nodes.contains(&node) {
                scores.push((edge.edge_type.as_str(), 0.0));
                continue;
            }
            let Some(to) = cache.node(node) else {
                scores.push((edge.edge_type.as_str(), 0.0));
                continue;
            };
            if phase == Phase::Wake
                && bias == WalkerBias::Contrarian
                && (edge.edge_type == "contradicts"
                    || temporal_conflict(edge, from.as_ref(), &to))
            {
                collective.vetoed_edges.insert(edge.id);
            }
            let model = &scout.model;
            let mut score = if matches!(phase, Phase::Rem { .. }) || model.mode == CognitiveMode::Compliant {
                let base_weight = if bias == WalkerBias::Random {
                    1.0
                } else {
                    bias.score_edge_compliant(&edge.edge_type, edge.weight, edge.traversal_count)
                };
                base_weight * collective.multiplier(node, &to.domain)
            } else if let Some(learned) = learned {
                let context = crate::graph::ScoreContext {
                    wounds: &model.wounds,
                    competencies: &model.competencies,
                    beliefs: &model.beliefs,
                    wm_domains: &wm_domains,
                };
                learned.score_edge(
                    &edge.edge_type,
                    edge.weight,
                    edge.emotional_charge,
                    edge.traversal_count,
                    emotion,
                    Some(&collective),
                    node,
                    &to.domain,
                    &scout.domain,
                    model.active_goal_domain.as_deref(),
                    model.active_goal_strength,
                    Some(&model.audience_model),
                    model.active_audience_id.as_deref(),
                    Some(&context),
                )
            } else if bias == WalkerBias::Random {
                scout.rng.random::<f32>() * collective.multiplier(node, &to.domain)
            } else {
                bias.score_edge_with_context(
                    &edge.edge_type,
                    edge.weight,
                    edge.emotional_charge,
                    edge.traversal_count,
                    emotion,
                    Some(&collective),
                    node,
                    &to.domain,
                    &model.beliefs,
                    &model.wounds,
                    &model.competencies,
                    &wm_domains,
                    model.active_goal_domain.as_deref(),
                    model.active_goal_strength,
                    Some(&model.audience_model),
                    model.active_audience_id.as_deref(),
                )
            };
            if cache.inhibition {
                let competition = collective.visited_nodes.get(&node).copied().unwrap_or(0) as f32;
                score *= 1.0 - crate::walker::lateral_inhibition_penalty(&edge.edge_type, competition);
            }
            if let Some(weight) = cache.salience(node) {
                score *= weight;
            }
            score *= collective.beacon_multiplier(node, scout.root_lineage_id);
            if collective.vetoed_edges.contains(&edge.id)
                && !collective.vetoed_nodes.contains(&node)
            {
                score *= 0.1;
            }
            if let Phase::Rem { noise } = phase {
                score *= 1.0 + noise * (2.0 * scout.rng.random::<f32>() - 1.0);
                if edge.weight < 0.30 {
                    score *= 2.0;
                }
            }
            scores.push((edge.edge_type.as_str(), score));
        }
        if plan.is_some() {
            crate::walker::fan_divide(&mut scores);
        }
        let total: f32 = scores.iter().map(|(_, score)| score).sum();
        let mut draw = scout.rng.random::<f32>() * total;
        let Some(edge) = edges.iter().zip(scores).find_map(|(edge, (_, score))| {
            draw -= score;
            (score > 0.0 && draw <= 0.0).then_some(edge)
        }) else {
            scout.result.dead_ends += 1;
            collective.dead_end_nodes.insert(current);
            if phase == Phase::Wake {
                crate::walker::record_dead_end(&mut scout.model, current, &scout.domain);
            }
            if root_plan.is_some_and(|plan| scout.restart(plan, cache, &mut collective, &refractory_nodes)) {
                queue.push_back(scout);
            } else {
                finished.insert(scout.id, scout.finish(&mut collective));
            }
            continue;
        };
        let node = destination(edge, current);
        let to = cache
            .node(node)
            .expect("only visible nodes receive a score");
        let cross_domain =
            !scout.domain.is_empty() && !to.domain.is_empty() && scout.domain != to.domain;
        let depth = scout
            .result
            .depths
            .last()
            .copied()
            .unwrap_or(0)
            .saturating_add(1);
        scout.result.path.push(node);
        scout.result.depths.push(depth);
        scout.result.edges_traversed.push(edge.id);
        scout.result.edge_types_used.push(edge.edge_type.clone());
        scout.result.total_weight += edge.weight;
        scout.result.surprises += usize::from(cross_domain);
        if !to.domain.is_empty() {
            *scout.result.domain_counts.entry(to.domain.clone()).or_default() += 1;
            if !scout.result.domains_visited.contains(&to.domain) {
                scout.result.domains_visited.push(to.domain.clone());
            }
        }
        scout.hops.push(Hop {
            edge_id: edge.id,
            from: current,
            to: node,
            domain: to.domain.clone(),
            cross_domain,
            grounded: to.grounded() || from.as_ref().is_some_and(|node| node.grounded()),
            edge_type: edge.edge_type.clone(),
            profile: scout.champion_profile,
        });

        if cross_domain || edge.edge_type == "contradicts" {
            collective
                .beacons
                .entry(node)
                .or_insert_with(|| BridgeBeacon {
                    node_id: node,
                    from_domain: scout.domain.clone(),
                    to_domain: to.domain.clone(),
                    edge_type: edge.edge_type.clone(),
                    salience: edge.weight.max(edge.emotional_charge.abs()),
                    claims: HashSet::new(),
                    publisher: scout.root_lineage_id,
                });
        }
        collective.transition(&scout.domain, &to.domain);
        collective.arrive(node, scout.root_lineage_id);
        scout.domain = to.domain.clone();
        if phase == Phase::Wake && (!scout.domain.is_empty() || scout.model.mode == CognitiveMode::Autonomous) {
            let mut signal = Signal::new(
                if cross_domain { "surprise" } else { "walk_step" },
                &format!("{} → {} via {}", current, node, edge.edge_type),
            )
            .with_domain(&scout.domain)
            .with_intensity(if cross_domain { 0.6 } else { 0.2 });
            if scout.model.mode == CognitiveMode::Autonomous {
                crate::walker::add_reinstatement(&mut signal, &to, edge, depth, now);
            }
            core::process(signal, &mut scout.model);
        }

        let should_spawn = match phase {
            Phase::Wake => scout.generation == 0
                && matches!(bias, WalkerBias::Curiosity | WalkerBias::Experience)
                && (matches!(edge.edge_type.as_str(), "analogous_to" | "dream_residue" | "verified_bridge")
                    || (cross_domain && edge.weight >= 0.45)),
            Phase::Rem { .. } => to.access_count <= 2
                || to.age_days(now).is_some_and(|days| days > 30)
                || edge.emotional_charge.abs() >= 0.65,
        };
        if should_spawn
            && scout.remaining > 0
            && scout.generation < max_generation
            && !collective.vetoed_edges.contains(&edge.id)
            && !collective.vetoed_nodes.contains(&node)
            && !spawned_nodes.contains(&node)
        {
            let biases: &[_] = match phase {
                Phase::Wake => &[WalkerBias::Analytical, WalkerBias::Contrarian],
                Phase::Rem { .. } if child_seed(scout.seed, scout.step, 0).is_multiple_of(2) => {
                    &[WalkerBias::Curiosity]
                }
                Phase::Rem { .. } => &[WalkerBias::Random],
            };
            let child_steps = scout.remaining.div_ceil(2);
            let slots = if next_id + biases.len() <= max_walkers && budget >= biases.len() {
                spawned_nodes.insert(node);
                budget -= biases.len();
                biases
            } else {
                &[]
            };
            for (slot, &bias) in slots.iter().enumerate() {
                let mut child = Scout::new(
                    next_id,
                    (node, bias, None),
                    child_seed(scout.seed, scout.step, slot),
                    child_steps,
                    to.domain.clone(),
                    base,
                );
                child.generation = scout.generation + 1;
                child.root_lineage_id = scout.root_lineage_id;
                child.champion_profile = scout.champion_profile;
                child.result.depths[0] = depth;
                child.first_step_reserved = true;
                collective.transition("", &to.domain);
                queue.push_back(child);
                next_id += 1;
            }
        }
        if scout.remaining == 0 {
            finished.insert(scout.id, scout.finish(&mut collective));
        } else {
            queue.push_back(scout);
        }
    }
    Ok(Session {
        pool_generation: base.pool_generation,
        trails: finished.into_iter()
            .filter_map(|(id, trail)| (id < root_count || !trail.hops.is_empty()).then_some(trail))
            .collect(),
        collective,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn all_walkers_skip_refractory_nodes_and_contrarian_vetoes_only_the_edge() {
        let pool = sqlx::postgres::PgPoolOptions::new().connect_lazy("postgresql://localhost/test").unwrap();
        pool.close().await;
        let cache = EdgeCache::new(pool);
        for id in 1..=3 {
            cache.cache_test_node(crate::db::GraphNode {
                id, domain: "archive".into(), source_type: "manual".into(), occurred_at: String::new(),
                access_count: 0, valence: 0.0, arousal: 0.25,
            });
        }
        for (id, target_id, edge_type) in [(1, 2, "related"), (2, 3, "contradicts"), (3, 3, "related")] {
            cache.cache_new_edge(&crate::db::MemoryEdge {
                id, source_id: 1, target_id, edge_type: edge_type.into(),
                weight: 1.0, emotional_charge: 0.0, traversal_count: 0,
            });
        }
        let mut model = SelfModel::new();
        model.mistake_lessons.push(crate::core::MistakeLesson {
            node_ids: vec![2], domains: Vec::new(), error_kind: "operator_reject".into(),
            expires_at: core::now() + 72.0 * 3600.0,
        });
        let roots = [(1, WalkerBias::Contrarian, None), (1, WalkerBias::Curiosity, None)];
        for phase in [Phase::Wake, Phase::Rem { noise: 0.0 }] {
            let session = traverse(&cache, &roots, 1, &model, phase, 42, None).await.unwrap();
            assert!(session.trails.iter().all(|trail| trail.result.path == [1, 3]));
            assert_eq!(session.trails.len(), 2);
            if phase == Phase::Wake {
                assert_eq!(session.collective.vetoed_edges, HashSet::from([2]));
                assert!(session.collective.vetoed_nodes.is_empty());
            }
        }
        let result = crate::walker::walk_single(
            &cache, 1, WalkerBias::Curiosity, &crate::graph::EmotionalState::default(), 1,
            &mut model, &std::sync::Arc::new(std::sync::Mutex::new(WalkerCollective::new())),
            None, &HashSet::new(), None, Some(42),
        );
        assert_eq!(result.path, [1, 3]);
    }

    #[test]
    fn outcome_feedback_penalizes_eligible_hops_and_preserves_fitness_statistics() {
        use crate::consolidation::{ErrorKind, TraceRing};

        let mut model = SelfModel::new();
        let mut scout = Scout::new(0, (1, WalkerBias::Curiosity, Some(0)), 0, 0, String::new(), &model);
        for (edge_id, from, to, edge_type, cross_domain) in [
            (1, 1, 2, "related", false),
            (2, 2, 3, "analogous_to", false),
            (3, 3, 4, "related", true),
            (4, 4, 5, "contradicts", true),
            (5, 5, 6, "related", true),
            (6, 6, 7, "related", true),
        ] {
            scout.hops.push(Hop {
                edge_id, from, to, edge_type: edge_type.into(), cross_domain,
                profile: Some(0), domain: "example".into(), grounded: true,
            });
        }
        let mut collective = WalkerCollective::new();
        collective.vetoed_edges.insert(5);
        collective.vetoed_nodes.insert(7);
        let session = Session {
            pool_generation: model.pool_generation,
            trails: vec![scout.finish(&mut collective)],
            collective,
        };
        let mut ring = TraceRing::default();
        let id = uuid::Uuid::from_u128(2);
        ring.register(id, &session, &[], &HashSet::new(), &HashSet::from([3, 4]));
        let trace = ring.get(id).unwrap();
        let suppressed_id = uuid::Uuid::from_u128(3);
        ring.register(suppressed_id, &session, &[], &HashSet::from([2]), &HashSet::from([3, 4]));
        assert_eq!(ring.get(suppressed_id).unwrap().feedback(true, String::new(), None, &[], 100.0).edge_ids, vec![3]);
        let failure = |nodes: &[i32]| trace.feedback(false, String::new(), Some(ErrorKind::OperatorReject), nodes, 100.0);
        assert_eq!(trace.feedback(true, String::new(), None, &[], 100.0).edge_ids, vec![1, 2, 3]);
        let explicit = failure(&[1]);
        assert_eq!(explicit.edge_ids, vec![1]);
        assert_eq!(explicit.lesson.unwrap().node_ids, vec![1]);
        let cautious = failure(&[]);
        assert_eq!(cautious.edge_ids, vec![2, 3]);
        assert!(cautious.lesson.as_ref().unwrap().node_ids.is_empty());
        model.learned_biases[0].scorecard.fitness = 0.5;
        model.learned_biases[0].scorecard.fitness_mean = 0.4;
        trace.apply(cautious, &mut model, 100.0);
        assert!((model.learned_biases[0].scorecard.fitness - 0.44).abs() < 1e-6);
        let scorecard = &mut model.learned_biases[0].scorecard;
        assert_eq!(scorecard.fitness_mean, 0.4);
        assert_eq!(scorecard.mistake_penalty, 0.06);
        scorecard.record(0.0, 0.0, 0.0, 0.0, 0.0, &model.selection_weights);
        assert!((scorecard.mistake_penalty - 0.048).abs() < 1e-6);
        assert!((scorecard.fitness + 0.048).abs() < 1e-6);
        assert!((scorecard.fitness_mean + 0.048).abs() < 1e-6);
    }

    #[test]
    fn children_share_their_roots_consensus_vote() {
        let model = SelfModel::new();
        let hop = Hop {
            edge_id: 7,
            from: 1,
            to: 2,
            domain: "example".into(),
            cross_domain: true,
            grounded: true,
            edge_type: "related".into(),
            profile: None,
        };
        let trail = |id, lineage| {
            let mut scout = Scout::new(
                id,
                (1, WalkerBias::Curiosity, None),
                0,
                0,
                String::new(),
                &model,
            );
            scout.root_lineage_id = lineage;
            scout.hops.push(hop.clone());
            scout.finish(&mut WalkerCollective::new())
        };
        let mut session = Session {
            pool_generation: 0,
            collective: WalkerCollective::new(),
            trails: vec![trail(0, 0), trail(2, 0)],
        };
        assert!(session.grounded_consensus_edges(&HashSet::new()).is_empty());
        session.trails.push(trail(1, 1));
        assert_eq!(session.grounded_consensus_edges(&HashSet::new()), vec![7]);
        assert!(session.grounded_consensus_edges(&HashSet::from([1])).is_empty());
        assert!(session.grounded_consensus_edges(&HashSet::from([2])).is_empty());
        session.collective.vetoed_nodes.insert(2);
        assert!(session.grounded_consensus_edges(&HashSet::new()).is_empty());
    }
}
