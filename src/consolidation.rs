//! Wake outcome eligibility and the mutation plan derived from a verified callback.

use std::{
    collections::{BTreeSet, HashSet, VecDeque},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    branching::Session,
    core::{MistakeLesson, SelfModel},
};

const TRACE_TTL: Duration = Duration::from_secs(2 * 60 * 60);
const TRACE_CAPACITY: usize = 1024;
const LESSON_TTL: f64 = 72.0 * 60.0 * 60.0;

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ErrorKind {
    TemporalPlaceBleed,
    WrongEta,
    UnsupportedClaim,
    ClicheLoop,
    OperatorReject,
}

#[derive(Clone, Debug)]
pub(crate) struct EligibilityTrace {
    id: Uuid,
    created: Instant,
    eligible: bool,
    generation: u64,
    hops: Vec<crate::branching::Hop>,
    bridges: Vec<(i32, i32)>,
    residues: Vec<(Vec<i32>, f64)>,
    seeds: BTreeSet<i32>,
}

#[derive(Debug, Default)]
pub(crate) struct TraceRing {
    entries: VecDeque<EligibilityTrace>,
    noop_entries: VecDeque<(Uuid, Instant)>,
}

impl TraceRing {
    pub fn register(
        &mut self,
        id: Uuid,
        session: &Session,
        residues: &[crate::core::DreamResidue],
        refractory: &HashSet<i32>,
        surfaced: &HashSet<i32>,
    ) {
        let created = Instant::now();
        self.entries
            .retain(|trace| created.duration_since(trace.created) < TRACE_TTL);
        let mut hops = Vec::new();
        let mut bridges = BTreeSet::new();
        let allowed_node = |node: i32| {
            !session.collective.vetoed_nodes.contains(&node) && !refractory.contains(&node)
        };
        let seeds = session.trails.iter().flat_map(|trail| trail.result.segments())
            .filter_map(|segment| segment.first().copied()).filter(|&node| allowed_node(node)).collect();
        for hop in session.trails.iter().flat_map(|trail| &trail.hops) {
            if allowed_node(hop.from) && allowed_node(hop.to)
                && !session.collective.vetoed_edges.contains(&hop.edge_id)
                && hop.edge_type != "contradicts"
            {
                if hop.cross_domain && hop.grounded
                    && (surfaced.contains(&hop.from) || surfaced.contains(&hop.to))
                {
                    bridges.insert((hop.from.min(hop.to), hop.from.max(hop.to)));
                }
                hops.push(hop.clone());
            }
        }
        self.entries.push_back(EligibilityTrace {
            id,
            generation: session.pool_generation,
            seeds,
            hops,
            created,
            bridges: bridges.into_iter().collect(),
            eligible: true,
            residues: residues
                .iter()
                .map(|r| (r.node_ids.clone(), r.expires_at))
                .collect(),
        });
        if self.entries.len() > TRACE_CAPACITY {
            self.entries.pop_front();
        }
    }

    /// Keep acknowledgment IDs apart from live learning traces and their capacity.
    pub fn register_noop(&mut self, id: Uuid) {
        self.noop_entries.push_back((id, Instant::now()));
        if self.noop_entries.len() > TRACE_CAPACITY {
            self.noop_entries.pop_front();
        }
    }

    pub fn get(&self, id: Uuid) -> Option<EligibilityTrace> {
        if let Some(trace) = self.entries.iter().find(|trace| trace.id == id && trace.created.elapsed() < TRACE_TTL) {
            return Some(trace.clone());
        }
        let &(_, created) = self.noop_entries.iter().find(|&&(candidate, created)| candidate == id && created.elapsed() < TRACE_TTL)?;
        Some(EligibilityTrace {
            id, created, eligible: false, generation: 0,
            hops: Vec::new(), bridges: Vec::new(), residues: Vec::new(), seeds: BTreeSet::new(),
        })
    }

}

#[derive(Serialize)]
pub(crate) struct WakeFeedback {
    pub persona: String,
    pub success: bool,
    pub outcome: String,
    pub edge_ids: Vec<i32>,
    pub bridges: Vec<(i32, i32)>,
    pub lesson: Option<MistakeLesson>,
}

impl EligibilityTrace {
    pub fn feedback(
        &self,
        success: bool,
        outcome: String,
        kind: Option<ErrorKind>,
        offending: &[i32],
        now: f64,
    ) -> WakeFeedback {
        let targeted: Vec<_> = self
            .hops
            .iter()
            .filter(|hop| {
                success || if offending.is_empty() {
                    hop.cross_domain || hop.edge_type == "analogous_to"
                } else {
                    offending.contains(&hop.to) || offending.contains(&hop.from)
                }
            })
            .collect();
        let residue_nodes = self.residues.iter()
            .flat_map(|(ids, _)| ids.iter().copied());
        let node_ids = targeted
            .iter()
            .flat_map(|hop| [hop.from, hop.to])
            .chain(self.seeds.iter().copied())
            .chain(residue_nodes)
            .filter(|node| offending.contains(node))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let domains = targeted
            .iter()
            .map(|hop| hop.domain.clone())
            .filter(|domain| !domain.is_empty())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        WakeFeedback {
            persona: crate::core::persona_id(),
            success,
            outcome,
            edge_ids: targeted
                .iter()
                .map(|hop| hop.edge_id)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            bridges: if success {
                self.bridges.clone()
            } else {
                Vec::new()
            },
            lesson: kind.map(|kind| MistakeLesson {
                node_ids,
                domains,
                error_kind: serde_json::to_value(kind)
                    .ok()
                    .and_then(|kind| kind.as_str().map(str::to_owned))
                    .unwrap_or_default(),
                expires_at: now + LESSON_TTL,
            }),
        }
    }

    pub fn eligible(&self) -> bool {
        self.eligible
    }

    pub fn apply(&self, feedback: WakeFeedback, model: &mut SelfModel, now: f64) {
        if model.mode != crate::core::CognitiveMode::Autonomous || !self.eligible {
            return;
        }
        if feedback.success {
            model.apply_affective_event(0.70, -0.08, 0.60, now);
        } else {
            model.apply_affective_event(-0.75, 0.14, 0.70, now);
            if model.pool_generation == self.generation {
                let profiles: BTreeSet<_> = self.hops.iter()
                    .filter(|hop| feedback.edge_ids.contains(&hop.edge_id))
                    .filter_map(|hop| hop.profile)
                    .collect();
                for index in profiles {
                    if let Some(bias) = model.learned_biases.get_mut(index) {
                        bias.scorecard.mistake_penalty = (bias.scorecard.mistake_penalty + 0.06).min(0.60);
                        bias.scorecard.fitness -= 0.06;
                    }
                }
            }
        }
        model.prune_consolidation_memory(now);
        if let Some(lesson) = feedback.lesson {
            model.mistake_lessons.push(lesson);
            if model.mistake_lessons.len() > 256 {
                model.mistake_lessons.remove(0);
            }
        }
        if !feedback.success || feedback.outcome.starts_with("published:") {
            model.dream_residues.retain(|residue| {
                !self.residues.iter().any(|(ids, expires_at)| {
                    residue.node_ids == *ids && residue.expires_at == *expires_at
                })
            });
        }
    }
}

pub(crate) struct WalkCallback {
    pub id: Uuid,
    pub success: bool,
    pub outcome: String,
    pub error_kind: Option<ErrorKind>,
    pub offending: Vec<i32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eligibility_ring_expires_traces_after_two_hours() {
        let mut ring = TraceRing::default();
        let id = Uuid::from_u128(1);
        let session = Session {
            pool_generation: 0,
            trails: Vec::new(),
            collective: crate::graph::WalkerCollective::new(),
        };
        ring.register(id, &session, &[], &HashSet::new(), &HashSet::new());
        let noop = Uuid::from_u128(2);
        ring.register_noop(noop);
        assert!(ring.get(id).is_some());
        assert!(!ring.get(noop).unwrap().eligible());
        ring.entries[0].created = Instant::now() - TRACE_TTL;
        ring.noop_entries[0].1 = Instant::now() - TRACE_TTL;
        assert!(ring.get(noop).is_none());
        assert!(ring.get(id).is_none());
    }

    #[test]
    fn compliant_acknowledgments_cannot_displace_live_traces() {
        let mut ring = TraceRing::default();
        let id = Uuid::from_u128(1);
        let session = Session {
            pool_generation: 0,
            trails: Vec::new(),
            collective: crate::graph::WalkerCollective::new(),
        };
        ring.register(id, &session, &[], &HashSet::new(), &HashSet::new());
        ring.register_noop(id);
        assert!(ring.get(id).unwrap().eligible());
        for id in 2..=(TRACE_CAPACITY as u128 + 1) {
            ring.register_noop(Uuid::from_u128(id));
        }
        assert_eq!(ring.noop_entries.len(), TRACE_CAPACITY);
        assert!(ring.get(id).unwrap().eligible());
    }
}
