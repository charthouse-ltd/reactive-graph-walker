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
/// A pinned trace (a published post or video) waits this long for late
/// platform outcomes such as retention, instead of [`TRACE_TTL`].
pub(crate) const PINNED_TRACE_TTL: Duration = Duration::from_secs(7 * 24 * 60 * 60);
/// Pinned traces are few and long-lived; the oldest pin is evicted first.
pub(crate) const MAX_PINNED_TRACES: usize = 256;
const LESSON_TTL: f64 = 72.0 * 60.0 * 60.0;

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ErrorKind {
    TemporalPlaceBleed,
    WrongEta,
    UnsupportedClaim,
    ClicheLoop,
    OperatorReject,
    /// The audience did not engage (for example a low engagement z-score).
    /// An honest low-engagement label, not a mistake: it changes no edge
    /// weight, bias or affect and leaves no refractory lesson.
    AudienceFlat,
}

impl ErrorKind {
    /// The wire name (`snake_case`, as serialized).
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::TemporalPlaceBleed => "temporal_place_bleed",
            Self::WrongEta => "wrong_eta",
            Self::UnsupportedClaim => "unsupported_claim",
            Self::ClicheLoop => "cliche_loop",
            Self::OperatorReject => "operator_reject",
            Self::AudienceFlat => "audience_flat",
        }
    }

    /// Whether this failure is a mistake the walk should be penalized for.
    pub(crate) fn penalizes(self) -> bool {
        match self {
            Self::TemporalPlaceBleed
            | Self::WrongEta
            | Self::UnsupportedClaim
            | Self::ClicheLoop
            | Self::OperatorReject => true,
            Self::AudienceFlat => false,
        }
    }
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
    /// Pinned traces with their expiry, oldest pin first.
    pinned: VecDeque<(EligibilityTrace, Instant)>,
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
        let now = Instant::now();
        if let Some((trace, _)) = self.pinned.iter().find(|(trace, expires)| trace.id == id && now < *expires) {
            return Some(trace.clone());
        }
        if let Some(trace) = self.entries.iter().find(|trace| trace.id == id && trace.created.elapsed() < TRACE_TTL) {
            return Some(trace.clone());
        }
        let &(_, created) = self.noop_entries.iter().find(|&&(candidate, created)| candidate == id && created.elapsed() < TRACE_TTL)?;
        Some(EligibilityTrace {
            id, created, eligible: false, generation: 0,
            hops: Vec::new(), bridges: Vec::new(), residues: Vec::new(), seeds: BTreeSet::new(),
        })
    }

    /// Keep a live trace for [`PINNED_TRACE_TTL`] from now, so late outcomes
    /// can still resolve it. Pinning again renews the pin. At most
    /// [`MAX_PINNED_TRACES`] are kept; the oldest pin is evicted. Returns
    /// false when the trace is missing or expired.
    pub fn pin(&mut self, id: Uuid) -> bool {
        let Some(trace) = self.get(id) else { return false };
        let now = Instant::now();
        self.pinned.retain(|(pinned, expires)| pinned.id != id && now < *expires);
        self.entries.retain(|entry| entry.id != id);
        self.noop_entries.retain(|&(entry, _)| entry != id);
        self.pinned.push_back((trace, now + PINNED_TRACE_TTL));
        while self.pinned.len() > MAX_PINNED_TRACES {
            self.pinned.pop_front();
        }
        true
    }

    /// Let `by` pass for every trace and pin, without sleeping.
    #[cfg(test)]
    pub(crate) fn elapse(&mut self, by: Duration) {
        let back = |at: &mut Instant| if let Some(earlier) = at.checked_sub(by) { *at = earlier };
        self.entries.iter_mut().for_each(|trace| back(&mut trace.created));
        self.noop_entries.iter_mut().for_each(|(_, created)| back(created));
        self.pinned.iter_mut().for_each(|(_, expires)| back(expires));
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
    /// False for a non-penalty failure ([`ErrorKind::AudienceFlat`]).
    #[serde(skip)]
    pub penalize: bool,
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
        let penalize = success || kind.is_none_or(ErrorKind::penalizes);
        if !penalize {
            // Low engagement says nothing about which hop was wrong: touch no
            // edge, promote no bridge and leave no lesson.
            return WakeFeedback {
                persona: crate::core::persona_id(), success, outcome,
                edge_ids: Vec::new(), bridges: Vec::new(), lesson: None, penalize,
            };
        }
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
            penalize,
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
        } else if feedback.penalize {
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

    fn empty_session() -> Session {
        Session { pool_generation: 0, trails: Vec::new(), collective: crate::graph::WalkerCollective::new() }
    }

    #[test]
    fn audience_flat_is_snake_case_and_never_penalizes() {
        assert_eq!(serde_json::to_value(ErrorKind::AudienceFlat).unwrap(), "audience_flat");
        let kind: ErrorKind = serde_json::from_value(serde_json::json!("audience_flat")).unwrap();
        assert!(!kind.penalizes());
        for kind in [ErrorKind::TemporalPlaceBleed, ErrorKind::WrongEta, ErrorKind::UnsupportedClaim,
            ErrorKind::ClicheLoop, ErrorKind::OperatorReject] {
            assert!(kind.penalizes(), "{kind:?}");
        }
        for kind in [ErrorKind::TemporalPlaceBleed, ErrorKind::WrongEta, ErrorKind::UnsupportedClaim,
            ErrorKind::ClicheLoop, ErrorKind::OperatorReject, ErrorKind::AudienceFlat] {
            assert_eq!(serde_json::to_value(kind).unwrap(), kind.as_str(), "{kind:?}");
        }
    }

    #[test]
    fn audience_flat_feedback_changes_no_edge_bias_affect_or_lesson() {
        let mut ring = TraceRing::default();
        let id = Uuid::from_u128(1);
        ring.register(id, &empty_session(), &[], &HashSet::new(), &HashSet::new());
        let trace = ring.get(id).unwrap();
        let flat = trace.feedback(false, "flat".into(), Some(ErrorKind::AudienceFlat), &[], 100.0);
        assert!(!flat.penalize && flat.lesson.is_none() && flat.edge_ids.is_empty() && flat.bridges.is_empty());
        let mut model = SelfModel::new();
        model.mode = crate::core::CognitiveMode::Autonomous;
        let before = serde_json::to_value(&model).unwrap();
        trace.apply(flat, &mut model, 100.0);
        assert_eq!(serde_json::to_value(&model).unwrap(), before, "audience_flat is not a penalty");

        let reject = trace.feedback(false, "rejected".into(), Some(ErrorKind::OperatorReject), &[], 100.0);
        assert!(reject.penalize);
        assert_eq!(reject.lesson.as_ref().unwrap().error_kind, "operator_reject");
        trace.apply(reject, &mut model, 100.0);
        assert_ne!(serde_json::to_value(&model).unwrap(), before);
        assert_eq!(model.mistake_lessons.len(), 1);
    }

    #[test]
    fn pinned_trace_outlives_the_two_hour_ttl_for_seven_days() {
        let mut ring = TraceRing::default();
        let (id, noop) = (Uuid::from_u128(1), Uuid::from_u128(2));
        ring.register(id, &empty_session(), &[], &HashSet::new(), &HashSet::new());
        ring.register_noop(noop);
        assert!(ring.pin(id) && ring.pin(noop));
        assert!(ring.pin(id), "pinning again renews the pin");
        assert_eq!(ring.pinned.len(), 2);
        ring.elapse(TRACE_TTL);
        assert!(ring.get(id).unwrap().eligible(), "a pinned trace survives the 2 h TTL");
        assert!(!ring.get(noop).unwrap().eligible(), "an acknowledgment stays ineligible");
        ring.elapse(PINNED_TRACE_TTL - TRACE_TTL - Duration::from_secs(60));
        assert!(ring.get(id).is_some());
        ring.elapse(Duration::from_secs(60));
        assert!(ring.get(id).is_none() && ring.get(noop).is_none());
        assert!(!ring.pin(id), "an expired pin cannot be renewed");
    }

    #[test]
    fn pin_rejects_unknown_or_expired_traces() {
        let mut ring = TraceRing::default();
        assert!(!ring.pin(Uuid::from_u128(7)));
        let id = Uuid::from_u128(1);
        ring.register(id, &empty_session(), &[], &HashSet::new(), &HashSet::new());
        ring.elapse(TRACE_TTL);
        assert!(!ring.pin(id));
        assert!(ring.pinned.is_empty());
    }

    #[test]
    fn pins_are_capped_and_evict_the_oldest() {
        let mut ring = TraceRing::default();
        let session = empty_session();
        for id in 1..=(MAX_PINNED_TRACES as u128 + 1) {
            ring.register(Uuid::from_u128(id), &session, &[], &HashSet::new(), &HashSet::new());
            assert!(ring.pin(Uuid::from_u128(id)));
        }
        assert_eq!(ring.pinned.len(), MAX_PINNED_TRACES);
        assert!(ring.entries.is_empty(), "a pinned trace leaves the live ring");
        assert!(ring.get(Uuid::from_u128(1)).is_none(), "the oldest pin was evicted");
        assert!(ring.get(Uuid::from_u128(2)).is_some());
        assert!(ring.get(Uuid::from_u128(MAX_PINNED_TRACES as u128 + 1)).is_some());
    }
}
