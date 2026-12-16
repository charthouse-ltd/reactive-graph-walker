//! Motor evidence is ordered by decision time, scoped and deduplicated by
//! the ledger. A correction invalidates the entire train/holdout snapshot.
use super::*;

pub(super) const MIN_RESOLVED: usize = 64;
/// Every motor action the head can condition on: the diverger's scout
/// actions, and the social actions of backend-driven walks (`POST /walk`).
/// An action outside this list is never a sample.
pub(super) const ACTIONS: [&str; 7] = ["journal", "search", "blog", "rest", "explore", "express", "reply"];

struct Sample {
    decision: f64,
    observed: f64,
    row: (Latent, usize, Latent),
}

#[derive(Default, Serialize)]
pub(super) struct ActionModel {
    pub(super) skilled: bool,
    n: usize,
    train: usize,
    holdout: usize,
    mse: Option<f64>,
    persistence_mse: Option<f64>,
    action_mean_mse: Option<f64>,
    #[serde(skip)]
    net: Option<mlp::ResidualMlp>,
    #[serde(skip)]
    supported: [bool; ACTIONS.len()],
}

impl ActionModel {
    fn fit(samples: &[Sample]) -> Self {
        let n = samples.len();
        let mut result = Self {
            n,
            ..Default::default()
        };
        if n < MIN_RESOLVED {
            return result;
        }
        let split = n * 4 / 5;
        let cutoff = samples[split].decision;
        // An earlier decision resolved after the cutoff would leak a future label.
        let train: Vec<_> = samples[..split]
            .iter()
            .filter(|s| s.observed < cutoff)
            .map(|s| s.row)
            .collect();
        result.train = train.len();
        result.holdout = n - split;
        if train.len() < MIN_RESOLVED / 2 {
            return result;
        }
        let mut means = [(); ACTIONS.len()].map(|_| ActionStats::new());
        for (x, a, y) in &train {
            let stats = &mut means[*a];
            stats.n += 1;
            for i in 0..LATENT_DIM {
                stats.sum[i] += y[i] as f64 - x[i] as f64;
            }
        }
        let Some(net) = mlp::ResidualMlp::fit_actions(&train, ACTIONS.len()) else {
            return result;
        };
        let mut losses = Vec::new();
        for sample in &samples[split..] {
            let (x, a, y) = &sample.row;
            let stats = &means[*a];
            let mean: Latent = std::array::from_fn(|i| {
                x[i] + (stats.sum[i] / (stats.n as f64 + ACTION_SHRINK)) as f32
            });
            let prediction = net.predict_unit(x, *a);
            let loss = |z: &[f32]| l2(z, y).powi(2) as f64 / LATENT_DIM as f64;
            let row = [loss(&prediction), loss(x), loss(&mean)];
            if !row.iter().all(|v| v.is_finite()) {
                return result;
            }
            losses.push(row);
            result.supported[*a] = stats.n >= 4;
        }
        let count = losses.len() as f64;
        let mse = |i: usize| losses.iter().map(|l| l[i]).sum::<f64>() / count;
        result.mse = Some(mse(0));
        result.persistence_mse = Some(mse(1));
        result.action_mean_mse = Some(mse(2));
        result.skilled = (1..=2).all(|i| {
            let gain = mse(i) - mse(0);
            let variance = losses
                .iter()
                .map(|l| (l[i] - l[0] - gain).powi(2))
                .sum::<f64>()
                / (count - 1.);
            gain > 0.
                && gain >= GATE_Z as f64 * (variance / count).sqrt()
                && mse(i) >= GATE_RELATIVE_MARGIN as f64 * mse(0)
        });
        if result.skilled {
            result.net = Some(net);
        }
        result
    }
}

impl Engine {
    // Fit outside the ledger mutex. Never use a checkpoint invalidated by
    // eviction, correction or a change of projection during fitting.
    pub(super) fn action_model(&self, revision: i64) -> Arc<ActionModel> {
        let st = self.lock();
        if revision != st.revision || revision == 0 {
            return Arc::default();
        }
        let cache = st.action_cache.clone();
        if let Some(model) = cache.get() {
            return model.clone();
        }
        let samples: Vec<_> = st
            .executed
            .iter()
            .filter_map(|(_, id)| {
                let t = st.entries.get(id)?;
                if t.model_revision != revision
                    || t.status != TransitionStatus::Ready
                    || t.outcome_fingerprint.as_deref().is_none_or(str::is_empty)
                    || t.success.is_none()
                    || !t.well_formed()
                {
                    return None;
                }
                let observed = t.observed_at?;
                if observed < t.sent_at? || t.sent_at? < t.decision_at {
                    return None;
                }
                let action = ACTIONS.iter().position(|a| *a == t.action)?;
                Some(Sample {
                    decision: t.decision_at,
                    observed,
                    row: (
                        t.state().try_into().ok()?,
                        action,
                        t.observed_next.as_deref()?.try_into().ok()?,
                    ),
                })
            })
            .collect();
        drop(st);
        let model = cache.get_or_init(|| Arc::new(ActionModel::fit(&samples)));
        if Arc::ptr_eq(&cache, &self.lock().action_cache) {
            model.clone()
        } else {
            Arc::default()
        }
    }

    /// Compare only caller-supplied options, requiring evidence for the
    /// incumbent too. Preserve its place on ties or missing evidence.
    pub fn rank_motor<'a>(&self, options: &[&'a str], path: &[i32], goal: &str) -> Option<&'a str> {
        let model = self.model();
        if self.mode.effective(model.skill.skilled) != JepaMode::Plan {
            return None;
        }
        let state = model.encode_path(path)?;
        let target = model.domain_centroid(goal)?;
        let head = self.action_model(model.revision());
        let net = head.net.as_ref()?;
        let score = |name: &str| {
            let a = ACTIONS.iter().position(|&s| s == name)?;
            if !head.supported[a] {
                return None;
            }
            let predicted = net.predict_unit(&state, a);
            let distance = l2(&predicted, &target);
            distance.is_finite().then_some(distance)
        };
        let mut best = *options.first()?;
        let mut distance = score(best)?;
        for &name in &options[1..] {
            if let Some(d) = score(name)
                && d < distance
            {
                best = name;
                distance = d;
            }
        }
        Some(best)
    }
}
