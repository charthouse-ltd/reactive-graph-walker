//! Pair-disjoint structural evaluation and refit.
use super::*;
use rayon::prelude::*;
use std::collections::BTreeMap;

type Pair = (usize, usize);
pub(super) fn pair(s: usize, t: usize) -> Pair {
    (s.min(t), s.max(t))
}

pub(super) fn chronological(
    nodes: &[&NodeInput],
    index: &HashMap<i32, usize>,
    config: &DynamicsConfig,
) -> Vec<EdgeInput> {
    if !config.chrono_pairs || config.excludes("chrono_next") {
        return Vec::new();
    }
    let mut times: Vec<_> = nodes
        .iter()
        .filter(|n| index.contains_key(&n.id))
        .filter_map(|n| n.created_at.filter(|v| v.is_finite()).map(|t| (t, n.id)))
        .collect();
    times.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    times
        .windows(2)
        .filter_map(|w| {
            let gap = w[1].0 - w[0].0;
            (gap > 0. && gap <= config.max_chrono_gap_secs).then(|| EdgeInput {
                source: w[0].1,
                target: w[1].1,
                edge_type: "chrono_next".into(),
                weight: None,
                created_at: Some(w[1].0),
            })
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(super) struct Edge {
    forward: Query,
    directional: bool,
    time: Option<f64>,
}
impl Edge {
    pub fn new(s: usize, t: usize, slot: usize, e: &EdgeInput) -> Self {
        Self {
            forward: (s, t, 2 * slot),
            time: e.created_at.filter(|t| t.is_finite()),
            directional: matches!(
                e.edge_type.as_str(),
                "happened_before"
                    | "causes"
                    | "requires"
                    | "blocks"
                    | "supersedes"
                    | "leads_to"
                    | "refines"
                    | "chrono_next"
            ),
        }
    }
    fn key(&self) -> Pair {
        pair(self.forward.0, self.forward.1)
    }
    fn queries(&self) -> impl Iterator<Item = Query> {
        let (s, t, r) = self.forward;
        std::iter::once(self.forward).chain((!self.directional).then_some((t, s, r + 1)))
    }
}

pub(super) struct Split {
    pub mode: SplitMode,
    pub cutoff: Option<f64>,
    pub train: Vec<Query>,
    pub eval: Vec<Query>,
    train_edges: usize,
}
const MIN_EVAL_EDGES: usize = 16;

pub(super) fn split(edges: &[Edge]) -> Split {
    let mut times: Vec<_> = edges.iter().filter_map(|e| e.time).collect();
    times.sort_by(f64::total_cmp);
    let mut mode = SplitMode::LeaveOneOut;
    let mut cutoff = None;
    let mut held = HashSet::new();
    if edges.len() >= 50 {
        if times.len() * 5 >= edges.len() * 4 {
            let last_train = times[times.len() * 4 / 5 - 1];
            held.extend(
                edges
                    .iter()
                    .filter(|e| e.time.is_some_and(|t| t > last_train))
                    .map(Edge::key),
            );
            if held.len() >= MIN_EVAL_EDGES && edges.iter().any(|e| e.time.is_some() && !held.contains(&e.key())) {
                mode = SplitMode::Temporal;
                // Public cutoff is the inclusive lower bound of the evaluation window.
                cutoff = times.iter().copied().find(|&t| t > last_train);
            }
        }
        if mode != SplitMode::Temporal {
            held.clear();
            mode = SplitMode::CanonicalHoldout;
            let mut keys: Vec<_> = edges.iter().map(Edge::key).collect();
            keys.sort_unstable();
            keys.dedup();
            // Reserve enough pairs to measure the minimum query count even on directed graphs.
            keys.sort_by_cached_key(|&(s, t)| SplitMix(((s as u64) << 32) | t as u64).next_u64());
            let count = keys
                .len()
                .div_ceil(5)
                .max(GATE_MIN_QUERIES)
                .min(keys.len().saturating_sub(1));
            held.extend(keys.iter().take(count).copied());
        }
    }
    let mut out = Split {
        mode,
        cutoff,
        train: vec![],
        eval: vec![],
        train_edges: 0,
    };
    for e in edges {
        if mode == SplitMode::LeaveOneOut {
            out.eval.extend(e.queries());
            continue;
        }
        if held.contains(&e.key()) {
            if cutoff.is_none_or(|ts| e.time.is_some_and(|t| t >= ts)) {
                out.eval.extend(e.queries());
            }
        } else if cutoff.is_none_or(|ts| e.time.is_some_and(|t| t < ts)) {
            out.train.extend(e.queries());
            out.train_edges += 1;
        }
    }
    out
}

#[derive(Clone, Debug, Default)]
pub(super) struct Linear {
    translation: Vec<Vector>,
    pub ridge: Vec<f32>,
}
impl Linear {
    fn fit(z: &[Vector], train: &[Query], d: usize, relations: usize) -> Self {
        let p = d + relations + 1;
        let mut a = vec![0.; p * p];
        let mut b = vec![0.; d * p];
        let mut x = vec![0.; p];
        let mut count = vec![TRANSLATION_SHRINK; relations];
        x[p - 1] = 1.;
        for &(s, t, r) in train {
            for i in 0..d {
                x[i] = z[s][i] as f64;
            }
            x[d + r] = 1.;
            count[r] += 1.;
            for i in 0..p {
                if x[i] == 0. {
                    continue;
                }
                for j in 0..=i {
                    a[i * p + j] += x[i] * x[j];
                }
                for j in 0..d {
                    b[j * p + i] += x[i] * (z[t][j] as f64 - x[j]);
                }
            }
            x[d + r] = 0.;
        }
        let mut translation = vec![[0.; MAX_D]; relations];
        for r in 0..relations {
            for i in 0..d {
                translation[r][i] = (b[i * p + d + r] / count[r]) as f32;
            }
        }
        let lambda = (RIDGE_RELATIVE_LAMBDA * (0..p).map(|i| a[i * p + i]).sum::<f64>() / p as f64).max(1e-6);
        for i in 0..p {
            a[i * p + i] += lambda;
        }
        let mut ridge = Vec::new();
        if cholesky(&mut a, p) {
            for row in b.chunks_mut(p) {
                cholesky_solve(&a, p, row);
            }
            ridge = b.into_iter().map(|x| x as f32).collect();
        }
        Self { translation, ridge }
    }
    pub(super) fn predict<const N: usize>(&self, z: &[f32; N], r: usize, d: usize, kind: ModelKind) -> [f32; N] {
        let width = d.min(N);
        let mut out = *z;
        match kind {
            ModelKind::Translation => {
                for i in 0..width {
                    out[i] += self.translation[r][i];
                }
            }
            ModelKind::Ridge if !self.ridge.is_empty() => {
                let p = d + self.translation.len() + 1;
                for (y, row) in out.iter_mut().zip(self.ridge.chunks_exact(p)) {
                    let mut delta = row[d + r] + row[p - 1];
                    for i in 0..width {
                        delta += row[i] * z[i];
                    }
                    *y += delta;
                }
            }
            _ => {}
        }
        out
    }
}

struct Row {
    key: Pair,
    r: usize,
    rr: [f32; 6],
    prediction: Vector,
}

struct Ranking<'a> {
    raw: &'a [&'a [f32]],
    raw_lengths: Vec<f64>,
    units: &'a [Vec<f32>],
    projection: &'a DynamicsProjection,
    z: &'a [Vector],
    normalized: &'a [Vector],
    known: HashSet<Query>,
    candidates: Vec<usize>,
    d: usize,
}
impl Ranking<'_> {
    fn score(&self, (s, t, r): Query, linear: &Linear, net: Option<&mlp::ResidualMlp>) -> Row {
        let d = self.d;
        let z = self.z;
        let tr = linear.predict(&z[s], r, d, ModelKind::Translation);
        let ridge = linear.predict(&z[s], r, d, ModelKind::Ridge);
        let full = !self.units.is_empty();
        let raw_prediction = net.filter(|_| full).map(|m| m.predict_unit(&self.units[s], r));
        let prediction = if let Some(y) = &raw_prediction {
            // Covariance is centered by effective_rank, so projecting needs no mean here.
            let mut out = [0.; MAX_D];
            for (v, q) in out.iter_mut().zip(self.projection.basis.chunks_exact(y.len())).take(64) {
                *v = dot(y, q);
            }
            out
        } else {
            net.map(|m| m.predict(&self.normalized[s], r))
                .unwrap_or(self.normalized[s])
        };
        let scores = |c: usize| {
            let x = &z[c][..d];
            let cos = cosine(&z[s][..d], x);
            let raw_cos = {
                let denominator = self.raw_lengths[s] * self.raw_lengths[c];
                if denominator <= 1e-12 {
                    0.
                } else {
                    (dot64(self.raw[s], self.raw[c]) / denominator) as f32
                }
            };
            [
                raw_cos,
                cos,
                -l2(&z[s][..d], x),
                -l2(&tr[..d], x),
                -l2(&ridge[..d], x),
                if let Some(y) = &raw_prediction {
                    if net.unwrap().steps == 0 {
                        raw_cos
                    } else {
                        dot(y, &self.units[c])
                    }
                } else if net.is_some_and(|m| m.steps > 0) {
                    cosine(&prediction[..d], x)
                } else {
                    cos
                },
            ]
        };
        let target = scores(t);
        let mut ranks = [1.; 6];
        for &c in &self.candidates {
            if c == s || c == t || self.known.contains(&(s, c, r)) {
                continue;
            }
            let alt = scores(c);
            for i in 0..6 {
                if alt[i] > target[i] {
                    ranks[i] += 1.;
                } else if alt[i] == target[i] {
                    ranks[i] += 0.5;
                }
            }
        }
        Row {
            key: pair(s, t),
            r,
            rr: ranks.map(|v| 1. / v),
            prediction,
        }
    }
}

// Average correlated directions and relation labels before estimating uncertainty.
fn paired<'a>(rows: impl IntoIterator<Item = &'a Row>, a: usize, b: usize) -> (f32, f32) {
    let mut groups = BTreeMap::new();
    for row in rows {
        let entry = groups.entry(row.key).or_insert((0., 0.));
        entry.0 += row.rr[a] - row.rr[b];
        entry.1 += 1.;
    }
    let n = groups.len() as f32;
    if n < 2. {
        return (0., 0.);
    }
    let gains = groups.values().map(|(sum, count)| sum / count);
    let mean = gains.clone().sum::<f32>() / n;
    let se = (gains.map(|x| (x - mean).powi(2)).sum::<f32>() / (n * (n - 1.))).sqrt();
    (mean, se)
}

fn metrics(rows: &[&Row], relation: String, candidate: usize) -> RelationSkill {
    let n = rows.len() as f32;
    let mrr = |i: usize| rows.iter().map(|row| row.rr[i]).sum::<f32>() / n;
    let hits = |i: usize, k: f32| rows.iter().filter(|row| row.rr[i] >= 1. / k).count() as f32 / n;
    let (gain, se) = paired(rows.iter().copied(), 5, 0);
    RelationSkill {
        relation,
        raw_mrr: mrr(0),
        model_hits: [0, 3, 4, 5].map(|i| [hits(i, 1.), hits(i, 5.)]),
        mlp_z_vs_raw: (se > 0.).then(|| gain / se),
        queries: rows.len(),
        baseline_mrr: mrr(0).max(mrr(1)).max(mrr(2)),
        translation_mrr: mrr(3),
        ridge_mrr: mrr(4),
        mlp_mrr: mrr(5),
        predictor_mrr: mrr(candidate),
        hits_at_1: hits(candidate, 1.),
        hits_at_5: hits(candidate, 5.),
    }
}

impl Model {
    pub(super) fn predict_full(&self, z: &Vector, r: usize) -> Vector {
        let d = self.skill.dynamics_dim;
        let result = if self.kind == ModelKind::ResidualMlp {
            self.mlp.as_ref().unwrap().predict(&unit(*z, d), r)
        } else {
            self.linear.predict(z, r, d, self.kind)
        };
        if result.iter().all(|x| x.is_finite()) {
            result
        } else {
            *z
        }
    }

    pub(super) fn train(&mut self, edges: &[Edge], raw: &[&[f32]], config: &DynamicsConfig) {
        let n = raw.len();
        let embedding_dim = self.projection.as_ref().unwrap().dim();
        let full = config.full_space.unwrap_or(embedding_dim > MAX_D);
        let d = if full {
            DYNAMICS_DIM
        } else {
            config.dynamics_dim.clamp(LATENT_DIM, MAX_D)
        };
        let width = if full { embedding_dim } else { d };
        let limit = config.mlp_max_steps.min(MLP_MAX_STEPS);
        let split = split(edges);
        let mut skill = Skill::none(n, edges.len(), self.relations, "insufficient_data");
        skill.split_mode = split.mode;
        skill.eval_cutoff_ts = split.cutoff;
        skill.dynamics_dim = d;
        skill.mlp_dim = width;
        self.skill = skill.clone();
        if split.eval.is_empty() || (split.mode != SplitMode::LeaveOneOut && split.train.is_empty()) {
            return;
        }
        let base = self.projection.as_ref().unwrap();
        let all: Vec<_> = edges.iter().flat_map(Edge::queries).collect();
        // Temporal evidence never uses a persisted or full-graph encoder, even its mean.
        let (projection, center) = if split.mode == SplitMode::Temporal {
            let ids: BTreeSet<_> = split.train.iter().flat_map(|&(s, t, _)| [s, t]).collect();
            let refs: Vec<_> = ids.iter().map(|&i| raw[i]).collect();
            let Some(p) = Projection::fit(&refs, 0) else { return };
            (DynamicsProjection::fit_extending_basis(&p, &refs, d), p.mean)
        } else {
            (DynamicsProjection::fit_extending_basis(base, raw, d), base.mean.clone())
        };
        let z = projection.encode(raw, &center);
        if z.iter().flatten().any(|x| !x.is_finite()) {
            return;
        }
        let normalized: Vec<_> = z.iter().map(|&x| unit(x, d)).collect();
        let units: Vec<_> = if full {
            raw.iter().map(|x| mlp::normalize(x)).collect()
        } else {
            vec![]
        };
        let inputs: Vec<&[f32]> = if full {
            units.iter().map(Vec::as_slice).collect()
        } else {
            normalized.iter().map(|x| &x[..d]).collect()
        };
        let ranking = Ranking {
            units: &units,
            projection: &projection,
            raw,
            raw_lengths: raw.iter().map(|x| dot64(x, x).sqrt()).collect(),
            z: &z,
            normalized: &normalized,
            d,
            known: all.iter().copied().collect(),
            candidates: (0..n).step_by(n.div_ceil(RANK_CANDIDATE_CAP).max(1)).collect(),
        };
        let net = if split.train_edges >= 64 {
            mlp::fit_residual_mlp(&inputs, &split.train, width, &self.edge_types, limit, None, full)
        } else {
            None
        };
        let rows: Vec<Row> = if split.mode == SplitMode::LeaveOneOut {
            let keys: BTreeSet<_> = edges.iter().map(Edge::key).collect();
            keys.into_iter()
                .collect::<Vec<_>>()
                .par_iter()
                .flat_map_iter(|&key| {
                    let (test, train): (Vec<_>, Vec<_>) = all.iter().copied().partition(|&(s, t, _)| pair(s, t) == key);
                    let linear = Linear::fit(&z, &train, d, self.relations);
                    test.into_iter()
                        .map(|q| ranking.score(q, &linear, None))
                        .collect::<Vec<_>>()
                })
                .collect()
        } else {
            let linear = Linear::fit(&z, &split.train, d, self.relations);
            split
                .eval
                .par_iter()
                .map(|&q| ranking.score(q, &linear, net.as_ref()))
                .collect()
        };
        skill.queries = rows.len();
        skill.evaluated_edges = rows.iter().map(|r| r.key).collect::<HashSet<_>>().len();
        skill.ranked_candidates = ranking.candidates.len();
        let mrr = |i: usize| rows.iter().map(|r| r.rr[i]).sum::<f32>() / rows.len() as f32;
        skill.baseline_mrr_raw_cosine = mrr(0);
        skill.baseline_mrr_latent_cosine = mrr(1);
        skill.baseline_mrr_latent_l2 = mrr(2);
        skill.baseline_mrr = mrr(0).max(mrr(1)).max(mrr(2));
        skill.translation_mrr = mrr(3);
        skill.ridge_mrr = mrr(4);
        let linear = if mrr(4) > mrr(3) { 4 } else { 3 };
        if let Some(m) = &net {
            skill.mlp_steps = m.steps;
            skill.mlp_mrr = mrr(5);
            skill.mlp_effective_rank = mlp::effective_rank(&rows.iter().map(|r| r.prediction).collect::<Vec<_>>(), d);
        }
        let (gain, se) = paired(&rows, 5, linear);
        let rank_floor = 4f32.min(projection.rank as f32 * 0.25);
        let dominates = |i: usize| {
            (0..3).all(|c| {
                let (g, se) = paired(&rows, i, c);
                g > 0. && g >= GATE_Z * se && mrr(i) >= GATE_RELATIVE_MARGIN * mrr(c)
            })
        };
        let winner = if net.as_ref().is_some_and(|m| m.steps > 0)
            && skill.mlp_effective_rank.is_finite()
            && skill.mlp_effective_rank >= rank_floor
            && skill.mlp_effective_rank > 0.
            && mrr(5) >= 1.03 * mrr(linear)
            && gain > 0.
            && gain >= 2. * se
            && dominates(5)
        {
            5
        } else {
            linear
        };
        skill.candidate = match winner {
            5 if full => ModelKind::FullSpaceResidualMlp,
            5 => ModelKind::ResidualMlp,
            4 => ModelKind::Ridge,
            _ => ModelKind::Translation,
        };
        skill.predictor_mrr = mrr(winner);
        (skill.mean_rr_gain, skill.gain_stderr) = (0..3)
            .map(|c| paired(&rows, winner, c))
            .min_by(|a, b| (a.0 - GATE_Z * a.1).total_cmp(&(b.0 - GATE_Z * b.1)))
            .unwrap();
        let overall = metrics(&rows.iter().collect::<Vec<_>>(), String::new(), winner);
        skill.mlp_z_vs_raw = net.as_ref().and(overall.mlp_z_vs_raw);
        skill.hits_at_1 = overall.hits_at_1;
        skill.hits_at_5 = overall.hits_at_5;
        for r in 0..self.relations {
            let group: Vec<_> = rows.iter().filter(|row| row.r == r).collect();
            if !group.is_empty() {
                let mut m = metrics(&group, self.relation_name(r), winner);
                if net.is_none() {
                    m.mlp_mrr = 0.;
                    m.model_hits[3] = [0.; 2];
                    m.mlp_z_vs_raw = None;
                }
                skill.per_relation.push(m);
            }
        }
        let enough = n >= GATE_MIN_NODES && rows.len() >= GATE_MIN_QUERIES;
        skill.skilled = enough && dominates(winner);
        skill.reason = if !enough {
            "insufficient_data"
        } else if skill.skilled {
            "beats_all_baselines"
        } else {
            "no_skill_over_baselines"
        };
        self.skill = skill;
        self.dynamics = if split.mode == SplitMode::Temporal {
            DynamicsProjection::fit_extending_basis(base, raw, d).encode(raw, base.mean())
        } else {
            z
        };
        // Preserve the evaluated checkpoint for explicit benchmark ablations even if Copy wins.
        if config.retain_mlp || (self.skill.skilled && winner == 5) {
            self.raw_units = units;
            self.mlp = net;
        }
        if !self.skill.skilled {
            return;
        }
        self.linear = Linear::fit(&self.dynamics, &all, d, self.relations);
        // The raw model needs no change of basis. Serve the train-only checkpoint
        // that was scored, keeping evaluation pairs out of its optimizer entirely.
        // Projected models must refit against the deployment PCA basis.
        if winner == 5 && !full {
            let projected: Vec<_> = self.dynamics.iter().map(|&x| unit(x, d)).collect();
            self.mlp = mlp::fit_residual_mlp(
                &projected,
                &all,
                d,
                &self.edge_types,
                limit,
                Some(self.skill.mlp_steps),
                false,
            );
            if self.mlp.is_none() {
                self.skill.skilled = false;
                self.skill.reason = "refit_failed";
                return;
            }
        }
        let served = if self.skill.candidate == ModelKind::FullSpaceResidualMlp { &split.train } else { &all };
        self.trained_relations = served.iter().map(|q| q.2).collect();
        self.kind = self.skill.candidate;
    }
}
