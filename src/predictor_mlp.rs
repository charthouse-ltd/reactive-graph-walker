//! Shared numerical kernels. Structural and action fits own disjoint weights and samples.
use super::*;
use rayon::prelude::*;

pub(super) const MAX_D: usize = 128;
const H: usize = 128;
const BATCH: usize = 32;
pub(super) type Vector = [f32; MAX_D];
pub(super) type Query = (usize, usize, usize);

// Cyclic symmetric Jacobi. Eigenvectors are accumulated as rows.
fn jacobi(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.; n * n];
    for i in 0..n {
        v[i * n + i] = 1.;
    }
    for _ in 0..40 {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                let (x, y, b) = (a[i * n + i], a[j * n + j], a[i * n + j]);
                if b.abs() <= 1e-12 * (x.abs() + y.abs()).max(1e-25) {
                    continue;
                }
                changed = true;
                let tau = (y - x) / (2. * b);
                let t = tau.signum() / (tau.abs() + tau.hypot(1.));
                let c = 1. / t.hypot(1.);
                let s = c * t;
                for k in 0..n {
                    let (u, w) = (v[i * n + k], v[j * n + k]);
                    v[i * n + k] = c * u - s * w;
                    v[j * n + k] = s * u + c * w;
                    if k == i || k == j {
                        continue;
                    }
                    let (u, w) = (a[i * n + k], a[j * n + k]);
                    a[i * n + k] = c * u - s * w;
                    a[k * n + i] = a[i * n + k];
                    a[j * n + k] = s * u + c * w;
                    a[k * n + j] = a[j * n + k];
                }
                a[i * n + i] = x - t * b;
                a[j * n + j] = y + t * b;
                a[i * n + j] = 0.;
                a[j * n + i] = 0.;
            }
        }
        if !changed {
            break;
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

pub(super) struct DynamicsProjection {
    pub basis: Vec<f32>,
    pub rank: usize,
}

impl DynamicsProjection {
    pub fn fit_extending_basis(base: &Projection, raw: &[&[f32]], d: usize) -> Self {
        Self::fit(raw, &base.mean, d, &base.basis)
    }

    pub fn fit(raw: &[&[f32]], mean: &[f32], d: usize, locked: &[f32]) -> Self {
        let width = mean.len();
        let start = locked.len() / width;
        let mut basis = vec![0.; d * width];
        basis[..locked.len()].copy_from_slice(locked);
        let mut rank = locked.chunks_exact(width).filter(|r| norm(r) > 0.5).count();
        let k = (d - start).min(width - rank).min(raw.len().saturating_sub(1));
        if k == 0 {
            return Self { basis, rank };
        }
        let stride = raw.len().div_ceil(PCA_SAMPLE_CAP);
        let sample: Vec<Vec<f32>> = raw
            .iter()
            .step_by(stride)
            .map(|e| e.iter().zip(mean).map(|(x, m)| x - m).collect())
            .collect();
        let mut rng = SplitMix(PCA_SEED);
        let mut q: Vec<f32> = (0..k * width).map(|_| rng.next_f32()).collect();
        // Twice-modified Gram-Schmidt keeps the locked prefix immutable.
        let orthogonalize = |q: &mut [f32]| {
            for j in 0..k {
                let (head, tail) = q.split_at_mut(j * width);
                let row = &mut tail[..width];
                let original = norm(row);
                for _ in 0..2 {
                    for prev in locked.chunks_exact(width).chain(head.chunks_exact(width)) {
                        let w = dot(prev, row);
                        for (x, y) in row.iter_mut().zip(prev) {
                            *x -= w * y;
                        }
                    }
                }
                let length = norm(row);
                if length <= original * 1e-7 || !length.is_finite() {
                    row.fill(0.)
                } else {
                    for x in row {
                        *x /= length;
                    }
                }
            }
        };
        orthogonalize(&mut q);
        for _ in 0..4 {
            q.par_chunks_mut(width).for_each(|row| {
                let mut next = vec![0.; width];
                for x in &sample {
                    let w = dot(x, row);
                    for (a, b) in next.iter_mut().zip(x) {
                        *a += w * b;
                    }
                }
                row.copy_from_slice(&next);
            });
            orthogonalize(&mut q);
        }
        let projected: Vec<Vec<f32>> = q
            .par_chunks(width)
            .map(|row| sample.iter().map(|x| dot(x, row)).collect())
            .collect();
        let mut gram = vec![0.; k * k];
        for i in 0..k {
            for j in 0..=i {
                gram[i * k + j] = dot64(&projected[i], &projected[j]);
                gram[j * k + i] = gram[i * k + j];
            }
        }
        let (values, v) = jacobi(gram, k);
        let mut order: Vec<_> = (0..k).collect();
        order.sort_by(|&i, &j| values[j].total_cmp(&values[i]));
        for (r, i) in order.into_iter().enumerate() {
            if values[i] <= 0. || !values[i].is_finite() {
                continue;
            }
            let row = &mut basis[(start + r) * width..(start + r + 1) * width];
            for (w, prev) in v[i * k..(i + 1) * k].iter().zip(q.chunks_exact(width)) {
                for (a, b) in row.iter_mut().zip(prev) {
                    *a += *w as f32 * b;
                }
            }
            if norm(row) > 0.99 {
                rank += 1;
            } else {
                row.fill(0.);
            }
        }
        Self { basis, rank }
    }

    pub fn encode(&self, raw: &[&[f32]], mean: &[f32]) -> Vec<Vector> {
        raw.par_iter()
            .map(|e| {
                let x: Vec<_> = e.iter().zip(mean).map(|(a, b)| a - b).collect();
                let mut out = [0.; MAX_D];
                for (z, row) in out.iter_mut().zip(self.basis.chunks_exact(mean.len())) {
                    *z = dot(&x, row);
                }
                out
            })
            .collect()
    }
}

pub(super) fn unit(mut x: Vector, d: usize) -> Vector {
    let n = dot64(&x[..d], &x[..d]).sqrt().max(1e-8);
    for a in &mut x[..d] {
        *a = (*a as f64 / n) as f32;
    }
    x
}

pub(super) fn effective_rank(xs: &[Vector], d: usize) -> f32 {
    if xs.is_empty() || xs.iter().flatten().any(|a| !a.is_finite()) {
        return 0.;
    }
    let mut center = [0.; MAX_D];
    for x in xs {
        for i in 0..d {
            center[i] += x[i] as f64 / xs.len() as f64;
        }
    }
    let mut cov = vec![0.; d * d];
    for x in xs {
        for i in 0..d {
            for j in 0..=i {
                cov[i * d + j] += (x[i] as f64 - center[i]) * (x[j] as f64 - center[j]);
            }
        }
    }
    for i in 0..d {
        for j in 0..i {
            cov[j * d + i] = cov[i * d + j];
        }
    }
    let (values, _) = jacobi(cov, d);
    let total: f64 = values.iter().sum();
    if total <= 1e-14 {
        return 0.;
    }
    values
        .into_iter()
        .filter(|x| *x > 0.)
        .map(|x| {
            let p = x / total;
            -p * p.ln()
        })
        .sum::<f64>()
        .exp() as f32
}

#[derive(Clone, Debug)]
pub(super) struct ResidualMlp {
    // Flat Adam buffers share W1, W2, then [bias, FiLM scale, offset, optional alpha] per relation.
    weights: Vec<f32>,
    d: usize,
    pub steps: usize,
    full: bool,
    regression: bool,
}
struct Cache {
    u: [f32; H],
    h: [f32; H],
    sigmoid: [f32; H],
    out: Vec<f32>,
    delta: Vec<f32>,
    length: f32,
}

pub(super) fn normalize(x: &[f32]) -> Vec<f32> {
    let len = dot64(x, x).sqrt().max(1e-8);
    x.iter().map(|&v| (v as f64 / len) as f32).collect()
}

pub(super) fn inner(a: &[f32], b: &[f32]) -> f32 {
    // Independent accumulators let LLVM vectorize both 768-wide and 128-wide rows.
    if a.len() >= MAX_D {
        let mut acc = [0.; 8];
        for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
            for j in 0..8 {
                acc[j] += x[j] * y[j];
            }
        }
        let tail = a.len() / 8 * 8;
        return acc.iter().sum::<f32>() + a[tail..].iter().zip(&b[tail..]).map(|(x, y)| x * y).sum::<f32>();
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl ResidualMlp {
    #[cfg(test)]
    fn new(d: usize, relations: usize) -> Self {
        Self::init(d, relations, false)
    }
    fn init(d: usize, relations: usize, full: bool) -> Self {
        let mut rng = SplitMix(0x7317);
        let mut weights = vec![0.; 2 * d * H + relations * (2 * H + d + usize::from(full))];
        for w in &mut weights[..d * H] {
            *w = rng.next_f32() * (6. / d as f32).sqrt();
        }
        for w in &mut weights[d * H..2 * d * H] {
            *w = rng.next_f32() * 1e-3 / (H as f32).sqrt();
        }
        Self {
            weights,
            d,
            steps: 0,
            full,
            regression: false,
        }
    }
    fn update(&mut self, grad: &[f32], m: &mut [f32], v: &mut [f32], step: usize, lr: f32, clip: f32) -> Option<()> {
        let b1 = 1. - 0.9f32.powi(step as i32);
        let b2 = 1. - 0.999f32.powi(step as i32);
        let wd = if self.full { 0.05 } else { 0.001 };
        for (i, w) in self.weights.iter_mut().enumerate() {
            let g = grad[i] * clip;
            m[i] = 0.9 * m[i] + 0.1 * g;
            v[i] = 0.999 * v[i] + 0.001 * g * g;
            *w -= lr * (m[i] / b1 / ((v[i] / b2).sqrt() + 1e-8) + wd * *w);
            if !w.is_finite() {
                return None;
            }
        }
        self.steps = step;
        Some(())
    }

    /// The ledger stores full 32-D states, including magnitude. Fit a new
    /// residual network with action FiLM slots and squared-error gradients.
    pub(super) fn fit_actions(rows: &[(Latent, usize, Latent)], actions: usize) -> Option<Self> {
        let mut net = Self::init(LATENT_DIM, actions, true);
        net.regression = true;
        let mut m = vec![0.; net.weights.len()];
        let mut v = m.clone();
        let mut grad = m.clone();
        let mut rng = SplitMix(0xacc710);
        for step in 1..=96 {
            grad.fill(0.);
            for _ in 0..16 {
                let (x, action, y) = &rows[rng.next_u64() as usize % rows.len()];
                let c = net.forward(x, *action);
                let dy: Latent = std::array::from_fn(|i| (c.out[i] - y[i]) / 16.);
                net.backward(x, *action, &c, &dy, &mut grad);
            }
            let clip = 5. / norm(&grad).max(5.);
            net.update(&grad, &mut m, &mut v, step, 0.003, clip)?;
        }
        Some(net)
    }

    fn offset(&self, r: usize) -> usize {
        2 * self.d * H + r * (2 * H + self.d + usize::from(self.full))
    }
    fn forward(&self, z: &[f32], r: usize) -> Cache {
        let d = self.d;
        let w = &self.weights;
        let b = self.offset(r);
        let mut c = Cache {
            u: [0.; H],
            h: [0.; H],
            sigmoid: [0.; H],
            out: z[..d].to_vec(),
            delta: vec![0.; d],
            length: 0.,
        };
        for j in 0..H {
            let u = inner(&w[j * d..(j + 1) * d], &z[..d]) + w[b + j];
            c.u[j] = u;
            c.sigmoid[j] = 1. / (1. + (-u).exp());
            c.h[j] = u * c.sigmoid[j] * (1. + w[b + H + j]);
        }
        for i in 0..d {
            let a = (d + i) * H;
            c.delta[i] = inner(&w[a..a + H], &c.h) + w[b + 2 * H + i];
            c.out[i] += self.alpha(b) * c.delta[i];
        }
        // Open the gate through its gradient even at identity. Unit inputs must
        // pass through bit-for-bit without a second floating-point normalization.
        if self.regression || (self.full && self.alpha(b) == 0.) {
            c.length = 1.;
            return c;
        }
        c.length = inner(&c.out[..d], &c.out[..d]).sqrt();
        for a in &mut c.out[..d] {
            *a /= c.length.max(1e-8);
        }
        c
    }
    // Scale the gate coordinate so Adam can open the residual within tens of updates.
    fn alpha(&self, b: usize) -> f32 {
        if self.full {
            32. * self.weights[b + 2 * H + self.d]
        } else {
            1.
        }
    }
    pub fn predict_unit(&self, z: &[f32], r: usize) -> Vec<f32> {
        if !self.full && self.steps == 0 {
            z[..self.d].to_vec()
        } else {
            self.forward(z, r).out
        }
    }
    pub fn predict(&self, z: &Vector, r: usize) -> Vector {
        let mut result = *z;
        result[..self.d].copy_from_slice(&self.predict_unit(z, r));
        result
    }
    fn backward(&self, z: &[f32], r: usize, c: &Cache, dy: &[f32], g: &mut [f32]) {
        let d = self.d;
        let b = self.offset(r);
        let radial = if !self.regression && c.length > 1e-8 {
            inner(&c.out[..d], &dy[..d])
        } else {
            0.
        };
        let mut dh = [0.; H];
        for i in 0..d {
            let grad = (dy[i] - radial * c.out[i]) / c.length.max(1e-8);
            if self.full {
                g[b + 2 * H + d] += 32. * grad * c.delta[i];
            }
            let grad = grad * self.alpha(b);
            g[b + 2 * H + i] += grad;
            let a = (d + i) * H;
            for j in 0..H {
                g[a + j] += grad * c.h[j];
                dh[j] += grad * self.weights[a + j];
            }
        }
        for j in 0..H {
            let s = c.sigmoid[j];
            g[b + H + j] += dh[j] * c.u[j] * s;
            let du = dh[j] * (1. + self.weights[b + H + j]) * s * (1. + c.u[j] * (1. - s));
            g[b + j] += du;
            for i in 0..d {
                g[j * d + i] += du * z[i];
            }
        }
    }
}

// Derivative of 0.5 mean(ReLU(0.85 - std)) + 0.04 ||offdiag(C)||² / D.
// Covariance and variance both operate on sqrt(D) times the unit output.
fn vicreg(batch: &[Cache], d: usize) -> Vec<Vector> {
    let scale = (d as f32).sqrt();
    let n = batch.len() as f32;
    let mut mu = [0.; MAX_D];
    for c in batch {
        for i in 0..d {
            mu[i] += c.out[i] / n;
        }
    }
    let mut centered = vec![[0.; MAX_D]; batch.len()];
    let mut cov = vec![0.; d * d];
    for (x, c) in centered.iter_mut().zip(batch) {
        for i in 0..d {
            x[i] = scale * (c.out[i] - mu[i]);
        }
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] += x[i] * x[j] / (n - 1.);
            }
        }
    }
    for i in 0..d {
        let sd = (cov[i * d + i] + 1e-4).sqrt();
        for j in 0..d {
            cov[i * d + j] *= 0.16;
        }
        cov[i * d + i] = if sd < 0.85 { -0.5 / sd } else { 0. };
    }
    centered
        .iter()
        .map(|x| {
            let mut grad = [0.; MAX_D];
            for i in 0..d {
                grad[i] = inner(&cov[i * d..(i + 1) * d], &x[..d]) * scale / ((n - 1.) * d as f32);
            }
            grad
        })
        .collect()
}

// Hyperspherical Gram isotropy regularizer for full-space unit outputs:
// derivative of (lambda / (n * (n - 1))) * sum_{a != b} (y_a · y_b)^2.
// Minimizing sum (y_a · y_b)^2 = Tr((Y^T Y)^2) directly prevents rank collapse
// on dominant relations in O(BATCH^2 * d) without materializing a d x d matrix.
fn gram_isotropy(batch: &[Cache], d: usize, lambda: f32) -> Vec<Vec<f32>> {
    let n = batch.len();
    if n < 2 || lambda <= 0. {
        return vec![vec![0.; d]; n];
    }
    let scale = 2. * lambda / (n * (n - 1)) as f32;
    let mut grads = vec![vec![0.; d]; n];
    for a in 0..n {
        let ya = &batch[a].out[..d];
        for b in (a + 1)..n {
            let yb = &batch[b].out[..d];
            let coeff = scale * inner(ya, yb);
            for k in 0..d {
                grads[a][k] += coeff * yb[k];
                grads[b][k] += coeff * ya[k];
            }
        }
    }
    grads
}

fn shuffle<T>(xs: &mut [T], rng: &mut SplitMix) {
    for i in (1..xs.len()).rev() {
        xs.swap(i, rng.next_u64() as usize % (i + 1));
    }
}

// A relation and its inverse share the same continuity policy.
fn hard_self_negative(types: &[String], relation: usize) -> bool {
    !matches!(types[relation / 2].as_str(), "chrono_next" | "happened_before")
}

// Refit uses the selected number of updates and the original LR schedule.
pub(super) fn fit_residual_mlp<T: AsRef<[f32]> + Sync>(
    inputs: &[T],
    queries: &[Query],
    d: usize,
    types: &[String],
    limit: usize,
    refit: Option<usize>,
    full: bool,
) -> Option<ResidualMlp> {
    let z: Vec<_> = inputs.iter().map(|x| &x.as_ref()[..d]).collect();
    let mut model = ResidualMlp::init(d, 2 * types.len(), full);
    let tau = if full { 0.07 } else { 0.10 };
    let mut rng = SplitMix(0x5eed);
    // Hold out validation queries from the tail of the training set (unseen late pairs)
    // so early stopping tracks forward generalization rather than memorizing shared hubs.
    let val_count = if refit.is_some() { 0 } else { queries.len() / 10 };
    let val_start = queries.len().saturating_sub(val_count);
    let held: HashSet<_> = queries[val_start..]
        .iter()
        .map(|&(s, t, _)| pair(s, t))
        .collect();
    let (validation, mut train): (Vec<_>, Vec<_>) = queries
        .iter()
        .copied()
        .partition(|&(s, t, _)| held.contains(&pair(s, t)));
    if train.is_empty() {
        return None;
    }
    let mut known = HashSet::new();
    let mut pool = Vec::new();
    for &(s, t, r) in &train {
        known.insert((s, t, r));
        pool.extend([s, t]);
    }
    pool.sort_unstable();
    pool.dedup();
    let mut best = model.clone();
    let val_slice = &validation[..validation.len().min(256)];
    let mut val_negs: Vec<usize> = val_slice.iter().map(|&(_, t, _)| t).collect();
    val_negs.sort_unstable();
    val_negs.dedup();
    if val_negs.len() > 64 {
        let step = val_negs.len().div_ceil(64);
        val_negs = val_negs.into_iter().step_by(step).take(64).collect();
    }
    let validation_loss = |net: &ResidualMlp| {
        if val_slice.is_empty() {
            return 0.;
        }
        val_slice
            .iter()
            .map(|&(s, t, r)| {
                let p = net.predict_unit(z[s], r);
                if full {
                    // Contrastive validation loss aligned with ranking over persistence (s) + targets.
                    let pos = inner(&p, z[t]) / tau;
                    let mut max_logit = pos;
                    let mut logits = Vec::with_capacity(val_negs.len() + 2);
                    logits.push(pos);
                    if hard_self_negative(types, r) {
                        let self_logit = inner(&p, z[s]) / tau;
                        max_logit = max_logit.max(self_logit);
                        logits.push(self_logit);
                    }
                    for &c in &val_negs {
                        if c != s && c != t && !known.contains(&(s, c, r)) {
                            let l = inner(&p, z[c]) / tau;
                            max_logit = max_logit.max(l);
                            logits.push(l);
                        }
                    }
                    let sum_exp: f32 = logits.iter().map(|&l| (l - max_logit).exp()).sum();
                    max_logit + sum_exp.ln() - pos
                } else {
                    1. - inner(&p, z[t])
                }
            })
            .sum::<f32>()
            / val_slice.len() as f32
    };
    let mut best_loss = if full { validation_loss(&model) } else { f32::INFINITY };
    let mut m = vec![0.; model.weights.len()];
    let mut v = m.clone();
    let warmup = limit.div_ceil(20);
    let mut cursor = train.len();
    for step in 1..=refit.unwrap_or(limit) {
        let batch: Vec<_> = (0..BATCH)
            .map(|_| {
                if cursor == train.len() {
                    shuffle(&mut train, &mut rng);
                    cursor = 0;
                }
                cursor += 1;
                train[cursor - 1]
            })
            .collect();
        let cache: Vec<_> = batch.iter().map(|&(s, _, r)| model.forward(z[s], r)).collect();
        let reg = (!full).then(|| vicreg(&cache, d));
        let full_reg = full.then(|| gram_isotropy(&cache, d, 0.5));
        let seed = rng.next_u64();
        // Indexed collect followed by a serial fold fixes floating point addition order.
        let chunks: Vec<_> = (0..4)
            .into_par_iter()
            .map(|chunk| {
                let mut rng = SplitMix(seed ^ chunk as u64);
                let mut g = vec![0.; model.weights.len()];
                for i in chunk * BATCH / 4..(chunk + 1) * BATCH / 4 {
                    let (s, t, r) = batch[i];
                    let p = &cache[i].out[..d];
                    let mut ids = [0; BATCH + 34];
                    ids[0] = t;
                    let mut len = 1;
                    if hard_self_negative(types, r) {
                        ids[1] = s;
                        len += 1;
                    }
                    for c in batch
                        .iter()
                        .map(|q| q.1)
                        .chain((0..32).map(|_| pool[rng.next_u64() as usize % pool.len()]))
                    {
                        if c != s && !known.contains(&(s, c, r)) {
                            ids[len] = c;
                            len += 1;
                        }
                    }
                    let mut logits = [0.; BATCH + 34];
                    let mut sum = 0.;
                    for j in 0..len {
                        logits[j] = (inner(p, &z[ids[j]][..d]) / tau).exp();
                        sum += logits[j];
                    }
                    let mut dy = if let Some(reg) = reg.as_ref() {
                        reg[i][..d].to_vec()
                    } else if let Some(reg) = full_reg.as_ref() {
                        reg[i].clone()
                    } else {
                        vec![0.; d]
                    };
                    for j in 0..len {
                        let a = (logits[j] / sum - f32::from(j == 0)) / (tau * BATCH as f32);
                        for k in 0..d {
                            dy[k] += a * z[ids[j]][k];
                        }
                    }
                    model.backward(z[s], r, &cache[i], &dy, &mut g);
                }
                g
            })
            .collect();
        let mut grad = vec![0.; m.len()];
        for g in chunks {
            for (a, b) in grad.iter_mut().zip(g) {
                *a += b;
            }
        }
        let length = norm(&grad);
        if !length.is_finite() {
            return None;
        }
        let clip = 5. / length.max(5.);
        let lr = if full {
            let phase = (step - 1) as f32 / limit.saturating_sub(1).max(1) as f32;
            0.0001 + 0.00095 * (1. + (std::f32::consts::PI * phase).cos())
        } else if step <= warmup {
            0.003 * step as f32 / warmup as f32
        } else {
            let phase = (step - warmup) as f32 / (limit - warmup) as f32;
            0.0001 + 0.00145 * (1. + (std::f32::consts::PI * phase).cos())
        };
        model.update(&grad, &mut m, &mut v, step, lr, clip)?;
        if refit.is_none() && (step % 10 == 0 || step == limit) {
            let loss = validation_loss(&model);
            if !loss.is_finite() {
                return None;
            }
            if loss < best_loss - 0.001 {
                best_loss = loss;
                best = model.clone();
            }
            if (step >= warmup + 120 && step >= best.steps + 60) || loss < 0.001 {
                break;
            }
        }
    }
    Some(if refit.is_some() { model } else { best })
}

#[test]
fn normalized_film_backward_matches_central_differences() {
    let mut m = ResidualMlp::new(32, 2);
    let mut z = [0.; MAX_D];
    z[..2].copy_from_slice(&[0.6, -0.8]);
    let mut dy = [0.; MAX_D];
    dy[..3].copy_from_slice(&[0.2, 0.3, -0.7]);
    let b = m.offset(1);
    m.weights[34 * H] = 0.3;
    m.weights[b] = 0.4;
    m.weights[b + H] = 0.2;
    m.weights[b + 2 * H] = 0.1;
    let mut g = vec![0.; m.weights.len()];
    m.backward(&z, 1, &m.forward(&z, 1), &dy, &mut g);
    for i in [0, 34 * H, b, b + H, b + 2 * H] {
        let w = m.weights[i];
        m.weights[i] = w + 0.001;
        let plus = inner(&m.forward(&z, 1).out, &dy);
        m.weights[i] = w - 0.001;
        let minus = inner(&m.forward(&z, 1).out, &dy);
        m.weights[i] = w;
        assert!(((plus - minus) / 0.002 - g[i]).abs() < 1e-4, "weight {i}");
    }
}

#[test]
fn extension_locks_prefix_and_orders_complement_by_variance() {
    let mut rng = SplitMix(123);
    let data: Vec<Vec<_>> = (0..160).map(|_| (0..128).map(|_| rng.next_f32()).collect()).collect();
    let raw: Vec<_> = data.iter().map(Vec::as_slice).collect();
    let base = Projection::fit(&raw, 7).unwrap();
    let q = DynamicsProjection::fit_extending_basis(&base, &raw, 128);
    assert_eq!(&q.basis[..base.basis.len()], base.basis.as_slice());
    assert_eq!(q.rank, 128);
    let encoded = q.encode(&raw, &base.mean);
    let mut previous = f64::INFINITY;
    for (i, row) in q.basis.chunks_exact(128).enumerate() {
        for (j, other) in q.basis.chunks_exact(128).enumerate().take(i + 1) {
            assert!((dot64(row, other) - f64::from(i == j)).abs() < 1e-5);
        }
        let variance = encoded.iter().map(|x| (x[i] as f64).powi(2)).sum::<f64>();
        assert!(i == LATENT_DIM || variance <= previous + 1e-4);
        previous = variance;
    }
}

#[test]
fn full_space_gate_gradient_opens_from_exact_identity() {
    let mut net = ResidualMlp::init(768, 2, true);
    let mut x = vec![0.; 768];
    x[0] = 1.;
    let mut dy = vec![0.; 768];
    dy[767] = 1.;
    let gate = net.offset(1) + 2 * H + 768;
    let c = net.forward(&x, 1);
    assert_eq!(c.out, x);
    let mut grad = vec![0.; net.weights.len()];
    net.backward(&x, 1, &c, &dy, &mut grad);
    net.weights[gate] = 0.001;
    let plus = net.forward(&x, 1).out[767];
    net.weights[gate] = -0.001;
    let minus = net.forward(&x, 1).out[767];
    assert!(grad[gate].abs() > 1e-8);
    assert!(((plus - minus) / 0.002 - grad[gate]).abs() < 1e-6);
    assert_eq!(net.forward(&x, 0).out, x);
}

#[test]
fn pr8_self_negative_policy_applies_in_both_directions() {
    let names = ["analogous_to", "verified_bridge", "chrono_next", "happened_before"].map(String::from);
    for r in 0..8 {
        assert_eq!(hard_self_negative(&names, r), r < 4);
    }
}
