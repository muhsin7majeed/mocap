//! Whole-clip motion solver. Estimates joint trajectories, camera poses, focal lengths,
//! sub-frame sync and bone lengths together, from 2D tracks plus a weak monocular 3D guess.
//! Levenberg-Marquardt with Cauchy losses. The normal matrix is banded (joints over time) with
//! a small dense border (cameras, bone lengths), so cost grows linearly with clip length.
#![allow(static_mut_refs)]
#![allow(clippy::needless_range_loop)]

const K: usize = 23;
const F: usize = K * 3; // unknowns per frame
const BW: usize = 2 * F; // half bandwidth: acceleration term links frame t with t+2
const NP: usize = 8; // rotvec, translation, log focal, time offset (frames)
const HIPS: [usize; 2] = [8, 18];
const NRIGID: usize = 24;
const NB: usize = 29;
/// Joint pairs. The first NRIGID keep a constant length, the rest (torso) may flex.
const BONES: [(usize, usize); NB] = [
    (3, 4), (4, 5), (5, 6), (5, 7), (6, 7), (8, 9), (9, 10), (10, 11), (10, 12), (12, 11),
    (13, 14), (14, 15), (15, 16), (15, 17), (16, 17), (18, 19), (19, 20), (20, 21), (20, 22), (22, 21),
    (8, 18), (1, 2), (0, 1), (0, 2),
    (3, 13), (3, 8), (13, 18), (3, 18), (13, 8),
];
const LEG: [usize; 4] = [5, 6, 15, 16];
type M3 = [[f64; 3]; 3];
type V3 = [f64; 3];

fn mv(m: &M3, v: V3) -> V3 {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}
fn tmv(m: &M3, v: V3) -> V3 {
    [0, 1, 2].map(|i| m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2])
}
fn rodrigues(w: &[f64]) -> M3 {
    let th = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    let (a, b) = if th < 1e-8 { (1.0, 0.5) } else { (th.sin() / th, (1.0 - th.cos()) / (th * th)) };
    let (x, y, z) = (w[0], w[1], w[2]);
    let c = 1.0 - b * th * th;
    [
        [c + b * x * x, b * x * y - a * z, b * x * z + a * y],
        [b * x * y + a * z, c + b * y * y, b * y * z - a * x],
        [b * x * z - a * y, b * y * z + a * x, c + b * z * z],
    ]
}
/// Weighted rigid alignment a -> b (Horn's quaternion method). Returns rotvec and translation.
fn rigid(a: &[V3], b: &[V3], w: &[f64]) -> (V3, V3) {
    let sw: f64 = w.iter().sum::<f64>().max(1e-12);
    let (mut ma, mut mb) = ([0.0; 3], [0.0; 3]);
    for i in 0..a.len() { for d in 0..3 { ma[d] += w[i] * a[i][d] / sw; mb[d] += w[i] * b[i][d] / sw; } }
    let mut s = [[0.0; 3]; 3];
    for i in 0..a.len() { for r in 0..3 { for c in 0..3 { s[r][c] += w[i] * (a[i][r] - ma[r]) * (b[i][c] - mb[c]); } } }
    let mut n = [
        [s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]],
        [0.0, s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2]],
        [0.0, 0.0, -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1]],
        [0.0, 0.0, 0.0, -s[0][0] - s[1][1] + s[2][2]],
    ];
    for i in 0..4 { for j in 0..i { n[i][j] = n[j][i]; } }
    let mut v = [[0.0; 4]; 4];
    for i in 0..4 { v[i][i] = 1.0; }
    for _ in 0..40 {
        for p in 0..3 { for q in p + 1..4 {
            if n[p][q].abs() < 1e-14 { continue; }
            let th = 0.5 * (2.0 * n[p][q]).atan2(n[q][q] - n[p][p]);
            let (sn, cs) = th.sin_cos();
            for k in 0..4 { let (x, y) = (n[k][p], n[k][q]); n[k][p] = cs * x - sn * y; n[k][q] = sn * x + cs * y; }
            for k in 0..4 { let (x, y) = (n[p][k], n[q][k]); n[p][k] = cs * x - sn * y; n[q][k] = sn * x + cs * y; }
            for k in 0..4 { let (x, y) = (v[k][p], v[k][q]); v[k][p] = cs * x - sn * y; v[k][q] = sn * x + cs * y; }
        } }
    }
    let m = (0..4).max_by(|&i, &j| n[i][i].total_cmp(&n[j][j])).unwrap();
    let mut q = [v[0][m], v[1][m], v[2][m], v[3][m]];
    if q[0] < 0.0 { q = q.map(|x| -x); }
    let sn = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let k = if sn < 1e-12 { 2.0 } else { 2.0 * sn.atan2(q[0]) / sn };
    let rv = [q[1] * k, q[2] * k, q[3] * k];
    let r = mv(&rodrigues(&rv), ma);
    (rv, [mb[0] - r[0], mb[1] - r[1], mb[2] - r[2]])
}
fn median(mut v: Vec<f64>) -> f64 { v.sort_by(f64::total_cmp); v[v.len() / 2] }
fn dist(a: V3, b: V3) -> f64 { ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() }
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0; 4];
    let (ca, cb) = (a.chunks_exact(4), b.chunks_exact(4));
    let t: f64 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) { for i in 0..4 { s[i] += x[i] * y[i]; } }
    s[0] + s[1] + s[2] + s[3] + t
}

struct Solver {
    t: usize, v: usize,
    uv: Vec<f64>, conf: Vec<f64>, m3d: Vec<f64>, px: Vec<f64>, body: f64, mono: V3,
    x: Vec<f64>, cams: Vec<f64>, cams0: Vec<f64>, len: Vec<f64>, lam: f64,
}
/// Normal equations: banded block a, border b, corner c.
struct Normal { n: usize, p: usize, a: Vec<f64>, b: Vec<f64>, c: Vec<f64>, g: Vec<f64> }
impl Normal {
    fn new(n: usize, p: usize) -> Self { Normal { n, p, a: vec![0.0; n * (BW + 1)], b: vec![0.0; n * p], c: vec![0.0; p * p], g: vec![0.0; n + p] } }
    /// Adds one residual row: `w` is the squared weight.
    #[inline]
    fn add(&mut self, cols: &[usize], vals: &[f64], r: f64, w: f64) {
        for i in 0..cols.len() {
            let (ci, wi) = (cols[i], vals[i] * w);
            self.g[ci] += wi * r;
            for j in 0..cols.len() {
                let cj = cols[j];
                if cj > ci { continue; }
                let val = wi * vals[j];
                if ci < self.n { self.a[ci * (BW + 1) + BW + cj - ci] += val; }
                else if cj < self.n { self.b[cj * self.p + ci - self.n] += val; }
                else { self.c[(ci - self.n) * self.p + cj - self.n] += val; }
            }
        }
    }
    fn solve(&self, lam: f64) -> Option<Vec<f64>> {
        let (n, p, s) = (self.n, self.p, BW + 1);
        let mut l = self.a.clone();
        for i in 0..n { l[i * s + BW] = l[i * s + BW] * (1.0 + lam) + 1e-9; }
        for i in 0..n {
            let j0 = i.saturating_sub(BW);
            for j in j0..=i {
                let k0 = j0.max(j.saturating_sub(BW));
                let (head, tail) = l.split_at_mut(i * s);
                let ri = &mut tail[..s];
                let sum = if i == j { dot(&ri[BW + k0 - i..BW], &ri[BW + k0 - i..BW]) }
                    else { dot(&ri[BW + k0 - i..BW + j - i], &head[j * s + BW + k0 - j..j * s + BW]) };
                let v = ri[BW + j - i] - sum;
                if i == j { if v <= 0.0 { return None; } ri[BW] = v.sqrt(); } else { ri[BW + j - i] = v / head[j * s + BW]; }
            }
        }
        // forward-substitute border and gradient together
        let q = p + 1;
        let mut y = vec![0.0; n * q];
        for i in 0..n {
            for k in 0..p { y[i * q + k] = self.b[i * p + k]; }
            y[i * q + p] = -self.g[i];
            for j in i.saturating_sub(BW)..i {
                let f = l[i * s + BW + j - i];
                if f == 0.0 { continue; }
                let (h, t) = y.split_at_mut(i * q);
                for k in 0..q { t[k] -= f * h[j * q + k]; }
            }
            let d = l[i * s + BW];
            for k in 0..q { y[i * q + k] /= d; }
        }
        let mut c = self.c.clone();
        let mut z: Vec<f64> = self.g[n..].iter().map(|g| -g).collect();
        for i in 0..p { c[i * p + i] = c[i * p + i] * (1.0 + lam) + 1e-9; }
        for r in 0..n { for i in 0..p {
            let f = y[r * q + i];
            if f == 0.0 { continue; }
            for j in 0..=i { c[i * p + j] -= f * y[r * q + j]; }
            z[i] -= f * y[r * q + p];
        } }
        for i in 0..p { for j in 0..=i {
            let mut v = c[i * p + j];
            for k in 0..j { v -= c[i * p + k] * c[j * p + k]; }
            if i == j { if v <= 0.0 { return None; } c[i * p + i] = v.sqrt(); } else { c[i * p + j] = v / c[j * p + j]; }
        } }
        for i in 0..p { for k in 0..i { z[i] -= c[i * p + k] * z[k]; } z[i] /= c[i * p + i]; }
        for i in (0..p).rev() { for k in i + 1..p { z[i] -= c[k * p + i] * z[k]; } z[i] /= c[i * p + i]; }
        let mut x: Vec<f64> = (0..n).map(|i| { let mut v = y[i * q + p]; for k in 0..p { v -= y[i * q + k] * z[k]; } v }).collect();
        for i in (0..n).rev() {
            x[i] /= l[i * s + BW];
            let xi = x[i];
            for j in i.saturating_sub(BW)..i { x[j] -= l[i * s + BW + j - i] * xi; }
        }
        x.extend(z);
        Some(x)
    }
}
fn cauchy(q2: f64, c2: f64) -> (f64, f64) { (1.0 / (1.0 + q2 / c2), c2 * (1.0 + q2 / c2).ln()) }

impl Solver {
    fn new(t: usize, v: usize, uv: Vec<f64>, conf: Vec<f64>, mut m3d: Vec<f64>, px: Vec<f64>, f0: &[f64], body: f64) -> Self {
        let g = |a: &[f64], i: usize, f: usize, k: usize| { let o = ((i * t + f) * K + k) * 3; [a[o], a[o + 1], a[o + 2]] };
        // The tracker's 3D guess has a generic body size: rescale it to this performer.
        for i in 0..v {
            let leg = median((0..t).map(|f| [8, 18].iter().map(|&h| dist(g(&m3d, i, f, h), g(&m3d, i, f, h + 1)) + dist(g(&m3d, i, f, h + 1), g(&m3d, i, f, h + 2))).sum::<f64>() / 2.0).collect());
            let s = if leg > 1e-3 { body / leg } else { 1.0 };
            m3d[i * t * F..(i + 1) * t * F].iter_mut().for_each(|x| *x *= s);
        }
        // Place each monocular guess in front of its camera so that it matches the 2D points.
        let mut placed: Vec<Vec<V3>> = vec![];
        for i in 0..v {
            let mut out = Vec::with_capacity(t * K);
            let mut last = [0.0, 0.0, 3.5];
            for f in 0..t {
                let (mut a, mut b, mut any) = ([[0.0; 3]; 3], [0.0; 3], 0.0);
                for k in 0..K {
                    let w = conf[(i * t + f) * K + k].min(1.0); any += w;
                    let m = g(&m3d, i, f, k);
                    for d in 0..2 {
                        let n = uv[((i * t + f) * K + k) * 2 + d] / f0[i];
                        let mut row = [0.0; 3]; row[d] = w; row[2] = -w * n;
                        let r = w * (n * m[2] - m[d]);
                        for x in 0..3 { b[x] += row[x] * r; for y in 0..3 { a[x][y] += row[x] * row[y]; } }
                    }
                }
                if any > 2.0 {
                    let det = |m: &M3| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
                    let d = det(&a);
                    if d.abs() > 1e-9 {
                        let s = [0, 1, 2].map(|c| { let mut m = a; for r in 0..3 { m[r][c] = b[r]; } det(&m) / d });
                        if s[2] > 0.3 && s[2] < 20.0 { last = s; }
                    }
                }
                for k in 0..K { let m = g(&m3d, i, f, k); out.push([m[0] + last[0], m[1] + last[1], m[2] + last[2]]); }
            }
            placed.push(out);
        }
        let mut cams = vec![0.0; v * NP];
        for i in 0..v {
            if i > 0 {
                let w: Vec<f64> = (0..t * K).map(|j| conf[j].min(1.0) * conf[i * t * K + j].min(1.0)).collect();
                let (r, tr) = rigid(&placed[0], &placed[i], &w);
                cams[i * NP..i * NP + 3].copy_from_slice(&r); cams[i * NP + 3..i * NP + 6].copy_from_slice(&tr);
            }
            cams[i * NP + 6] = f0[i].ln();
        }
        let mut x = vec![0.0; t * F];
        for j in 0..t * K {
            let (mut s, mut sw) = ([0.0; 3], 0.0);
            for i in 0..v {
                let c = &cams[i * NP..]; let w = conf[i * t * K + j].min(1.0) + 1e-3; let p = placed[i][j];
                let q = tmv(&rodrigues(c), [p[0] - c[3], p[1] - c[4], p[2] - c[5]]);
                for d in 0..3 { s[d] += w * q[d]; } sw += w;
            }
            for d in 0..3 { x[j * 3 + d] = s[d] / sw; }
        }
        let len = BONES.iter().map(|&(a, b)| median((0..t).map(|f| dist(g(&x, 0, f, a), g(&x, 0, f, b))).collect()).max(1e-3).ln()).collect();
        let m = if v > 1 { 2.5 } else { 1.0 }; // geometry should decide once there is parallax
        Solver { t, v, uv, conf, m3d, px, body, mono: [0.05 * m, 0.05 * m, 0.12 * m], cams0: cams.clone(), x, cams, len, lam: 1e-3 }
    }
    /// Robust cost; accumulates normal equations when `n` is given.
    fn eval(&self, x: &[f64], cams: &[f64], len: &[f64], mut n: Option<&mut Normal>) -> f64 {
        let (t, v) = (self.t, self.v);
        let (oc, ol) = (t * F, t * F + v * NP);
        let p3 = |f: usize, k: usize| { let o = f * F + k * 3; [x[o], x[o + 1], x[o + 2]] };
        let mut cost = 0.0;
        for i in 0..v {
            let c = &cams[i * NP..(i + 1) * NP];
            let r = rodrigues(c);
            let mut pert: Vec<([f64; NP], M3)> = vec![];
            if n.is_some() { for d in 0..NP { let mut q = [0.0; NP]; q.copy_from_slice(c); q[d] += 1e-5; pert.push((q, rodrigues(&q))); } }
            let proj = |p: V3, vel: V3, c: &[f64], r: &M3| {
                let q = mv(r, [p[0] + c[7] * vel[0], p[1] + c[7] * vel[1], p[2] + c[7] * vel[2]]);
                let q = [q[0] + c[3], q[1] + c[4], q[2] + c[5]]; let z = q[2].max(0.2); let f = c[6].exp();
                (q, z, f, [f * q[0] / z, f * q[1] / z])
            };
            for f in 0..t { for k in 0..K {
                let j = (i * t + f) * K + k; let conf = self.conf[j];
                if conf <= 0.0 { continue; }
                let p = p3(f, k);
                let (f0, f1) = (f.saturating_sub(1), (f + 1).min(t - 1));
                let (a, b) = (p3(f0, k), p3(f1, k)); let h = (f1 - f0).max(1) as f64;
                let vel = [(b[0] - a[0]) / h, (b[1] - a[1]) / h, (b[2] - a[2]) / h];
                let (q, z, fo, u) = proj(p, vel, c, &r);
                let e = [u[0] - self.uv[j * 2], u[1] - self.uv[j * 2 + 1]];
                let s2 = (conf.max(0.05).powf(1.5) / self.px[i]).powi(2);
                let (w, co) = cauchy((e[0] * e[0] + e[1] * e[1]) * s2, 9.0); cost += co;
                if let Some(n) = n.as_deref_mut() {
                    let o = f * F + k * 3;
                    let pj: Vec<[f64; 2]> = pert.iter().map(|(c2, r2)| proj(p, vel, c2, r2).3).collect();
                    for d in 0..2 {
                        let (mut cols, mut vals) = ([0usize; 3 + NP], [0.0; 3 + NP]);
                        for m in 0..3 { cols[m] = o + m; vals[m] = fo / z * r[d][m] - fo * q[d] / (z * z) * r[2][m]; }
                        for m in 0..NP { cols[3 + m] = oc + i * NP + m; vals[3 + m] = (pj[m][d] - u[d]) / 1e-5; }
                        n.add(&cols, &vals, e[d], w * s2);
                    }
                }
                // monocular shape guess, relative to mid-hip; errors are correlated over ~8 frames
                let (hl, hr) = (p3(f, HIPS[0]), p3(f, HIPS[1]));
                let rel = mv(&r, [0, 1, 2].map(|d| p[d] - (hl[d] + hr[d]) / 2.0));
                for d in 0..3 {
                    let e = rel[d] - self.m3d[j * 3 + d];
                    let s = self.mono[d] * (1.5 - 0.5 * conf.min(1.0)) * 8f64.sqrt();
                    let (w, co) = cauchy(e * e / (s * s), 9.0); cost += co;
                    if let Some(n) = n.as_deref_mut() {
                        let (mut cols, mut vals) = ([0usize; 9], [0.0; 9]);
                        for (b, (jt, sc)) in [(k, 1.0), (HIPS[0], -0.5), (HIPS[1], -0.5)].into_iter().enumerate() {
                            for m in 0..3 { cols[b * 3 + m] = f * F + jt * 3 + m; vals[b * 3 + m] = sc * r[d][m]; }
                        }
                        n.add_dup(&cols, &vals, e, w / (s * s));
                    }
                }
            } }
        }
        for f in 0..t { for (b, &(i, j)) in BONES.iter().enumerate() {
            let (p, q) = (p3(f, i), p3(f, j)); let l = dist(p, q).max(1e-6); let l0 = len[b].exp();
            let w = if b < NRIGID { 1.0 / 0.004f64 } else { 1.0 / 0.03 }.powi(2); let e = l - l0; cost += e * e * w;
            if let Some(n) = n.as_deref_mut() {
                let u = [0, 1, 2].map(|d| (p[d] - q[d]) / l); let (a, c) = (f * F + i * 3, f * F + j * 3);
                n.add(&[a, a + 1, a + 2, c, c + 1, c + 2, ol + b], &[u[0], u[1], u[2], -u[0], -u[1], -u[2], -l0], e, w);
            }
        } }
        let sw = 1.0 / (0.004f64 * 0.004);
        for f in 1..t - 1 { for m in 0..F {
            let o = f * F + m; let e = x[o + F] - 2.0 * x[o] + x[o - F];
            let (w, co) = cauchy(e * e * sw, 16.0); cost += co;
            if let Some(n) = n.as_deref_mut() { n.add(&[o + F, o, o - F], &[1.0, -2.0, 1.0], e, w * sw); }
        } }
        let e = LEG.iter().map(|&b| len[b].exp()).sum::<f64>() / 2.0 - self.body; let w = 1.0 / 0.0005f64.powi(2); cost += e * e * w;
        if let Some(n) = n.as_deref_mut() { n.add(&LEG.map(|b| ol + b), &LEG.map(|b| len[b].exp() / 2.0), e, w); }
        for i in 0..v { for d in 0..NP {
            // the first camera defines the world
            let s: f64 = match (i, d) { (_, 6) => 0.06, (0, _) => 1e-6, (_, 7) => 0.5, _ => 1e3 };
            let e = cams[i * NP + d] - self.cams0[i * NP + d]; cost += e * e / (s * s);
            if let Some(n) = n.as_deref_mut() { n.add(&[oc + i * NP + d], &[1.0], e, 1.0 / (s * s)); }
        } }
        cost
    }
    fn step(&mut self) -> f64 {
        let (nx, p) = (self.t * F, self.v * NP + NB);
        let mut n = Normal::new(nx, p);
        let c0 = self.eval(&self.x, &self.cams, &self.len, Some(&mut n));
        for _ in 0..7 {
            if let Some(dx) = n.solve(self.lam) {
                let add = |a: &[f64], o: usize| a.iter().enumerate().map(|(i, v)| v + dx[o + i]).collect::<Vec<f64>>();
                let (x, c, l) = (add(&self.x, 0), add(&self.cams, nx), add(&self.len, nx + self.v * NP));
                let c1 = self.eval(&x, &c, &l, None);
                if c1 < c0 { self.x = x; self.cams = c; self.len = l; self.lam = (self.lam / 5.0).max(1e-7); return c1; }
            }
            self.lam *= 8.0;
        }
        c0
    }
}
impl Normal {
    /// As `add`, but tolerates repeated columns (a hip joint measured relative to the hips).
    fn add_dup(&mut self, cols: &[usize; 9], vals: &[f64; 9], r: f64, w: f64) {
        let (mut c, mut v, mut m) = ([0usize; 9], [0.0; 9], 0);
        for i in 0..9 { match c[..m].iter().position(|&x| x == cols[i]) { Some(j) => v[j] += vals[i], None => { c[m] = cols[i]; v[m] = vals[i]; m += 1; } } }
        self.add(&c[..m], &v[..m], r, w);
    }
}

static mut S: Option<Solver> = None;
#[no_mangle]
pub extern "C" fn alloc(n: usize) -> *mut f64 { let mut v = vec![0.0f64; n]; let p = v.as_mut_ptr(); std::mem::forget(v); p }
/// # Safety
/// Pointers must come from `alloc` with matching sizes; ownership moves here.
#[no_mangle]
pub unsafe extern "C" fn init(t: usize, v: usize, uv: *mut f64, conf: *mut f64, m3d: *mut f64, px: *mut f64, f0: *mut f64, body: f64) {
    let take = |p: *mut f64, n: usize| Vec::from_raw_parts(p, n, n);
    let f0 = take(f0, v);
    S = Some(Solver::new(t, v, take(uv, v * t * K * 2), take(conf, v * t * K), take(m3d, v * t * F), take(px, v), &f0, body));
}
#[no_mangle]
pub extern "C" fn step() -> f64 { unsafe { S.as_mut().map_or(-1.0, |s| s.step()) } }
#[no_mangle]
pub extern "C" fn joints() -> *const f64 { unsafe { S.as_ref().unwrap().x.as_ptr() } }
#[no_mangle]
pub extern "C" fn cameras() -> *const f64 { unsafe { S.as_ref().unwrap().cams.as_ptr() } }
