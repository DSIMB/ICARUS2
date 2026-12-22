//! Candidate placement refinement and seed grid scoring of ICARUS2 (`align::refine_from`) on the GPU,
//! one warp (32 threads) per candidate: all 32 lanes share the anti-diagonal DP wavefront and the
//! Horn/IRLS f64 superposition products, accumulating in exact CPU order. Built via `scripts/build_kernels.sh`
//! (`cargo oxide build --arch sm_75 --no-fmad`); buffer layouts match `src/gpu.rs`.
use cuda_device::{SharedArray, cuda_module, kernel, thread, warp};

const DIAG: u8 = 1;
const UP: u8 = 2;
const LEFT: u8 = 3;
const REFINE_GAIN_STOP: f64 = 0.002;
const BAND_FIRST: i64 = 20;
const BAND: i64 = 14;
const GAP: f32 = -0.6;
pub const CAND: usize = 24;
pub const JOB: usize = 8;
pub const OUT: usize = 16;

/// Profiling (feature `prof`): cycle counters per candidate, `NPH` u64 each: the phases below, then
/// the total and the number of rounds, then event counts (`PH_N*`).
pub const NPH: usize = 24;
pub const PH_APPLY: usize = 0;
pub const PH_GO_SWEEP: usize = 1;
pub const PH_GO_BACK: usize = 2;
pub const PH_BAND_BOUNDS: usize = 3;
pub const PH_BAND_SWEEP: usize = 4;
pub const PH_BAND_BACK: usize = 5;
pub const PH_CENTERS: usize = 6;
pub const PH_GATHER: usize = 7;
pub const PH_SCORE: usize = 8;
pub const PH_WEIGHTS: usize = 9;
pub const PH_SUP_A: usize = 10;
pub const PH_SUP_B: usize = 11;
pub const PH_HORN: usize = 12;
pub const PH_REST: usize = 13;
pub const PH_TOTAL: usize = 14;
pub const PH_ROUNDS: usize = 15;
/// superpositions, Jacobi fallbacks in Horn, Newton steps, pairs summed by the superpositions, scores,
/// pairs scored, candidate length, target length
pub const PH_NSUP: usize = 16;
pub const PH_NJAC: usize = 17;
pub const PH_NNEWT: usize = 18;
pub const PH_NPSUP: usize = 19;
pub const PH_NSCORE: usize = 20;
pub const PH_NPSCORE: usize = 21;
pub const PH_LEN: usize = 22;
pub const PH_NT: usize = 23;

/// The cycles since `*t` added to phase `ph` of `pf` (lane 0's counters; null elsewhere or without
/// the feature `prof`, where it does nothing).
#[inline(always)]
unsafe fn tick(pf: *mut u64, ph: usize, t: &mut u64) {
    #[cfg(feature = "prof")]
    unsafe {
        let now = cuda_device::debug::clock64();
        if !pf.is_null() {
            *pf.add(ph) += now - *t;
        }
        *t = now;
    }
    #[cfg(not(feature = "prof"))]
    {
        let _ = (pf, ph, t);
    }
}

/// `v` added to event counter `ph` of `pf` (feature `prof`; nothing otherwise).
#[inline(always)]
unsafe fn count(pf: *mut u64, ph: usize, v: u64) {
    #[cfg(feature = "prof")]
    unsafe {
        if !pf.is_null() {
            *pf.add(ph) += v;
        }
    }
    #[cfg(not(feature = "prof"))]
    {
        let _ = (pf, ph, v);
    }
}

type Tr = ([[f64; 3]; 3], [f64; 3]);

#[inline(always)]
fn apply(tr: &Tr, x: [f64; 3]) -> [f64; 3] {
    let (r, t) = tr;
    [
        r[0][0] * x[0] + r[0][1] * x[1] + r[0][2] * x[2] + t[0],
        r[1][0] * x[0] + r[1][1] * x[1] + r[1][2] * x[2] + t[1],
        r[2][0] * x[0] + r[2][1] * x[1] + r[2][2] * x[2] + t[2],
    ]
}

#[inline(always)]
fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

#[inline(always)]
fn kernel_tm(d2: f64, inv: f64) -> f64 {
    1.0 / (1.0 + d2 * inv)
}

#[inline(always)]
fn signum(x: f64) -> f64 {
    if x != x {
        x
    } else if x.is_sign_negative() {
        -1.0
    } else {
        1.0
    }
}

/// `geom::sym4_max_eigen`.
fn sym4_max_eigen(mut a: [[f64; 4]; 4]) -> (f64, [f64; 4]) {
    let mut v = [[0.0f64; 4]; 4];
    for i in 0..4 {
        v[i][i] = 1.0;
    }
    for _sweep in 0..32 {
        let mut off = 0.0;
        for p in 0..4 {
            for q in (p + 1)..4 {
                off += a[p][q] * a[p][q];
            }
        }
        let scale = a[0][0].abs() + a[1][1].abs() + a[2][2].abs() + a[3][3].abs();
        if off <= 1e-22 * (scale * scale + 1e-300) {
            break;
        }
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = signum(theta) / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let akp = a[k][p];
                    let akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let apk = a[p][k];
                    let aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for k in 0..4 {
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut best = 0;
    for i in 1..4 {
        if a[i][i] > a[best][best] {
            best = i;
        }
    }
    (a[best][best], [v[0][best], v[1][best], v[2][best], v[3][best]])
}

#[inline(always)]
fn det3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// The coordinates of the pairs: query residue i (from s) and target residue j.
#[derive(Clone, Copy)]
struct Pts {
    q: *const f64, // q[s]
    s: usize,
    t: *const f64,
}

impl Pts {
    #[inline(always)]
    unsafe fn q(&self, i: u32) -> [f64; 3] {
        unsafe {
            let p = self.q.add(3 * (i as usize - self.s));
            [*p, *p.add(1), *p.add(2)]
        }
    }
    #[inline(always)]
    unsafe fn t(&self, j: u32) -> [f64; 3] {
        unsafe {
            let p = self.t.add(3 * j as usize);
            [*p, *p.add(1), *p.add(2)]
        }
    }
}

/// Point k of a gathered coordinate array.
#[inline(always)]
unsafe fn g3(a: *const f64, k: usize) -> [f64; 3] {
    unsafe { [*a.add(3 * k), *a.add(3 * k + 1), *a.add(3 * k + 2)] }
}

/// `v[i]` for a lane-dependent `i` (selects, so that the array stays in registers).
#[inline(always)]
fn sel4(v: &[f64; 4], i: usize) -> f64 {
    if i == 0 {
        v[0]
    } else if i == 1 {
        v[1]
    } else if i == 2 {
        v[2]
    } else {
        v[3]
    }
}

/// `a[r][c]` for lane-dependent `r`, `c`.
#[inline(always)]
fn at4(a: &[[f64; 4]; 4], r: usize, c: usize) -> f64 {
    let col = [sel4(&a[0], c), sel4(&a[1], c), sel4(&a[2], c), sel4(&a[3], c)];
    sel4(&col, r)
}

/// `minor(m, r, c)` for lane-dependent `r`, `c`.
#[inline(always)]
fn minor_sel(m: &[[f64; 4]; 4], r: usize, c: usize) -> [[f64; 3]; 3] {
    let ri = |k: usize| k + (k >= r) as usize;
    let ci = |k: usize| k + (k >= c) as usize;
    [
        [at4(m, ri(0), ci(0)), at4(m, ri(0), ci(1)), at4(m, ri(0), ci(2))],
        [at4(m, ri(1), ci(0)), at4(m, ri(1), ci(1)), at4(m, ri(1), ci(2))],
        [at4(m, ri(2), ci(0)), at4(m, ri(2), ci(1)), at4(m, ri(2), ci(2))],
    ]
}

#[inline(always)]
fn shf(v: f64, src: usize) -> f64 {
    warp::shuffle_f64(v, src as u32)
}

/// `geom::horn_max_eigen` by the warp, every lane holding `a`: the same operations, the 16 entries
/// of A², the 16 terms of tr A³, the 4 terms of det A and the 16 cofactors of A - λI each computed
/// by one lane (lane k: row k / 4, column k % 4; lanes 16-31 repeat them), gathered by shuffles and
/// added in the CPU's order by every lane. The same answer in every lane.
unsafe fn horn_warp(l: i64, a: [[f64; 4]; 4], upper: f64, pf: *mut u64) -> (f64, [f64; 4]) {
    let k = (l as usize) & 15;
    let (i, j) = (k >> 2, k & 3);
    // A² entry (i, j): a[i][0] a[0][j] + a[i][1] a[1][j] + a[i][2] a[2][j] + a[i][3] a[3][j]
    let a2 = at4(&a, i, 0) * at4(&a, 0, j) + at4(&a, i, 1) * at4(&a, 1, j) + at4(&a, i, 2) * at4(&a, 2, j)
        + at4(&a, i, 3) * at4(&a, 3, j);
    let tr2 = shf(a2, 0) + shf(a2, 5) + shf(a2, 10) + shf(a2, 15);
    // tr A³: the terms a2[i][j] a[j][i], i then j
    let p3 = a2 * at4(&a, j, i);
    let mut tr3 = 0.0;
    for src in 0..16 {
        tr3 += shf(p3, src);
    }
    // det A by the first row: term j of lane j
    let sgn = if j % 2 == 0 { 1.0 } else { -1.0 };
    let dt = sgn * at4(&a, 0, j) * det3(minor_sel(&a, 0, j));
    let mut det = 0.0;
    for src in 0..4 {
        det += shf(dt, src);
    }
    let c2 = -0.5 * tr2;
    let c1 = -tr3 / 3.0;
    let c0 = det;
    let mut lam = upper.max(tr2.max(0.0).sqrt() * 0.5 + 1e-12);
    for _ in 0..60 {
        unsafe { count(pf, PH_NNEWT, 1) };
        let l2 = lam * lam;
        let f = ((l2 + c2) * lam + c1) * lam + c0;
        let df = (4.0 * l2 + 2.0 * c2) * lam + c1;
        if df.abs() < 1e-300 {
            break;
        }
        let step = f / df;
        lam -= step;
        if step.abs() <= 1e-11 * lam.abs().max(1e-12) {
            break;
        }
    }
    // cofactors of A - λI: lane k's (row i, column j); each row's squared norm
    let mut m = a;
    for d in 0..4 {
        m[d][d] -= lam;
    }
    let sg = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
    let v = sg * det3(minor_sel(&m, i, j));
    let rb = k & 12;
    let (v0, v1, v2, v3) = (shf(v, rb), shf(v, rb + 1), shf(v, rb + 2), shf(v, rb + 3));
    let n2 = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    let (mut bn2, mut br) = (0.0f64, 4usize);
    for r in 0..4 {
        let x = shf(n2, 4 * r);
        if x > bn2 {
            bn2 = x;
            br = r;
        }
    }
    // component j of the best row (0 when no row has a positive norm)
    let bj = shf(v, (4 * br + j) & 15);
    let bj = if br < 4 { bj } else { 0.0 };
    // the largest |a[r][c]|: lane k's entry, then a butterfly over the 16 lanes (max is exact in
    // any order; f64::max skips NaN like the CPU's fold, which starts at 0 for |x| >= 0)
    let mut scale = at4(&a, i, j).abs();
    for x in [8u32, 4, 2, 1] {
        scale = scale.max(warp::shuffle_xor_f64(scale, x));
    }
    let scale = scale.max(1e-300);
    if bn2.sqrt() < 1e-9 * scale * scale * scale || !lam.is_finite() {
        unsafe { count(pf, PH_NJAC, 1) };
        return sym4_max_eigen(a);
    }
    let n = bn2.sqrt();
    // component j divided by lane j (lanes 0-3), gathered
    let qj = bj / n;
    (lam, [shf(qj, 0), shf(qj, 1), shf(qj, 2), shf(qj, 3)])
}

/// `v[i]` for a lane-dependent `i` < 3.
#[inline(always)]
fn sel3(v: &[f64; 3], i: usize) -> f64 {
    if i == 0 {
        v[0]
    } else if i == 1 {
        v[1]
    } else {
        v[2]
    }
}

/// The rotation of the unit quaternion `q` and the translation `cy - R cx`, as `geom::superpose`
/// writes them, by the warp: entry e of R by lane e (0-8) with the CPU's expression for that entry
/// (a - b computed as a + (-b), the same IEEE operation), then row k of R cx and t by lane k (0-2);
/// every lane gets all of them by shuffles.
fn rot_warp(l: i64, q: [f64; 4], cx: [f64; 3], cy: [f64; 3]) -> Tr {
    let e = (l as usize) & 15;
    let e = if e < 9 { e } else { 8 };
    let (r, c) = (e / 3, e % 3);
    // diagonal: ((q0² ± q1²) ± q2²) ± q3², + for the entry's own axis
    let (t0, t1, t2, t3) = (q[0] * q[0], q[1] * q[1], q[2] * q[2], q[3] * q[3]);
    let n1 = if r == 0 { t1 } else { -t1 };
    let n2 = if r == 1 { t2 } else { -t2 };
    let n3 = if r == 2 { t3 } else { -t3 };
    let dg = ((t0 + n1) + n2) + n3;
    // off the diagonal: 2 (qa qb ± q0 qd): (0,1) and (1,0) a b d = 1 2 3; (0,2), (2,0) 1 3 2;
    // (1,2), (2,1) 2 3 1; minus for (0,1), (2,0), (1,2)
    let pair = r + c; // 1, 2 or 3 for the three unordered pairs
    let (ia, ib, id) = if pair == 1 { (1, 2, 3) } else if pair == 2 { (1, 3, 2) } else { (2, 3, 1) };
    let plus = (r == 1 && c == 0) || (r == 0 && c == 2) || (r == 2 && c == 1);
    let ab = sel4(&q, ia) * sel4(&q, ib);
    let od = q[0] * sel4(&q, id);
    let od = if plus { od } else { -od };
    let off = 2.0 * (ab + od);
    let val = if r == c { dg } else { off };
    let rot = [
        [shf(val, 0), shf(val, 1), shf(val, 2)],
        [shf(val, 3), shf(val, 4), shf(val, 5)],
        [shf(val, 6), shf(val, 7), shf(val, 8)],
    ];
    // row k of R cx and t[k] by lane k
    let k = if e < 3 { e } else { 2 };
    let (x0, x1, x2) = (shf(val, 3 * k), shf(val, 3 * k + 1), shf(val, 3 * k + 2));
    let rc = x0 * cx[0] + x1 * cx[1] + x2 * cx[2];
    let tk = sel3(&cy, k) - rc;
    (rot, [shf(tk, 0), shf(tk, 1), shf(tk, 2)])
}

/// Shared memory per warp: the terms of 32 pairs, `SHS` f64 each (odd stride: no bank conflicts).
pub const SHS: usize = 11;
pub const SH_WARP: usize = 32 * SHS;
/// Warps per block (the host launches blocks of 128 threads).
pub const WARPS: usize = 4;

/// The sums `v += term(i, la)` over the pairs in order, `nsum` of them (lane `la` < `nsum` has sum
/// `la`): the terms of each chunk of 32 pairs are computed by every lane (its pair) into the warp's
/// shared buffer `sh` (row of the pair), then each sum's lane adds its column in pair order. The
/// same additions as the CPU's loop; the products are rounded to f64 in both. Every lane returns
/// its own sum (0 for lanes >= `nsum`).
#[inline(always)]
unsafe fn chunk_sums<F: Fn(usize, *mut f64)>(la: usize, np: usize, nsum: usize, sh: *mut f64, terms: F) -> f64 {
    unsafe {
        let mut v = 0.0f64;
        let mut c0 = 0usize;
        while c0 < np {
            let i = c0 + la;
            if i < np {
                terms(i, sh.add(la * SHS));
            }
            warp::sync_mask(u32::MAX);
            let cn = if np - c0 < 32 { np - c0 } else { 32 };
            if la < nsum {
                for k in 0..cn {
                    v += *sh.add(k * SHS + la);
                }
            }
            warp::sync_mask(u32::MAX);
            c0 += 32;
        }
        v
    }
}

/// `geom::superpose(xs, ys, Some(w))` with xs, ys the pairs' coordinates, by the warp. Each sum by
/// one lane over the pairs in order (`chunk_sums`), so the same additions as the CPU: first the
/// weight and the centroids (sums 0: w; 1-3: w x; 4-6: w y), then the spread (sum 0: w (|a|² + |b|²))
/// and the 3 x 3 correlation (sums 1-9: (w a[p]) b[q]). The transform in every lane.
#[allow(clippy::too_many_arguments)]
unsafe fn superpose_warp(
    l: i64,
    gx: *const f64,
    gy: *const f64,
    np: usize,
    w: *const f64,
    acc: *mut f64,
    sh: *mut f64,
    pf: *mut u64,
    tk: &mut u64,
) -> Tr {
    unsafe {
        let la = l as usize;
        let v = chunk_sums(la, np, 7, sh, |i, r| {
            let wi = *w.add(i);
            let (x, y) = (g3(gx, i), g3(gy, i));
            *r = wi;
            *r.add(1) = wi * x[0];
            *r.add(2) = wi * x[1];
            *r.add(3) = wi * x[2];
            *r.add(4) = wi * y[0];
            *r.add(5) = wi * y[1];
            *r.add(6) = wi * y[2];
        });
        if la < 7 {
            *acc.add(la) = v;
        }
        warp::sync_mask(u32::MAX);
        tick(pf, PH_SUP_A, tk);
        let sw = *acc;
        let mut cx = [*acc.add(1), *acc.add(2), *acc.add(3)];
        let mut cy = [*acc.add(4), *acc.add(5), *acc.add(6)];
        let ident: Tr = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);
        if sw <= 0.0 {
            warp::sync_mask(u32::MAX);
            return ident;
        }
        for k in 0..3 {
            cx[k] /= sw;
            cy[k] /= sw;
        }
        let v = chunk_sums(la, np, 10, sh, |i, r| {
            let wi = *w.add(i);
            let (x, y) = (g3(gx, i), g3(gy, i));
            let a = [x[0] - cx[0], x[1] - cx[1], x[2] - cx[2]];
            let b = [y[0] - cy[0], y[1] - cy[1], y[2] - cy[2]];
            *r = wi * (a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
            for p in 0..3 {
                let wa = wi * a[p];
                for q in 0..3 {
                    *r.add(1 + 3 * p + q) = wa * b[q];
                }
            }
        });
        if la < 10 {
            *acc.add(7 + la) = v;
        }
        warp::sync_mask(u32::MAX);
        tick(pf, PH_SUP_B, tk);
        let ex = *acc.add(7);
        let g = |p: usize, q: usize| *acc.add(8 + 3 * p + q);
        let (sxx, sxy, sxz) = (g(0, 0), g(0, 1), g(0, 2));
        let (syx, syy, syz) = (g(1, 0), g(1, 1), g(1, 2));
        let (szx, szy, szz) = (g(2, 0), g(2, 1), g(2, 2));
        let nmat = [
            [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
            [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
            [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
            [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
        ];
        count(pf, PH_NSUP, 1);
        count(pf, PH_NPSUP, np as u64);
        let (_lambda, q) = horn_warp(l, nmat, 0.5 * ex, pf);
        let tr = rot_warp(l, q, cx, cy);
        // (every lane read `acc` above; the next sums write it after this barrier)
        warp::sync_mask(u32::MAX);
        tick(pf, PH_HORN, tk);
        tr
    }
}

/// The pairs' kernel sum under `tr` (every lane holds `tr`): terms by all lanes, added in order by
/// lane 0 (the sum in lane 0).
#[allow(clippy::too_many_arguments)]
unsafe fn score_warp(
    l: i64,
    gx: *const f64,
    gy: *const f64,
    np: usize,
    tr: &Tr,
    inv: f64,
    trm: *mut f64,
    pf: *mut u64,
    tk: &mut u64,
) -> f64 {
    unsafe {
        let mut k = l as usize;
        while k < np {
            *trm.add(k) = kernel_tm(dist2(apply(tr, g3(gx, k)), g3(gy, k)), inv);
            k += 32;
        }
        warp::sync_mask(u32::MAX);
        let mut acc = 0.0;
        if l == 0 {
            for k in 0..np {
                acc += *trm.add(k);
            }
        }
        warp::sync_mask(u32::MAX);
        tick(pf, PH_SCORE, tk);
        count(pf, PH_NSCORE, 1);
        count(pf, PH_NPSCORE, np as u64);
        acc
    }
}

/// `align::irls(q, t, pairs, tr0, inv, 3)` (np >= 3) by the warp; the answer in lane 0.
#[allow(clippy::too_many_arguments)]
unsafe fn irls_warp(
    l: i64,
    gx: *const f64,
    gy: *const f64,
    np: usize,
    tr0: Tr,
    inv: f64,
    w: *mut f64,
    trm: *mut f64,
    acc: *mut f64,
    sh: *mut f64,
    pf: *mut u64,
    tk: &mut u64,
) -> (Tr, f64) {
    unsafe {
        let mut best_tr = tr0;
        let mut best = score_warp(l, gx, gy, np, &tr0, inv, trm, pf, tk);
        let mut tr = tr0;
        for _ in 0..3 {
            // the weights: the squares of the kernel terms of `tr`, which the last score just
            // computed into `trm` (the same function of the same pairs), each lane its own pairs
            let _ = &tr;
            let mut k = l as usize;
            while k < np {
                let k1 = *trm.add(k);
                *w.add(k) = k1 * k1;
                k += 32;
            }
            warp::sync_mask(u32::MAX);
            tick(pf, PH_WEIGHTS, tk);
            let nt = superpose_warp(l, gx, gy, np, w, acc, sh, pf, tk);
            let s = score_warp(l, gx, gy, np, &nt, inv, trm, pf, tk);
            tr = nt;
            let mut go = 0u32;
            if l == 0 && s > best + 1e-9 {
                best = s;
                best_tr = nt;
                go = 1;
            }
            if warp::shuffle(go, 0) == 0 {
                break;
            }
        }
        (best_tr, best)
    }
}

/// Inclusive prefix max over the lanes (integer: exact).
#[inline(always)]
fn scan_max_i32(l: i64, mut x: i32) -> i32 {
    for d in [1u32, 2, 4, 8, 16] {
        let y = warp::shuffle_up(x as u32, d) as i32;
        if l >= d as i64 {
            x = x.max(y);
        }
    }
    x
}

/// Inclusive suffix min over the lanes (integer: exact).
#[inline(always)]
fn scan_min_rev_i32(l: i64, mut x: i32) -> i32 {
    for d in [1u32, 2, 4, 8, 16] {
        let y = warp::shuffle_down(x as u32, d) as i32;
        if l + (d as i64) < 32 {
            x = x.min(y);
        }
    }
    x
}

/// `align::fill_centers` by the warp: for each undefined centre, the nearest defined ones before
/// and after it (warp scans over the original values, 32 residues at a time; `nxt`: len i32 of
/// scratch), then the same formula as the CPU for that residue. False when none is defined.
unsafe fn fill_centers_warp(l: i64, c: *mut i32, len: usize, nxt: *mut i32) -> bool {
    unsafe {
        const NONE: i32 = i32::MAX;
        let nch = len.div_ceil(32);
        // the next defined index at or after each residue (descending chunks)
        let mut carry = NONE;
        for ch in (0..nch).rev() {
            let i = ch * 32 + l as usize;
            let v = if i < len && *c.add(i) >= 0 { i as i32 } else { NONE };
            let v = scan_min_rev_i32(l, v).min(carry);
            if i < len {
                *nxt.add(i) = v;
            }
            carry = warp::shuffle(v as u32, 0) as i32;
        }
        if carry == NONE {
            return false;
        }
        // the previous defined index (ascending chunks), then the value
        let mut carry = -1i32;
        for ch in 0..nch {
            let i = ch * 32 + l as usize;
            let ci = if i < len { *c.add(i) } else { -1 };
            let v = if i < len && ci >= 0 { i as i32 } else { -1 };
            let prev = scan_max_i32(l, v).max(carry);
            carry = warp::shuffle(prev as u32, 31) as i32;
            if i < len && ci < 0 {
                let next = *nxt.add(i);
                *c.add(i) = if prev < 0 {
                    let f = next as usize;
                    *c.add(f) - (f - i) as i32
                } else if next == NONE {
                    let a = prev as usize;
                    *c.add(a) + (i - a) as i32
                } else {
                    let (a, b) = (prev as usize, next as usize);
                    let (ca, cb) = (*c.add(a), *c.add(b));
                    ca + ((cb - ca) as f64 * (i - a) as f64 / (b - a) as f64).round() as i32
                };
            }
        }
        true
    }
}

/// `align::fill_centers`.
#[allow(dead_code)]
unsafe fn fill_centers(c: *mut i32, len: usize) -> bool {
    unsafe {
        let mut f = usize::MAX;
        let mut l = 0;
        for i in 0..len {
            if *c.add(i) >= 0 {
                if f == usize::MAX {
                    f = i;
                }
                l = i;
            }
        }
        if f == usize::MAX {
            return false;
        }
        let mut a = f;
        for b in f + 1..=l {
            if *c.add(b) < 0 {
                continue;
            }
            let (ca, cb) = (*c.add(a), *c.add(b));
            for i in a + 1..b {
                *c.add(i) = ca + ((cb - ca) as f64 * (i - a) as f64 / (b - a) as f64).round() as i32;
            }
            a = b;
        }
        let (cf, cl) = (*c.add(f), *c.add(l));
        for i in 0..f {
            *c.add(i) = cf - (f - i) as i32;
        }
        for i in l + 1..len {
            *c.add(i) = cl + (i - l) as i32;
        }
        true
    }
}

/// `kern32` with the query residue's coordinates already in registers (loaded once per block of
/// rows: the compiler reloads them at every step otherwise, as the trace stores might alias them).
#[inline(always)]
unsafe fn kern32v(xi: [f32; 3], y: (*const f32, *const f32, *const f32), j: usize, inv: f32) -> f32 {
    unsafe {
        let dx = xi[0] - *y.0.add(j);
        let dy = xi[1] - *y.1.add(j);
        let dz = xi[2] - *y.2.add(j);
        1.0 / (1.0 + (dx * dx + dy * dy + dz * dz) * inv)
    }
}

#[allow(dead_code)]
#[inline(always)]
unsafe fn kern32(x: *const f32, i: usize, y: (*const f32, *const f32, *const f32), j: usize, inv: f32) -> f32 {
    unsafe {
        let dx = *x.add(3 * i) - *y.0.add(j);
        let dy = *x.add(3 * i + 1) - *y.1.add(j);
        let dz = *x.add(3 * i + 2) - *y.2.add(j);
        1.0 / (1.0 + (dx * dx + dy * dy + dz * dz) * inv)
    }
}

#[inline(always)]
unsafe fn reverse(out: *mut u32, c: usize) {
    unsafe {
        let (mut a, mut z) = (0usize, c);
        while a + 1 < z {
            z -= 1;
            for h in 0..2 {
                let t = *out.add(2 * a + h);
                *out.add(2 * a + h) = *out.add(2 * z + h);
                *out.add(2 * z + h) = t;
            }
            a += 1;
        }
    }
}

/// `DpWork::align_gap_open_f(x, y, lo, lo + n, ...)` by one warp; pairs (window columns) into
/// `out`; returns their number (every lane).
#[allow(clippy::too_many_arguments)]
unsafe fn gap_open_warp(
    l: i64,
    x: *const f32,
    m: i64,
    y: (*const f32, *const f32, *const f32),
    n: i64,
    inv: f32,
    edge: *mut f32,
    edgem: *mut u32,
    tr: *mut u8,
    out: *mut u32,
    pf: *mut u64,
    tk: &mut u64,
) -> usize {
    unsafe {
        let w = n + 1;
        let gap = GAP;
        let mut c = l;
        while c < w {
            *edge.add(c as usize) = 0.0;
            *edgem.add(c as usize) = 0;
            c += 32;
        }
        warp::sync_mask(u32::MAX);
        let mut r0 = 0i64;
        while r0 < m {
            let i = r0 + l + 1;
            let act = i <= m;
            let xi = if act {
                let p = x.add(3 * (i - 1) as usize);
                [*p, *p.add(1), *p.add(2)]
            } else {
                [0.0f32; 3]
            };
            let last = (m - r0).min(32) - 1;
            let inner = i < m;
            let (mut left, mut ld) = (0.0f32, false);
            let (mut mine, mut minem) = (0.0f32, 0u32);
            let mut last_up = 0.0f32;
            // lane 0 reads the previous block's bottom row at column 1 + t: fetched 32 columns at a
            // time by all lanes, handed out by shuffles (overwritten only `last` steps later)
            let (mut pe, mut pm) = (0.0f32, 0u32);
            let mut t = 0i64;
            while t < n + last {
                let c = 1 + t - l;
                if t % 32 == 0 {
                    let cc = 1 + t + l;
                    (pe, pm) = if cc <= n { (*edge.add(cc as usize), *edgem.add(cc as usize)) } else { (0.0, 0) };
                }
                let ev = warp::shuffle_f32(pe, (t % 32) as u32);
                let em = warp::shuffle(pm, (t % 32) as u32);
                let mut upv = warp::shuffle_up_f32(mine, 1);
                let mut upm = warp::shuffle_up(minem, 1);
                let inr = c >= 1 && c <= n;
                if l == 0 && inr {
                    upv = ev;
                    upm = em;
                }
                if act && inr {
                    let d = last_up + kern32v(xi, y, (c - 1) as usize, inv);
                    let h = if upm != 0 && c < n { upv + gap } else { upv };
                    let v = if ld && inner { left + gap } else { left };
                    let (g, tg) = if h >= v { (h, UP) } else { (v, LEFT) };
                    let diag = d >= g;
                    left = if diag { d } else { g };
                    ld = diag;
                    minem = if diag { u32::MAX } else { 0 };
                    mine = left;
                    *tr.add((i * w + c) as usize) = if diag { DIAG } else { tg };
                    last_up = upv;
                }
                warp::sync_mask(u32::MAX);
                if l == last && inr {
                    *edge.add(c as usize) = mine;
                    *edgem.add(c as usize) = minem;
                }
                warp::sync_mask(u32::MAX);
                t += 1;
            }
            r0 += 32;
        }
        tick(pf, PH_GO_SWEEP, tk);
        let mut cnt = 0u32;
        if l == 0 {
            let (mut i, mut j, mut c) = (m as usize, n as usize, 0usize);
            let w = w as usize;
            while i > 0 && j > 0 {
                let t = *tr.add(i * w + j);
                if t == DIAG {
                    *out.add(2 * c) = (i - 1) as u32;
                    *out.add(2 * c + 1) = (j - 1) as u32;
                    c += 1;
                    i -= 1;
                    j -= 1;
                } else if t == UP {
                    i -= 1;
                } else {
                    j -= 1;
                }
            }
            reverse(out, c);
            cnt = c as u32;
        }
        let r = warp::shuffle(cnt, 0) as usize;
        tick(pf, PH_GO_BACK, tk);
        r
    }
}

/// Inclusive prefix max over the lanes (f32; max rounds nothing, so any order gives the same).
#[inline(always)]
fn scan_max_f32(l: i64, mut x: f32) -> f32 {
    for d in [1u32, 2, 4, 8, 16] {
        let y = warp::shuffle_up_f32(x, d);
        if l >= d as i64 {
            x = x.max(y);
        }
    }
    x
}

/// `DpWork::align_free_f` by one warp, row by row: a row of the gap-free DP is a running maximum
/// of max(d, up) from 0 (`free_row`), so the warp takes 32 columns at a time, each lane one column,
/// and the running maximum is a prefix max over the lanes carried from chunk to chunk (max rounds
/// nothing: the CPU's values exactly). The moves compare the same numbers as `free_row`; they are
/// written 32 bytes at a time. `rows`: 2 (n + 1) f32 of scratch. Pairs into `out`; returns their
/// number (every lane).
#[allow(clippy::too_many_arguments)]
unsafe fn free_rows(
    l: i64,
    x: *const f32,
    m: i64,
    y: (*const f32, *const f32, *const f32),
    n: i64,
    inv: f32,
    rows: *mut f32,
    tr: *mut u8,
    out: *mut u32,
) -> usize {
    unsafe {
        let w = n + 1;
        let (mut pr, mut cr) = (rows, rows.add(w as usize));
        let mut c = l;
        while c < w {
            *pr.add(c as usize) = 0.0;
            c += 32;
        }
        if l == 0 {
            *cr = 0.0;
        }
        warp::sync_mask(u32::MAX);
        for i in 1..=m {
            let p = x.add(3 * (i - 1) as usize);
            let xi = [*p, *p.add(1), *p.add(2)];
            let trow = tr.add((i * w) as usize);
            let mut carry = 0.0f32;
            let mut k0 = 0i64;
            while k0 < n {
                let k = k0 + l;
                let valid = k < n;
                let (d, up) = if valid {
                    let s = kern32v(xi, y, k as usize, inv);
                    (*pr.add(k as usize) + s, *pr.add(k as usize + 1))
                } else {
                    (0.0, 0.0)
                };
                let a = if valid { d.max(up) } else { 0.0 };
                let run = scan_max_f32(l, a).max(carry);
                let mut left = warp::shuffle_up_f32(run, 1);
                if l == 0 {
                    left = carry;
                }
                if valid {
                    let g = if up <= left { left } else { up };
                    let tg = if up <= left { LEFT } else { UP };
                    *trow.add(k as usize + 1) = if d >= g { DIAG } else { tg };
                    *cr.add(k as usize + 1) = run;
                }
                carry = warp::shuffle_f32(run, 31);
                k0 += 32;
            }
            warp::sync_mask(u32::MAX);
            core::mem::swap(&mut pr, &mut cr);
        }
        let mut cnt = 0u32;
        if l == 0 {
            let (mut i, mut j, mut c) = (m as usize, n as usize, 0usize);
            let w = w as usize;
            while i > 0 && j > 0 {
                let t = *tr.add(i * w + j);
                if t == DIAG {
                    *out.add(2 * c) = (i - 1) as u32;
                    *out.add(2 * c + 1) = (j - 1) as u32;
                    c += 1;
                    i -= 1;
                    j -= 1;
                } else if t == UP {
                    i -= 1;
                } else {
                    j -= 1;
                }
            }
            reverse(out, c);
            cnt = c as u32;
        }
        warp::shuffle(cnt, 0) as usize
    }
}

/// Chunks of 32 columns held in registers by `free_regs`: targets of up to 32 x 32 - 1 residues.
pub const RCH: usize = 32;

/// `$body` 32 times with `$r` = 0, 1, ..., 31 as a constant (so that arrays indexed by `$r` stay in
/// registers: the compiler does not unroll loops this large).
macro_rules! unroll32 {
    ($r:ident, $body:block) => {
        { const $r: usize = 0; $body }
        { const $r: usize = 1; $body }
        { const $r: usize = 2; $body }
        { const $r: usize = 3; $body }
        { const $r: usize = 4; $body }
        { const $r: usize = 5; $body }
        { const $r: usize = 6; $body }
        { const $r: usize = 7; $body }
        { const $r: usize = 8; $body }
        { const $r: usize = 9; $body }
        { const $r: usize = 10; $body }
        { const $r: usize = 11; $body }
        { const $r: usize = 12; $body }
        { const $r: usize = 13; $body }
        { const $r: usize = 14; $body }
        { const $r: usize = 15; $body }
        { const $r: usize = 16; $body }
        { const $r: usize = 17; $body }
        { const $r: usize = 18; $body }
        { const $r: usize = 19; $body }
        { const $r: usize = 20; $body }
        { const $r: usize = 21; $body }
        { const $r: usize = 22; $body }
        { const $r: usize = 23; $body }
        { const $r: usize = 24; $body }
        { const $r: usize = 25; $body }
        { const $r: usize = 26; $body }
        { const $r: usize = 27; $body }
        { const $r: usize = 28; $body }
        { const $r: usize = 29; $body }
        { const $r: usize = 30; $body }
        { const $r: usize = 31; $body }
    };
}

/// `free_rows` with the row in registers (n + 1 <= 32 RCH): lane l holds column 32 r + l of the
/// row above in `prow[r]`. Each row in two passes: the cells' kernel and each chunk's own prefix
/// max (independent chunks), then the carries along the chunks, the moves and the new row (the
/// value on the left of a cell is its column's new value). The same values and moves as the CPU.
#[allow(clippy::too_many_arguments)]
unsafe fn free_regs(
    l: i64,
    x: *const f32,
    m: i64,
    y: (*const f32, *const f32, *const f32),
    n: i64,
    inv: f32,
    tr: *mut u8,
) {
    unsafe {
        let w = (n + 1) as usize;
        let nch = w.div_ceil(32);
        let lu = l as usize;
        let mut prow = [0.0f32; RCH];
        for i in 1..=m as usize {
            let p = x.add(3 * (i - 1));
            let xi = [*p, *p.add(1), *p.add(2)];
            let trow = tr.add(i * w);
            let mut ss = [0.0f32; RCH];
            let mut loc = [0.0f32; RCH];
            unroll32!(r, {
                if r < nch {
                    let k = 32 * r + lu;
                    // up = column k + 1 of the row above: the next lane's, or lane 0's of the next chunk
                    let nx = warp::shuffle_down_f32(prow[r], 1);
                    let nc = if r + 1 < RCH { warp::shuffle_f32(prow[r + 1], 0) } else { 0.0 };
                    let up = if l == 31 { nc } else { nx };
                    let a = if (k as i64) < n {
                        let s = kern32v(xi, y, k, inv);
                        ss[r] = s;
                        (prow[r] + s).max(up)
                    } else {
                        0.0
                    };
                    loc[r] = scan_max_f32(l, a);
                }
            });
            let mut carry = 0.0f32;
            unroll32!(r, {
                if r < nch {
                    let k = 32 * r + lu;
                    let nx = warp::shuffle_down_f32(prow[r], 1);
                    let nc = if r + 1 < RCH { warp::shuffle_f32(prow[r + 1], 0) } else { 0.0 };
                    let up = if l == 31 { nc } else { nx };
                    let run = loc[r].max(carry);
                    let mut left = warp::shuffle_up_f32(run, 1);
                    if l == 0 {
                        left = carry;
                    }
                    if (k as i64) < n {
                        let d = prow[r] + ss[r];
                        let g = if up <= left { left } else { up };
                        let tg = if up <= left { LEFT } else { UP };
                        *trow.add(k + 1) = if d >= g { DIAG } else { tg };
                    }
                    prow[r] = left;
                    carry = warp::shuffle_f32(run, 31);
                }
            });
        }
        warp::sync_mask(u32::MAX);
    }
}

/// The pairs of a gap-free DP's moves, by lane 0, into `out`; their number (every lane).
unsafe fn free_back(l: i64, m: i64, n: i64, tr: *const u8, out: *mut u32) -> usize {
    unsafe {
        let mut cnt = 0u32;
        if l == 0 {
            let w = (n + 1) as usize;
            let (mut i, mut j, mut c) = (m as usize, n as usize, 0usize);
            while i > 0 && j > 0 {
                let t = *tr.add(i * w + j);
                if t == DIAG {
                    *out.add(2 * c) = (i - 1) as u32;
                    *out.add(2 * c + 1) = (j - 1) as u32;
                    c += 1;
                    i -= 1;
                    j -= 1;
                } else if t == UP {
                    i -= 1;
                } else {
                    j -= 1;
                }
            }
            reverse(out, c);
            cnt = c as u32;
        }
        warp::shuffle(cnt, 0) as usize
    }
}

/// Gap-free DP job (8 u64): f32 index of the chimera's coordinates, m, address of the target's f32
/// x (y at + n, z at + 2 n), n, inv_d02 (f32 bits), scratch byte offset, u32 index of the answer
/// (count, then the pairs), unused.
pub const FJOB: usize = 8;

/// Scratch bytes of a gap-free DP: two rows (2 (n + 1) f32) and the moves ((m + 1) (n + 1) bytes).
pub const fn free_scratch_bytes(m: usize, n: usize) -> usize {
    (8 * (n + 1) + (m + 1) * (n + 1) + 7) & !7
}

/// Problem `p` of a gap-free DP batch, by the warp.
pub unsafe fn free_one(jobs: *const u64, f32s: *const f32, scr: *mut u8, out: *mut u32, p: usize, lane: u32) {
    unsafe {
        let jb = jobs.add(p * FJOB);
        let x = f32s.add(*jb as usize);
        let m = *jb.add(1) as i64;
        let tf = *jb.add(2) as *const f32;
        let n = *jb.add(3) as i64;
        let inv = f32::from_bits(*jb.add(4) as u32);
        let rows = scr.add(*jb.add(5) as usize) as *mut f32;
        let tr = rows.add(2 * (n as usize + 1)) as *mut u8;
        let o = out.add(*jb.add(6) as usize);
        let y = (tf, tf.add(n as usize), tf.add(2 * n as usize));
        let cnt = if ((n + 1) as usize) <= 32 * RCH {
            free_regs(lane as i64, x, m, y, n, inv, tr);
            free_back(lane as i64, m, n, tr, o.add(1))
        } else {
            free_rows(lane as i64, x, m, y, n, inv, rows, tr, o.add(1))
        };
        if lane == 0 {
            *o = cnt as u32;
        }
    }
}

/// `DpWork::align_band_f` by one warp (`lohi`: 2 m scratch); pairs into `out`; returns their
/// number (every lane).
#[allow(clippy::too_many_arguments)]
unsafe fn band_warp(
    l: i64,
    x: *const f32,
    m: i64,
    y: (*const f32, *const f32, *const f32),
    n: i64,
    cen: *const i32,
    band: i64,
    inv: f32,
    edge: *mut f32,
    edgem: *mut u32,
    lohi: *mut i32,
    tr: *mut u8,
    out: *mut u32,
    pf: *mut u64,
    tk: &mut u64,
) -> usize {
    unsafe {
        let gap = GAP;
        let neg = f32::NEG_INFINITY;
        let w = n + 1;
        let lo = lohi;
        let hi = lohi.add(m as usize);
        // the band's bounds by warp scans, 32 rows at a time (integers: the serial loops' values):
        // lo = running max of clamp(c - band, 0, n - 1) from 0; then the running min from the end of
        // clamp(c + band + 1, 1, n) from n, at least lo + 1; then hi = running max of that
        let (ni, bi) = (n as i32, band as i32);
        let nch = (m as usize).div_ceil(32);
        let mut carry = 0i32;
        for ch in 0..nch {
            let i = ch * 32 + l as usize;
            let v = if (i as i64) < m { (*cen.add(i) - bi).clamp(0, ni - 1) } else { 0 };
            let v = scan_max_i32(l, v).max(carry);
            if (i as i64) < m {
                *lo.add(i) = v;
            }
            carry = warp::shuffle(v as u32, 31) as i32;
        }
        let mut carry = ni;
        for ch in (0..nch).rev() {
            let i = ch * 32 + l as usize;
            let v = if (i as i64) < m { (*cen.add(i) + bi + 1).clamp(1, ni) } else { ni };
            let v = scan_min_rev_i32(l, v).min(carry);
            if (i as i64) < m {
                *hi.add(i) = v.max(*lo.add(i) + 1);
            }
            carry = warp::shuffle(v as u32, 0) as i32;
        }
        let mut carry = i32::MIN;
        let mut wm = 2 * band + 1;
        for ch in 0..nch {
            let i = ch * 32 + l as usize;
            let v = if (i as i64) < m { *hi.add(i) } else { i32::MIN };
            let v = scan_max_i32(l, v).max(carry);
            if (i as i64) < m {
                *hi.add(i) = v;
                wm = wm.max((v - *lo.add(i)) as i64);
            }
            carry = warp::shuffle(v as u32, 31) as i32;
        }
        for x in [16u32, 8, 4, 2, 1] {
            wm = wm.max(warp::shuffle_xor_u64(wm as u64, x) as i64);
        }
        let wmax = wm;
        let mut c = l;
        while c < w {
            *edge.add(c as usize) = neg;
            *edgem.add(c as usize) = 0;
            c += 32;
        }
        warp::sync_mask(u32::MAX);
        tick(pf, PH_BAND_BOUNDS, tk);
        let (mut gbest, mut gbi, mut gbj) = (0f32, -1i64, 0i64);
        let mut r0 = 0i64;
        while r0 < m {
            let i = r0 + l;
            let act = i < m;
            let xi = if act {
                let p = x.add(3 * i as usize);
                [*p, *p.add(1), *p.add(2)]
            } else {
                [0.0f32; 3]
            };
            let last = (m - r0).min(32) - 1;
            let j0 = *lo.add(r0 as usize) as i64;
            let j1 = *hi.add((r0 + last) as usize) as i64;
            let (li, hi_i) = if act { (*lo.add(i as usize) as i64, *hi.add(i as usize) as i64) } else { (0, 0) };
            let (mut left, mut ld) = (neg, false);
            let (mut mine, mut minem) = (neg, 0u32);
            let mut last_up = if l == 0 && j0 > 0 { *edge.add((j0 - 1) as usize) } else { neg };
            let (mut bv, mut bj) = (0f32, -1i64);
            // lane 0 reads the previous block's bottom row at column j0 + t: fetched 32 columns at
            // a time by all lanes (one load), handed out by shuffles. This block's last row
            // overwrites a column only `last` steps after lane 0 has read it.
            let (mut pe, mut pm) = (neg, 0u32);
            let mut t = 0i64;
            while t < j1 - j0 + last {
                let j = j0 + t - l;
                if t % 32 == 0 {
                    let jj = j0 + t + l;
                    (pe, pm) = if jj >= 0 && jj < n { (*edge.add(jj as usize), *edgem.add(jj as usize)) } else { (neg, 0) };
                }
                let ev = warp::shuffle_f32(pe, (t % 32) as u32);
                let em = warp::shuffle(pm, (t % 32) as u32);
                let mut upv = warp::shuffle_up_f32(mine, 1);
                let mut upm = warp::shuffle_up(minem, 1);
                if l == 0 {
                    upv = ev;
                    upm = em;
                }
                if act && j >= li && j < hi_i {
                    let d = last_up.max(0.0) + kern32v(xi, y, j as usize, inv);
                    let hup = if upm != 0 { upv + gap } else { upv };
                    let vl = if ld { left + gap } else { left };
                    let (g, tg) = if hup >= vl { (hup, UP) } else { (vl, LEFT) };
                    let diag = d >= g;
                    let start = if last_up > 0.0 { DIAG } else { 4 };
                    left = if diag { d } else { g };
                    ld = diag;
                    mine = left;
                    minem = if diag { u32::MAX } else { 0 };
                    *tr.add((i * wmax + j - li) as usize) = if diag { start } else { tg };
                    if left > bv {
                        bv = left;
                        bj = j;
                    }
                } else {
                    left = neg;
                    ld = false;
                    mine = neg;
                    minem = 0;
                }
                last_up = upv;
                warp::sync_mask(u32::MAX);
                if l == last && j >= 0 && j < n {
                    *edge.add(j as usize) = mine;
                    *edgem.add(j as usize) = minem;
                }
                warp::sync_mask(u32::MAX);
                t += 1;
            }
            if l == last && j0 > 0 {
                *edge.add((j0 - 1) as usize) = neg;
            }
            let mut src = 0u32;
            while src < 32 {
                let v = warp::shuffle_f32(bv, src);
                let jj = warp::shuffle_u64(bj as u64, src) as i64;
                if (src as i64) <= last && jj >= 0 && v > gbest {
                    gbest = v;
                    gbi = r0 + src as i64;
                    gbj = jj;
                }
                src += 1;
            }
            warp::sync_mask(u32::MAX);
            r0 += 32;
        }
        tick(pf, PH_BAND_SWEEP, tk);
        let mut cnt = 0u32;
        if l == 0 && gbi >= 0 {
            let mut c = 0usize;
            let (mut i, mut j) = (gbi, gbj);
            while i >= 0 && j >= *lo.add(i as usize) as i64 && j < *hi.add(i as usize) as i64 {
                let t = *tr.add((i * wmax + j - *lo.add(i as usize) as i64) as usize);
                if t == DIAG {
                    *out.add(2 * c) = i as u32;
                    *out.add(2 * c + 1) = j as u32;
                    c += 1;
                    i -= 1;
                    j -= 1;
                } else if t == 4 {
                    *out.add(2 * c) = i as u32;
                    *out.add(2 * c + 1) = j as u32;
                    c += 1;
                    break;
                } else if t == UP {
                    i -= 1;
                } else {
                    j -= 1;
                }
            }
            reverse(out, c);
            cnt = c as u32;
        }
        let r = warp::shuffle(cnt, 0) as usize;
        tick(pf, PH_BAND_BACK, tk);
        r
    }
}

/// Bytes of the DP moves: the full window ((len + 1) (n + 1)) or the band (len rows of at most
/// max(n, 2 x 20 + 1) columns: the band can be wider than a short target).
#[allow(clippy::manual_max)]
const fn trace_bytes(len: usize, n: usize) -> usize {
    let full = (len + 1) * (n + 1);
    let band = len * if n > 41 { n } else { 41 };
    if full > band { full } else { band }
}

/// Bytes of scratch of a candidate of `len` residues against a target of `n`.
pub const fn scratch_bytes(len: usize, n: usize) -> usize {
    let b = 384 + 64 * len + 12 * len + 4 * len + 8 * len + 8 * len + 8 * len + 8 * (n + 1) + trace_bytes(len, n);
    (b + 7) & !7
}

#[inline(always)]
fn rd_tr(p: *const u64) -> Tr {
    unsafe {
        let f = |k: usize| f64::from_bits(*p.add(k));
        ([[f(0), f(1), f(2)], [f(3), f(4), f(5)], [f(6), f(7), f(8)]], [f(9), f(10), f(11)])
    }
}

/// Candidate `c` refined by the warp (`lane` 0..32).
#[allow(clippy::too_many_arguments)]
pub unsafe fn refine(
    cands: *const u64,
    jobs: *const u64,
    d64: *const f64,
    d32: *const f32,
    di: *const i32,
    out: *mut u64,
    scr: *mut u8,
    prof: *mut u64,
    sh: *mut f64,
    c: usize,
    lane: u32,
) {
    unsafe {
        let cd = cands.add(c * CAND);
        let jb = jobs.add(*cd as usize * JOB);
        let s = *cd.add(1) as usize;
        let e = *cd.add(2) as usize;
        let fit = *cd.add(3) != 0;
        let len = e - s + 1;
        let n = *jb.add(2) as usize;
        let inv = f64::from_bits(*jb.add(3));
        let invs = f64::from_bits(*jb.add(4)) as f32;
        // rounds of the refinement (`AlignParams::refine_iters`: 4, or 2 in a search's quick first pass)
        let iters = *jb.add(5) as usize;
        // addresses: q[s] (candidate), the target's f64 and f32 coordinates (job)
        let _ = (d64, d32);
        let pt = Pts { q: *cd.add(4) as *const f64, s, t: *jb as *const f64 };
        let tf = *jb.add(1) as *const f32;
        let ysoa = (tf, tf.add(n), tf.add(2 * n));
        let win = *cd.add(17);
        let (wlo, whi) = (*cd.add(18) as usize, *cd.add(19) as usize);
        let cen0 = di.add(*cd.add(20) as usize);
        // scratch
        let base = scr.add(*cd.add(21) as usize);
        let trb = base as *mut f64;
        let acc = trb.add(12);
        let trn = acc.add(24);
        let wts = trn.add(12);
        let trm = wts.add(len);
        let gx = trm.add(len);
        let gy = gx.add(3 * len);
        let x = gy.add(3 * len) as *mut f32;
        let cen = x.add(3 * len) as *mut i32;
        let lohi = cen.add(len);
        let pairs = lohi.add(2 * len) as *mut u32;
        let bpairs = pairs.add(2 * len);
        let edge = bpairs.add(2 * len) as *mut f32;
        let edgem = edge.add(n + 1) as *mut u32;
        let trace = edgem.add(n + 1) as *mut u8;
        let o = out.add(c * OUT);
        let l = lane as i64;
        // profiling (feature `prof`): lane 0's counters of this candidate
        let pf = if cfg!(feature = "prof") && !prof.is_null() && l == 0 { prof.add(c * NPH) } else { core::ptr::null_mut() };
        #[cfg(feature = "prof")]
        let mut tk = cuda_device::debug::clock64();
        #[cfg(not(feature = "prof"))]
        let mut tk = 0u64;
        let t_start = tk;
        let mut rounds = 0u64;

        let mut tr = rd_tr(cd.add(5));
        let (mut has_best, mut best_raw, mut best_tr, mut bnp) = (false, 0.0f64, tr, 0usize);
        for iter in 0..iters {
            rounds += 1;
            let mut k = lane as usize;
            while k < len {
                let p = pt.q((s + k) as u32);
                let v = apply(&tr, p);
                *x.add(3 * k) = v[0] as f32;
                *x.add(3 * k + 1) = v[1] as f32;
                *x.add(3 * k + 2) = v[2] as f32;
                k += 32;
            }
            warp::sync_mask(u32::MAX);
            tick(pf, PH_APPLY, &mut tk);
            let np;
            if iter == 0 || !has_best {
                if win == 0 {
                    break;
                } else if win == 1 {
                    let y = (ysoa.0.add(wlo), ysoa.1.add(wlo), ysoa.2.add(wlo));
                    np = gap_open_warp(l, x, len as i64, y, (whi - wlo) as i64, invs, edge, edgem, trace, pairs, pf, &mut tk);
                    // the window's offset, each lane its pairs (lane 0 wrote them)
                    warp::sync_mask(u32::MAX);
                    let mut k = lane as usize;
                    while k < np {
                        *pairs.add(2 * k + 1) += wlo as u32;
                        k += 32;
                    }
                } else {
                    np = band_warp(l, x, len as i64, ysoa, n as i64, cen0, BAND_FIRST, invs, edge, edgem, lohi, trace, pairs, pf, &mut tk);
                }
            } else {
                // the band centres from the best pairs, by the warp (distinct query residues)
                warp::sync_mask(u32::MAX);
                let mut k = lane as usize;
                while k < len {
                    *cen.add(k) = -1;
                    k += 32;
                }
                warp::sync_mask(u32::MAX);
                let mut k = lane as usize;
                while k < bnp {
                    *cen.add(*bpairs.add(2 * k) as usize - s) = *bpairs.add(2 * k + 1) as i32;
                    k += 32;
                }
                warp::sync_mask(u32::MAX);
                let ok = fill_centers_warp(l, cen, len, lohi);
                if !ok {
                    break;
                }
                warp::sync_mask(u32::MAX);
                tick(pf, PH_CENTERS, &mut tk);
                np = band_warp(l, x, len as i64, ysoa, n as i64, cen, BAND, invs, edge, edgem, lohi, trace, pairs, pf, &mut tk);
            }
            if np < 3 {
                break;
            }
            let mut stop = 0u32;
            // the pairs' coordinates, gathered by all lanes, and the query index from s (as the CPU
            // adds it) written back by the same lane
            warp::sync_mask(u32::MAX);
            let mut k = lane as usize;
            while k < np {
                let (i, j) = (*pairs.add(2 * k), *pairs.add(2 * k + 1));
                let (a, b) = (pt.q(i + s as u32), pt.t(j));
                for d in 0..3 {
                    *gx.add(3 * k + d) = a[d];
                    *gy.add(3 * k + d) = b[d];
                }
                *pairs.add(2 * k) = i + s as u32;
                k += 32;
            }
            warp::sync_mask(u32::MAX);
            tick(pf, PH_GATHER, &mut tk);
            let (ntr, raw) = if fit {
                irls_warp(l, gx, gy, np, tr, inv, wts, trm, acc, sh, pf, &mut tk)
            } else {
                (tr, score_warp(l, gx, gy, np, &tr, inv, trm, pf, &mut tk))
            };
            let mut take = 0u32;
            if l == 0 {
                let gain = if has_best { raw - best_raw } else { f64::INFINITY };
                tr = ntr;
                if gain > 1e-6 {
                    has_best = true;
                    best_raw = raw;
                    best_tr = ntr;
                    bnp = np;
                    take = 1;
                }
                if !fit || gain < REFINE_GAIN_STOP * raw.max(1.0) {
                    stop = 1;
                }
                for a in 0..3 {
                    for b in 0..3 {
                        *trb.add(3 * a + b) = tr.0[a][b];
                    }
                    *trb.add(9 + a) = tr.1[a];
                }
            }
            // every lane: the state of lane 0; a new best: its pairs copied, each lane its own
            if warp::shuffle(take, 0) != 0 {
                let mut k = lane as usize;
                while k < 2 * np {
                    *bpairs.add(k) = *pairs.add(k);
                    k += 32;
                }
            }
            has_best = warp::shuffle(has_best as u32, 0) != 0;
            bnp = warp::shuffle(bnp as u32, 0) as usize;
            let stop = warp::shuffle(stop, 0);
            warp::sync_mask(u32::MAX);
            tr = (
                [
                    [*trb, *trb.add(1), *trb.add(2)],
                    [*trb.add(3), *trb.add(4), *trb.add(5)],
                    [*trb.add(6), *trb.add(7), *trb.add(8)],
                ],
                [*trb.add(9), *trb.add(10), *trb.add(11)],
            );
            tick(pf, PH_REST, &mut tk);
            if stop != 0 {
                break;
            }
        }
        if l == 0 {
            *o = 0;
            // lane 0's best transform, for every lane
            for a in 0..3 {
                for b in 0..3 {
                    *trn.add(3 * a + b) = best_tr.0[a][b];
                }
                *trn.add(9 + a) = best_tr.1[a];
            }
            if !pf.is_null() {
                tick(pf, PH_REST, &mut tk);
                *pf.add(PH_TOTAL) += tk - t_start;
                *pf.add(PH_ROUNDS) += rounds;
                *pf.add(PH_LEN) += len as u64;
                *pf.add(PH_NT) += n as u64;
            }
        }
        // (has_best and bnp are the same in every lane)
        if !has_best {
            return;
        }
        warp::sync_mask(u32::MAX);
        let btr: Tr = (
            [
                [*trn, *trn.add(1), *trn.add(2)],
                [*trn.add(3), *trn.add(4), *trn.add(5)],
                [*trn.add(6), *trn.add(7), *trn.add(8)],
            ],
            [*trn.add(9), *trn.add(10), *trn.add(11)],
        );
        // core_span: each lane its pairs, then the lowest and highest target index over the lanes
        let (mut lo, mut hi) = (u32::MAX, 0u32);
        let mut k = lane as usize;
        while k < bnp {
            let (i, j) = (*bpairs.add(2 * k), *bpairs.add(2 * k + 1));
            if dist2(apply(&btr, pt.q(i)), pt.t(j)) < 16.0 {
                lo = lo.min(j);
                hi = hi.max(j);
            }
            k += 32;
        }
        for m in [16u32, 8, 4, 2, 1] {
            lo = lo.min(warp::shuffle_xor(lo, m));
            hi = hi.max(warp::shuffle_xor(hi, m));
        }
        if l != 0 || lo == u32::MAX {
            return;
        }
        let (ta, tb) = if hi - lo >= 10 { (lo + 2, hi - 2) } else { (lo, hi) };
        if !pf.is_null() {
            let t0 = tk;
            tick(pf, PH_REST, &mut tk);
            *pf.add(PH_TOTAL) += tk - t0;
        }
        *o = 1;
        for a in 0..3 {
            for b in 0..3 {
                *o.add(1 + 3 * a + b) = best_tr.0[a][b].to_bits();
            }
            *o.add(10 + a) = best_tr.1[a].to_bits();
        }
        *o.add(13) = best_raw.to_bits();
        *o.add(14) = ta as u64;
        *o.add(15) = tb as u64;
    }
}


pub const SJOB: usize = 16;
pub const STR: usize = 4;

/// Transform `k` of a grid-scoring batch (`align_in_frame`, step 2, as `grid_prefix`): the kernel of
/// the nearest target residue of every `stride`-th query residue moved by the transform, summed in
/// the CPU's order; each unit's score is the sum at its end less the sum at its start, the same
/// subtraction as `prefix[end + 1] - prefix[start]`, read at the unit boundaries only.
///
/// Job (16 u64): address of q, m, stride, address of the grid, nx, ny, nz, origin x, y, z and 1/h
/// (f64 bits), lut offset (f32 index), events offset (u32 index), events, units, 1 unused. Events
/// (3 u32 each, by position): position i (the sum of the residues before i), unit, 0 start / 1 end.
/// Transform (4 u64): job, offset of r then t (f64 index), offset of its unit scores (f32), unused.
#[allow(clippy::too_many_arguments)]
pub unsafe fn score_one(
    trs: *const u64,
    jobs: *const u64,
    d64: *const f64,
    grid: *const u8,
    lut: *const f32,
    events: *const u32,
    _prefix: *mut f32,
    out: *mut f32,
    k: usize,
) {
    unsafe {
        let _ = grid;
        let tk = trs.add(k * STR);
        let jb = jobs.add(*tk as usize * SJOB);
        let q = *jb as *const f64;
        let m = *jb.add(1) as usize;
        let stride = *jb.add(2) as usize;
        let g = *jb.add(3) as *const u8;
        let (nx, ny, nz) = (*jb.add(4) as usize, *jb.add(5) as usize, *jb.add(6) as usize);
        let origin = [f64::from_bits(*jb.add(7)), f64::from_bits(*jb.add(8)), f64::from_bits(*jb.add(9))];
        let inv_h = f64::from_bits(*jb.add(10));
        let lt = lut.add(*jb.add(11) as usize);
        let ev = events.add(*jb.add(12) as usize);
        let nev = *jb.add(13) as usize;
        let tp = d64.add(*tk.add(1) as usize);
        let r = [[*tp, *tp.add(1), *tp.add(2)], [*tp.add(3), *tp.add(4), *tp.add(5)], [*tp.add(6), *tp.add(7), *tp.add(8)]];
        let t = [*tp.add(9), *tp.add(10), *tp.add(11)];
        let o = out.add(*tk.add(2) as usize);
        let weight = stride as f32;
        let (mut acc, mut next, mut e) = (0f32, 0usize, 0usize);
        for i in 0..=m {
            // the sum of the residues before i
            while e < nev && *ev.add(3 * e) as usize == i {
                let u = *ev.add(3 * e + 1) as usize;
                if *ev.add(3 * e + 2) == 0 {
                    *o.add(u) = acc;
                } else {
                    *o.add(u) = acc - *o.add(u);
                }
                e += 1;
            }
            if i < m && i == next {
                let x = [*q.add(3 * i), *q.add(3 * i + 1), *q.add(3 * i + 2)];
                let mut gc = [0.0f64; 3];
                for d in 0..3 {
                    let p = r[d][0] * x[0] + r[d][1] * x[1] + r[d][2] * x[2] + t[d];
                    gc[d] = (p - origin[d]) * inv_h + 0.5;
                }
                let dv = if gc[0] <= 0.0 || gc[1] <= 0.0 || gc[2] <= 0.0 {
                    255u8
                } else {
                    let (gx, gy, gz) = (gc[0] as usize, gc[1] as usize, gc[2] as usize);
                    if gx >= nx || gy >= ny || gz >= nz { 255u8 } else { *g.add((gx * ny + gy) * nz + gz) }
                };
                acc += *lt.add(dv as usize) * weight;
                next += stride;
            }
        }
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    /// The warps' shared buffers (`superpose_warp`), `WARPS` per block.
    static mut SUMS: SharedArray<f64, { WARPS * SH_WARP }, 16> = SharedArray::UNINIT;

    /// One warp per candidate.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn refine_warp(
        cands: *const u64,
        jobs: *const u64,
        d64: *const f64,
        d32: *const f32,
        di: *const i32,
        out: *mut u64,
        scr: *mut u8,
        prof: *mut u64,
        ncand: u32,
    ) {
        let g = thread::index_1d().get();
        let c = g / 32;
        if c >= ncand as usize {
            return;
        }
        // (blocks of WARPS warps: the host launches 128 threads per block)
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS).add((thread::threadIdx_x() as usize / 32) * SH_WARP) };
        unsafe { refine(cands, jobs, d64, d32, di, out, scr, prof, sh, c, (g % 32) as u32) }
    }

    /// One warp per gap-free DP (`chimera_align`).
    #[kernel]
    pub unsafe fn free_dp(jobs: *const u64, f32s: *const f32, scr: *mut u8, out: *mut u32, nprob: u32) {
        let g = thread::index_1d().get();
        let p = g / 32;
        if p >= nprob as usize {
            return;
        }
        unsafe { free_one(jobs, f32s, scr, out, p, (g % 32) as u32) }
    }

    /// One thread per transform.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn score_grid(
        trs: *const u64,
        jobs: *const u64,
        d64: *const f64,
        grid: *const u8,
        lut: *const f32,
        units: *const u32,
        prefix: *mut f32,
        out: *mut f32,
        ntr: u32,
    ) {
        let k = thread::index_1d().get();
        if k >= ntr as usize {
            return;
        }
        unsafe { score_one(trs, jobs, d64, grid, lut, units, prefix, out, k) }
    }
}

fn main() {
    // the PTX is the product (gpu_refine.ptx); this only checks that it loads
    let ctx = cuda_core::CudaContext::new(0).expect("CUDA context");
    let _ = kernels::load(&ctx).expect("module");
    println!("gpu_refine: module loads");
}
