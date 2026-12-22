//! Stage-2 3D seed, contact, null-model, and sequence micro-verifier for `icarus prefilter`.
//!
//! Stage 1 (constellation + intrinsic diagonal hashing) narrows the database to the top `M`
//! candidates per query and records up to two offset-plane peak centres `(di, dj)`. Stage 2
//! re-scores those `M` candidates in ~10 µs each directly from quantized C-alpha coordinates
//! (`1/16 Å`), secondary-structure shares, and amino-acid codes stored in `.icx`:
//!   1. candidate rigid transforms are seeded from Stage-1 peak diagonals (both 3D distance-
//!      geometry-compatible two-segment tertiary pairs across insertions and extended gapless
//!      diagonal blocks), with a stepped global 8-mer fallback when peak seeds are weak;
//!   2. transforms are screened on a tight-AABB `24 x 24 x 24` target voxel table (`2 x 2 x 2`
//!      neighbourhood, exact within `4.0 Å`), and the best distinct placements are refined by
//!      two-iteration core-weighted Kabsch superposition;
//!   3. a sparse Fenwick tree extracts the highest-scoring colinear chain, with guarded circular-
//!      permutation and two-body hinge rescue where a second segment scores well above chance;
//!   4. candidates are ranked by fusing ICARUS's length- and secondary-structure-conditioned
//!      global rigid null model (`evalue_coef::NULLS[0][0]`), `tm_max`, conserved 3D contacts
//!      (`homology::gate`), sequence surprise (`homology::SEQ_P0` + `BLOSUM62`), and Stage-1
//!      constellation excess above query background.

use crate::evalue_coef::NULLS;
use crate::tm;

/// Scale factor of quantized C-alpha coordinates stored in `.icx` (`1/16 Å` = `0.0625 Å`).
pub const CA_SCALE: f32 = 16.0;
const INV_CA_SCALE: f32 = 1.0 / CA_SCALE;

/// Minimum voxel grid width (`8.0 Å`): a `2 x 2 x 2` lookup around `(u - 0.5).floor()` covers every
/// point within `0.5 * vox_w >= 4.0 Å`, scaling up automatically for multi-domain chains `> 188 Å`.
const MIN_VOX_W: f32 = 8.0;
const VOX_DIM: usize = 24;
const VOX_CELLS: usize = VOX_DIM * VOX_DIM * VOX_DIM;
const MATCH_R: f32 = 4.0;
const MATCH_R2: f32 = MATCH_R * MATCH_R;
const CONTACT_R2: f32 = 64.0;
const CONTACT_SEP: usize = 6;

/// Canonical 20 amino acids in NCBI BLOSUM62 order (`0..20`), `20` = unknown/other.
#[inline]
pub fn aa_code(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => 0,
        b'R' => 1,
        b'N' => 2,
        b'D' => 3,
        b'C' => 4,
        b'Q' => 5,
        b'E' => 6,
        b'G' => 7,
        b'H' => 8,
        b'I' => 9,
        b'L' => 10,
        b'K' => 11,
        b'M' => 12,
        b'F' => 13,
        b'P' => 14,
        b'S' => 15,
        b'T' => 16,
        b'W' => 17,
        b'Y' => 18,
        b'V' => 19,
        _ => 20,
    }
}

/// Pack `(s3, aa)` into one byte (`aa` in bits `0..5`, `s3` in bits `5..7`).
#[inline]
pub fn pack_tok(s3: u8, seq_byte: u8) -> u8 {
    (aa_code(seq_byte) & 0x1F) | ((s3.min(2) & 0x03) << 5)
}

#[inline]
pub fn unpack_tok(tok: u8) -> (u8, u8) {
    ((tok >> 5) & 0x03, tok & 0x1F)
}

/// Helix and strand shares from C-alpha coordinates by TM-align's 5-residue rule
/// (`crate::descriptors::Descriptors::of`), avoiding heap allocation.
pub fn ca_ss_shares(ca: &[[f32; 3]]) -> (f64, f64) {
    let n = ca.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let d = |a: usize, b: usize| -> f64 {
        let (dx, dy, dz) = (
            ca[a][0] as f64 - ca[b][0] as f64,
            ca[a][1] as f64 - ca[b][1] as f64,
            ca[a][2] as f64 - ca[b][2] as f64,
        );
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    let near = |v: f64, to: f64, by: f64| (v - to).abs() < by;
    let (mut nh, mut ne) = (0usize, 0usize);
    for i in 2..n.saturating_sub(2) {
        let (d13, d14, d15, d24, d25, d35) = (
            d(i - 2, i),
            d(i - 2, i + 1),
            d(i - 2, i + 2),
            d(i - 1, i + 1),
            d(i - 1, i + 2),
            d(i, i + 2),
        );
        if near(d15, 6.37, 2.1)
            && near(d14, 5.18, 2.1)
            && near(d25, 5.18, 2.1)
            && near(d13, 5.45, 2.1)
            && near(d24, 5.45, 2.1)
            && near(d35, 5.45, 2.1)
        {
            nh += 1;
        } else if near(d15, 13.0, 1.42)
            && near(d14, 10.4, 1.42)
            && near(d25, 10.4, 1.42)
            && near(d13, 6.1, 1.42)
            && near(d24, 6.1, 1.42)
            && near(d35, 6.1, 1.42)
        {
            ne += 1;
        }
    }
    (nh as f64 / n as f64, ne as f64 / n as f64)
}

/// Pack `(helix, strand)` shares into `[u16; 2]` (`0..=65535`).
pub fn pack_ss_shares(ca: &[[f32; 3]]) -> [u16; 2] {
    let (h, e) = ca_ss_shares(ca);
    [
        (h.clamp(0.0, 1.0) * 65535.0).round() as u16,
        (e.clamp(0.0, 1.0) * 65535.0).round() as u16,
    ]
}

#[inline]
pub fn unpack_ss_shares(s: [u16; 2]) -> (f64, f64) {
    const INV: f64 = 1.0 / 65535.0;
    (s[0] as f64 * INV, s[1] as f64 * INV)
}

/// Zero-allocation global rigid significance proxy `-ln P_model` from `evalue_coef::NULLS[0][0]`
/// (`candidate == 1`, symmetric `Roles::Shorter`), smoothly ramping from `0` at `0.85 * Q_50` to
/// `-ln(0.01) = 4.60517` at `Q_01` and matching `-ln P_model` in the exponential GPD tail above `Q_01`.
#[inline]
pub fn rigid_null_z(
    len_q: usize,
    h_q: f64,
    e_q: f64,
    len_t: usize,
    h_t: f64,
    e_t: f64,
    raw_rigid: f64,
) -> f64 {
    if raw_rigid <= 0.0 || !raw_rigid.is_finite() {
        return 0.0;
    }
    let null = &NULLS[0][0];
    debug_assert_eq!(null.candidate, 1);
    let (l1, hr1, er1, l2, hr2, er2) = if len_t < len_q {
        (len_t, h_t, e_t, len_q, h_q, e_q)
    } else {
        (len_q, h_q, e_q, len_t, h_t, e_t)
    };
    // Clamp log lengths to outer knots (matching `evalue::row` / `evalue::tail_scale`) so
    // extreme short or giant chains never extrapolate wildly; tiny chains (< exp(k_lo), 33 aa
    // in global mode) also floor `lmin` at `exp(k_lo)` and lower-clamp `t` (matching `evalue::lmin_eff`).
    let x1_raw = (l1.max(1) as f64).ln();
    let x2_raw = (l2.max(1) as f64).ln();
    let k_lo = null.knots1[0];
    let x1 = x1_raw.clamp(k_lo, null.knots1[null.knots1.len() - 1]);
    let x2 = x2_raw.clamp(null.knots2[0], null.knots2[null.knots2.len() - 1]);
    let h1 = hr1.clamp(null.lo[0], null.hi[0]);
    let e1 = er1.clamp(null.lo[1], null.hi[1]);
    let h2 = hr2.clamp(null.lo[0], null.hi[0]);
    let e2 = er2.clamp(null.lo[1], null.hi[1]);

    #[inline]
    fn basis6(x: f64, knots: &[f64]) -> [f64; 6] {
        debug_assert_eq!(knots.len(), 6);
        let cube = |v: f64| if v > 0.0 { v * v * v } else { 0.0 };
        let d = |j: usize| (cube(x - knots[j]) - cube(x - knots[5])) / (knots[5] - knots[j]);
        let last = d(4);
        [1.0, x, d(0) - last, d(1) - last, d(2) - last, d(3) - last]
    }

    let b1 = basis6(x1, null.knots1);
    let b2 = basis6(x2, null.knots2);
    let mut row = [0.0f64; 64];
    let mut idx = 0;
    for u in 0..6 {
        for v in 0..6 {
            row[idx] = b1[u] * b2[v];
            idx += 1;
        }
    }
    let [cx1, cx2, cs, ct] = null.centre;
    let s = 0.5 * (x1 + x2) - cs;
    let t = (x2_raw.max(k_lo) - x1_raw.max(k_lo))
        .clamp(0.0, (null.knots2[null.knots2.len() - 1] - k_lo).max(0.0));
    let tc = t - ct;
    let base = [
        h1 + h2,
        e1 + e2,
        h1 * h2,
        e1 * e2,
        h1 * e2 + e1 * h2,
        h1 * h1 + h2 * h2,
        e1 * e1 + e2 * e2,
        h1 * e1 + h2 * e2,
    ];
    for k in 0..8 {
        row[36 + k] = base[k];
        row[44 + k] = base[k] * s;
        row[52 + k] = base[k] * tc;
    }
    row[60] = (h1 - h2) * t;
    row[61] = (e1 - e2) * t;
    row[62] = (h1 * h1 - h2 * h2) * t;
    row[63] = (e1 * e1 - e2 * e2) * t;

    let dot = |c: &[f64]| -> f64 {
        let mut acc = 0.0f64;
        for k in 0..64 {
            acc += c[k] * row[k];
        }
        acc
    };
    let lmin = (l1.max(1) as f64).max(null.knots1[0].min(null.knots2[0]).exp());
    let q_of = |eta: f64| -lmin * (-eta.min(50.0).exp()).exp_m1();
    // LEVELS[6] = 0.50, LEVELS[11] = 0.10 (`spread`), LEVELS[16] = 0.01 (`tau`)
    let q50 = q_of(dot(null.coef[6]));
    let q10 = q_of(dot(null.coef[11])).max(q50);
    let q01 = q_of(dot(null.coef[16])).max(q10);
    const NEG_LN_001: f64 = 4.605_170_185_988_091;
    let floor = 0.85 * q50;
    if raw_rigid <= floor {
        return 0.0;
    }
    if raw_rigid < q01 {
        return NEG_LN_001 * (raw_rigid - floor) / (q01 - floor).max(1e-6);
    }
    let t01 = crate::evalue::log_barrier(q01, lmin);
    let t10 = crate::evalue::log_barrier(q10, lmin);
    let ts = crate::evalue::log_barrier(raw_rigid, lmin);
    let spread = (t01 - t10).max(null.min_spread * t01).max(1e-6);
    let tscale = (null.scale + null.slope[0] * (x1 - cx1) + null.slope[1] * (x2 - cx2))
        .max(0.1 * null.scale);
    let y = ((ts - t01) / spread).max(0.0);
    let tail = if null.shape > 1e-9 {
        (null.shape * y / tscale).ln_1p() / null.shape
    } else {
        y / tscale
    };
    NEG_LN_001 + tail
}

/// Quantize a model's C-alpha coordinates around its centroid into `[i16; 3]` (`1/16 Å`).
pub fn quantize_ca(ca: &[[f32; 3]], out: &mut Vec<[i16; 3]>) {
    if ca.is_empty() {
        return;
    }
    let inv_n = 1.0 / ca.len() as f64;
    let (mut cx, mut cy, mut cz) = (0.0f64, 0.0f64, 0.0f64);
    for p in ca {
        cx += p[0] as f64;
        cy += p[1] as f64;
        cz += p[2] as f64;
    }
    let (cx, cy, cz) = (
        (cx * inv_n) as f32,
        (cy * inv_n) as f32,
        (cz * inv_n) as f32,
    );
    let q = |v: f32| -> i16 {
        if !v.is_finite() {
            return 0;
        }
        (v * CA_SCALE)
            .round()
            .clamp((i16::MIN + 1) as f32, i16::MAX as f32) as i16
    };
    out.extend(
        ca.iter()
            .map(|p| [q(p[0] - cx), q(p[1] - cy), q(p[2] - cz)]),
    );
}

#[rustfmt::skip]
const BLOSUM62: [[i8; 21]; 21] = [
    // A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V   X
    [  4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0,  0], // A
    [ -1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3,  0], // R
    [ -2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3,  0], // N
    [ -2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3,  0], // D
    [  0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1,  0], // C
    [ -1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2,  0], // Q
    [ -1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2,  0], // E
    [  0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3,  0], // G
    [ -2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3,  0], // H
    [ -1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3,  0], // I
    [ -1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1,  0], // L
    [ -1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2,  0], // K
    [ -1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1,  0], // M
    [ -2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1,  0], // F
    [ -1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2,  0], // P
    [  1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2,  0], // S
    [  0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0,  0], // T
    [ -3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3,  0], // W
    [ -2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1,  0], // Y
    [  0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4,  0], // V
    [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0], // X
];

#[inline]
fn dist2_f32(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn chir7_sign(ca: &[[f32; 3]], i: usize) -> i8 {
    let u = [
        ca[i + 2][0] - ca[i][0],
        ca[i + 2][1] - ca[i][1],
        ca[i + 2][2] - ca[i][2],
    ];
    let v = [
        ca[i + 5][0] - ca[i + 2][0],
        ca[i + 5][1] - ca[i + 2][1],
        ca[i + 5][2] - ca[i + 2][2],
    ];
    let w = [
        ca[i + 7][0] - ca[i + 5][0],
        ca[i + 7][1] - ca[i + 5][1],
        ca[i + 7][2] - ca[i + 5][2],
    ];
    let det = u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0]);
    if det > 18.0 {
        1
    } else if det < -18.0 {
        -1
    } else {
        0
    }
}

#[derive(Clone, Copy)]
struct Xform32 {
    r: [[f32; 3]; 3],
    t: [f32; 3],
}

impl Xform32 {
    #[inline]
    fn apply(&self, x: [f32; 3]) -> [f32; 3] {
        [
            self.r[0][0] * x[0] + self.r[0][1] * x[1] + self.r[0][2] * x[2] + self.t[0],
            self.r[1][0] * x[0] + self.r[1][1] * x[1] + self.r[1][2] * x[2] + self.t[1],
            self.r[2][0] * x[0] + self.r[2][1] * x[1] + self.r[2][2] * x[2] + self.t[2],
        ]
    }

    #[inline]
    fn same_as(&self, o: &Xform32, probe: [f32; 3]) -> bool {
        let mut tr = 0.0f32;
        for i in 0..3 {
            for k in 0..3 {
                tr += self.r[i][k] * o.r[i][k];
            }
        }
        tr > 2.75 && dist2_f32(self.apply(probe), o.apply(probe)) < 9.0
    }
}

/// Fast single-precision Horn quaternion superposition (`x -> R x + t`) via 4x4 Jacobi sweeps.
fn superpose_f32(x: &[[f32; 3]], y: &[[f32; 3]], w: Option<&[f32]>) -> Xform32 {
    let n = x.len().min(y.len());
    if n < 3 {
        return Xform32 {
            r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            t: [0.0; 3],
        };
    }
    let mut sw = 0.0f32;
    let (mut cx, mut cy) = ([0.0f32; 3], [0.0f32; 3]);
    for i in 0..n {
        let wi = w.map_or(1.0, |ww| ww[i]);
        sw += wi;
        for k in 0..3 {
            cx[k] += wi * x[i][k];
            cy[k] += wi * y[i][k];
        }
    }
    if sw <= 1e-12 {
        return Xform32 {
            r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            t: [0.0; 3],
        };
    }
    let inv_sw = 1.0 / sw;
    for k in 0..3 {
        cx[k] *= inv_sw;
        cy[k] *= inv_sw;
    }
    let mut s = [[0.0f32; 3]; 3];
    for i in 0..n {
        let wi = w.map_or(1.0, |ww| ww[i]);
        let ax = [x[i][0] - cx[0], x[i][1] - cx[1], x[i][2] - cx[2]];
        let by = [y[i][0] - cy[0], y[i][1] - cy[1], y[i][2] - cy[2]];
        for p in 0..3 {
            for q in 0..3 {
                s[p][q] += wi * ax[p] * by[q];
            }
        }
    }
    let (sxx, sxy, sxz) = (s[0][0], s[0][1], s[0][2]);
    let (syx, syy, syz) = (s[1][0], s[1][1], s[1][2]);
    let (szx, szy, szz) = (s[2][0], s[2][1], s[2][2]);
    let mut a = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let mut v = [
        [1.0f32, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for _ in 0..5 {
        let mut off = 0.0f32;
        for p in 0..4 {
            for q in (p + 1)..4 {
                off += a[p][q] * a[p][q];
            }
        }
        if off <= 1e-11 {
            break;
        }
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                if apq.abs() < 1e-18 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * c;
                for k in 0..4 {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - sn * akq;
                    a[k][q] = sn * akp + c * akq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - sn * aqk;
                    a[q][k] = sn * apk + c * aqk;
                }
                for row in &mut v {
                    let (vkp, vkq) = (row[p], row[q]);
                    row[p] = c * vkp - sn * vkq;
                    row[q] = sn * vkp + c * vkq;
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
    let (mut q0, mut q1, mut q2, mut q3) = (v[0][best], v[1][best], v[2][best], v[3][best]);
    let nrm = (q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3).sqrt().max(1e-12);
    q0 /= nrm;
    q1 /= nrm;
    q2 /= nrm;
    q3 /= nrm;
    let r = [
        [
            q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3,
            2.0 * (q1 * q2 - q0 * q3),
            2.0 * (q1 * q3 + q0 * q2),
        ],
        [
            2.0 * (q1 * q2 + q0 * q3),
            q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3,
            2.0 * (q2 * q3 - q0 * q1),
        ],
        [
            2.0 * (q1 * q3 - q0 * q2),
            2.0 * (q2 * q3 + q0 * q1),
            q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3,
        ],
    ];
    let t = [
        cy[0] - (r[0][0] * cx[0] + r[0][1] * cx[1] + r[0][2] * cx[2]),
        cy[1] - (r[1][0] * cx[0] + r[1][1] * cx[1] + r[1][2] * cx[2]),
        cy[2] - (r[2][0] * cx[0] + r[2][1] * cx[1] + r[2][2] * cx[2]),
    ];
    Xform32 { r, t }
}

/// Fast `-ln P(X >= k)` for `X ~ Binomial(n, SEQ_P0)` (`homology::chance_identity` in `f32`).
#[inline]
fn chance_id_f32(k: usize, n: usize) -> f32 {
    if n == 0 || k == 0 {
        return 0.0;
    }
    let k = k.min(n);
    let p0 = crate::homology::SEQ_P0;
    let (lp, lq) = (p0.ln(), (-p0).ln_1p());
    let mut t = k as f64 * lp + (n - k) as f64 * lq;
    for i in 1..=k.min(n - k) {
        t += ((n - i + 1) as f64 / i as f64).ln();
    }
    let mut best = t;
    let mut sum_exp = 1.0f64;
    let ratio = p0 / (1.0 - p0);
    for j in k..n {
        t += (((n - j) as f64 / (j + 1) as f64) * ratio).ln();
        if t > best {
            sum_exp = sum_exp * (best - t).exp() + 1.0;
            best = t;
        } else {
            sum_exp += (t - best).exp();
        }
    }
    (-(best + sum_exp.ln())).max(0.0) as f32
}

/// Precomputed per-query representation for Stage-2 verification.
pub struct QueryPrep {
    pub ca: Vec<[f32; 3]>,
    pub aa: Vec<u8>,
    pub s3: Vec<u8>,
    pub helix: f64,
    pub strand: f64,
    d04: Vec<f32>,
    d07: Vec<f32>,
    chir7: Vec<i8>,
    c_starts: Vec<u32>,
    contacts: Vec<u16>,
    probe: [f32; 3],
}

impl QueryPrep {
    pub fn new(ca_in: &[[f32; 3]], s3_in: &[u8], seq_in: &[u8]) -> Self {
        let n = ca_in.len();
        let (helix, strand) = ca_ss_shares(ca_in);
        let mut ca = Vec::with_capacity(n);
        if n > 0 {
            let inv = 1.0 / n as f64;
            let (mut cx, mut cy, mut cz) = (0.0f64, 0.0f64, 0.0f64);
            for p in ca_in {
                cx += p[0] as f64;
                cy += p[1] as f64;
                cz += p[2] as f64;
            }
            let (cx, cy, cz) = ((cx * inv) as f32, (cy * inv) as f32, (cz * inv) as f32);
            for p in ca_in {
                ca.push([p[0] - cx, p[1] - cy, p[2] - cz]);
            }
        }
        let aa: Vec<u8> = (0..n)
            .map(|i| seq_in.get(i).copied().map_or(20, aa_code))
            .collect();
        let s3: Vec<u8> = (0..n)
            .map(|i| s3_in.get(i).copied().unwrap_or(2).min(2))
            .collect();
        let d04: Vec<f32> = (0..n.saturating_sub(4))
            .map(|i| dist2_f32(ca[i], ca[i + 4]).sqrt())
            .collect();
        let d07: Vec<f32> = (0..n.saturating_sub(7))
            .map(|i| dist2_f32(ca[i], ca[i + 7]).sqrt())
            .collect();
        let chir7: Vec<i8> = (0..n.saturating_sub(7))
            .map(|i| chir7_sign(&ca, i))
            .collect();
        let mut c_starts = Vec::with_capacity(n + 1);
        let mut contacts = Vec::new();
        c_starts.push(0);
        for i in 0..n {
            if i + CONTACT_SEP < n {
                for k in (i + CONTACT_SEP)..n {
                    if dist2_f32(ca[i], ca[k]) < CONTACT_R2 {
                        contacts.push(k as u16);
                    }
                }
            }
            c_starts.push(contacts.len() as u32);
        }
        let probe = if n > 0 { ca[n / 2] } else { [0.0; 3] };
        QueryPrep {
            ca,
            aa,
            s3,
            helix,
            strand,
            d04,
            d07,
            chir7,
            c_starts,
            contacts,
            probe,
        }
    }
}

/// Reusable thread-local scratch buffers for Stage-2 verification.
pub struct VerifyWork {
    t_ca: Vec<[f32; 3]>,
    t_aa: Vec<u8>,
    t_s3: Vec<u8>,
    t_d04: Vec<f32>,
    t_d07: Vec<f32>,
    t_chir7: Vec<i8>,
    vox_head: Vec<u16>,
    vox_next: Vec<u16>,
    vox_touched: Vec<u16>,
    bb_lo: [f32; 3],
    bb_hi: [f32; 3],
    vox_lo: [f32; 3],
    vox_inv_w: f32,
    sx: Vec<[f32; 3]>,
    sy: Vec<[f32; 3]>,
    sw: Vec<f32>,
    pair_j: Vec<u16>,
    pair_d2: Vec<f32>,
    pair_w: Vec<f32>,
    dp: Vec<f32>,
    prev: Vec<u16>,
    bit_val: Vec<f32>,
    bit_idx: Vec<u16>,
    bit_touched: Vec<u16>,
    aln_map: Vec<u16>,
    at_q: Vec<u16>,
    at_t: Vec<u16>,
}

impl Default for VerifyWork {
    fn default() -> Self {
        Self {
            t_ca: Vec::new(),
            t_aa: Vec::new(),
            t_s3: Vec::new(),
            t_d04: Vec::new(),
            t_d07: Vec::new(),
            t_chir7: Vec::new(),
            vox_head: vec![u16::MAX; VOX_CELLS],
            vox_next: Vec::new(),
            vox_touched: Vec::new(),
            bb_lo: [0.0; 3],
            bb_hi: [0.0; 3],
            vox_lo: [0.0; 3],
            vox_inv_w: 1.0 / MIN_VOX_W,
            sx: Vec::new(),
            sy: Vec::new(),
            sw: Vec::new(),
            pair_j: Vec::new(),
            pair_d2: Vec::new(),
            pair_w: Vec::new(),
            dp: Vec::new(),
            prev: Vec::new(),
            bit_val: Vec::new(),
            bit_idx: Vec::new(),
            bit_touched: Vec::new(),
            aln_map: Vec::new(),
            at_q: Vec::new(),
            at_t: Vec::new(),
        }
    }
}

impl VerifyWork {
    fn build_voxels(&mut self, min_p: [f32; 3], max_p: [f32; 3]) {
        for &c in &self.vox_touched {
            self.vox_head[c as usize] = u16::MAX;
        }
        self.vox_touched.clear();
        let lt = self.t_ca.len();
        self.vox_next.resize(lt, u16::MAX);
        self.bb_lo = [min_p[0] - MATCH_R, min_p[1] - MATCH_R, min_p[2] - MATCH_R];
        self.bb_hi = [max_p[0] + MATCH_R, max_p[1] + MATCH_R, max_p[2] + MATCH_R];
        let span = (self.bb_hi[0] - self.bb_lo[0])
            .max(self.bb_hi[1] - self.bb_lo[1])
            .max(self.bb_hi[2] - self.bb_lo[2]);
        let inv_w = 1.0 / (span / (VOX_DIM as f32 - 0.5)).max(MIN_VOX_W);
        self.vox_inv_w = inv_w;
        let lo = self.bb_lo;
        self.vox_lo = lo;
        for (j, p) in self.t_ca.iter().enumerate() {
            if j >= u16::MAX as usize {
                break;
            }
            let cx = (((p[0] - lo[0]) * inv_w) as usize).min(VOX_DIM - 1);
            let cy = (((p[1] - lo[1]) * inv_w) as usize).min(VOX_DIM - 1);
            let cz = (((p[2] - lo[2]) * inv_w) as usize).min(VOX_DIM - 1);
            let cell = ((cx * VOX_DIM + cy) * VOX_DIM + cz) as u16;
            let prev = self.vox_head[cell as usize];
            if prev == u16::MAX {
                self.vox_touched.push(cell);
            }
            self.vox_next[j] = prev;
            self.vox_head[cell as usize] = j as u16;
        }
    }

    #[inline(always)]
    fn nearest_within(&self, p: [f32; 3], max_r2: f32) -> (u16, f32) {
        if p[0] < self.bb_lo[0]
            || p[0] > self.bb_hi[0]
            || p[1] < self.bb_lo[1]
            || p[1] > self.bb_hi[1]
            || p[2] < self.bb_lo[2]
            || p[2] > self.bb_hi[2]
        {
            return (u16::MAX, max_r2);
        }
        // Hardware integer floor (no libm floorf call): exact for ux > -16.0 (here ux >= -0.5).
        let inv_w = self.vox_inv_w;
        let ux = (p[0] - self.vox_lo[0]) * inv_w - 0.5;
        let uy = (p[1] - self.vox_lo[1]) * inv_w - 0.5;
        let uz = (p[2] - self.vox_lo[2]) * inv_w - 0.5;
        let x0 = (ux + 16.0) as i32 - 16;
        let y0 = (uy + 16.0) as i32 - 16;
        let z0 = (uz + 16.0) as i32 - 16;
        let mut best_j = u16::MAX;
        let mut best_d2 = max_r2;
        for dx in 0..=1 {
            let cx = x0 + dx;
            if (cx as u32) >= VOX_DIM as u32 {
                continue;
            }
            for dy in 0..=1 {
                let cy = y0 + dy;
                if (cy as u32) >= VOX_DIM as u32 {
                    continue;
                }
                for dz in 0..=1 {
                    let cz = z0 + dz;
                    if (cz as u32) >= VOX_DIM as u32 {
                        continue;
                    }
                    let cell = (cx as usize * VOX_DIM + cy as usize) * VOX_DIM + cz as usize;
                    let mut cur = self.vox_head[cell];
                    while cur != u16::MAX {
                        let d2 = dist2_f32(p, self.t_ca[cur as usize]);
                        if d2 < best_d2 || (d2 == best_d2 && cur < best_j) {
                            best_d2 = d2;
                            best_j = cur;
                        }
                        cur = self.vox_next[cur as usize];
                    }
                }
            }
        }
        (best_j, best_d2)
    }

    /// Maximum-weight strictly increasing chain `(i_r, j_r)` over `i_lo..i_hi` and `j_lo..j_hi`,
    /// written into `aln_map` where `aln_map[i] == u16::MAX`.
    fn fenwick_chain(
        &mut self,
        i_lo: usize,
        i_hi: usize,
        j_lo: u16,
        j_hi: u16,
    ) -> (usize, f32, usize, usize, u16, u16) {
        if i_lo >= i_hi || j_lo >= j_hi {
            return (0, 0.0, 0, 0, 0, 0);
        }
        let m = (j_hi - j_lo) as usize;
        if self.bit_val.len() <= m + 1 {
            self.bit_val.resize(m + 2, 0.0);
            self.bit_idx.resize(m + 2, u16::MAX);
        }
        for &z in &self.bit_touched {
            self.bit_val[z as usize] = 0.0;
            self.bit_idx[z as usize] = u16::MAX;
        }
        self.bit_touched.clear();
        self.dp.resize(i_hi, 0.0);
        self.prev.resize(i_hi, u16::MAX);

        let mut best_val = 0.0f32;
        let mut best_i = u16::MAX;
        for i in i_lo..i_hi {
            let j = self.pair_j[i];
            if j < j_lo || j >= j_hi || self.aln_map[i] != u16::MAX {
                self.dp[i] = 0.0;
                self.prev[i] = u16::MAX;
                continue;
            }
            let r = (j - j_lo) as usize + 1;
            let mut qv = 0.0f32;
            let mut qi = u16::MAX;
            let mut x = r - 1;
            while x > 0 {
                if self.bit_val[x] > qv {
                    qv = self.bit_val[x];
                    qi = self.bit_idx[x];
                }
                x &= x - 1;
            }
            let cur = qv + self.pair_w[i];
            self.dp[i] = cur;
            self.prev[i] = qi;
            if cur > best_val {
                best_val = cur;
                best_i = i as u16;
            }
            let mut u = r;
            while u <= m {
                if cur > self.bit_val[u] {
                    if self.bit_idx[u] == u16::MAX {
                        self.bit_touched.push(u as u16);
                    }
                    self.bit_val[u] = cur;
                    self.bit_idx[u] = i as u16;
                }
                u += u & u.wrapping_neg();
            }
        }
        if best_i == u16::MAX {
            return (0, 0.0, 0, 0, 0, 0);
        }
        let mut cnt = 0usize;
        let i_last = best_i as usize;
        let j_last = self.pair_j[i_last];
        let mut i_first = i_last;
        let mut j_first = j_last;
        let mut cur = best_i;
        while cur != u16::MAX {
            let ci = cur as usize;
            i_first = ci;
            j_first = self.pair_j[ci];
            self.aln_map[ci] = self.pair_j[ci];
            cnt += 1;
            cur = self.prev[ci];
        }
        (cnt, best_val, i_first, i_last, j_first, j_last)
    }
}

/// Score an 8-mer `(qi, tj)` by local 3D geometry, chirality, SS, and non-punitive BLOSUM62
/// (so 10%-identity remote folds keep high geometric scores while sequence motifs rise further).
#[inline(always)]
fn frag8_geom_score(q: &QueryPrep, w: &VerifyWork, qi: usize, tj: usize) -> f32 {
    let dd7 = (q.d07[qi] - w.t_d07[tj]).abs();
    if dd7 > 2.2 {
        return -1e9;
    }
    if q.chir7[qi] != 0 && w.t_chir7[tj] != 0 && q.chir7[qi] != w.t_chir7[tj] {
        return -1e9;
    }
    let dd4 = (q.d04[qi] - w.t_d04[tj]).abs() + (q.d04[qi + 3] - w.t_d04[tj + 3]).abs();
    if dd4 > 3.0 {
        return -1e9;
    }
    let mut bl = 0i32;
    let mut ss_eq = 0i32;
    for r in 0..8 {
        bl += BLOSUM62[q.aa[qi + r] as usize][w.t_aa[tj + r] as usize] as i32;
        ss_eq += i32::from(q.s3[qi + r] == w.t_s3[tj + r]);
    }
    (8.0 - 2.2 * dd7 - 1.3 * dd4) + 0.35 * ss_eq as f32 + 0.14 * bl.max(-2) as f32
}

/// Collect up to 4 non-overlapping 8-mer segments `(score, qi, tj)` across ALL diagonals
/// `diag - band ..= diag + band` (step 1 so odd/even beta-pleat registers are never skipped!).
fn collect_band_frags(
    q: &QueryPrep,
    w: &VerifyWork,
    diag: i32,
    band: i32,
    tail: bool,
) -> ([(f32, u16, u16); 4], usize) {
    let mut top = [(-1e9f32, 0u16, 0u16); 4];
    let qmax = q.d07.len();
    let tmax = w.t_d07.len();
    if qmax == 0 || tmax == 0 {
        return (top, 0);
    }
    let q_step = if tail {
        if qmax > 90 {
            5
        } else if qmax > 45 {
            3
        } else {
            1
        }
    } else if qmax > 100 {
        4
    } else if qmax > 45 {
        2
    } else {
        1
    };
    for d in (diag - band)..=(diag + band) {
        let qi_lo = (-d).max(0) as usize;
        let qi_hi = (tmax as i32 - d).min(qmax as i32).max(0) as usize;
        if qi_lo >= qi_hi {
            continue;
        }
        let mut qi = qi_lo;
        while qi < qi_hi {
            let tj = (qi as i32 + d) as usize;
            let sc = frag8_geom_score(q, w, qi, tj);
            if sc > top[3].0 && sc > -1e8 {
                let mut ov = None;
                for k in 0..4 {
                    if top[k].0 > -1e8
                        && (qi.abs_diff(top[k].1 as usize) < 7
                            || tj.abs_diff(top[k].2 as usize) < 7)
                    {
                        ov = Some(k);
                        break;
                    }
                }
                if let Some(k) = ov {
                    if sc > top[k].0 {
                        top[k] = (sc, qi as u16, tj as u16);
                        top.sort_by(|a, b| b.0.total_cmp(&a.0));
                    }
                } else {
                    top[3] = (sc, qi as u16, tj as u16);
                    top.sort_by(|a, b| b.0.total_cmp(&a.0));
                }
            }
            qi += q_step;
        }
    }
    let mut n = 0;
    for item in &mut top {
        if item.0 <= -1e8 {
            break;
        }
        // Fine ±1..±2 polish along the same diagonal d = tj - qi
        let (bqi, btj) = (item.1 as usize, item.2 as usize);
        let d = btj as i32 - bqi as i32;
        let reach = (q_step as i32 / 2).max(1);
        for step in -reach..=reach {
            if step == 0 {
                continue;
            }
            let nqi = bqi as i32 + step;
            let ntj = nqi + d;
            if nqi >= 0 && (nqi as usize) < qmax && ntj >= 0 && (ntj as usize) < tmax {
                let sc = frag8_geom_score(q, w, nqi as usize, ntj as usize);
                if sc > item.0 {
                    *item = (sc, nqi as u16, ntj as u16);
                }
            }
        }
        n += 1;
    }
    top[..n].sort_by(|a, b| b.0.total_cmp(&a.0));
    (top, n)
}

/// True when two 8-mer pairs `(qa, ta)` and `(qb, tb)` have rigid 3D cross-distances agreeing within `2.8 Å`
/// (guarantees consistent 3D domain orientation and exact beta-strand pleat phase before Kabsch).
#[inline]
fn two_seg_compatible(
    q: &QueryPrep,
    w: &VerifyWork,
    qa: usize,
    ta: usize,
    qb: usize,
    tb: usize,
) -> bool {
    if qa.abs_diff(qb) < 7 || ta.abs_diff(tb) < 7 || (qa < qb) != (ta < tb) {
        return false;
    }
    let ok = |iq1: usize, iq2: usize, it1: usize, it2: usize| -> bool {
        let dq = dist2_f32(q.ca[iq1], q.ca[iq2]);
        let dt = dist2_f32(w.t_ca[it1], w.t_ca[it2]);
        // |sqrt(dq) - sqrt(dt)| < 2.8  <=>  |dq - dt| < 2.8 * (sqrt(dq) + sqrt(dt))
        let diff = (dq - dt).abs();
        diff < 7.84 || diff * diff < 7.84 * 4.0 * dq.max(dt)
    };
    ok(qa, qb, ta, tb) && ok(qa + 7, qb + 7, ta + 7, tb + 7) && ok(qa + 1, qb + 6, ta + 1, tb + 6)
}

/// Extend an 8-mer `(qi, tj)` up to 16 residues along its gapless diagonal while local geometry holds.
#[inline]
fn extended_block_len(q: &QueryPrep, w: &VerifyWork, qi: usize, tj: usize) -> usize {
    let qmax = q.d07.len();
    let tmax = w.t_d07.len();
    let mut len = 8usize;
    for off in [4usize, 8] {
        if qi + off < qmax
            && tj + off < tmax
            && (q.d07[qi + off] - w.t_d07[tj + off]).abs() <= 2.5
            && (q.d04[qi + off] - w.t_d04[tj + off]).abs() <= 2.2
        {
            len = off + 8;
        } else {
            break;
        }
    }
    len
}

/// Score one candidate model in Stage 2. Always returns a finite score `> 0.0`.
pub fn score_candidate(
    q: &QueryPrep,
    t_ca_q: &[[i16; 3]],
    t_tok: &[u8],
    t_ss_packed: [u16; 2],
    stage1_rank: usize,
    stage1_score: f32,
    s1_bg: f32,
    stage1_peaks: [(i16, i16); 2],
    n_peaks: u8,
    w: &mut VerifyWork,
) -> f32 {
    let lq = q.ca.len();
    let lt = t_ca_q.len();
    let z_s1 = ((stage1_score - s1_bg) / s1_bg.max(1.0)).max(0.0);
    let s1_ev = 0.38 * z_s1.ln_1p();
    let s1_tie = 0.002 * stage1_score.max(0.0).ln_1p() + 1e-6;
    if lq == 0 || lt == 0 {
        return s1_ev + s1_tie;
    }

    // Decode quantized target C-alpha, tokens, and tight bounding box via pre-sized slices (auto-vectorized)
    w.t_ca.resize(lt, [0.0; 3]);
    w.t_aa.resize(lt, 20);
    w.t_s3.resize(lt, 2);
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for (dst, c) in w.t_ca[..lt].iter_mut().zip(t_ca_q) {
        let p = [
            c[0] as f32 * INV_CA_SCALE,
            c[1] as f32 * INV_CA_SCALE,
            c[2] as f32 * INV_CA_SCALE,
        ];
        min_p[0] = min_p[0].min(p[0]);
        min_p[1] = min_p[1].min(p[1]);
        min_p[2] = min_p[2].min(p[2]);
        max_p[0] = max_p[0].max(p[0]);
        max_p[1] = max_p[1].max(p[1]);
        max_p[2] = max_p[2].max(p[2]);
        *dst = p;
    }
    for j in 0..lt {
        let (s3, aa) = unpack_tok(t_tok[j]);
        w.t_s3[j] = s3;
        w.t_aa[j] = aa;
    }

    // Short peptide fallback (< 8 residues on either side)
    if lq < 8 || lt < 8 {
        let win = lq.min(lt);
        let mut best_bl = -100i32;
        let mut best_id = 0usize;
        for qi in 0..=lq - win {
            for tj in 0..=lt - win {
                let mut bl = 0i32;
                let mut id = 0usize;
                for r in 0..win {
                    let (qa, ta) = (q.aa[qi + r], w.t_aa[tj + r]);
                    bl += BLOSUM62[qa as usize][ta as usize] as i32;
                    if qa < 20 && qa == ta {
                        id += 1;
                    }
                }
                if bl > best_bl {
                    best_bl = bl;
                    best_id = id;
                }
            }
        }
        let cid = chance_id_f32(best_id, win);
        return (0.035 * best_bl.max(0) as f32 + 0.05 * cid + s1_ev + s1_tie).max(1e-6);
    }

    w.t_d04.resize(lt - 4, 0.0);
    for j in 0..lt - 4 {
        w.t_d04[j] = dist2_f32(w.t_ca[j], w.t_ca[j + 4]).sqrt();
    }
    w.t_d07.resize(lt - 7, 0.0);
    for j in 0..lt - 7 {
        w.t_d07[j] = dist2_f32(w.t_ca[j], w.t_ca[j + 7]).sqrt();
    }
    w.t_chir7.resize(lt - 7, 0);
    for j in 0..lt - 7 {
        w.t_chir7[j] = chir7_sign(&w.t_ca, j);
    }

    let mut xforms: [Xform32; 6] = [Xform32 {
        r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        t: [0.0; 3],
    }; 6];
    let mut nx = 0usize;
    let push_xf = |xf: Xform32, xforms: &mut [Xform32; 6], nx: &mut usize| {
        if *nx < xforms.len() && !xforms[..*nx].iter().any(|o| xf.same_as(o, q.probe)) {
            xforms[*nx] = xf;
            *nx += 1;
        }
    };

    // 1. Seeds guided by Stage-1 offset peaks (bin d = floor(t/8) - floor(q/8) centres at 8*d, band ±5 = 11 diagonals)
    let tail = stage1_rank >= 400;
    let max_pk = if stage1_rank < 500 { 2 } else { 1 };
    for pk in 0..(n_peaks as usize).min(max_pk) {
        let (di_b, dj_b) = (stage1_peaks[pk].0 as i32 * 8, stage1_peaks[pk].1 as i32 * 8);
        let (fa, na) = collect_band_frags(q, w, di_b, 5, tail);
        let (fb, nb) = if (dj_b - di_b).abs() <= 4 {
            (fa, na)
        } else {
            collect_band_frags(q, w, dj_b, 5, tail)
        };
        let mut best_pair: Option<(f32, usize, usize, usize, usize)> = None;
        for a in 0..na {
            let (sa, qa, ta) = (fa[a].0, fa[a].1 as usize, fa[a].2 as usize);
            for b in 0..nb {
                let (sb, qb, tb) = (fb[b].0, fb[b].1 as usize, fb[b].2 as usize);
                if two_seg_compatible(q, w, qa, ta, qb, tb) {
                    let sc = sa + sb;
                    if best_pair.is_none_or(|bp| sc > bp.0) {
                        best_pair = Some((sc, qa, ta, qb, tb));
                    }
                }
            }
        }
        if let Some((_, qa, ta, qb, tb)) = best_pair {
            w.sx.clear();
            w.sy.clear();
            w.sx.extend_from_slice(&q.ca[qa..qa + 8]);
            w.sx.extend_from_slice(&q.ca[qb..qb + 8]);
            w.sy.extend_from_slice(&w.t_ca[ta..ta + 8]);
            w.sy.extend_from_slice(&w.t_ca[tb..tb + 8]);
            push_xf(superpose_f32(&w.sx, &w.sy, None), &mut xforms, &mut nx);
        }
        if na > 0 {
            let (qa, ta) = (fa[0].1 as usize, fa[0].2 as usize);
            let len = extended_block_len(q, w, qa, ta);
            push_xf(
                superpose_f32(&q.ca[qa..qa + len], &w.t_ca[ta..ta + len], None),
                &mut xforms,
                &mut nx,
            );
        }
        if nb > 0 && (dj_b - di_b).abs() > 4 {
            let (qb, tb) = (fb[0].1 as usize, fb[0].2 as usize);
            let len = extended_block_len(q, w, qb, tb);
            push_xf(
                superpose_f32(&q.ca[qb..qb + len], &w.t_ca[tb..tb + len], None),
                &mut xforms,
                &mut nx,
            );
        }
    }

    let l_min = lq.min(lt);
    let l_max = lq.max(lt);
    let allow_fallback = n_peaks == 0 || (l_min < 80 && stage1_rank < 550) || stage1_rank < 240;
    if nx == 0 && !allow_fallback {
        return (s1_ev + s1_tie).max(1e-6);
    }

    // 2. Build tight-AABB target voxel grid and coarse-screen Stage-1 peak transforms
    w.build_voxels(min_p, max_p);
    let d0_min = tm::d0(l_min) as f32;
    let d0_max = tm::d0(l_max) as f32;
    let inv_d02_min = 1.0 / (d0_min * d0_min);
    let inv_d02_max = 1.0 / (d0_max * d0_max);
    let screen_stride = (lq / 42).clamp(1, 5);

    let screen_xf = |xf: &Xform32, w: &VerifyWork| -> f32 {
        let mut s = 0.0f32;
        let mut i = 0;
        while i < lq {
            let (j, d2) = w.nearest_within(xf.apply(q.ca[i]), MATCH_R2);
            if j != u16::MAX {
                s += 1.0 / (1.0 + d2 * inv_d02_min);
            }
            i += screen_stride;
        }
        s * screen_stride as f32
    };

    let mut scores = [-1.0f32; 6];
    let mut best1 = (0usize, -1.0f32);
    for k in 0..nx {
        let s = screen_xf(&xforms[k], w);
        scores[k] = s;
        if s > best1.1 {
            best1 = (k, s);
        }
    }

    // 3. Stepped global 8-mer fallback ONLY when Stage-1 peak seeds did not already lock onto a fold
    if nx < xforms.len() && allow_fallback && best1.1 < (0.26 * l_min as f32).max(6.5) {
        let q_step = (q.d07.len() / 24).clamp(2, 6);
        let t_step = if w.t_d07.len() > 96 { 2 } else { 1 };
        let mut top_g = [(-1e9f32, 0u16, 0u16); 2];
        let mut qi = 0;
        while qi < q.d07.len() {
            let qd7 = q.d07[qi];
            let qch = q.chir7[qi];
            let qd4a = q.d04[qi];
            let qd4b = q.d04[qi + 3];
            let mut best_j = u16::MAX;
            let mut best_sc = top_g[1].0;
            let mut tj = 0;
            while tj < w.t_d07.len() {
                let dd7 = (qd7 - w.t_d07[tj]).abs();
                if dd7 <= 1.9 && (qch == 0 || w.t_chir7[tj] == 0 || qch == w.t_chir7[tj]) {
                    let dd4 = (qd4a - w.t_d04[tj]).abs() + (qd4b - w.t_d04[tj + 3]).abs();
                    if dd4 <= 2.5 {
                        let mut bl = 0i32;
                        let mut ss_eq = 0i32;
                        for r in 0..8 {
                            bl += BLOSUM62[q.aa[qi + r] as usize][w.t_aa[tj + r] as usize] as i32;
                            ss_eq += i32::from(q.s3[qi + r] == w.t_s3[tj + r]);
                        }
                        let sc = (8.0 - 2.2 * dd7 - 1.3 * dd4)
                            + 0.35 * ss_eq as f32
                            + 0.18 * bl.max(-2) as f32;
                        if sc > best_sc {
                            best_sc = sc;
                            best_j = tj as u16;
                        }
                    }
                }
                tj += t_step;
            }
            if best_j != u16::MAX {
                if top_g[0].0 > -1e8 && qi.abs_diff(top_g[0].1 as usize) < 10 {
                    if best_sc > top_g[0].0 {
                        top_g[0] = (best_sc, qi as u16, best_j);
                    }
                } else if best_sc > top_g[1].0 {
                    top_g[1] = (best_sc, qi as u16, best_j);
                    if top_g[1].0 > top_g[0].0 {
                        top_g.swap(0, 1);
                    }
                }
            }
            qi += q_step;
        }
        let nx_before = nx;
        for &(sc, fq, ft) in &top_g {
            if sc > -1e8 {
                let (mut bqi, mut btj) = (fq as usize, ft as usize);
                if t_step == 2 {
                    let mut bsc = sc;
                    for dt in [-1i32, 1] {
                        let ntj = btj as i32 + dt;
                        if ntj >= 0 && (ntj as usize) < w.t_d07.len() {
                            let s2 = frag8_geom_score(q, w, bqi, ntj as usize);
                            if s2 > bsc {
                                bsc = s2;
                                btj = ntj as usize;
                            }
                        }
                    }
                    let _ = &mut bqi;
                }
                let len = extended_block_len(q, w, bqi, btj);
                push_xf(
                    superpose_f32(&q.ca[bqi..bqi + len], &w.t_ca[btj..btj + len], None),
                    &mut xforms,
                    &mut nx,
                );
            }
        }
        for k in nx_before..nx {
            let s = screen_xf(&xforms[k], w);
            scores[k] = s;
            if s > best1.1 {
                best1 = (k, s);
            }
        }
    }

    if nx == 0
        || (best1.1 < 2.8 && l_min >= 28)
        || (l_min >= 45 && stage1_rank >= 220 && best1.1 < (0.085 * l_min as f32).clamp(3.8, 8.5))
    {
        return (s1_ev + s1_tie).max(1e-6);
    }

    // 4. Two-iteration strided core-weighted Kabsch polish on best1 (and runner-up distinct seed if strong)
    let st0 = (lq / 44).clamp(1, 5);
    let st1 = (lq / 72).clamp(1, 3);
    let polish2 = |mut xf: Xform32, w: &mut VerifyWork| -> (Xform32, f32) {
        let mut last_sum = 0.0f32;
        for (it, &st) in [st0, st1].iter().enumerate() {
            w.sx.clear();
            w.sy.clear();
            w.sw.clear();
            let mut sum = 0.0f32;
            let mut prev_j: Option<i32> = None;
            let mut prev_i: usize = 0;
            let mut i = 0usize;
            while i < lq {
                let (j, d2) = w.nearest_within(xf.apply(q.ca[i]), MATCH_R2);
                if j != u16::MAX {
                    let wt = 1.0 / (1.0 + d2 * inv_d02_min);
                    sum += wt;
                    let max_jump = 24 + (i.saturating_sub(prev_i)) as i32;
                    let coherent =
                        prev_j.is_none_or(|pj| (j as i32 - pj).abs() <= max_jump) || d2 < 9.0;
                    if coherent {
                        w.sx.push(q.ca[i]);
                        w.sy.push(w.t_ca[j as usize]);
                        w.sw.push(wt);
                        prev_j = Some(j as i32);
                        prev_i = i;
                    }
                }
                i += st;
            }
            last_sum = sum * st as f32;
            if w.sx.len() < 3 || w.sx.len() * st < 5 {
                break;
            }
            xf = superpose_f32(&w.sx, &w.sy, Some(&w.sw));
            if it == 0 && l_min >= 45 && last_sum < (0.125 * l_min as f32).clamp(4.5, 12.5) {
                break;
            }
        }
        (xf, last_sum)
    };

    let (mut xf1, mut pol1_sum) = polish2(xforms[best1.0], w);
    let mut xf_alt: Option<Xform32> = None;
    if nx > 1 {
        let mut runner = (usize::MAX, 0.0f32);
        for k in 0..nx {
            if k != best1.0 && !xforms[k].same_as(&xf1, q.probe) && scores[k] > runner.1 {
                runner = (k, scores[k]);
            }
        }
        if runner.0 != usize::MAX {
            if pol1_sum < 0.42 * l_min as f32
                && runner.1 >= (0.14 * l_min as f32).clamp(5.2, 12.5)
                && runner.1 >= 0.68 * best1.1
            {
                let (xf2, pol2_sum) = polish2(xforms[runner.0], w);
                if pol2_sum > pol1_sum {
                    if !xf1.same_as(&xf2, q.probe) {
                        xf_alt = Some(xf1);
                    }
                    xf1 = xf2;
                    pol1_sum = pol2_sum;
                } else if !xf2.same_as(&xf1, q.probe) {
                    xf_alt = Some(xf2);
                }
            } else if runner.1 >= (0.12 * l_min as f32).clamp(4.8, 10.5) {
                xf_alt = Some(xforms[runner.0]);
            }
        }
    }

    if xf_alt.is_none() && l_min >= 45 && pol1_sum < (0.135 * l_min as f32).clamp(5.0, 13.5) {
        return (0.05 * pol1_sum / l_max as f32 + s1_ev + s1_tie).max(1e-6);
    }

    w.pair_j.clear();
    w.pair_d2.clear();
    w.pair_w.clear();
    w.pair_j.reserve(lq);
    w.pair_d2.reserve(lq);
    w.pair_w.reserve(lq);
    for i in 0..lq {
        let (j, d2) = w.nearest_within(xf1.apply(q.ca[i]), MATCH_R2);
        w.pair_j.push(j);
        w.pair_d2.push(d2);
        if j != u16::MAX {
            let bl = BLOSUM62[q.aa[i] as usize][w.t_aa[j as usize] as usize].max(0) as f32;
            w.pair_w.push(1.0 / (1.0 + d2 * inv_d02_min) + 0.04 * bl);
        } else {
            w.pair_w.push(0.0);
        }
    }

    w.aln_map.clear();
    w.aln_map.resize(lq, u16::MAX);
    let lt16 = (lt.min(u16::MAX as usize)) as u16;
    let (n1, _, i1_lo, i1_hi, j1_lo, j1_hi) = w.fenwick_chain(0, lq, 0, lt16);
    if n1 == 0 {
        return (s1_ev + s1_tie).max(1e-6);
    }

    let mut topo_penalty = 0.0f32;
    let mut used_cp = false;

    // Circular permutation rescue under shared rigid transform xf1
    if n1 >= 10 && lq - n1 >= 15 && lt > (j1_hi - j1_lo) as usize + 14 {
        let mut best_cp = (0u8, 0.0f32);
        if i1_lo >= 14 && (j1_hi as usize) + 1 < (lt16 as usize) {
            let mut est = 0.0f32;
            for i in 0..i1_lo {
                if w.pair_j[i] > j1_hi && w.pair_j[i] < lt16 {
                    est += w.pair_w[i];
                }
            }
            if est > 4.5 {
                best_cp = (1, est);
            }
        }
        if lq > i1_hi + 14 && j1_lo >= 14 {
            let mut est = 0.0f32;
            for i in (i1_hi + 1)..lq {
                if w.pair_j[i] < j1_lo {
                    est += w.pair_w[i];
                }
            }
            if est > 4.5 && est > best_cp.1 {
                best_cp = (2, est);
            }
        }
        if best_cp.0 == 1 {
            let (ncp, wcp, _, _, _, _) = w.fenwick_chain(0, i1_lo, j1_hi + 1, lt16);
            if ncp >= 12 && wcp >= 4.2 {
                topo_penalty += 1.4;
                used_cp = true;
            } else {
                w.aln_map[0..i1_lo].fill(u16::MAX);
            }
        } else if best_cp.0 == 2 {
            let (ncp, wcp, _, _, _, _) = w.fenwick_chain(i1_hi + 1, lq, 0, j1_lo);
            if ncp >= 12 && wcp >= 4.2 {
                topo_penalty += 1.4;
                used_cp = true;
            } else {
                w.aln_map[(i1_hi + 1)..lq].fill(u16::MAX);
            }
        }
    }

    // Two-body hinge rescue using distinct transform `xf_alt` on unaligned flanks
    // (mutually exclusive with CP rescue so flanks cannot be overwritten)
    if !used_cp {
        if let Some(xf_seed2) = xf_alt {
            if n1 >= 12 && lq >= 55 && lq - n1 >= 20 {
                let mut flank_est = 0.0f32;
                let mut i = 0;
                while i < lq {
                    if w.aln_map[i] == u16::MAX {
                        let (j, d2) = w.nearest_within(xf_seed2.apply(q.ca[i]), MATCH_R2);
                        if j != u16::MAX && (j < j1_lo || j > j1_hi) {
                            flank_est += 1.0 / (1.0 + d2 * inv_d02_min);
                        }
                    }
                    i += screen_stride;
                }
                if flank_est * screen_stride as f32 >= 4.5 {
                    let (xf2, _) = polish2(xf_seed2, w);
                    if !xf2.same_as(&xf1, q.probe) {
                        for idx in 0..lq {
                            if w.aln_map[idx] == u16::MAX {
                                let (j, d2) = w.nearest_within(xf2.apply(q.ca[idx]), MATCH_R2);
                                w.pair_j[idx] = j;
                                w.pair_d2[idx] = d2;
                                w.pair_w[idx] = if j != u16::MAX {
                                    let bl = BLOSUM62[q.aa[idx] as usize]
                                        [w.t_aa[j as usize] as usize]
                                        .max(0) as f32;
                                    1.0 / (1.0 + d2 * inv_d02_min) + 0.04 * bl
                                } else {
                                    0.0
                                };
                            }
                        }
                        if i1_lo >= 18 && j1_lo >= 18 {
                            let (nb, wb, _, _, _, _) = w.fenwick_chain(0, i1_lo, 0, j1_lo);
                            if nb >= 15 && wb >= 4.8 {
                                topo_penalty += 2.2;
                            } else {
                                w.aln_map[0..i1_lo].fill(u16::MAX);
                            }
                        }
                        if lq > i1_hi + 18 && (j1_hi as usize) + 18 < (lt16 as usize) {
                            let (nb, wb, _, _, _, _) =
                                w.fenwick_chain(i1_hi + 1, lq, j1_hi + 1, lt16);
                            if nb >= 15 && wb >= 4.8 {
                                topo_penalty += 2.2;
                            } else {
                                w.aln_map[(i1_hi + 1)..lq].fill(u16::MAX);
                            }
                        }
                        for idx in i1_lo..=i1_hi.min(lq - 1) {
                            let j = w.aln_map[idx];
                            if j != u16::MAX {
                                w.pair_d2[idx] =
                                    dist2_f32(xf1.apply(q.ca[idx]), w.t_ca[j as usize]);
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Compute rigid null-model z-score, tm_max, conserved 3D contacts (when any is possible),
    //    and sequence conservation
    let mut n_aln = 0usize;
    let mut sum_min = 0.0f32;
    let mut sum_max = 0.0f32;
    let mut k_ident = 0usize;
    let mut bl_sum = 0i32;
    w.at_q.clear();
    w.at_q.resize(lq, u16::MAX);
    w.at_t.clear();
    w.at_t.resize(lt, u16::MAX);

    for i in 0..lq {
        let j = w.aln_map[i];
        if j == u16::MAX {
            continue;
        }
        let ju = j as usize;
        w.at_q[i] = n_aln as u16;
        if ju < lt {
            w.at_t[ju] = n_aln as u16;
        }
        let d2 = w.pair_d2[i];
        n_aln += 1;
        sum_min += 1.0 / (1.0 + d2 * inv_d02_min);
        sum_max += 1.0 / (1.0 + d2 * inv_d02_max);
        let (qa, ta) = (q.aa[i], w.t_aa[ju]);
        if qa < 20 && qa == ta {
            k_ident += 1;
        }
        bl_sum += BLOSUM62[qa as usize][ta as usize] as i32;
    }
    if n_aln == 0 {
        return (s1_ev + s1_tie).max(1e-6);
    }

    let raw_rigid = (sum_min - topo_penalty).max(0.35 * sum_min);
    let raw_max = (sum_max - topo_penalty).max(0.35 * sum_max);
    let tm_max = raw_max / l_max as f32;
    let (t_helix, t_strand) = unpack_ss_shares(t_ss_packed);
    let z_rigid = rigid_null_z(
        lq,
        q.helix,
        q.strand,
        lt,
        t_helix,
        t_strand,
        raw_rigid as f64,
    ) as f32;

    // Exact `homology::contact_counts_with` (`kept_contacts` and `possible_contacts` in O(n_aln + contacts))
    let mut kept_contacts = 0usize;
    let (mut near1, mut near2, mut near_both) = (0usize, 0usize, 0usize);
    for i in 0..lq {
        let ji = w.aln_map[i];
        if ji == u16::MAX {
            continue;
        }
        let ju = ji as usize;
        let (cs, ce) = (q.c_starts[i] as usize, q.c_starts[i + 1] as usize);
        for &k in &q.contacts[cs..ce] {
            let jk = w.aln_map[k as usize];
            if jk != u16::MAX
                && ji.abs_diff(jk) as usize >= CONTACT_SEP
                && dist2_f32(w.t_ca[ju], w.t_ca[jk as usize]) < CONTACT_R2
            {
                kept_contacts += 1;
            }
        }
        for k in (i + 1)..(i + CONTACT_SEP).min(lq) {
            if w.at_q[k] != u16::MAX {
                near1 += 1;
                near_both += usize::from(ji.abs_diff(w.aln_map[k]) < CONTACT_SEP as u16);
            }
        }
        for l in (ju + 1)..(ju + CONTACT_SEP).min(lt) {
            if w.at_t[l] != u16::MAX {
                near2 += 1;
            }
        }
    }
    let all_pairs = n_aln * n_aln.saturating_sub(1) / 2;
    let possible_contacts = (all_pairs + near_both).saturating_sub(near1 + near2);
    let c_gate = if possible_contacts == 0 {
        0.0
    } else {
        let m1 = kept_contacts as f32 / n_aln as f32;
        (1.0 - m1 / 0.05).clamp(0.0, 1.0)
    };

    let contact_bonus = 0.25 * (kept_contacts as f32 / l_min.max(20) as f32).min(1.0);
    let struct_ev =
        (0.20 * z_rigid.min(35.0) + 0.90 * tm_max + contact_bonus) * (1.0 - 0.65 * c_gate);

    let seq_surprise = chance_id_f32(k_ident, n_aln);
    let bl_pos = (bl_sum.max(0) as f32) / (n_aln as f32).sqrt().max(3.0);
    let seq_ev = (1.0 + 1.2 * c_gate) * (0.022 * seq_surprise.min(25.0) + 0.012 * bl_pos.min(18.0));

    (struct_ev + seq_ev + s1_ev + s1_tie).max(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::Mode;
    use crate::descriptors::Descriptors;
    use crate::evalue;

    #[test]
    fn rigid_null_z_matches_evalue_tail_model() {
        for &(lq, hq, eq, lt, ht, et, raw) in &[
            (180, 0.35, 0.22, 210, 0.30, 0.28, 95.0),
            (65, 0.45, 0.10, 620, 0.40, 0.18, 42.0),
            (480, 0.20, 0.35, 95, 0.15, 0.40, 58.0),
        ] {
            let d1 = Descriptors {
                len: lq,
                helix: hq,
                strand: eq,
                elements: 4.0,
                long_helix: 0.2,
                compact: 0.0,
                breaks: 0.0,
            };
            let d2 = Descriptors {
                len: lt,
                helix: ht,
                strand: et,
                elements: 4.0,
                long_helix: 0.2,
                compact: 0.0,
                breaks: 0.0,
            };
            let sig = evalue::significance(Mode::Global, &d1, &d2, raw, 0.0);
            let want = -sig.ln_p_model[0];
            let got = rigid_null_z(lq, hq, eq, lt, ht, et, raw);
            assert!(
                (got - want).abs() < 1e-6,
                "got={got}, want={want} for ({lq}, {lt}, {raw})"
            );
        }
    }

    #[test]
    fn rigid_null_z_tiny_peptide_not_inflated() {
        let mk = |len: usize, helix: f64, strand: f64| Descriptors {
            len,
            helix,
            strand,
            elements: 2.0,
            long_helix: 0.0,
            compact: 0.0,
            breaks: 0.0,
        };
        // 5-aa random overlap or self-match must stay at 0 (never inflated by shrunk lmin).
        assert_eq!(rigid_null_z(128, 0.35, 0.25, 5, 0.0, 0.0, 3.6), 0.0);
        assert_eq!(rigid_null_z(5, 0.0, 0.0, 128, 0.35, 0.25, 3.6), 0.0);
        assert_eq!(rigid_null_z(5, 0.0, 0.0, 5, 0.0, 0.0, 5.0), 0.0);
        // 15-aa peptide against 200-aa chain: stays well below the Q01 tail on realistic scores,
        // and matches `-ln P_model` in the tail above Q01 identically to `evalue::significance`.
        assert!(rigid_null_z(15, 0.4, 0.0, 200, 0.3, 0.2, 12.0) < 1.0);
        let d1 = mk(28, 0.4, 0.0);
        let d2 = mk(200, 0.3, 0.2);
        let raw_tail = 24.0;
        let sig = evalue::significance(Mode::Global, &d1, &d2, raw_tail, 0.0);
        let want = -sig.ln_p_model[0];
        let got = rigid_null_z(28, 0.4, 0.0, 200, 0.3, 0.2, raw_tail);
        assert!(
            (got - want).abs() < 1e-6,
            "got={got}, want={want} for tiny-peptide tail (28, 200, {raw_tail})"
        );
    }

    #[test]
    fn identical_domain_scores_far_above_unrelated_chain() {
        let helix_hairpin = |n: usize, shift: f32| -> Vec<[f32; 3]> {
            let half = n / 2;
            let mut v = Vec::with_capacity(n);
            for k in 0..half {
                let t = (k as f32 + shift) * 1.745;
                v.push([2.3 * t.cos(), 2.3 * t.sin(), 1.5 * k as f32]);
            }
            for k in (0..n - half).rev() {
                let t = (k as f32 + shift) * 1.745;
                v.push([7.8 + 2.3 * t.cos(), 2.3 * t.sin(), 1.5 * k as f32]);
            }
            v
        };
        let beta_zigzag = |n: usize| -> Vec<[f32; 3]> {
            (0..n)
                .map(|k| {
                    let strand = k / 12;
                    let pos = k % 12;
                    let y = if strand % 2 == 0 {
                        pos as f32 * 3.3
                    } else {
                        (11 - pos) as f32 * 3.3
                    };
                    [
                        strand as f32 * 4.7,
                        y,
                        if pos % 2 == 0 { 0.6 } else { -0.6 },
                    ]
                })
                .collect()
        };

        let q_ca = helix_hairpin(80, 0.0);
        let q_s3 = vec![0u8; 80];
        let q_seq = b"ACDEFGHIKLMNPQRSTVWY".repeat(4);
        let qp = QueryPrep::new(&q_ca, &q_s3, &q_seq);

        let mut t1_q = Vec::new();
        quantize_ca(&q_ca, &mut t1_q);
        let t1_tok: Vec<u8> = (0..80).map(|i| pack_tok(0, q_seq[i])).collect();
        let t1_ss = pack_ss_shares(&q_ca);

        let u_ca = beta_zigzag(84);
        let mut t2_q = Vec::new();
        quantize_ca(&u_ca, &mut t2_q);
        let u_seq = b"GGGGGGGGGGGGGGGGGGGG".repeat(5);
        let t2_tok: Vec<u8> = (0..84).map(|i| pack_tok(1, u_seq[i])).collect();
        let t2_ss = pack_ss_shares(&u_ca);

        let mut w = VerifyWork::default();
        let s_same = score_candidate(
            &qp,
            &t1_q,
            &t1_tok,
            t1_ss,
            0,
            50.0,
            5.0,
            [(0, 0); 2],
            1,
            &mut w,
        );
        let s_diff = score_candidate(
            &qp,
            &t2_q,
            &t2_tok,
            t2_ss,
            10,
            5.0,
            5.0,
            [(0, 0); 2],
            1,
            &mut w,
        );
        assert!(s_same > 2.0, "s_same={s_same}");
        assert!(s_same > 5.0 * s_diff, "s_same={s_same}, s_diff={s_diff}");
    }
}
