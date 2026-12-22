//! Dynamic programming alignment of two coordinate sets in a common frame,
//! scored with the TM kernel 1/(1 + d²/d0²).

use crate::geom::V3;

const DIAG: u8 = 1;
const UP: u8 = 2; // consume x (x_i against a gap)
const LEFT: u8 = 3; // consume y

/// Target coordinates in structure-of-arrays f32 layout (SIMD-friendly).
#[derive(Default, Clone)]
pub struct SoA {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    /// Every coordinate is a finite single-precision number (`eight_at_a_time`).
    finite: bool,
}

impl SoA {
    pub fn new(p: &[V3]) -> Self {
        Self {
            x: p.iter().map(|v| v[0] as f32).collect(),
            y: p.iter().map(|v| v[1] as f32).collect(),
            z: p.iter().map(|v| v[2] as f32).collect(),
            finite: finite_in_single(p),
        }
    }
    pub fn len(&self) -> usize {
        self.x.len()
    }
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }
}

/// Every coordinate of `p` is finite and stays finite in single precision (below 2^127 in size;
/// the test is a little stricter than needed: no number that passes it rounds to infinity).
fn finite_in_single(p: &[V3]) -> bool {
    // the exponent field of a double: 0x7ff for an infinity or a NaN, 0x47e from 2^127 on;
    // adding 0x800 - 0x47e carries into the sign bit from there on
    // (one flat run of numbers: the loop is a few vector operations for several points)
    let mut seen = 0u64;
    for v in p.as_flattened() {
        seen |= (v.to_bits() & (u64::MAX >> 1)) + ((0x800 - 0x47e) << 52);
    }
    seen >> 63 == 0
}

/// The rows of a DP of `x` against `y` may be computed eight cells at a time: the processor has
/// AVX2, and every coordinate is a finite single-precision number. Those forms compare scores
/// through their bits, which holds for finite scores only: with finite coordinates a kernel
/// is a number between 0 and 1 and no score is NaN. Structures with a coordinate that is not
/// finite (a damaged file) are aligned one row at a time.
#[cfg(target_arch = "x86_64")]
fn eight_at_a_time(x: &[V3], y: &SoA) -> bool {
    has_avx2() && y.finite && finite_in_single(x)
}

/// The TM kernel of point `xi` against target residues lo..hi of `y`, into
/// `row`. The same operations in single precision on every processor; with
/// AVX, eight cells at a time.
#[inline]
fn kernel_row(xi: &V3, y: &SoA, lo: usize, hi: usize, inv_d02: f32, row: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx() {
        // (checked: the processor has AVX)
        return unsafe { kernel_row_avx(xi, y, lo, hi, inv_d02, row) };
    }
    kernel_row_body(xi, y, lo, hi, inv_d02, row)
}

#[inline(always)]
fn kernel_row_body(xi: &V3, y: &SoA, lo: usize, hi: usize, inv_d02: f32, row: &mut [f32]) {
    let (x0, x1, x2) = (xi[0] as f32, xi[1] as f32, xi[2] as f32);
    let (ys0, ys1, ys2) = (&y.x[lo..hi], &y.y[lo..hi], &y.z[lo..hi]);
    for (k, r) in row.iter_mut().enumerate().take(hi - lo) {
        let dx = x0 - ys0[k];
        let dy = x1 - ys1[k];
        let dz = x2 - ys2[k];
        *r = 1.0 / (1.0 + (dx * dx + dy * dy + dz * dz) * inv_d02);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn kernel_row_avx(xi: &V3, y: &SoA, lo: usize, hi: usize, inv_d02: f32, row: &mut [f32]) {
    kernel_row_body(xi, y, lo, hi, inv_d02, row)
}

/// The processor has AVX (checked once).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static AVX: AtomicU8 = AtomicU8::new(0);
    match AVX.load(Ordering::Relaxed) {
        0 => {
            let yes = std::is_x86_feature_detected!("avx");
            AVX.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
            yes
        }
        v => v == 2,
    }
}

/// The processor has AVX2 (checked once).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static AVX2: AtomicU8 = AtomicU8::new(0);
    match AVX2.load(Ordering::Relaxed) {
        0 => {
            let yes = std::is_x86_feature_detected!("avx2");
            AVX2.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
            yes
        }
        v => v == 2,
    }
}

/// One row of the gap-free DP in the order of the target (`DpWork::free_rows`, the processors
/// without AVX2): `prev` the row above (its first cell 0), `s` the kernel of this row's cells,
/// `cur` this row (written from its second cell; its first is 0). A cell keeps the best of the
/// diagonal (`d` = the cell above-left plus the kernel), the cell above (`up`) and the cell on
/// the left: every score is finite and not negative, so the row is a running maximum of
/// max(d, up) from 0. The moves are kept as the two comparisons they are made of: `bits` holds,
/// for each run of eight cells, one byte of "diagonal" bits (`d` at least the better of `up`
/// and the left cell) and one byte of "the cell above is not above the left one" bits (cell k:
/// bit k % 8 of bytes 2 (k / 8) and 2 (k / 8) + 1). The values four at a time (SSE2), the
/// comparisons cell by cell: the same bits as the cell by cell form (`free_row_scalar`, tests).
#[inline]
fn free_row_bits(prev: &[f32], s: &[f32], cur: &mut [f32], bits: &mut [u8]) {
    let n = s.len();
    assert!(prev.len() > n && cur.len() > n && bits.len() >= 2 * n.div_ceil(8));
    free_row_values(prev, s, cur);
    free_bits_from(prev, s, cur, bits, 0);
}

/// The values of a row of the gap-free DP, without its moves.
#[inline]
fn free_row_values(prev: &[f32], s: &[f32], cur: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        // SSE2 is part of every x86-64 processor
        unsafe { free_row_values_sse2(prev, s, cur) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut run = 0.0f32;
        for k in 0..s.len() {
            let d = prev[k] + s[k];
            run = run.max(d.max(prev[k + 1]));
            cur[k + 1] = run;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn free_row_values_sse2(prev: &[f32], s: &[f32], cur: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = s.len();
    assert!(prev.len() > n && cur.len() > n);
    let (pp, sp, cp) = (prev.as_ptr(), s.as_ptr(), cur.as_mut_ptr());
    let mut carry = _mm_setzero_ps();
    let mut k = 0;
    while k + 4 <= n {
        let d = _mm_add_ps(_mm_loadu_ps(pp.add(k)), _mm_loadu_ps(sp.add(k)));
        let mut a = _mm_max_ps(d, _mm_loadu_ps(pp.add(k + 1)));
        a = _mm_max_ps(
            a,
            _mm_castsi128_ps(_mm_slli_si128::<4>(_mm_castps_si128(a))),
        );
        a = _mm_max_ps(
            a,
            _mm_castsi128_ps(_mm_slli_si128::<8>(_mm_castps_si128(a))),
        );
        a = _mm_max_ps(a, carry);
        _mm_storeu_ps(cp.add(k + 1), a);
        carry = _mm_shuffle_ps::<0xFF>(a, a);
        k += 4;
    }
    let mut r = _mm_cvtss_f32(carry);
    for j in k..n {
        let d = prev[j] + s[j];
        r = r.max(d.max(prev[j + 1]));
        cur[j + 1] = r;
    }
}

/// The move bits of the cells from `k0` on (a multiple of 8), from the values of the row.
#[inline]
fn free_bits_from(prev: &[f32], s: &[f32], cur: &[f32], bits: &mut [u8], k0: usize) {
    let n = s.len();
    let mut k = k0;
    while k < n {
        let (mut dg, mut le) = (0u8, 0u8);
        for b in 0..8.min(n - k) {
            let j = k + b;
            let d = prev[j] + s[j];
            let up = prev[j + 1];
            // the cell on the left; at the first column, 0
            let left = cur[j];
            let l = up <= left;
            let g = if l { left } else { up };
            dg |= ((d >= g) as u8) << b;
            le |= (l as u8) << b;
        }
        bits[2 * (k / 8)] = dg;
        bits[2 * (k / 8) + 1] = le;
        k += 8;
    }
}

/// One row of the gap-free DP cell by cell, with its moves as codes: the reference of
/// `free_row_bits` (tests). `prev` the row above (its first cell 0), `s` the kernel of this
/// row's cells, `cur` this row (written from its second cell; its first is 0), `tr` the moves.
/// A cell keeps the best of the diagonal (`d`), the cell above (`up`) and the cell on the left:
/// every score is finite and not negative, so the row is a running maximum of max(d, up) from 0.
/// The moves: diagonal when `d` is at least the better of `up` and the left cell, else the left
/// cell when `up` is not above it.
#[cfg(test)]
fn free_row_scalar(prev: &[f32], s: &[f32], cur: &mut [f32], tr: &mut [u8]) {
    let n = s.len();
    let mut run = 0.0f32;
    for k in 0..n {
        let d = prev[k] + s[k];
        run = run.max(d.max(prev[k + 1]));
        cur[k + 1] = run;
    }
    for k in 0..n {
        let d = prev[k] + s[k];
        let up = prev[k + 1];
        // the cell on the left; at the first column, 0
        let left = cur[k];
        let g = if up <= left { left } else { up };
        let tg = if up <= left { LEFT } else { UP };
        tr[k] = if d >= g { DIAG } else { tg };
    }
}

/// One row of the gap-opening DP over a window (`DpWork::align_gap_open_f`):
/// `s` the kernel of its `n` cells, `prev` and `above` the scores and match
/// masks of the row above (first cell: column 0), `cur` and `here` this
/// row's (from their second cell), `tr` its moves; `inner`: not the last
/// row (a gap that leaves it costs the opening, at the end it is free).
/// A cell takes its diagonal value `d`, or else the better of the cell above
/// and the cell on the left, each less the gap opening when it is a match;
/// the cell on the left offers then its diagonal value, whose sum with the
/// opening is made before the choice. Ties go to the diagonal, then to the
/// cell above: the values and moves of the cell by cell form.
#[inline]
#[allow(clippy::too_many_arguments)]
fn gap_row(
    s: &[f32],
    prev: &[f32],
    above: &[u32],
    cur: &mut [f32],
    here: &mut [u32],
    tr: &mut [u8],
    gap: f32,
    inner: bool,
) {
    let n = s.len();
    assert!(prev.len() > n && above.len() > n && cur.len() > n && here.len() > n && tr.len() >= n);
    #[cfg(target_arch = "x86_64")]
    {
        // SSE2 is part of every x86-64 processor (checked bounds above)
        unsafe { gap_row_sse2(s, prev, above, cur, here, tr, gap, inner) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let (mut left, mut left_diag) = (0.0f32, false);
        for k in 0..n {
            let d = prev[k] + s[k];
            let h = if above[k + 1] != 0 && k + 1 < n {
                prev[k + 1] + gap
            } else {
                prev[k + 1]
            };
            let v = if left_diag && inner { left + gap } else { left };
            let (g, tg) = if h >= v { (h, UP) } else { (v, LEFT) };
            let diag = d >= g;
            left = if diag { d } else { g };
            left_diag = diag;
            cur[k + 1] = left;
            here[k + 1] = if diag { u32::MAX } else { 0 };
            tr[k] = if diag { DIAG } else { tg };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn gap_row_sse2(
    s: &[f32],
    prev: &[f32],
    above: &[u32],
    cur: &mut [f32],
    here: &mut [u32],
    tr: &mut [u8],
    gap: f32,
    inner: bool,
) {
    use std::arch::x86_64::*;
    let n = s.len();
    let (sp, pp, ap) = (s.as_ptr(), prev.as_ptr(), above.as_ptr());
    let (cp, hp, tp) = (cur.as_mut_ptr(), here.as_mut_ptr(), tr.as_mut_ptr());
    let gv = _mm_set_ss(gap);
    // the cell on the left: column 0 (score 0, not a match)
    let mut g_left = _mm_setzero_ps();
    let mut d_gap = _mm_setzero_ps();
    let mut ld = _mm_setzero_ps();
    for k in 0..n {
        let d = _mm_add_ss(_mm_load_ss(pp.add(k)), _mm_load_ss(sp.add(k)));
        let up = _mm_load_ss(pp.add(k + 1));
        // (the last column: no opening from above)
        let am = if k + 1 < n { *ap.add(k + 1) } else { 0 };
        let am = _mm_castsi128_ps(_mm_cvtsi32_si128(am as i32));
        let h = _mm_or_ps(_mm_and_ps(am, _mm_add_ss(up, gv)), _mm_andnot_ps(am, up));
        let v = _mm_or_ps(_mm_and_ps(ld, d_gap), _mm_andnot_ps(ld, g_left));
        // h >= v ? h : v, and d >= g ? d : g
        let g = _mm_max_ss(v, h);
        let hge = _mm_cmpge_ss(h, v);
        let diag = _mm_cmpge_ss(d, g);
        _mm_store_ss(cp.add(k + 1), _mm_max_ss(g, d));
        let dm = _mm_cvtsi128_si32(_mm_castps_si128(diag));
        *hp.add(k + 1) = dm as u32;
        let tg = LEFT - (_mm_movemask_ps(hge) & 1) as u8;
        *tp.add(k) = if dm != 0 { DIAG } else { tg };
        g_left = g;
        d_gap = if inner { _mm_add_ss(d, gv) } else { d };
        ld = diag;
    }
}

/// One row of the banded DP (`DpWork::align_band_f`, local: a match may
/// start the alignment): `s` the kernel of its cells, `prev` and `above`
/// the scores and match masks of the row above in the same columns, `cur`,
/// `here`, `tr` this row's; `dprev` the score above-left of its first cell;
/// `best` the best score so far, with its row and column (strictly better
/// replaces it), `i` this row and `j0` its first column. The choices of
/// `gap_row`; a match after a score not above 0 starts the alignment (move
/// 4).
#[inline]
#[allow(clippy::too_many_arguments)]
fn band_row(
    s: &[f32],
    prev: &[f32],
    above: &[u32],
    cur: &mut [f32],
    here: &mut [u32],
    tr: &mut [u8],
    dprev: f32,
    gap: f32,
    best: (&mut f32, &mut usize, &mut usize),
    i: usize,
    j0: usize,
) {
    let n = s.len();
    assert!(
        prev.len() >= n && above.len() >= n && cur.len() >= n && here.len() >= n && tr.len() >= n
    );
    #[cfg(target_arch = "x86_64")]
    {
        // SSE2 is part of every x86-64 processor (checked bounds above)
        unsafe { band_row_sse2(s, prev, above, cur, here, tr, dprev, gap, best, i, j0) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let (best, bi, bj) = best;
        let neg = f32::NEG_INFINITY;
        let mut dprev = dprev;
        let (mut left, mut left_diag) = (neg, false);
        for k in 0..n {
            let d = dprev.max(0.0) + s[k];
            let up = prev[k];
            let hup = if above[k] != 0 { up + gap } else { up };
            let vl = if left_diag { left + gap } else { left };
            let (g, tg) = if hup >= vl { (hup, UP) } else { (vl, LEFT) };
            let diag = d >= g;
            let start = if dprev > 0.0 { DIAG } else { 4 };
            left = if diag { d } else { g };
            left_diag = diag;
            cur[k] = left;
            here[k] = if diag { u32::MAX } else { 0 };
            tr[k] = if diag { start } else { tg };
            if left > *best {
                *best = left;
                *bi = i;
                *bj = j0 + k;
            }
            dprev = up;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn band_row_sse2(
    s: &[f32],
    prev: &[f32],
    above: &[u32],
    cur: &mut [f32],
    here: &mut [u32],
    tr: &mut [u8],
    dprev: f32,
    gap: f32,
    best: (&mut f32, &mut usize, &mut usize),
    i: usize,
    j0: usize,
) {
    use std::arch::x86_64::*;
    let (best, bi, bj) = best;
    let n = s.len();
    let (sp, pp, ap) = (s.as_ptr(), prev.as_ptr(), above.as_ptr());
    let (cp, hp, tp) = (cur.as_mut_ptr(), here.as_mut_ptr(), tr.as_mut_ptr());
    let (zero, gv) = (_mm_setzero_ps(), _mm_set_ss(gap));
    let neg = _mm_set_ss(f32::NEG_INFINITY);
    let mut dprev = _mm_set_ss(dprev);
    // the cell on the left: outside the band (-inf, not a match)
    let (mut g_left, mut d_gap, mut ld) = (neg, neg, _mm_setzero_ps());
    let mut bv = _mm_set_ss(*best);
    for k in 0..n {
        // max(dprev, 0): 0 when the score above-left is not above 0
        let d = _mm_add_ss(_mm_max_ss(dprev, zero), _mm_load_ss(sp.add(k)));
        let up = _mm_load_ss(pp.add(k));
        let am = _mm_castsi128_ps(_mm_cvtsi32_si128(*ap.add(k) as i32));
        let hup = _mm_or_ps(_mm_and_ps(am, _mm_add_ss(up, gv)), _mm_andnot_ps(am, up));
        let vl = _mm_or_ps(_mm_and_ps(ld, d_gap), _mm_andnot_ps(ld, g_left));
        let g = _mm_max_ss(vl, hup);
        let hge = _mm_cmpge_ss(hup, vl);
        let diag = _mm_cmpge_ss(d, g);
        let left = _mm_max_ss(g, d);
        _mm_store_ss(cp.add(k), left);
        let dm = _mm_cvtsi128_si32(_mm_castps_si128(diag));
        *hp.add(k) = dm as u32;
        let start = 4 - 3 * _mm_comigt_ss(dprev, zero) as u8;
        let tg = LEFT - (_mm_movemask_ps(hge) & 1) as u8;
        *tp.add(k) = if dm != 0 { start } else { tg };
        if _mm_comigt_ss(left, bv) != 0 {
            bv = left;
            *bi = i;
            *bj = j0 + k;
        }
        g_left = g;
        d_gap = _mm_add_ss(d, gv);
        ld = diag;
        dprev = up;
    }
    *best = _mm_cvtss_f32(bv);
}

/// Scratch of a row of the gap-opening DPs eight cells at a time (`DpWork::rows_avx2`), per
/// cell: the diagonal value, the offer of the cell above, what the cell offers when it
/// receives no more than its threshold, that threshold, and the offer it receives, all as the
/// bits of the scores.
#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct RowScratch {
    d: Vec<i32>,
    hup: Vec<i32>,
    c: Vec<i32>,
    t: Vec<i32>,
    vl: Vec<i32>,
}

#[cfg(target_arch = "x86_64")]
impl RowScratch {
    /// Room for rows of `n` cells (and the eight cells the last eight may reach past the end).
    fn reserve(&mut self, n: usize) {
        for v in [
            &mut self.d,
            &mut self.hup,
            &mut self.c,
            &mut self.t,
            &mut self.vl,
        ] {
            if v.len() < n + 8 {
                v.resize(n + 8, 0);
            }
        }
    }
}

/// The best cell of a banded DP in each of eight lanes (`DpWork::rows_avx2`): its score (as
/// its bits: a positive score; 0 before any cell), its row and its column. A lane sees the
/// cells whose place in their row is the lane's, modulo 8, in the order of the rows, and a cell
/// replaces its lane's best only when strictly better: each lane holds the first of its cells
/// that reaches its highest score.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct BestCell {
    score: std::arch::x86_64::__m256i,
    row: std::arch::x86_64::__m256i,
    col: std::arch::x86_64::__m256i,
}

#[cfg(target_arch = "x86_64")]
impl BestCell {
    /// The best cell of all: the highest score, at its first row, then its first column
    /// (score, row, column); none when no cell is above 0.
    #[target_feature(enable = "avx2")]
    unsafe fn first(&self) -> Option<(f32, usize, usize)> {
        use std::arch::x86_64::*;
        let (mut v, mut i, mut j) = ([0i32; 8], [0i32; 8], [0i32; 8]);
        _mm256_storeu_si256(v.as_mut_ptr() as *mut __m256i, self.score);
        _mm256_storeu_si256(i.as_mut_ptr() as *mut __m256i, self.row);
        _mm256_storeu_si256(j.as_mut_ptr() as *mut __m256i, self.col);
        let mut b = 0;
        for l in 1..8 {
            if v[l] > v[b] || (v[l] == v[b] && (i[l], j[l]) < (i[b], j[b])) {
                b = l;
            }
        }
        (v[b] > 0).then(|| (f32::from_bits(v[b] as u32), i[b] as usize, j[b] as usize))
    }
}

/// Scratch of the rigid-body assembly DP (`align::assemble`): its current
/// row, the masks that hold a value in each layer, the rows later candidates
/// build on (sparse), and which cells each row changed.
#[derive(Default)]
pub struct AsmWork {
    pub cur: Vec<f32>,
    pub live: Vec<Vec<u32>>,
    pub snaps: Vec<Vec<Vec<(u32, f32)>>>,
    pub changed: Vec<u64>,
}

/// Scratch of `align::irls`: the points of the pairs as `superpose` reads them (`xs`, `ys`) and a coordinate
/// a row (`rows`), the kernel of each pair and its weight.
#[derive(Default)]
pub struct FitWork {
    pub xs: Vec<V3>,
    pub ys: Vec<V3>,
    pub rows: Vec<f64>,
    pub kern: Vec<f64>,
    pub w: Vec<f64>,
}

/// Scratch of `align::refine_from`: the residues of the unit moved, the centres of its band, the pairs of the
/// round and those of the best round so far.
#[derive(Default)]
pub struct RefineWork {
    pub x: Vec<V3>,
    pub centers: Vec<i32>,
    pub pairs: Vec<(u32, u32)>,
    pub best: Vec<(u32, u32)>,
}

/// One gap-free DP kept (`DpWork::align_free_kept`): the points aligned (their bits, and a
/// hash of them) and the pairs found.
#[derive(Default)]
struct FreeKept {
    hash: u64,
    x: Vec<[u64; 3]>,
    pairs: Vec<(u32, u32)>,
}

/// Reusable DP buffers.
#[derive(Default)]
pub struct DpWork {
    /// Scratch of the rigid-body assembly DP (`align::assemble`).
    pub asm: AsmWork,
    rowf: Vec<f32>,
    prevf: Vec<f32>,
    curf: Vec<f32>,
    prev: Vec<f64>,
    cur: Vec<f64>,
    diag_prev: Vec<bool>,
    diag_cur: Vec<bool>,
    /// The match flags of the gap-opening DPs as masks (0 or all ones).
    mask_prev: Vec<u32>,
    mask_cur: Vec<u32>,
    trace: Vec<u8>,
    /// The moves of the DPs whose rows are computed eight cells at a time, two bits a cell
    /// (`free_row_bits`, `rows_avx2`).
    bits: Vec<u8>,
    /// Scratch of a row of the gap-opening DPs (`rows_avx2`).
    #[cfg(target_arch = "x86_64")]
    row: RowScratch,
    /// The band of `align_band_f`: the columns [lo_i, hi_i) of row i.
    lo: Vec<i32>,
    hi: Vec<i32>,
    /// The target's coordinates in the striped order of `free_striped_avx2`.
    #[cfg(target_arch = "x86_64")]
    stripes: [Vec<f32>; 3],
    /// The gap-free DPs done since `forget_free` (`align_free_kept`): the first `kept` entries.
    free_kept: Vec<FreeKept>,
    kept: usize,
    /// Scratch of `align::first_window`: the nearest target residue of the residues of a unit.
    pub near: Vec<(u8, u32)>,
    /// Scratch of `align::irls` and of `align::refine_from`.
    pub fit: FitWork,
    pub refine: RefineWork,
}

impl DpWork {
    fn prepare_f(&mut self, m: usize, n: usize) {
        self.rowf.clear();
        self.rowf.resize(n, 0.0);
        self.prevf.clear();
        self.prevf.resize(n + 1, 0.0);
        self.curf.clear();
        self.curf.resize(n + 1, 0.0);
        self.diag_prev.clear();
        self.diag_prev.resize(n + 1, false);
        self.diag_cur.clear();
        self.diag_cur.resize(n + 1, false);
        self.mask_prev.clear();
        self.mask_prev.resize(n + 1, 0);
        self.mask_cur.clear();
        self.mask_cur.resize(n + 1, 0);
        self.trace.clear();
        self.trace.resize((m + 1) * (n + 1), 0);
    }

    /// TM-align style DP against target residues lo..hi of `y`: a gap costs
    /// `gap_open` when it opens after a match, extensions are free, and end
    /// gaps are free. Returned pairs index the full target. With AVX2 its rows
    /// are computed eight cells at a time (`rows_avx2`), otherwise cell by
    /// cell (`gap_row`): the same score and pairs.
    pub fn align_gap_open_f(
        &mut self,
        x: &[V3],
        y: &SoA,
        lo: usize,
        hi: usize,
        inv_d02: f32,
        gap_open: f32,
        out: &mut Vec<(u32, u32)>,
    ) -> f32 {
        let (m, n) = (x.len(), hi - lo);
        crate::prof::count(crate::prof::C_GAP, m * n);
        #[cfg(target_arch = "x86_64")]
        let score = if eight_at_a_time(x, y) {
            // (checked: the processor has AVX2, the coordinates are finite)
            unsafe { self.gap_open_avx2(x, y, lo, hi, inv_d02, gap_open, out) }
        } else {
            self.gap_open_rows(x, y, lo, hi, inv_d02, gap_open, out)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let score = self.gap_open_rows(x, y, lo, hi, inv_d02, gap_open, out);
        for p in out.iter_mut() {
            p.1 += lo as u32;
        }
        score
    }

    /// `align_gap_open_f` cell by cell (pairs: columns of the window).
    fn gap_open_rows(
        &mut self,
        x: &[V3],
        y: &SoA,
        lo: usize,
        hi: usize,
        inv_d02: f32,
        gap_open: f32,
        out: &mut Vec<(u32, u32)>,
    ) -> f32 {
        let (m, n) = (x.len(), hi - lo);
        self.prepare_f(m, n);
        let w = n + 1;
        for i in 1..=m {
            kernel_row(&x[i - 1], y, lo, hi, inv_d02, &mut self.rowf);
            gap_row(
                &self.rowf[..n],
                &self.prevf[..w],
                &self.mask_prev[..w],
                &mut self.curf[..w],
                &mut self.mask_cur[..w],
                &mut self.trace[i * w + 1..(i + 1) * w],
                gap_open,
                i < m,
            );
            self.curf[0] = 0.0;
            self.mask_cur[0] = 0;
            std::mem::swap(&mut self.prevf, &mut self.curf);
            std::mem::swap(&mut self.mask_prev, &mut self.mask_cur);
        }
        let score = self.prevf[n];
        self.traceback(m, n, out);
        score
    }

    /// The rows of a gap-opening DP eight cells at a time (AVX2): of the DP over the window
    /// `window` of the target (`align_gap_open_f`), or of the banded DP (`align_band_f`, from
    /// its band `self.lo`, `self.hi`). The same scores, match masks and moves as `gap_row` and
    /// `band_row`. Returns the room each row takes in `self.bits` and, for the banded DP, its
    /// best cell.
    ///
    /// A cell takes its diagonal value `d` (the score above-left, not below 0 in the banded
    /// DP, plus the kernel) unless the cell above (`hup`: its score, less the gap opening when
    /// it is a match) or the cell on the left offers more. What a cell offers the cell on its
    /// right is its `d` less the gap opening when it is a match, else the better of the two
    /// others: so it depends on what its own left neighbour offered, cell after cell along the
    /// row, and that chain is the only thing that cannot be done for eight cells at once. With
    /// `e` the offer received, a cell offers `e` itself when `e` is above a threshold `t`, else
    /// a value `c` that does not depend on `e`:
    ///   - `hup` above `d`: never a match; it offers max(e, hup): c = t = hup;
    ///   - otherwise: a match unless `e` is above `d`: c = d less the gap opening, t = d.
    ///
    /// A row is computed in three sweeps:
    ///   1. eight cells at a time: the kernel (as `kernel_row`), `d`, `hup`, `c` and `t`;
    ///   2. cell after cell: the offer each cell receives (one comparison, one choice);
    ///   3. eight cells at a time: each cell from `d`, `hup` and the offer it receives.
    ///
    /// Every sum is made in sweep 1, as the cell by cell forms make it; sweeps 2 and 3 only
    /// compare scores and choose between them, on their bits read as integers. A score that
    /// is not negative compares as its bits do. A negative one (a small score less the gap
    /// opening, or -inf) has negative bits, and that is all that is needed of it: `d` is
    /// always positive, so a negative offer never passes a threshold, never beats `d`, and the
    /// choice between two negative offers changes nothing (the cell is a match, of score `d`,
    /// which offers `c`). No score is NaN or -0.
    ///
    /// The scores of a row are kept by column, column j at j + 1; index 0 is the cell before
    /// the first column (the window DP: score 0; the banded DP: -inf, as every column outside
    /// the band of a row that a later row reads: the columns of the band are prepared as -inf
    /// before the first row, and each row clears the one cell a row left there). The match masks
    /// are kept by column. The moves: for each eight cells of a row, one byte of "match" bits
    /// and one byte of bits that say, for a match, that the score above-left is above 0 (the
    /// alignment goes on; `band_row`'s move 4 otherwise) and, for the others, that the offer
    /// from the left is not above the upper one (move up, else left). The last eight cells of
    /// a row may reach past its end: the arrays have room, the target is read to the end of the
    /// row only, and in the banded DP the scores written there are -inf.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn rows_avx2(
        &mut self,
        x: &[V3],
        y: &SoA,
        window: Option<(usize, usize)>,
        inv_d02: f32,
        gap_open: f32,
    ) -> (usize, Option<(f32, usize, usize)>) {
        use std::arch::x86_64::*;
        /// Lanes of the last eight cells that are in the row.
        static VALID: [[i32; 8]; 8] = {
            let mut t = [[0i32; 8]; 8];
            let mut k = 0;
            while k < 8 {
                let mut l = 0;
                while l < k {
                    t[k][l] = -1;
                    l += 1;
                }
                k += 1;
            }
            t
        };
        let m = x.len();
        assert!(y.y.len() == y.x.len() && y.z.len() == y.x.len());
        let band = window.is_none();
        let neg = f32::NEG_INFINITY;
        // the columns the rows are kept on, the widest row, and the first target residue
        let (cols, wmax, y0) = match window {
            Some((lo, hi)) => {
                assert!(lo <= hi && hi <= y.len());
                (hi - lo, hi - lo, lo)
            }
            None => {
                // (the band lies inside the target)
                assert!(m == 0 || self.hi[m - 1] as usize <= y.len());
                let w = self.hi.iter().zip(&self.lo).map(|(h, l)| (h - l) as usize);
                (y.len(), w.max().unwrap_or(0), 0)
            }
        };
        let edge = if band { neg } else { 0.0 };
        if band {
            // Only the columns the band reaches are prepared: a row reads the row above from
            // the column before its first one to the end of its last eight cells, and both
            // bounds of the band rise with the rows. Elsewhere the arrays keep what earlier
            // DPs left, which no row reads. The match masks need no value: a mask is read
            // only to add the gap opening to the score above, and where no row of this DP
            // wrote a mask that score is -inf, with or without the opening.
            let (first, last) = if m == 0 {
                (0, 0)
            } else {
                (self.lo[0] as usize, self.hi[m - 1] as usize + 9)
            };
            for v in [&mut self.prevf, &mut self.curf] {
                if v.len() < cols + 9 {
                    v.resize(cols + 9, edge);
                }
                v[first..last].fill(edge);
            }
            for v in [&mut self.mask_prev, &mut self.mask_cur] {
                if v.len() < cols + 8 {
                    v.resize(cols + 8, 0);
                }
            }
        } else {
            for v in [&mut self.prevf, &mut self.curf] {
                v.clear();
                v.resize(cols + 9, edge);
            }
            for v in [&mut self.mask_prev, &mut self.mask_cur] {
                v.clear();
                v.resize(cols + 8, 0);
            }
        }
        self.row.reserve(wmax);
        let stride = 2 * wmax.div_ceil(8);
        if self.bits.len() < m * stride {
            self.bits.resize(m * stride, 0);
        }
        // every array through a pointer taken here: the work space is not read again before the
        // last row is done (a store through a pointer could have changed any of its fields)
        let (pd, ph, pc, pt, pv) = (
            self.row.d.as_mut_ptr(),
            self.row.hup.as_mut_ptr(),
            self.row.c.as_mut_ptr(),
            self.row.t.as_mut_ptr(),
            self.row.vl.as_mut_ptr(),
        );
        let bits = self.bits.as_mut_ptr();
        let (blo, bhi) = (self.lo.as_ptr(), self.hi.as_ptr());
        // the row above and the row being computed, in turn
        let (mut sprev, mut scur) = (self.prevf.as_mut_ptr(), self.curf.as_mut_ptr());
        let (mut mprev, mut mcur) = (self.mask_prev.as_mut_ptr(), self.mask_cur.as_mut_ptr());
        let yp = [
            y.x.as_ptr().add(y0),
            y.y.as_ptr().add(y0),
            y.z.as_ptr().add(y0),
        ];
        let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
        let (inv, gv) = (_mm256_set1_ps(inv_d02), _mm256_set1_ps(gap_open));
        // the banded DP is local: a score above-left that is not above 0 is left behind
        let fl = _mm256_set1_ps(if band { 0.0 } else { neg });
        let negv = _mm256_castps_si256(_mm256_set1_ps(neg));
        let eight = _mm256_set1_epi32(8);
        let iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let z = _mm256_setzero_si256();
        let mut best = BestCell {
            score: z,
            row: z,
            col: z,
        };
        for i in 0..m {
            let (l, h) = if band {
                (*blo.add(i) as usize, *bhi.add(i) as usize)
            } else {
                (0, cols)
            };
            let n = h - l;
            if band {
                // Every score outside the band of a row must read as -inf. This row is written
                // over the row two rows up, whose cells left of this band stay; the next row
                // reads this one from the column before its own first column, which is not
                // left of this row's: of those cells it can only read the one before this
                // band. (To the right nothing stays: a band never ends before an earlier one,
                // and the cells past the end of a row are written as -inf.)
                *scur.add(l) = neg;
            }
            let prev = sprev.add(l + 1) as *const f32;
            let above = mprev.add(l) as *const u32;
            let cur = scur.add(l + 1);
            let here = mcur.add(l);
            let rbits = bits.add(i * stride);
            // a match of the last row of the window DP opens no gap to its right
            let gl = if band || i + 1 < m { gv } else { zero };
            let xi = &x[i];
            let (x0, x1, x2) = (
                _mm256_set1_ps(xi[0] as f32),
                _mm256_set1_ps(xi[1] as f32),
                _mm256_set1_ps(xi[2] as f32),
            );
            // 1. every cell without its left neighbour
            let mut k = 0;
            while k < n {
                let (yx, yy, yz) = if k + 8 <= n {
                    (
                        _mm256_loadu_ps(yp[0].add(l + k)),
                        _mm256_loadu_ps(yp[1].add(l + k)),
                        _mm256_loadu_ps(yp[2].add(l + k)),
                    )
                } else {
                    let v = _mm256_loadu_si256(VALID[n - k].as_ptr() as *const __m256i);
                    (
                        _mm256_maskload_ps(yp[0].add(l + k), v),
                        _mm256_maskload_ps(yp[1].add(l + k), v),
                        _mm256_maskload_ps(yp[2].add(l + k), v),
                    )
                };
                let (dx, dy, dz) = (
                    _mm256_sub_ps(x0, yx),
                    _mm256_sub_ps(x1, yy),
                    _mm256_sub_ps(x2, yz),
                );
                let d2 = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                    _mm256_mul_ps(dz, dz),
                );
                let kern = _mm256_div_ps(one, _mm256_add_ps(one, _mm256_mul_ps(d2, inv)));
                _mm256_storeu_ps(pd.add(k) as *mut f32, kern);
                k += 8;
            }
            let mut k = 0;
            while k < n {
                let kern = _mm256_loadu_ps(pd.add(k) as *const f32);
                let dprev = _mm256_loadu_ps(prev.add(k).sub(1));
                let up = _mm256_loadu_ps(prev.add(k));
                let am = _mm256_loadu_ps(above.add(k) as *const f32);
                let d = _mm256_add_ps(_mm256_max_ps(dprev, fl), kern);
                let hk = _mm256_castps_si256(_mm256_blendv_ps(up, _mm256_add_ps(up, gv), am));
                let dk = _mm256_castps_si256(d);
                let never = _mm256_cmpgt_epi32(hk, dk);
                _mm256_storeu_si256(pd.add(k) as *mut __m256i, dk);
                _mm256_storeu_si256(ph.add(k) as *mut __m256i, hk);
                _mm256_storeu_si256(
                    pc.add(k) as *mut __m256i,
                    _mm256_blendv_epi8(_mm256_castps_si256(_mm256_add_ps(d, gl)), hk, never),
                );
                _mm256_storeu_si256(pt.add(k) as *mut __m256i, _mm256_max_epi32(dk, hk));
                k += 8;
            }
            // 2. what each cell receives from its left neighbour (the cell before the row:
            // score 0 and not a match in the window DP, -inf in the banded DP)
            let mut e = edge.to_bits() as i32;
            for k in 0..n {
                *pv.add(k) = e;
                e = std::hint::select_unpredictable(e > *pt.add(k), e, *pc.add(k));
            }
            // 3. the cells
            let rowv = _mm256_set1_epi32(i as i32);
            let mut colv = _mm256_add_epi32(_mm256_set1_epi32(l as i32), iota);
            let mut k = 0;
            while k < n {
                let vl = _mm256_loadu_si256(pv.add(k) as *const __m256i);
                let hk = _mm256_loadu_si256(ph.add(k) as *const __m256i);
                let dk = _mm256_loadu_si256(pd.add(k) as *const __m256i);
                // the better of the left and the upper offers (the left one when it is above),
                // and the cell: a match unless that offer is above `d`
                let g = _mm256_max_epi32(vl, hk);
                let mut score = _mm256_max_epi32(g, dk);
                // the move: a match (`d` is not below that offer: the score is `d`), which goes
                // on when the score above-left is above 0 and else starts the alignment; else
                // up when the left offer is not above the upper one (their maximum is the upper)
                let diag = _mm256_castsi256_ps(_mm256_cmpeq_epi32(score, dk));
                let goes = _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_loadu_ps(prev.add(k).sub(1)), zero);
                let up_first = _mm256_castsi256_ps(_mm256_cmpeq_epi32(g, hk));
                *rbits.add(k / 4) = _mm256_movemask_ps(diag) as u8;
                *rbits.add(k / 4 + 1) =
                    _mm256_movemask_ps(_mm256_blendv_ps(up_first, goes, diag)) as u8;
                _mm256_storeu_ps(here.add(k) as *mut f32, diag);
                if band {
                    if k + 8 > n {
                        // past the row: -inf (negative bits: below the score of every cell
                        // and below the best score, which starts at 0)
                        let v = _mm256_loadu_si256(VALID[n - k].as_ptr() as *const __m256i);
                        score = _mm256_blendv_epi8(negv, score, v);
                    }
                    let better = _mm256_cmpgt_epi32(score, best.score);
                    best.score = _mm256_blendv_epi8(best.score, score, better);
                    best.row = _mm256_blendv_epi8(best.row, rowv, better);
                    best.col = _mm256_blendv_epi8(best.col, colv, better);
                    colv = _mm256_add_epi32(colv, eight);
                }
                _mm256_storeu_si256(cur.add(k) as *mut __m256i, score);
                k += 8;
            }
            if !band {
                // the cell before the first column; a cell of the last column never opens a gap
                // from above: its mask is written as 0 (no other cell reads it)
                *scur = 0.0;
                if n > 0 {
                    *mcur.add(n - 1) = 0;
                }
            }
            std::mem::swap(&mut sprev, &mut scur);
            std::mem::swap(&mut mprev, &mut mcur);
        }
        // the last row computed is left in `prevf`, its masks in `mask_prev`
        if m % 2 == 1 {
            std::mem::swap(&mut self.prevf, &mut self.curf);
            std::mem::swap(&mut self.mask_prev, &mut self.mask_cur);
        }
        (stride, if band { best.first() } else { None })
    }

    /// `align_gap_open_f`, its rows eight cells at a time (`rows_avx2`; pairs: columns of the
    /// window).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn gap_open_avx2(
        &mut self,
        x: &[V3],
        y: &SoA,
        lo: usize,
        hi: usize,
        inv_d02: f32,
        gap_open: f32,
        out: &mut Vec<(u32, u32)>,
    ) -> f32 {
        let (m, n) = (x.len(), hi - lo);
        let (stride, _) = self.rows_avx2(x, y, Some((lo, hi)), inv_d02, gap_open);
        // (the last row is `prevf`; column j at j + 1; no row: the score is 0)
        let score = self.prevf[n];
        out.clear();
        let (mut i, mut j) = (m, n);
        while i > 0 && j > 0 {
            let k = j - 1;
            let at = (i - 1) * stride + 2 * (k / 8);
            if self.bits[at] >> (k % 8) & 1 == 1 {
                out.push(((i - 1) as u32, (j - 1) as u32));
                i -= 1;
                j -= 1;
            } else if self.bits[at + 1] >> (k % 8) & 1 == 1 {
                i -= 1;
            } else {
                j -= 1;
            }
        }
        out.reverse();
        score
    }

    /// Forget the gap-free DPs kept by `align_free_kept`: before the first one against another
    /// target, or with another scale of the kernel.
    pub fn forget_free(&mut self) {
        self.kept = 0;
    }

    /// The pairs of `align_free_f`, kept until `forget_free`: points already aligned since then
    /// (the same coordinates, bit for bit, in the same order) get the pairs found the first
    /// time, without the DP. The caller keeps `y` and `inv_d02` the same between two
    /// `forget_free`: the same points against the same target give the same DP.
    pub fn align_free_kept(&mut self, x: &[V3], y: &SoA, inv_d02: f32) -> Vec<(u32, u32)> {
        let bits = |p: &V3| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        let mut hash = x.len() as u64;
        for p in x {
            for b in bits(p) {
                hash = (hash.rotate_left(23) ^ b).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
        }
        let same = |e: &FreeKept| {
            e.hash == hash && e.x.len() == x.len() && e.x.iter().zip(x).all(|(a, b)| *a == bits(b))
        };
        if let Some(e) = self.free_kept[..self.kept].iter().find(|e| same(e)) {
            crate::prof::count(crate::prof::C_FREE_SAME, x.len() * y.len());
            return e.pairs.clone();
        }
        let mut pairs = Vec::with_capacity(x.len().min(y.len()));
        self.align_free_f(x, y, inv_d02, &mut pairs);
        if self.kept == self.free_kept.len() {
            self.free_kept.push(FreeKept::default());
        }
        let e = &mut self.free_kept[self.kept];
        self.kept += 1;
        e.hash = hash;
        e.x.clear();
        e.x.extend(x.iter().map(bits));
        e.pairs.clear();
        e.pairs.extend_from_slice(&pairs);
        pairs
    }

    /// f32 version of `align_free` (gap-free DP) against the full target. With AVX2 the cells of
    /// a row are computed eight at a time in a striped order (`free_striped_avx2`), otherwise
    /// row by row (`free_rows`): the same score and pairs.
    pub fn align_free_f(
        &mut self,
        x: &[V3],
        y: &SoA,
        inv_d02: f32,
        out: &mut Vec<(u32, u32)>,
    ) -> f32 {
        let (m, n) = (x.len(), y.len());
        crate::prof::count(crate::prof::C_FREE, m * n);
        #[cfg(target_arch = "x86_64")]
        let score = if m > 0 && n > 0 && eight_at_a_time(x, y) {
            // (checked: the processor has AVX2, the coordinates are finite)
            unsafe { self.free_striped_avx2(x, y, inv_d02, out) }
        } else {
            self.free_rows(x, y, inv_d02, out)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let score = self.free_rows(x, y, inv_d02, out);
        score
    }

    /// `align_free_f` row by row, the cells in the order of the target (`free_row_bits`).
    fn free_rows(&mut self, x: &[V3], y: &SoA, inv_d02: f32, out: &mut Vec<(u32, u32)>) -> f32 {
        let (m, n) = (x.len(), y.len());
        // the rows: the one above starts at 0; the moves, two bits a cell, a row after the other
        // (every byte read is written by its row)
        self.rowf.clear();
        self.rowf.resize(n, 0.0);
        self.prevf.clear();
        self.prevf.resize(n + 1, 0.0);
        self.curf.clear();
        self.curf.resize(n + 1, 0.0);
        let stride = 2 * n.div_ceil(8);
        if self.bits.len() < m * stride {
            self.bits.resize(m * stride, 0);
        }
        let w = n + 1;
        for i in 1..=m {
            kernel_row(&x[i - 1], y, 0, n, inv_d02, &mut self.rowf);
            // A cell keeps the best of the diagonal (`d`), the cell above
            // (`up`) and the cell on the left: every score is finite and
            // positive, so this is a running maximum along the row of
            // max(d, up), with 0 before the first cell. The values of the
            // row first (no branch, no dependence but the running maximum),
            // then the moves, which compare the same numbers as before.
            free_row_bits(
                &self.prevf[..w],
                &self.rowf[..n],
                &mut self.curf[..w],
                &mut self.bits[(i - 1) * stride..i * stride],
            );
            self.curf[0] = 0.0;
            std::mem::swap(&mut self.prevf, &mut self.curf);
        }
        let score = self.prevf[n];
        // the path back: diagonal; else left when the cell above is not above the left one
        out.clear();
        let (mut i, mut j) = (m, n);
        while i > 0 && j > 0 {
            let k = j - 1;
            let at = (i - 1) * stride + 2 * (k / 8);
            if self.bits[at] >> (k % 8) & 1 == 1 {
                out.push(((i - 1) as u32, (j - 1) as u32));
                i -= 1;
                j -= 1;
            } else if self.bits[at + 1] >> (k % 8) & 1 == 1 {
                j -= 1;
            } else {
                i -= 1;
            }
        }
        out.reverse();
        score
    }

    /// `align_free_f` eight cells at a time, the cells of a row taken in a striped order (the
    /// layout of Farrar's striped Smith-Waterman, here for a running maximum of
    /// single-precision scores). With `l` the number of cells of a row over eight, rounded up,
    /// the row is cut in eight stretches of `l` cells and step p handles cell p of every
    /// stretch: cell `lane * l + p` is lane `lane` of step p (the cells past the end of the
    /// row repeat the last residue; nothing reads them back, as a cell only depends on the
    /// cells before it in its row and in the row above). A cell's value is the running
    /// maximum, along its row, of `a` = max(diagonal, above). For each row:
    ///
    ///   1. the kernels of its cells;
    ///   2. the diagonal values, `a`, and the running maximum of `a` inside each stretch, one
    ///      maximum a step: the cells of a stretch follow one another in the same lane;
    ///   3. what every stretch receives from the stretches before it (the highest of their
    ///      maxima; 0 for the first), taken into each of its cells by one more maximum, and
    ///      the two move bits of every cell (`free_row_bits`), from its diagonal value, the
    ///      cell above and the cell on its left: the cell before it in its lane, and for the
    ///      first cell of a stretch what the stretch receives.
    ///
    /// Every score is finite and not negative, so its bits read as an integer order it, and a
    /// maximum does not depend on the order it is taken in: the same values and the same
    /// moves as `free_rows`, cell for cell. The moves of row i, step p: bytes 2 p and 2 p + 1
    /// of the row's bits, bit `lane`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn free_striped_avx2(
        &mut self,
        x: &[V3],
        y: &SoA,
        inv_d02: f32,
        out: &mut Vec<(u32, u32)>,
    ) -> f32 {
        use std::arch::x86_64::*;
        let (m, n) = (x.len(), y.len());
        assert!(m > 0 && n > 0 && y.y.len() >= n && y.z.len() >= n);
        let l = n.div_ceil(8);
        let w = 8 * l;
        for (striped, coord) in self.stripes.iter_mut().zip([&y.x, &y.y, &y.z]) {
            striped.clear();
            striped.resize(w, 0.0);
            for lane in 0..8 {
                for p in 0..l {
                    striped[8 * p + lane] = coord[(lane * l + p).min(n - 1)];
                }
            }
        }
        // the row above (0 before the first row), the row at hand, and its diagonal values
        for row in [&mut self.prevf, &mut self.curf, &mut self.rowf] {
            row.clear();
            row.resize(w, 0.0);
        }
        let stride = 2 * l;
        if self.bits.len() < m * stride {
            self.bits.resize(m * stride, 0);
        }
        let (sx, sy, sz) = (
            self.stripes[0].as_ptr(),
            self.stripes[1].as_ptr(),
            self.stripes[2].as_ptr(),
        );
        let (mut above, mut here) = (self.prevf.as_mut_ptr(), self.curf.as_mut_ptr());
        let diag = self.rowf.as_mut_ptr();
        let bits = self.bits.as_mut_ptr();
        // lane k takes lane k - 1, 2 or 4 (the first lanes themselves)
        let i1 = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
        let i2 = _mm256_setr_epi32(0, 1, 0, 1, 2, 3, 4, 5);
        let i4 = _mm256_setr_epi32(0, 1, 2, 3, 0, 1, 2, 3);
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_ps(1.0);
        let inv = _mm256_set1_ps(inv_d02);
        for (i, xi) in x.iter().enumerate() {
            let (vx, vy, vz) = (
                _mm256_set1_ps(xi[0] as f32),
                _mm256_set1_ps(xi[1] as f32),
                _mm256_set1_ps(xi[2] as f32),
            );
            // 1. the kernels, where the diagonal values will be
            let (mut s1, mut s2) = (one, one);
            let mut k = 0;
            while k < w {
                let dx = _mm256_sub_ps(vx, _mm256_loadu_ps(sx.add(k)));
                let dy = _mm256_sub_ps(vy, _mm256_loadu_ps(sy.add(k)));
                let dz = _mm256_sub_ps(vz, _mm256_loadu_ps(sz.add(k)));
                let d2 = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                    _mm256_mul_ps(dz, dz),
                );
                let s = _mm256_add_ps(one, _mm256_mul_ps(d2, inv));
                if k >= 16 {
                    _mm256_storeu_ps(diag.add(k - 16), _mm256_div_ps(one, s2));
                }
                s2 = s1;
                s1 = s;
                k += 8;
            }
            if w >= 16 {
                _mm256_storeu_ps(diag.add(w - 16), _mm256_div_ps(one, s2));
            }
            _mm256_storeu_ps(diag.add(w - 8), _mm256_div_ps(one, s1));
            // 2. The cell above-left of a stretch's first cell is the last cell of the stretch
            // before, in the row above (0 before the first stretch); then the cell above the
            // cell before.
            let last = _mm256_loadu_si256(above.add(w - 8) as *const __m256i);
            let mut above_left = _mm256_castsi256_ps(_mm256_blend_epi32::<1>(
                _mm256_permutevar8x32_epi32(last, i1),
                zero,
            ));
            let mut run = zero;
            let mut k = 0;
            while k < w {
                let d = _mm256_add_ps(above_left, _mm256_loadu_ps(diag.add(k)));
                let up = _mm256_loadu_ps(above.add(k));
                _mm256_storeu_ps(diag.add(k), d);
                let a = _mm256_max_epi32(_mm256_castps_si256(d), _mm256_castps_si256(up));
                run = _mm256_max_epi32(run, a);
                _mm256_storeu_si256(here.add(k) as *mut __m256i, run);
                above_left = up;
                k += 8;
            }
            // 3. what each stretch receives: the highest maximum of the stretches before it
            let mut t = run;
            t = _mm256_max_epi32(t, _mm256_permutevar8x32_epi32(t, i1));
            t = _mm256_max_epi32(t, _mm256_permutevar8x32_epi32(t, i2));
            t = _mm256_max_epi32(t, _mm256_permutevar8x32_epi32(t, i4));
            let received = _mm256_blend_epi32::<1>(_mm256_permutevar8x32_epi32(t, i1), zero);
            let bp = bits.add(i * stride);
            let mut left = received;
            let mut k = 0;
            while k < w {
                let cur =
                    _mm256_max_epi32(_mm256_loadu_si256(here.add(k) as *const __m256i), received);
                _mm256_storeu_si256(here.add(k) as *mut __m256i, cur);
                // the moves: diagonal when the diagonal value is at least the better of the
                // cell above and the cell on the left; else the left cell when the cell above
                // is not above it
                let g = _mm256_max_epi32(left, _mm256_loadu_si256(above.add(k) as *const __m256i));
                let le = _mm256_cmpeq_epi32(g, left);
                let below =
                    _mm256_cmpgt_epi32(g, _mm256_loadu_si256(diag.add(k) as *const __m256i));
                *bp.add(k / 4) = !(_mm256_movemask_ps(_mm256_castsi256_ps(below)) as u8);
                *bp.add(k / 4 + 1) = _mm256_movemask_ps(_mm256_castsi256_ps(le)) as u8;
                left = cur;
                k += 8;
            }
            std::mem::swap(&mut above, &mut here);
        }
        // the last row is the row `above` now; its last cell holds the score
        let (mut lane, mut p) = ((n - 1) / l, (n - 1) % l);
        let score = *above.add(8 * p + lane);
        // the path back from the last cell: diagonal; else left when the cell above is not
        // above the left one. The cell on the left is the step before in the same lane, or
        // the last step of the lane before.
        out.clear();
        let (mut i, mut j) = (m, n);
        while i > 0 && j > 0 {
            let at = (i - 1) * stride + 2 * p;
            let go_left = if self.bits[at] >> lane & 1 == 1 {
                out.push(((i - 1) as u32, (j - 1) as u32));
                i -= 1;
                true
            } else if self.bits[at + 1] >> lane & 1 == 1 {
                true
            } else {
                i -= 1;
                false
            };
            if go_left {
                j -= 1;
                if p > 0 {
                    p -= 1;
                } else if j > 0 {
                    p = l - 1;
                    lane -= 1;
                }
            }
        }
        out.reverse();
        score
    }

    /// Banded variant of `align_gap_open_f`: row i may only use target
    /// columns [lo_i, hi_i) with lo_i = clamp(center_i - band), both bounds
    /// non-decreasing. Local semantics (free end gaps anywhere). Pairs index
    /// the full target. With AVX2 its rows are computed eight cells at a time
    /// (`rows_avx2`), otherwise cell by cell (`band_row`): the same score
    /// and pairs.
    pub fn align_band_f(
        &mut self,
        x: &[V3],
        y: &SoA,
        centers: &[i32],
        band: usize,
        inv_d02: f32,
        gap_open: f32,
        out: &mut Vec<(u32, u32)>,
    ) -> f32 {
        let m = x.len();
        let n = y.len() as i32;
        // monotone band bounds
        let (lo, hi) = (&mut self.lo, &mut self.hi);
        lo.clear();
        lo.resize(m, 0);
        hi.clear();
        hi.resize(m, 0);
        let mut run_lo = 0i32;
        for i in 0..m {
            let c = centers[i];
            run_lo = run_lo.max((c - band as i32).clamp(0, n - 1));
            lo[i] = run_lo;
        }
        let mut run_hi = n;
        for i in (0..m).rev() {
            let c = centers[i];
            run_hi = run_hi.min((c + band as i32 + 1).clamp(1, n));
            hi[i] = run_hi.max(lo[i] + 1);
        }
        for i in 1..m {
            hi[i] = hi[i].max(hi[i - 1]);
        }
        crate::prof::count(
            crate::prof::C_BAND,
            hi.iter()
                .zip(lo.iter())
                .map(|(h, l)| (h - l) as usize)
                .sum(),
        );
        #[cfg(target_arch = "x86_64")]
        let best = if m > 0 && eight_at_a_time(x, y) {
            // (checked: the processor has AVX2, the coordinates are finite)
            unsafe { self.band_avx2(x, y, inv_d02, gap_open, out) }
        } else {
            self.band_rows(x, y, band, inv_d02, gap_open, out)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let best = self.band_rows(x, y, band, inv_d02, gap_open, out);
        best
    }

    /// `align_band_f` cell by cell, from its band (`self.lo`, `self.hi`).
    fn band_rows(
        &mut self,
        x: &[V3],
        y: &SoA,
        band: usize,
        inv_d02: f32,
        gap_open: f32,
        out: &mut Vec<(u32, u32)>,
    ) -> f32 {
        let m = x.len();
        let n = y.len();
        let w = 2 * band + 1;
        let (lo, hi) = (&self.lo, &self.hi);
        let neg = f32::NEG_INFINITY;
        self.prevf.clear();
        self.prevf.resize(n + 1, neg);
        self.curf.clear();
        self.curf.resize(n + 1, neg);
        self.mask_prev.clear();
        self.mask_prev.resize(n + 1, 0);
        self.mask_cur.clear();
        self.mask_cur.resize(n + 1, 0);
        let wmax = hi
            .iter()
            .zip(lo)
            .map(|(h, l)| (h - l) as usize)
            .max()
            .unwrap_or(0)
            .max(w);
        self.trace.clear();
        self.trace.resize(m * wmax, 0);
        self.rowf.clear();
        self.rowf.resize(wmax, 0.0);
        let (mut best, mut bi, mut bj) = (0f32, usize::MAX, 0usize);
        let (mut plo, mut phi) = (0i32, 0i32);
        for i in 0..m {
            let (l, h) = (lo[i], hi[i]);
            kernel_row(&x[i], y, l as usize, h as usize, inv_d02, &mut self.rowf);
            // A score is -inf outside the band of its row: the row before
            // is cleared when it is left, so that no bound needs checking
            // (-inf stays -inf when a gap opens).
            let (lu, hu) = (l as usize, h as usize);
            let dprev = if lu > 0 { self.prevf[lu - 1] } else { neg };
            band_row(
                &self.rowf[..hu - lu],
                &self.prevf[lu..hu],
                &self.mask_prev[lu..hu],
                &mut self.curf[lu..hu],
                &mut self.mask_cur[lu..hu],
                &mut self.trace[i * wmax..i * wmax + (hu - lu)],
                dprev,
                gap_open,
                (&mut best, &mut bi, &mut bj),
                i,
                lu,
            );
            // clear previous row outside the new band to keep invariants
            for j in plo..phi {
                self.prevf[j as usize] = neg;
            }
            std::mem::swap(&mut self.prevf, &mut self.curf);
            std::mem::swap(&mut self.mask_prev, &mut self.mask_cur);
            plo = l;
            phi = h;
        }
        out.clear();
        if bi == usize::MAX {
            return 0.0;
        }
        let (mut i, mut j) = (bi as i64, bj as i64);
        while i >= 0 && j >= lo[i as usize] as i64 && j < hi[i as usize] as i64 {
            let t = self.trace[i as usize * wmax + (j - lo[i as usize] as i64) as usize];
            match t {
                DIAG => {
                    out.push((i as u32, j as u32));
                    i -= 1;
                    j -= 1;
                }
                4 => {
                    out.push((i as u32, j as u32));
                    break;
                }
                UP => i -= 1,
                _ => j -= 1,
            }
        }
        out.reverse();
        best
    }

    /// `align_band_f` from its band (`self.lo`, `self.hi`), its rows eight cells at a time
    /// (`rows_avx2`). The best cell: the first row, then the first column, that reaches the
    /// highest score, as the cell by cell form finds it (a cell replaces the best one only when
    /// strictly better).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn band_avx2(
        &mut self,
        x: &[V3],
        y: &SoA,
        inv_d02: f32,
        gap_open: f32,
        out: &mut Vec<(u32, u32)>,
    ) -> f32 {
        let (stride, cell) = self.rows_avx2(x, y, None, inv_d02, gap_open);
        let (lo, hi) = (&self.lo, &self.hi);
        out.clear();
        let Some((best, bi, bj)) = cell else {
            return 0.0;
        };
        let (mut i, mut j) = (bi as i64, bj as i64);
        while i >= 0 && j >= lo[i as usize] as i64 && j < hi[i as usize] as i64 {
            let k = (j - lo[i as usize] as i64) as usize;
            let at = i as usize * stride + 2 * (k / 8);
            let second = self.bits[at + 1] >> (k % 8) & 1 == 1;
            if self.bits[at] >> (k % 8) & 1 == 1 {
                out.push((i as u32, j as u32));
                if !second {
                    break;
                }
                i -= 1;
                j -= 1;
            } else if second {
                i -= 1;
            } else {
                j -= 1;
            }
        }
        out.reverse();
        best
    }

    fn prepare(&mut self, m: usize, n: usize) {
        self.prev.clear();
        self.prev.resize(n + 1, 0.0);
        self.cur.clear();
        self.cur.resize(n + 1, 0.0);
        self.trace.clear();
        self.trace.resize((m + 1) * (n + 1), 0);
    }

    fn traceback(&self, m: usize, n: usize, out: &mut Vec<(u32, u32)>) {
        out.clear();
        let w = n + 1;
        let (mut i, mut j) = (m, n);
        while i > 0 && j > 0 {
            match self.trace[i * w + j] {
                DIAG => {
                    out.push(((i - 1) as u32, (j - 1) as u32));
                    i -= 1;
                    j -= 1;
                }
                UP => i -= 1,
                _ => j -= 1,
            }
        }
        out.reverse();
    }

    /// Gap-penalty-free DP maximising the kernel sum (the alignment step
    /// ICARUS uses to score flexible alignments). Tie-breaking: diagonal first, then left if up <= left.
    pub fn align_free(
        &mut self,
        x: &[V3],
        y: &[V3],
        inv_d02: f64,
        out: &mut Vec<(u32, u32)>,
    ) -> f64 {
        let (m, n) = (x.len(), y.len());
        self.prepare(m, n);
        let w = n + 1;
        for i in 1..=m {
            let xi = x[i - 1];
            self.cur[0] = 0.0;
            for j in 1..=n {
                let yj = &y[j - 1];
                let dx = xi[0] - yj[0];
                let dy = xi[1] - yj[1];
                let dz = xi[2] - yj[2];
                let s = 1.0 / (1.0 + (dx * dx + dy * dy + dz * dz) * inv_d02);
                let d = self.prev[j - 1] + s;
                let up = self.prev[j];
                let left = self.cur[j - 1];
                let t = if d >= up && d >= left {
                    self.cur[j] = d;
                    DIAG
                } else if up <= left {
                    self.cur[j] = left;
                    LEFT
                } else {
                    self.cur[j] = up;
                    UP
                };
                self.trace[i * w + j] = t;
            }
            std::mem::swap(&mut self.prev, &mut self.cur);
        }
        let score = self.prev[n];
        self.traceback(m, n, out);
        score
    }
}

#[cfg(test)]
pub(crate) mod tests_support {
    pub use super::tests::chains;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels as first written (every bound tested in the inner loop):
    /// the references the current ones must reproduce exactly.
    impl DpWork {
        pub(crate) fn gap_open_reference(
            &mut self,
            x: &[V3],
            y: &SoA,
            lo: usize,
            hi: usize,
            inv_d02: f32,
            gap_open: f32,
            out: &mut Vec<(u32, u32)>,
        ) -> f32 {
            let (m, n) = (x.len(), hi - lo);
            self.prepare_f(m, n);
            let w = n + 1;
            for i in 1..=m {
                kernel_row(&x[i - 1], y, lo, hi, inv_d02, &mut self.rowf);
                self.curf[0] = 0.0;
                self.diag_cur[0] = false;
                let tr = &mut self.trace[i * w..(i + 1) * w];
                for j in 1..=n {
                    let d = self.prevf[j - 1] + self.rowf[j - 1];
                    let mut h = self.prevf[j];
                    if self.diag_prev[j] && j < n {
                        h += gap_open;
                    }
                    let mut v = self.curf[j - 1];
                    if self.diag_cur[j - 1] && i < m {
                        v += gap_open;
                    }
                    tr[j] = if d >= h && d >= v {
                        self.diag_cur[j] = true;
                        self.curf[j] = d;
                        DIAG
                    } else if h >= v {
                        self.diag_cur[j] = false;
                        self.curf[j] = h;
                        UP
                    } else {
                        self.diag_cur[j] = false;
                        self.curf[j] = v;
                        LEFT
                    };
                }
                std::mem::swap(&mut self.prevf, &mut self.curf);
                std::mem::swap(&mut self.diag_prev, &mut self.diag_cur);
            }
            let score = self.prevf[n];
            self.traceback(m, n, out);
            for p in out.iter_mut() {
                p.1 += lo as u32;
            }
            score
        }

        pub(crate) fn free_reference(
            &mut self,
            x: &[V3],
            y: &SoA,
            inv_d02: f32,
            out: &mut Vec<(u32, u32)>,
        ) -> f32 {
            let (m, n) = (x.len(), y.len());
            self.prepare_f(m, n);
            let w = n + 1;
            for i in 1..=m {
                kernel_row(&x[i - 1], y, 0, n, inv_d02, &mut self.rowf);
                self.curf[0] = 0.0;
                let tr = &mut self.trace[i * w..(i + 1) * w];
                for j in 1..=n {
                    let d = self.prevf[j - 1] + self.rowf[j - 1];
                    let up = self.prevf[j];
                    let left = self.curf[j - 1];
                    tr[j] = if d >= up && d >= left {
                        self.curf[j] = d;
                        DIAG
                    } else if up <= left {
                        self.curf[j] = left;
                        LEFT
                    } else {
                        self.curf[j] = up;
                        UP
                    };
                }
                std::mem::swap(&mut self.prevf, &mut self.curf);
            }
            let score = self.prevf[n];
            self.traceback(m, n, out);
            score
        }

        pub(crate) fn band_reference(
            &mut self,
            x: &[V3],
            y: &SoA,
            centers: &[i32],
            band: usize,
            inv_d02: f32,
            gap_open: f32,
            out: &mut Vec<(u32, u32)>,
        ) -> f32 {
            let m = x.len();
            let n = y.len() as i32;
            let w = 2 * band + 1;
            // monotone band bounds
            let mut lo = vec![0i32; m];
            let mut hi = vec![0i32; m];
            let mut run_lo = 0i32;
            for i in 0..m {
                let c = centers[i];
                run_lo = run_lo.max((c - band as i32).clamp(0, n - 1));
                lo[i] = run_lo;
            }
            let mut run_hi = n;
            for i in (0..m).rev() {
                let c = centers[i];
                run_hi = run_hi.min((c + band as i32 + 1).clamp(1, n));
                hi[i] = run_hi.max(lo[i] + 1);
            }
            for i in 1..m {
                hi[i] = hi[i].max(hi[i - 1]);
            }
            let neg = f32::NEG_INFINITY;
            self.prevf.clear();
            self.prevf.resize(n as usize + 1, neg);
            self.curf.clear();
            self.curf.resize(n as usize + 1, neg);
            self.diag_prev.clear();
            self.diag_prev.resize(n as usize + 1, false);
            self.diag_cur.clear();
            self.diag_cur.resize(n as usize + 1, false);
            let wmax = hi
                .iter()
                .zip(&lo)
                .map(|(h, l)| (h - l) as usize)
                .max()
                .unwrap_or(0)
                .max(w);
            self.trace.clear();
            self.trace.resize(m * wmax, 0);
            self.rowf.clear();
            self.rowf.resize(wmax, 0.0);
            let (mut best, mut bi, mut bj) = (0f32, usize::MAX, 0usize);
            let (mut plo, mut phi) = (0i32, 0i32);
            for i in 0..m {
                let (l, h) = (lo[i], hi[i]);
                kernel_row(&x[i], y, l as usize, h as usize, inv_d02, &mut self.rowf);
                let tr = &mut self.trace[i * wmax..(i + 1) * wmax];
                for j in l..h {
                    let ju = j as usize;
                    let s = self.rowf[(j - l) as usize];
                    // predecessors (row i-1 valid in [plo, phi))
                    let dprev = if i > 0 && j > plo && j - 1 < phi {
                        self.prevf[ju - 1]
                    } else {
                        neg
                    };
                    let d = dprev.max(0.0) + s;
                    let mut hup = if i > 0 && j >= plo && j < phi {
                        self.prevf[ju]
                    } else {
                        neg
                    };
                    if hup != neg && self.diag_prev[ju] {
                        hup += gap_open;
                    }
                    let mut vl = if j > l { self.curf[ju - 1] } else { neg };
                    if vl != neg && self.diag_cur[ju - 1] {
                        vl += gap_open;
                    }
                    let t = if d >= hup && d >= vl {
                        self.diag_cur[ju] = true;
                        self.curf[ju] = d;
                        if dprev > 0.0 {
                            DIAG
                        } else {
                            4
                        } // 4 = alignment start
                    } else if hup >= vl {
                        self.diag_cur[ju] = false;
                        self.curf[ju] = hup;
                        UP
                    } else {
                        self.diag_cur[ju] = false;
                        self.curf[ju] = vl;
                        LEFT
                    };
                    tr[(j - l) as usize] = t;
                    if self.curf[ju] > best {
                        best = self.curf[ju];
                        bi = i;
                        bj = ju;
                    }
                }
                // clear previous row outside the new band to keep invariants
                for j in plo..phi {
                    self.prevf[j as usize] = neg;
                }
                std::mem::swap(&mut self.prevf, &mut self.curf);
                std::mem::swap(&mut self.diag_prev, &mut self.diag_cur);
                plo = l;
                phi = h;
            }
            out.clear();
            if bi == usize::MAX {
                return 0.0;
            }
            let (mut i, mut j) = (bi as i64, bj as i64);
            while i >= 0 && j >= lo[i as usize] as i64 && j < hi[i as usize] as i64 {
                let t = self.trace[i as usize * wmax + (j - lo[i as usize] as i64) as usize];
                match t {
                    DIAG => {
                        out.push((i as u32, j as u32));
                        i -= 1;
                        j -= 1;
                    }
                    4 => {
                        out.push((i as u32, j as u32));
                        break;
                    }
                    UP => i -= 1,
                    _ => j -= 1,
                }
            }
            out.reverse();
            best
        }
    }

    /// Two chains that wander differently (fixed pseudo-random walks).
    pub fn chains(m: usize, n: usize, seed: u64) -> (Vec<V3>, Vec<V3>) {
        let mut state = seed;
        let mut rnd = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        };
        let mut chain = |n: usize| -> Vec<V3> {
            let mut x = vec![[0.0, 0.0, 0.0]];
            for i in 1..n {
                let p = x[i - 1];
                x.push([p[0] + 2.0 + rnd(), p[1] + 4.0 * rnd(), p[2] + 4.0 * rnd()]);
            }
            x
        };
        (chain(m), chain(n))
    }

    #[test]
    fn rows_are_the_same_on_every_processor() {
        // the row kernel with AVX and without, and the gap-free row with AVX2,
        // without, and cell by cell: the same bits
        let mut row = vec![0f32; 200];
        let mut plain = vec![0f32; 200];
        for (trial, n) in [1usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 64, 150, 199]
            .into_iter()
            .enumerate()
        {
            let (x, y) = chains(5, n, 101 + trial as u64);
            let soa = SoA::new(&y);
            for xi in &x {
                kernel_row(xi, &soa, 0, n, 1.0 / 13.0, &mut row);
                kernel_row_body(xi, &soa, 0, n, 1.0 / 13.0, &mut plain);
                assert!(row[..n]
                    .iter()
                    .zip(&plain[..n])
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            // a row of the gap-free DP above random scores
            let prev: Vec<f32> = std::iter::once(0.0)
                .chain((0..n).map(|k| ((k * 7919 + trial) % 97) as f32 / 9.0))
                .collect();
            let s: Vec<f32> = (0..n)
                .map(|k| ((k * 104729 + 3 * trial) % 89) as f32 / 31.0)
                .collect();
            // the row as the program computes it (AVX2 where present), without AVX2, and cell
            // by cell: the same values, and the moves its bits stand for
            let mut want_c = vec![0f32; n + 1];
            let mut want_t = vec![0u8; n];
            free_row_scalar(&prev, &s, &mut want_c, &mut want_t);
            let moves = |bits: &[u8]| -> Vec<u8> {
                (0..n)
                    .map(|k| {
                        if bits[2 * (k / 8)] >> (k % 8) & 1 == 1 {
                            DIAG
                        } else if bits[2 * (k / 8) + 1] >> (k % 8) & 1 == 1 {
                            LEFT
                        } else {
                            UP
                        }
                    })
                    .collect()
            };
            let nb = 2 * n.div_ceil(8);
            let (mut c1, mut b1) = (vec![0f32; n + 1], vec![0xA5u8; nb]);
            free_row_bits(&prev, &s, &mut c1, &mut b1);
            let (mut c2, mut b2) = (vec![0f32; n + 1], vec![0x5Au8; nb]);
            free_row_values(&prev, &s, &mut c2);
            free_bits_from(&prev, &s, &c2, &mut b2, 0);
            for (c, b) in [(&c1, &b1), (&c2, &b2)] {
                assert!(
                    c.iter()
                        .zip(&want_c)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{n}"
                );
                assert_eq!(moves(b), want_t, "{n}");
            }
            assert_eq!(b1, b2, "{n}");
        }
    }

    #[test]
    fn the_gap_free_alignment_is_the_same_in_every_form() {
        // The striped form (AVX2, where present), the row by row form and the cell by cell
        // reference: the same score and pairs. Every target length around the eight stretches
        // of a row (1 to 40, and longer ones), chains that follow each other and chains on a
        // lattice, where many scores are equal and the order of the moves decides.
        let (mut w, mut r) = (DpWork::default(), DpWork::default());
        let (mut got, mut want) = (Vec::new(), Vec::new());
        let mut trials = 0;
        for n in (1..=40).chain([47, 48, 49, 63, 64, 65, 96, 127, 128, 129, 200]) {
            for (k, m) in [1usize, 2, 7, 33].into_iter().enumerate() {
                for kind in 0..3 {
                    let (mut x, mut y) = chains(m, n, 500 + (n * 4 + k) as u64);
                    if kind == 1 {
                        // the same chain, shifted: long runs of matches
                        x = y.iter().take(m).map(|p| [p[0] + 0.3, p[1], p[2]]).collect();
                        while x.len() < m {
                            x.push([1.0, 2.0, 3.0]);
                        }
                    } else if kind == 2 {
                        // points on a lattice: equal kernels, equal scores
                        let grid = |i: usize| [(i % 3) as f64 * 3.0, (i / 3 % 3) as f64 * 3.0, 0.0];
                        x = (0..m).map(grid).collect();
                        y = (0..n).map(|j| grid(j + 1)).collect();
                    }
                    let soa = SoA::new(&y);
                    for inv in [1.0 / 16.0, 1.0 / 4.0] {
                        let b = r.free_reference(&x, &soa, inv, &mut want);
                        let a = w.align_free_f(&x, &soa, inv, &mut got);
                        assert_eq!(
                            (a.to_bits(), &got),
                            (b.to_bits(), &want),
                            "{m} x {n}, {kind}"
                        );
                        let a = w.free_rows(&x, &soa, inv, &mut got);
                        assert_eq!(
                            (a.to_bits(), &got),
                            (b.to_bits(), &want),
                            "rows {m} x {n}, {kind}"
                        );
                        trials += 1;
                    }
                }
            }
        }
        assert_eq!(trials, 51 * 4 * 3 * 2);
    }

    #[test]
    fn coordinates_that_are_not_finite_take_the_first_forms() {
        // A NaN, an infinity or a number too large for single precision among the coordinates of
        // either structure: the three DPs are computed by the row forms (scores compared
        // as numbers), never eight cells at a time (scores compared through their bits).
        let (mut w, mut r) = (DpWork::default(), DpWork::default());
        let (mut got, mut want) = (Vec::new(), Vec::new());
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        let mut cases = 0;
        for (trial, bad) in [f64::NAN, f64::INFINITY, -f64::INFINITY, 1e39, -2e38]
            .into_iter()
            .enumerate()
        {
            for side in 0..2 {
                for (m, n) in [(9usize, 23usize), (30, 41), (17, 8)] {
                    let (mut x, mut y) = chains(m, n, 900 + trial as u64);
                    if side == 0 {
                        x[m / 2][trial % 3] = bad;
                    } else {
                        y[n / 3][trial % 3] = bad;
                    }
                    let soa = SoA::new(&y);
                    assert!(!eight_at_a_time_or_no_avx2(&x, &soa));
                    let inv = 1.0 / 16.0;
                    let a = w.align_free_f(&x, &soa, inv, &mut got);
                    let b = r.free_reference(&x, &soa, inv, &mut want);
                    assert!(same(a, b) && got == want, "free {bad} {side} {m} x {n}");
                    // the window DP and the banded DP: the row forms (`gap_row`,
                    // `band_row`), called here directly
                    let (lo, hi) = (n / 5, n - n / 7);
                    let a = w.align_gap_open_f(&x, &soa, lo, hi, inv, -0.6, &mut got);
                    let b = r.gap_open_rows(&x, &soa, lo, hi, inv, -0.6, &mut want);
                    for p in want.iter_mut() {
                        p.1 += lo as u32;
                    }
                    assert!(same(a, b) && got == want, "gap {bad} {side} {m} x {n}");
                    let centers: Vec<i32> = (0..m as i32).map(|i| i + 2).collect();
                    let a = w.align_band_f(&x, &soa, &centers, 6, inv, -0.6, &mut got);
                    r.lo.clone_from(&w.lo);
                    r.hi.clone_from(&w.hi);
                    let b = r.band_rows(&x, &soa, 6, inv, -0.6, &mut want);
                    assert!(same(a, b) && got == want, "band {bad} {side} {m} x {n}");
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 30);
        // large but finite in single precision: eight at a time where the processor can
        let (mut x, y) = chains(9, 23, 1);
        x[2][1] = 1e30;
        assert!(finite_in_single(&x) && SoA::new(&y).finite);
    }

    /// `eight_at_a_time`, false on the processors without AVX2 too.
    fn eight_at_a_time_or_no_avx2(x: &[V3], y: &SoA) -> bool {
        #[cfg(target_arch = "x86_64")]
        return eight_at_a_time(x, y);
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (x, y);
            false
        }
    }

    #[test]
    fn the_band_is_the_same_in_every_form() {
        // The banded DP along anti-diagonals (AVX2, where present), row by row, and cell by
        // cell with every bound tested: the same score and pairs. Chains that wander apart and
        // chains that follow each other (long matches); centres along a diagonal, drifting,
        // going back, and anywhere (bands that jump, leave the target, or hold one column).
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move |k: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % k
        };
        let (mut w, mut r) = (DpWork::default(), DpWork::default());
        let (mut got, mut want, mut rows) = (Vec::new(), Vec::new(), Vec::new());
        for trial in 0..1500u64 {
            let m = 1 + rnd(if trial % 5 == 0 { 300 } else { 90 }) as usize;
            let n = 1 + rnd(if trial % 7 == 0 { 300 } else { 110 }) as usize;
            let (x, mut y) = chains(m, n, 1000 + trial);
            if trial % 3 == 0 {
                // the target follows the query, shifted by a few residues, with noise
                let shift = rnd(7) as usize;
                let (long, _) = chains(m + n + 8, 1, 1000 + trial);
                y = (0..n)
                    .map(|j| {
                        let p = long[(j + shift).min(long.len() - 1)];
                        let e = (rnd(100) as f64 - 50.0) / 40.0;
                        [p[0] + e, p[1] - e, p[2] + 0.5 * e]
                    })
                    .collect();
            }
            let soa = SoA::new(&y);
            let kind = rnd(4);
            let mut c = rnd(n as u64) as i32 - 5;
            let centers: Vec<i32> = (0..m)
                .map(|_| {
                    match kind {
                        0 => c += 1,
                        1 => c += rnd(3) as i32,
                        2 => c += rnd(9) as i32 - 2,
                        _ => c = rnd(n as u64 + 20) as i32 - 10,
                    }
                    c
                })
                .collect();
            let band = 1 + rnd(25) as usize;
            let inv = [1.0 / 16.0, 1.0 / 60.0][(trial % 2) as usize];
            // whatever earlier DPs left in the rows must not be read: high scores and matches
            // everywhere
            for v in [&mut w.prevf, &mut w.curf] {
                v.clear();
                v.resize(420, 1.0e30);
            }
            for v in [&mut w.mask_prev, &mut w.mask_cur] {
                v.clear();
                v.resize(420, u32::MAX);
            }
            let a = w.align_band_f(&x, &soa, &centers, band, inv, -0.6, &mut got);
            let b = r.band_reference(&x, &soa, &centers, band, inv, -0.6, &mut want);
            assert_eq!(
                (a.to_bits(), &got),
                (b.to_bits(), &want),
                "trial {trial}: {m} x {n}, band {band}, centres {kind}"
            );
            // row by row, from the band `align_band_f` left in the work space
            let c2 = w.band_rows(&x, &soa, band, inv, -0.6, &mut rows);
            assert_eq!(
                (c2.to_bits(), &rows),
                (b.to_bits(), &want),
                "rows, trial {trial}: {m} x {n}, band {band}, centres {kind}"
            );
        }
    }

    #[test]
    fn kernels_reproduce_their_references() {
        let (mut w, mut r) = (DpWork::default(), DpWork::default());
        let (mut got, mut want) = (Vec::new(), Vec::new());
        let sizes = [(40, 55), (55, 40), (1, 30), (30, 1), (73, 73)]
            .into_iter()
            .chain((0..40).map(|k| (1 + (k * 37) % 120, 1 + (k * 53 + 11) % 130)));
        for (trial, (m, n)) in sizes.enumerate() {
            let (x, y) = chains(m, n, 11 + trial as u64);
            let soa = SoA::new(&y);
            for inv in [1.0 / 16.0, 1.0 / 60.0] {
                let a = w.align_free_f(&x, &soa, inv, &mut got);
                let b = r.free_reference(&x, &soa, inv, &mut want);
                assert_eq!((a, &got), (b, &want), "free {m} x {n}");
                // the form of the processors without AVX2
                let a = w.free_rows(&x, &soa, inv, &mut got);
                assert_eq!((a, &got), (b, &want), "free, row by row, {m} x {n}");
                // and the same alignment again: kept, not computed
                w.forget_free();
                let first = w.align_free_kept(&x, &soa, inv);
                let again = w.align_free_kept(&x, &soa, inv);
                assert_eq!((&first, &again), (&want, &want), "free, kept, {m} x {n}");
                let (lo, hi) = (n / 5, n - n / 7);
                let a = w.align_gap_open_f(&x, &soa, lo, hi, inv, -0.6, &mut got);
                let b = r.gap_open_reference(&x, &soa, lo, hi, inv, -0.6, &mut want);
                assert_eq!((a, &got), (b, &want), "gap open {m} x {n}");
                // band centres along a diagonal, with a jump and a run off
                // the end of the target
                let centers: Vec<i32> = (0..m as i32)
                    .map(|i| if i < m as i32 / 2 { i - 3 } else { i + 9 })
                    .collect();
                for band in [2, 14] {
                    let a = w.align_band_f(&x, &soa, &centers, band, inv, -0.6, &mut got);
                    let b = r.band_reference(&x, &soa, &centers, band, inv, -0.6, &mut want);
                    assert_eq!((a, &got), (b, &want), "band {band}, {m} x {n}");
                }
            }
        }
    }
}

#[cfg(test)]
mod bench {
    use super::tests_support::*;
    use super::*;
    use std::time::Instant;

    /// One kernel alone, for `perf stat`: `ICARUS_BENCH=band|free|gap|kernel` and
    /// `cargo test --release -- --ignored --nocapture bench_one`. Sizes of a search: a unit of
    /// 60 residues in a band of 29 or 41 columns, a chimera of 350 on a target of 480.
    #[test]
    #[ignore]
    fn bench_one() {
        let which = std::env::var("ICARUS_BENCH").unwrap_or_default();
        let mut w = DpWork::default();
        let mut out = Vec::new();
        let t = Instant::now();
        let (cells, reps): (usize, usize) = match which.as_str() {
            "band" => {
                let (x, y) = chains(60, 480, 7);
                let soa = SoA::new(&y);
                let centers: Vec<i32> = (0..60).map(|i| 200 + i).collect();
                let reps = 200_000;
                for k in 0..reps {
                    let band = if k % 3 == 0 { 20 } else { 14 };
                    w.align_band_f(&x, &soa, &centers, band, 1.0 / 16.0, -0.6, &mut out);
                }
                (60 * (41 + 29 + 29) / 3, reps)
            }
            "band14" | "rows14" => {
                // the same band eight cells at a time (where AVX2 is) and cell by cell
                let (x, y) = chains(60, 480, 7);
                let soa = SoA::new(&y);
                let centers: Vec<i32> = (0..60).map(|i| 200 + i).collect();
                let reps = 200_000;
                w.align_band_f(&x, &soa, &centers, 14, 1.0 / 16.0, -0.6, &mut out);
                for _ in 0..reps {
                    if which == "band14" {
                        w.align_band_f(&x, &soa, &centers, 14, 1.0 / 16.0, -0.6, &mut out);
                    } else {
                        w.band_rows(&x, &soa, 14, 1.0 / 16.0, -0.6, &mut out);
                    }
                }
                (60 * 29, reps)
            }
            "free" => {
                let (x, y) = chains(350, 480, 7);
                let soa = SoA::new(&y);
                let reps = 4_000;
                for _ in 0..reps {
                    w.align_free_f(&x, &soa, 1.0 / 16.0, &mut out);
                }
                (350 * 480, reps)
            }
            "gap" => {
                let (x, y) = chains(60, 480, 7);
                let soa = SoA::new(&y);
                let reps = 100_000;
                for _ in 0..reps {
                    w.align_gap_open_f(&x, &soa, 200, 290, 1.0 / 16.0, -0.6, &mut out);
                }
                (60 * 90, reps)
            }
            w if w.starts_with("superpose") => {
                // a seed's fragment pair, the pairs of a unit, a body: weighted fits
                // (superpose8, superpose31, superpose120; "ref" before the number: the solver's
                // first form)
                let first = w.starts_with("superposeref");
                crate::geom::tests::SOLVER.store(
                    if first { 2 } else { 1 },
                    std::sync::atomic::Ordering::Relaxed,
                );
                let n: usize = w[if first { 12 } else { 9 }..].parse().unwrap();
                let (x, y) = chains(n, n, 7);
                let wts: Vec<f64> = (0..n).map(|i| 1.0 / (1.0 + (i % 7) as f64)).collect();
                let reps = 2_000_000;
                let mut acc = 0.0;
                for k in 0..reps {
                    let (tr, r) = crate::geom::superpose(&x, &y[k % 2..], Some(&wts));
                    acc += tr.t[0] + r;
                }
                assert!(acc.is_finite());
                (n, reps)
            }
            "kernel" => {
                let (x, y) = chains(350, 480, 7);
                let soa = SoA::new(&y);
                let mut row = vec![0f32; 480];
                let reps = 4_000;
                let mut acc = 0.0f32;
                for _ in 0..reps {
                    for xi in &x {
                        kernel_row(xi, &soa, 0, 480, 1.0 / 16.0, &mut row);
                        acc += row[7];
                    }
                }
                assert!(acc > 0.0);
                (350 * 480, reps)
            }
            _ => return,
        };
        let s = t.elapsed().as_secs_f64();
        println!(
            "{which}: {:.2} us per call, {:.3} ns per cell ({} pairs in the last one)",
            s / reps as f64 * 1e6,
            s / (reps * cells) as f64 * 1e9,
            out.len()
        );
    }

    /// Speed of the kernels against their references (same binary, runs
    /// interleaved): `cargo test --release -- --ignored --nocapture bench_kernels`.
    #[test]
    #[ignore]
    fn bench_kernels() {
        let (mut w, mut r) = (DpWork::default(), DpWork::default());
        let mut out = Vec::new();
        let (x, y) = chains(150, 160, 7);
        let soa = SoA::new(&y);
        let centers: Vec<i32> = (0..150).collect();
        let reps = 400;
        type K<'a> = Box<dyn FnMut(&mut DpWork, &mut Vec<(u32, u32)>) + 'a>;
        let kernels: Vec<(&str, K, K)> = vec![
            (
                "free",
                Box::new(|w, o| {
                    w.align_free_f(&x, &soa, 1.0 / 16.0, o);
                }),
                Box::new(|w, o| {
                    w.free_reference(&x, &soa, 1.0 / 16.0, o);
                }),
            ),
            (
                "gap_open",
                Box::new(|w, o| {
                    w.align_gap_open_f(&x, &soa, 10, 150, 1.0 / 16.0, -0.6, o);
                }),
                Box::new(|w, o| {
                    w.gap_open_reference(&x, &soa, 10, 150, 1.0 / 16.0, -0.6, o);
                }),
            ),
            (
                "band20",
                Box::new(|w, o| {
                    w.align_band_f(&x, &soa, &centers, 20, 1.0 / 16.0, -0.6, o);
                }),
                Box::new(|w, o| {
                    w.band_reference(&x, &soa, &centers, 20, 1.0 / 16.0, -0.6, o);
                }),
            ),
        ];
        {
            let mut row = vec![0f32; 160];
            let t = Instant::now();
            let mut acc = 0.0f32;
            for _ in 0..reps * 5 {
                for xi in &x {
                    kernel_row(xi, &soa, 0, 160, 1.0 / 16.0, &mut row);
                    acc += row[7];
                }
            }
            println!(
                "kernel_row: {:.1} us per 150 rows ({acc})",
                t.elapsed().as_secs_f64() / (5 * reps) as f64 * 1e6
            );
        }
        for (name, mut new, mut old) in kernels {
            let (mut tn, mut to) = (0.0, 0.0);
            for _ in 0..5 {
                let t = Instant::now();
                for _ in 0..reps {
                    new(&mut w, &mut out);
                }
                tn += t.elapsed().as_secs_f64();
                let t = Instant::now();
                for _ in 0..reps {
                    old(&mut r, &mut out);
                }
                to += t.elapsed().as_secs_f64();
            }
            println!(
                "{name}: new {:.1} us, reference {:.1} us per call ({:.2}x)",
                tn / (5 * reps) as f64 * 1e6,
                to / (5 * reps) as f64 * 1e6,
                to / tn
            );
        }
    }
}
