//! Distance-transform grid of a target structure.
//!
//! Every grid cell stores the distance from its centre to the nearest target
//! C-alpha (up to `rmax`) and the index of that residue. Scoring a candidate
//! superposition then costs one memory access per query residue, which makes
//! it possible to rank thousands of candidate transforms per pair.

use crate::geom::{Transform, V3};

pub struct DistGrid {
    origin: V3,
    inv_h: f64,
    #[cfg_attr(not(any(test, feature = "gpu")), allow(dead_code))]
    nx: usize,
    ny: usize,
    nz: usize,
    /// The last cell in each direction, as the coordinates are compared with it.
    last: V3,
    /// The grid has the cells its sizes say (at least one in each direction, their product
    /// without overflow): a structure with an absurd extent (a coordinate 1e19 A away, or
    /// infinite) gives sizes that wrap, and its grid is then read with every bound tested
    /// (`lookup_tested`), never through `cell`.
    sound: bool,
    /// Nearest distance in units of 0.1 Å (255 = beyond rmax).
    dist: std::sync::Arc<Vec<u8>>,
    nearest: Vec<u32>,
}

pub const FAR: u8 = 255;

impl DistGrid {
    pub fn build(ca: &[V3], h: f64, rmax: f64) -> Self {
        #[cfg(target_arch = "x86_64")]
        return Self::build_with(ca, h, rmax, crate::dp::has_avx());
        #[cfg(not(target_arch = "x86_64"))]
        Self::build_with(ca, h, rmax, false)
    }

    /// `build`, the runs of cells along z four at a time (`simd`, with AVX) or one at a time: the same grid.
    fn build_with(ca: &[V3], h: f64, rmax: f64, simd: bool) -> Self {
        /// Safety cap (~500 MB across `d2best` + `nearest` + `dist`) so an
        /// absurd coordinate extent cannot trigger OOM or integer overflow.
        const MAX_GRID_CELLS: usize = 50_000_000;
        #[cfg(not(target_arch = "x86_64"))]
        let _ = simd;
        let empty = || Self {
            origin: [0.0; 3],
            inv_h: if h > 0.0 && h.is_finite() {
                1.0 / h
            } else {
                0.0
            },
            nx: 0,
            ny: 0,
            nz: 0,
            last: [0.0; 3],
            sound: false,
            dist: std::sync::Arc::new(Vec::new()),
            nearest: Vec::new(),
        };
        if ca.is_empty() || !(h > 0.0 && h.is_finite() && rmax >= 0.0 && rmax.is_finite()) {
            return empty();
        }
        let mut lo = [f64::MAX; 3];
        let mut hi = [f64::MIN; 3];
        for p in ca {
            for k in 0..3 {
                if !p[k].is_finite() {
                    return empty();
                }
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let pad = rmax + h;
        let origin = [lo[0] - pad, lo[1] - pad, lo[2] - pad];
        let dim = |a: f64, b: f64| -> Option<usize> {
            let span = (b - a + 2.0 * pad) / h;
            if !span.is_finite() || span < 0.0 || span > (MAX_GRID_CELLS as f64) {
                return None;
            }
            (span.ceil() as usize).checked_add(1)
        };
        let (Some(nx), Some(ny), Some(nz)) =
            (dim(lo[0], hi[0]), dim(lo[1], hi[1]), dim(lo[2], hi[2]))
        else {
            return empty();
        };
        let Some(total) = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .filter(|&t| t > 0 && t <= MAX_GRID_CELLS)
        else {
            return empty();
        };
        crate::prof::count(crate::prof::C_GRID, total);
        let mut d2best = vec![f32::MAX; total];
        let mut nearest = vec![u32::MAX; total];
        let r = (rmax / h).ceil() as isize;
        let rmax2 = rmax * rmax;
        for (idx, p) in ca.iter().enumerate() {
            let cx = ((p[0] - origin[0]) / h).round() as isize;
            let cy = ((p[1] - origin[1]) / h).round() as isize;
            let cz = ((p[2] - origin[2]) / h).round() as isize;
            for gx in (cx - r).max(0)..=(cx + r).min(nx as isize - 1) {
                let x = origin[0] + gx as f64 * h;
                let dx2 = (x - p[0]) * (x - p[0]);
                if dx2 > rmax2 {
                    continue;
                }
                for gy in (cy - r).max(0)..=(cy + r).min(ny as isize - 1) {
                    let y = origin[1] + gy as f64 * h;
                    let dxy2 = dx2 + (y - p[1]) * (y - p[1]);
                    if dxy2 > rmax2 {
                        continue;
                    }
                    let base = (gx as usize * ny + gy as usize) * nz;
                    let (z0, z1) = (
                        (cz - r).max(0) as usize,
                        (cz + r).min(nz as isize - 1) as usize,
                    );
                    #[cfg(target_arch = "x86_64")]
                    if simd {
                        // (checked: the processor has AVX)
                        unsafe {
                            z_run_avx(
                                &mut d2best,
                                &mut nearest,
                                base,
                                (z0, z1),
                                (origin[2], h, p[2]),
                                (dxy2, rmax2),
                                idx as u32,
                            )
                        };
                        continue;
                    }
                    z_run(
                        &mut d2best,
                        &mut nearest,
                        base,
                        (z0, z1),
                        (origin[2], h, p[2]),
                        (dxy2, rmax2),
                        idx as u32,
                    );
                }
            }
        }
        let mut dist = vec![FAR; total];
        #[cfg(target_arch = "x86_64")]
        if simd {
            // (checked: the processor has AVX)
            unsafe { quantise_avx(&d2best, &mut dist) };
        } else {
            quantise(&d2best, &mut dist, 0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        quantise(&d2best, &mut dist, 0);
        Self {
            origin,
            inv_h: 1.0 / h,
            nx,
            ny,
            nz,
            last: [
                nx.wrapping_sub(1) as f64,
                ny.wrapping_sub(1) as f64,
                nz.wrapping_sub(1) as f64,
            ],
            sound: nx > 0
                && ny > 0
                && nz > 0
                && nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)) == Some(dist.len())
                && nearest.len() == dist.len(),
            dist: std::sync::Arc::new(dist),
            nearest,
        }
    }

    /// The cell of a point from its grid coordinates (`(x - origin) / h + 0.5` in each
    /// direction): the nearest cell, by truncation; for a point outside the grid, the first or
    /// the last cell in that direction. The grid extends `rmax + h` beyond the atoms on every
    /// side, so its first and last cells in any direction are farther than `rmax` from every
    /// atom: they hold `FAR` and no residue, which is what a point outside the grid must read.
    /// No branch: the look-ups of many points do not wait for one another.
    #[inline(always)]
    fn cell(&self, gx: f64, gy: f64, gz: f64) -> usize {
        // (between 0 and the last cell, not NaN: the conversion needs no test)
        let at =
            |g: f64, last: f64| -> usize { unsafe { g.max(0.0).min(last).to_int_unchecked() } };
        let (gx, gy, gz) = (
            at(gx, self.last[0]),
            at(gy, self.last[1]),
            at(gz, self.last[2]),
        );
        (gx * self.ny + gy) * self.nz + gz
    }

    /// The quantised distances (`lookup`) of the points `xs[0]`, `xs[step]`,
    /// `xs[2 step]`… moved by `tr`, into `out`. The same arithmetic as
    /// `tr.apply` and `lookup`, in two passes: the grid coordinates of a
    /// block of points (with AVX, four at a time), then their cells
    /// (`cell`); no branch in either.
    pub fn moved_dists(&self, tr: &Transform, xs: &[V3], step: usize, out: &mut Vec<u8>) {
        if !self.sound {
            // (a grid whose sizes wrapped: every bound tested, as `lookup`)
            out.clear();
            out.extend(
                xs.iter()
                    .step_by(step.max(1))
                    .map(|x| self.lookup_tested(&tr.apply(x)).0),
            );
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if crate::dp::has_avx2() && self.dist.len() < i32::MAX as usize {
            // (checked: the processor has AVX2; the grid is sound and a cell's number fits in
            // 32 bits)
            return unsafe { self.moved_dists_avx2(tr, xs, step, out) };
        }
        #[cfg(target_arch = "x86_64")]
        if crate::dp::has_avx() {
            // (checked: the processor has AVX)
            return unsafe { self.moved_dists_avx(tr, xs, step, out) };
        }
        self.moved_dists_body(tr, xs, step, out)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx")]
    unsafe fn moved_dists_avx(&self, tr: &Transform, xs: &[V3], step: usize, out: &mut Vec<u8>) {
        self.moved_dists_body(tr, xs, step, out)
    }

    /// `moved_dists`, the cells of four points at a time: the grid coordinates as
    /// `moved_dists_body` computes them, each brought between 0 and the last cell and truncated
    /// (`cell`), and the cell's number; then the four bytes, read one by one (not gathered: the
    /// gather instruction is slow on the processors whose microcode guards it).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn moved_dists_avx2(&self, tr: &Transform, xs: &[V3], step: usize, out: &mut Vec<u8>) {
        use std::arch::x86_64::*;
        const B: usize = 64;
        out.clear();
        out.reserve(xs.len().div_ceil(step.max(1)) + B);
        let (r, t) = (&tr.r, &tr.t);
        let mut g = [[0.0f64; B]; 3];
        let mut pts = [[0.0f64; 3]; B];
        let zero = _mm256_setzero_pd();
        let last = [
            _mm256_set1_pd(self.last[0]),
            _mm256_set1_pd(self.last[1]),
            _mm256_set1_pd(self.last[2]),
        ];
        let (ny, nz) = (
            _mm_set1_epi32(self.ny as i32),
            _mm_set1_epi32(self.nz as i32),
        );
        let base = self.dist.as_ptr();
        let cells = self.dist.len() as u32;
        let mut at = [0u32; 4];
        let mut i = 0;
        while i < xs.len() {
            // a block of the points looked at
            let mut nb = 0;
            while nb < B && i < xs.len() {
                pts[nb] = xs[i];
                nb += 1;
                i += step;
            }
            for k in 0..nb {
                let x = &pts[k];
                for d in 0..3 {
                    let p = r[d][0] * x[0] + r[d][1] * x[1] + r[d][2] * x[2] + t[d];
                    g[d][k] = (p - self.origin[d]) * self.inv_h + 0.5;
                }
            }
            // (the last four of a block may reach past its points: read from what the block
            // holds, written in the room reserved, and not counted)
            let o = out.as_mut_ptr().add(out.len());
            let mut k = 0;
            while k < nb {
                let cell = |d: usize| {
                    let v = _mm256_loadu_pd(g[d].as_ptr().add(k));
                    _mm256_cvttpd_epi32(_mm256_min_pd(_mm256_max_pd(v, zero), last[d]))
                };
                let c = _mm_add_epi32(
                    _mm_mullo_epi32(_mm_add_epi32(_mm_mullo_epi32(cell(0), ny), cell(1)), nz),
                    cell(2),
                );
                _mm_storeu_si128(at.as_mut_ptr() as *mut __m128i, c);
                for (l, &a) in at.iter().enumerate() {
                    // (every coordinate is inside the grid, so the cell is)
                    debug_assert!(a < cells);
                    *o.add(k + l) = *base.add(a as usize);
                }
                k += 4;
            }
            out.set_len(out.len() + nb);
        }
    }

    /// The nearest target residue of every point of `xs` moved by `tr`, into `out`: the distance
    /// code and the residue that `lookup` gives for the moved point (`tr.apply`), the same
    /// arithmetic; with AVX2, the cells of four points at a time (`moved_dists_avx2`).
    pub fn moved_nearest(&self, tr: &Transform, xs: &[V3], out: &mut Vec<(u8, u32)>) {
        #[cfg(target_arch = "x86_64")]
        if crate::dp::has_avx2() && self.sound && self.dist.len() < i32::MAX as usize {
            // (checked: the processor has AVX2; the grid is sound and a cell's number fits in
            // 32 bits)
            return unsafe { self.moved_nearest_avx2(tr, xs, out) };
        }
        out.clear();
        out.extend(xs.iter().map(|x| self.lookup(&tr.apply(x))));
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn moved_nearest_avx2(&self, tr: &Transform, xs: &[V3], out: &mut Vec<(u8, u32)>) {
        use std::arch::x86_64::*;
        const B: usize = 64;
        out.clear();
        out.reserve(xs.len() + 4);
        let (r, t) = (&tr.r, &tr.t);
        let mut g = [[0.0f64; B]; 3];
        let zero = _mm256_setzero_pd();
        let last = [
            _mm256_set1_pd(self.last[0]),
            _mm256_set1_pd(self.last[1]),
            _mm256_set1_pd(self.last[2]),
        ];
        let (ny, nz) = (
            _mm_set1_epi32(self.ny as i32),
            _mm_set1_epi32(self.nz as i32),
        );
        let (dist, nearest) = (self.dist.as_ptr(), self.nearest.as_ptr());
        let cells = self.dist.len() as u32;
        let mut at = [0u32; 4];
        for block in xs.chunks(B) {
            let nb = block.len();
            for (k, x) in block.iter().enumerate() {
                for d in 0..3 {
                    let p = r[d][0] * x[0] + r[d][1] * x[1] + r[d][2] * x[2] + t[d];
                    g[d][k] = (p - self.origin[d]) * self.inv_h + 0.5;
                }
            }
            // (the last four of a block may reach past its points: read from what `g` holds,
            // written in the room reserved, and not counted)
            let o = out.as_mut_ptr().add(out.len());
            let mut k = 0;
            while k < nb {
                let cell = |d: usize| {
                    let v = _mm256_loadu_pd(g[d].as_ptr().add(k));
                    _mm256_cvttpd_epi32(_mm256_min_pd(_mm256_max_pd(v, zero), last[d]))
                };
                let c = _mm_add_epi32(
                    _mm_mullo_epi32(_mm_add_epi32(_mm_mullo_epi32(cell(0), ny), cell(1)), nz),
                    cell(2),
                );
                _mm_storeu_si128(at.as_mut_ptr() as *mut __m128i, c);
                for (l, &a) in at.iter().enumerate() {
                    // (every coordinate is inside the grid, so the cell is)
                    debug_assert!(a < cells);
                    *o.add(k + l) = (*dist.add(a as usize), *nearest.add(a as usize));
                }
                k += 4;
            }
            out.set_len(out.len() + nb);
        }
    }

    #[inline(always)]
    fn moved_dists_body(&self, tr: &Transform, xs: &[V3], step: usize, out: &mut Vec<u8>) {
        const B: usize = 64;
        crate::prof::count(crate::prof::C_MOVED, xs.len().div_ceil(step.max(1)));
        out.clear();
        let (r, t) = (&tr.r, &tr.t);
        let mut g = [[0.0f64; B]; 3];
        let mut pts = [[0.0f64; 3]; B];
        let mut i = 0;
        while i < xs.len() {
            // a block of the points looked at
            let mut nb = 0;
            while nb < B && i < xs.len() {
                pts[nb] = xs[i];
                nb += 1;
                i += step;
            }
            for k in 0..nb {
                let x = &pts[k];
                for d in 0..3 {
                    let p = r[d][0] * x[0] + r[d][1] * x[1] + r[d][2] * x[2] + t[d];
                    g[d][k] = (p - self.origin[d]) * self.inv_h + 0.5;
                }
            }
            let mut found = [0u8; B];
            for k in 0..nb {
                found[k] = self.dist[self.cell(g[0][k], g[1][k], g[2][k])];
            }
            out.extend_from_slice(&found[..nb]);
        }
    }

    /// The grid as the GPU reads it (feature `gpu`): origin, 1/h, nx, ny, nz, quantised distances.
    #[cfg(feature = "gpu")]
    pub fn raw(&self) -> (V3, f64, usize, usize, usize, std::sync::Arc<Vec<u8>>) {
        (
            self.origin,
            self.inv_h,
            self.nx,
            self.ny,
            self.nz,
            self.dist.clone(),
        )
    }

    /// Nearest target residue to point `x`: (quantised distance in 0.1 Å, index).
    /// Returns (FAR, u32::MAX) outside the grid or beyond rmax.
    #[inline]
    pub fn lookup(&self, x: &V3) -> (u8, u32) {
        if !self.sound {
            return self.lookup_tested(x);
        }
        // nearest cell: rounding by truncation of a positive number (no call
        // to the C library); outside the grid, a cell no atom reaches (`cell`)
        let c = self.cell(
            (x[0] - self.origin[0]) * self.inv_h + 0.5,
            (x[1] - self.origin[1]) * self.inv_h + 0.5,
            (x[2] - self.origin[2]) * self.inv_h + 0.5,
        );
        (self.dist[c], self.nearest[c])
    }

    /// `lookup` as it was first written, every bound tested: the look-up of a grid whose sizes
    /// wrapped (`sound`), and the reference of the tests.
    fn lookup_tested(&self, x: &V3) -> (u8, u32) {
        let gx = (x[0] - self.origin[0]) * self.inv_h + 0.5;
        let gy = (x[1] - self.origin[1]) * self.inv_h + 0.5;
        let gz = (x[2] - self.origin[2]) * self.inv_h + 0.5;
        if gx <= 0.0 || gy <= 0.0 || gz <= 0.0 {
            return (FAR, u32::MAX);
        }
        let (gx, gy, gz) = (gx as usize, gy as usize, gz as usize);
        if gx >= self.nx || gy >= self.ny || gz >= self.nz {
            return (FAR, u32::MAX);
        }
        let c = (gx * self.ny + gy) * self.nz + gz;
        (self.dist[c], self.nearest[c])
    }
}

/// The stored distance of each cell from `k0` on: 0.1 A units, rounded half away from zero, 254 at most; FAR
/// where no atom is within reach (`f32::MAX`).
#[inline(always)]
fn quantise(d2best: &[f32], dist: &mut [u8], k0: usize) {
    for (o, &d2) in dist[k0..].iter_mut().zip(&d2best[k0..]) {
        *o = if d2 == f32::MAX {
            FAR
        } else {
            ((d2.sqrt() * 10.0).round() as u32).min(254) as u8
        };
    }
}

/// `quantise` eight cells at a time: the same square root and product in single precision; the rounding half away
/// from zero of a number between 0 and 2^23 is its integer part plus one when the rest is at least one half (both
/// exact in single precision).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn quantise_avx(d2best: &[f32], dist: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = d2best.len().min(dist.len());
    let (ten, half, one, cap) = (
        _mm256_set1_ps(10.0),
        _mm256_set1_ps(0.5),
        _mm256_set1_ps(1.0),
        _mm256_set1_ps(254.0),
    );
    let far = _mm256_set1_ps(f32::MAX);
    let mut k = 0;
    let mut out = [0i32; 8];
    while k + 8 <= n {
        let d2 = _mm256_loadu_ps(d2best.as_ptr().add(k));
        let x = _mm256_mul_ps(_mm256_sqrt_ps(d2), ten);
        let t = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(x);
        let up = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_sub_ps(x, t), half), one);
        let q = _mm256_min_ps(_mm256_add_ps(t, up), cap);
        // cells no atom reaches: 255
        let q = _mm256_blendv_ps(
            q,
            _mm256_set1_ps(255.0),
            _mm256_cmp_ps::<_CMP_EQ_OQ>(d2, far),
        );
        _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, _mm256_cvttps_epi32(q));
        for j in 0..8 {
            *dist.get_unchecked_mut(k + j) = out[j] as u8;
        }
        k += 8;
    }
    quantise(d2best, dist, k);
}

/// One run of cells along z (`base + z0 ..= base + z1`) against the atom of index `idx` at height `oz_h_pz.2`:
/// the cells within `rmax` (squared distance `dxy2` in x and y plus the one in z, cell z at `oz + z h`) take the
/// atom when it is nearer than what they hold.
#[inline(always)]
fn z_run(
    d2best: &mut [f32],
    nearest: &mut [u32],
    base: usize,
    (z0, z1): (usize, usize),
    (oz, h, pz): (f64, f64, f64),
    (dxy2, rmax2): (f64, f64),
    idx: u32,
) {
    for gz in z0..=z1 {
        let z = oz + gz as f64 * h;
        let d2 = dxy2 + (z - pz) * (z - pz);
        if d2 > rmax2 {
            continue;
        }
        let c = base + gz;
        if (d2 as f32) < d2best[c] {
            d2best[c] = d2 as f32;
            nearest[c] = idx;
        }
    }
}

/// `z_run` four cells at a time, the same arithmetic per cell (double precision to the squared distance, rounded
/// to single precision for the comparison), the cells updated without branches; the last cells one at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn z_run_avx(
    d2best: &mut [f32],
    nearest: &mut [u32],
    base: usize,
    (z0, z1): (usize, usize),
    (oz, h, pz): (f64, f64, f64),
    (dxy2, rmax2): (f64, f64),
    idx: u32,
) {
    use std::arch::x86_64::*;
    assert!(base + z1 < d2best.len() && base + z1 < nearest.len());
    let (ozv, hv, pzv) = (_mm256_set1_pd(oz), _mm256_set1_pd(h), _mm256_set1_pd(pz));
    let (dxyv, rv) = (_mm256_set1_pd(dxy2), _mm256_set1_pd(rmax2));
    let idxv = _mm_castsi128_ps(_mm_set1_epi32(idx as i32));
    let mut gz = z0;
    while gz + 3 <= z1 {
        let g = _mm256_set_pd((gz + 3) as f64, (gz + 2) as f64, (gz + 1) as f64, gz as f64);
        let dz = _mm256_sub_pd(_mm256_add_pd(ozv, _mm256_mul_pd(g, hv)), pzv);
        let d2 = _mm256_add_pd(dxyv, _mm256_mul_pd(dz, dz));
        // within rmax: the four 64-bit lanes of the comparison as four 32-bit lanes
        let inr = _mm256_castpd_ps(_mm256_cmp_pd::<_CMP_LE_OQ>(d2, rv));
        let inr = _mm_shuffle_ps::<0b10_00_10_00>(
            _mm256_castps256_ps128(inr),
            _mm256_extractf128_ps::<1>(inr),
        );
        let c = base + gz;
        let cur = _mm_loadu_ps(d2best.as_ptr().add(c));
        let d2f = _mm256_cvtpd_ps(d2);
        let take = _mm_and_ps(inr, _mm_cmplt_ps(d2f, cur));
        _mm_storeu_ps(d2best.as_mut_ptr().add(c), _mm_blendv_ps(cur, d2f, take));
        let np = nearest.as_mut_ptr().add(c) as *mut f32;
        _mm_storeu_ps(np, _mm_blendv_ps(_mm_loadu_ps(np), idxv, take));
        gz += 4;
    }
    if gz <= z1 {
        z_run(
            d2best,
            nearest,
            base,
            (gz, z1),
            (oz, h, pz),
            (dxy2, rmax2),
            idx,
        );
    }
}

/// Kernel lookup table indexed by quantised distance (0.1 Å units).
pub struct KernelLut {
    pub v: [f32; 256],
}

impl KernelLut {
    pub fn new(d0: f64) -> Self {
        let mut v = [0.0f32; 256];
        for (q, item) in v.iter_mut().enumerate().take(255) {
            let d = q as f64 / 10.0;
            *item = (1.0 / (1.0 + d * d / (d0 * d0))) as f32;
        }
        v[255] = 0.0;
        Self { v }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::dist2;

    fn brute_nearest(ca: &[V3], x: &V3) -> (f64, usize) {
        let mut best = (f64::MAX, 0);
        for (i, p) in ca.iter().enumerate() {
            let d = dist2(p, x);
            if d < best.0 {
                best = (d, i);
            }
        }
        (best.0.sqrt(), best.1)
    }

    #[test]
    fn moved_dists_are_the_lookups_of_the_moved_points() {
        let ca: Vec<V3> = (0..80)
            .map(|i| {
                let t = i as f64 * 0.45;
                [11.0 * t.cos(), 9.0 * t.sin(), 1.4 * i as f64]
            })
            .collect();
        let g = DistGrid::build(&ca, 1.25, 7.5);
        let mut out = Vec::new();
        for k in 0..40 {
            let a = 0.37 * k as f64;
            let tr = Transform {
                r: [
                    [a.cos(), -a.sin(), 0.0],
                    [a.sin(), a.cos(), 0.0],
                    [0.0, 0.0, 1.0],
                ],
                t: [
                    3.0 * (k as f64).sin(),
                    -2.0 + 0.1 * k as f64,
                    7.0 - 0.4 * k as f64,
                ],
            };
            for step in [1, 2, 3] {
                g.moved_dists(&tr, &ca, step, &mut out);
                let want: Vec<u8> = ca
                    .iter()
                    .step_by(step)
                    .map(|x| g.lookup(&tr.apply(x)).0)
                    .collect();
                assert_eq!(out, want, "{k} {step}");
                g.moved_dists_body(&tr, &ca, step, &mut out);
                assert_eq!(out, want, "{k} {step}");
            }
        }
    }

    #[test]
    fn moved_nearest_is_the_lookup_of_every_moved_point() {
        // stretches of every length around a block of 64, moved onto the target, across it
        // and far outside the grid
        let mut seed = 77u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        };
        let ca: Vec<V3> = (0..150)
            .map(|i| {
                let a = i as f64 * 0.37;
                [
                    8.0 * a.cos() + rnd(),
                    8.0 * a.sin() + rnd(),
                    1.5 * i as f64 * 0.3,
                ]
            })
            .collect();
        let g = DistGrid::build(&ca, 1.25, 7.5);
        let mut got = Vec::new();
        for trial in 0..400 {
            let n = [0, 1, 3, 4, 5, 63, 64, 65, 127, 130][trial % 10];
            let xs: Vec<V3> = (0..n)
                .map(|i| {
                    let p = ca[(i * 7 + trial) % ca.len()];
                    [p[0] + 6.0 * rnd(), p[1] + 6.0 * rnd(), p[2] + 6.0 * rnd()]
                })
                .collect();
            let (c, sn) = ((trial as f64).cos(), (trial as f64).sin());
            let far = if trial % 4 == 3 { 500.0 } else { 0.0 };
            let tr = Transform {
                r: [[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]],
                t: [3.0 * rnd() + far, 3.0 * rnd(), 20.0 * rnd() - far],
            };
            g.moved_nearest(&tr, &xs, &mut got);
            let want: Vec<(u8, u32)> = xs.iter().map(|x| g.lookup(&tr.apply(x))).collect();
            assert_eq!(got, want, "trial {trial}");
        }
    }

    #[test]
    fn a_grid_whose_sizes_wrap_is_read_with_every_bound_tested() {
        // a structure with one atom absurdly far, or at infinity: the number of cells along x
        // wraps to 0 and the grid holds no cell; every look-up then says "no atom within reach",
        // as the tested look-up does, and none reads outside the grid
        for far in [1e20, f64::INFINITY, -3e19] {
            let mut ca: Vec<V3> = (0..30)
                .map(|i| [i as f64 * 3.8, (i % 4) as f64, 0.0])
                .collect();
            ca[7][0] = far;
            let g = DistGrid::build(&ca, 1.25, 7.5);
            assert!(!g.sound, "{far}");
            let tr = Transform {
                r: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                t: [1.0, 2.0, 3.0],
            };
            let pts: Vec<V3> = (0..70).map(|i| [i as f64, 2.0, -1.0]).collect();
            let want: Vec<(u8, u32)> = pts.iter().map(|x| g.lookup_tested(&tr.apply(x))).collect();
            assert!(want.iter().all(|&(d, j)| d == FAR && j == u32::MAX));
            let mut near = Vec::new();
            g.moved_nearest(&tr, &pts, &mut near);
            assert_eq!(near, want, "{far}");
            for step in [1, 2] {
                let mut dists = Vec::new();
                g.moved_dists(&tr, &pts, step, &mut dists);
                assert_eq!(dists, vec![FAR; pts.len().div_ceil(step)], "{far}");
            }
            assert_eq!(g.lookup(&[3.8, 0.0, 0.0]), (FAR, u32::MAX));
        }
        // an ordinary structure: sound
        let ca: Vec<V3> = (0..30)
            .map(|i| [i as f64 * 3.8, (i % 4) as f64, 0.0])
            .collect();
        assert!(DistGrid::build(&ca, 1.25, 7.5).sound);
    }

    #[test]
    fn a_point_outside_the_grid_reads_a_cell_no_atom_reaches() {
        // random compact chains; the first and last cells in every direction hold FAR and no
        // residue, and the look-up without branches is the look-up with every bound tested, for
        // points inside the grid, around its faces and far outside (also NaN-free extremes)
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        for trial in 0..30 {
            let n = 3 + (trial * 41) % 300;
            let mut ca: Vec<V3> = vec![[next() * 3.0, next() * 3.0, next() * 3.0]];
            for _ in 1..n {
                let l = ca[ca.len() - 1];
                let (th, ph) = (
                    next() * std::f64::consts::PI,
                    next() * 2.0 * std::f64::consts::PI,
                );
                ca.push([
                    0.9 * l[0] + 3.8 * th.sin() * ph.cos(),
                    0.9 * l[1] + 3.8 * th.sin() * ph.sin(),
                    0.9 * l[2] + 3.8 * th.cos(),
                ]);
            }
            let g = DistGrid::build(&ca, 1.25, 7.5);
            for gx in 0..g.nx {
                for gy in 0..g.ny {
                    for gz in 0..g.nz {
                        let edge = gx == 0
                            || gy == 0
                            || gz == 0
                            || gx == g.nx - 1
                            || gy == g.ny - 1
                            || gz == g.nz - 1;
                        if edge {
                            let c = (gx * g.ny + gy) * g.nz + gz;
                            assert_eq!((g.dist[c], g.nearest[c]), (FAR, u32::MAX), "trial {trial}");
                        }
                    }
                }
            }
            let size = [g.nx as f64 * 1.25, g.ny as f64 * 1.25, g.nz as f64 * 1.25];
            let mut pts: Vec<V3> = Vec::new();
            for k in 0..4000 {
                // inside and up to two grid sizes outside; every tenth point on a face
                let mut p = [0.0; 3];
                for d in 0..3 {
                    p[d] = g.origin[d] + (next() * 5.0 - 2.0) * size[d];
                    if k % 10 == d {
                        p[d] = g.origin[d] + [-0.625, -0.6249999, 0.0, size[d] - 1.25][k % 4];
                    }
                }
                pts.push(p);
            }
            pts.push([1e300, -1e300, 0.0]);
            pts.push([-1e15, 1e15, 1e15]);
            let mut out = Vec::new();
            let id = Transform {
                r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                t: [0.0; 3],
            };
            g.moved_dists(&id, &pts, 1, &mut out);
            assert_eq!(out.len(), pts.len());
            for (p, &d) in pts.iter().zip(&out) {
                assert_eq!(g.lookup(p), g.lookup_tested(p), "trial {trial} {p:?}");
                assert_eq!(d, g.lookup_tested(p).0, "trial {trial} {p:?}");
            }
            // the form without AVX2, and every third point
            let mut plain = Vec::new();
            g.moved_dists_body(&id, &pts, 1, &mut plain);
            assert_eq!(out, plain, "trial {trial}");
            g.moved_dists(&id, &pts, 3, &mut out);
            g.moved_dists_body(&id, &pts, 3, &mut plain);
            assert_eq!(out, plain, "trial {trial}");
            assert_eq!(out.len(), pts.len().div_ceil(3));
            // the last cells of the grid, which a read of four bytes would pass
            let h = 1.25;
            let far: Vec<V3> = (0..6)
                .map(|k| {
                    [
                        g.origin[0] + (g.nx - 1) as f64 * h,
                        g.origin[1] + (g.ny - 1) as f64 * h,
                        g.origin[2] + (g.nz - 1 - k) as f64 * h,
                    ]
                })
                .collect();
            g.moved_dists(&id, &far, 1, &mut out);
            assert_eq!(out, vec![FAR; 6], "trial {trial}");
        }
    }

    #[test]
    fn the_grid_is_the_same_four_cells_at_a_time() {
        // random compact chains of 5 to 400 residues, and the two grids of the search
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        for trial in 0..40 {
            let n = 5 + (trial * 37) % 400;
            let mut ca: Vec<V3> = vec![[next() * 3.0, next() * 3.0, next() * 3.0]];
            for _ in 1..n {
                let l = ca[ca.len() - 1];
                let (th, ph) = (
                    next() * std::f64::consts::PI,
                    next() * 2.0 * std::f64::consts::PI,
                );
                ca.push([
                    0.92 * l[0] + 3.8 * th.sin() * ph.cos(),
                    0.92 * l[1] + 3.8 * th.sin() * ph.sin(),
                    0.92 * l[2] + 3.8 * th.cos(),
                ]);
            }
            for (h, rmax) in [(1.25, 7.5), (1.0, 8.0)] {
                let a = DistGrid::build_with(&ca, h, rmax, false);
                let b = DistGrid::build(&ca, h, rmax);
                assert_eq!((a.nx, a.ny, a.nz), (b.nx, b.ny, b.nz));
                assert!(a.dist == b.dist && a.nearest == b.nearest, "trial {trial}");
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_grid_build() {
        // cargo test --release grid::tests::bench_grid_build -- --ignored --nocapture
        let ca: Vec<V3> = (0..160)
            .map(|i| {
                let t = i as f64 * 0.31;
                [
                    14.0 * t.cos() + (i % 7) as f64,
                    12.0 * t.sin(),
                    0.9 * i as f64 - 60.0,
                ]
            })
            .collect();
        for simd in [false, true, false, true] {
            let t = std::time::Instant::now();
            let mut cells = 0;
            for _ in 0..300 {
                cells += DistGrid::build_with(&ca, 1.25, 7.5, simd).dist.len();
            }
            eprintln!(
                "simd {simd}: {:.3} ms a grid ({} cells)",
                t.elapsed().as_secs_f64() * 1e3 / 300.0,
                cells / 300
            );
        }
    }

    #[test]
    fn grid_lookup_is_close_to_brute_force() {
        let ca: Vec<V3> = (0..50)
            .map(|i| {
                let t = i as f64 * 0.5;
                [10.0 * t.cos(), 10.0 * t.sin(), 1.5 * i as f64]
            })
            .collect();
        let g = DistGrid::build(&ca, 1.0, 8.0);
        for k in 0..200 {
            let x = [
                ((k * 37) % 23) as f64 - 11.0,
                ((k * 53) % 21) as f64 - 10.0,
                (k % 70) as f64,
            ];
            let (d, _) = brute_nearest(&ca, &x);
            let (q, _) = g.lookup(&x);
            if d < 7.0 {
                assert!(q != FAR);
                assert!(((q as f64) / 10.0 - d).abs() < 0.9, "d={d} q={q}");
            }
        }
    }
}
