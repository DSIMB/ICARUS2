//! Seed superpositions from aligned fragment pairs (AFPs).
//!
//! Two 8-residue fragments form an AFP when their intra-fragment C-alpha
//! distance matrices agree (dRMS below a tolerance), which is invariant to
//! rigid motion and needs no superposition. AFPs on the same diagonal are
//! merged into gapless blocks; each block yields one candidate transform.

use crate::geom::{superpose, Transform, V3};
use crate::prep::{FRAG, FRAG_D};

#[derive(Debug, Clone, Copy)]
pub struct Block {
    pub qi: u32,
    pub tj: u32,
    pub len: u32,
}

/// Distances used for the quick rejection test (long-range pairs of the fragment).
/// Packed indices of pairs (0,7), (0,4), (3,7), (2,6).
const QUICK: [usize; 4] = [6, 3, 21, 16];

#[inline]
fn quick_reject(a: &[f32; FRAG_D], b: &[f32; FRAG_D], tol: f32) -> bool {
    QUICK.iter().any(|&k| (a[k] - b[k]).abs() > tol)
}

#[inline]
fn drms2(a: &[f32; FRAG_D], b: &[f32; FRAG_D]) -> f32 {
    let mut s = 0.0f32;
    for k in 0..FRAG_D {
        let d = a[k] - b[k];
        s += d * d;
    }
    s / FRAG_D as f32
}

/// The target windows whose fragment matches the query window `i` (`a`: its distances): for
/// each, (diagonal j - i, i) into `afps`, by rising j. `quick`: the four distances of the quick
/// test of every target window, one array per distance.
#[inline]
fn matches_of(
    i: usize,
    a: &[f32; FRAG_D],
    tf: &[[f32; FRAG_D]],
    quick: &[Vec<f32>; 4],
    (quick_tol, tol2): (f32, f32),
    afps: &mut Vec<(i32, u32)>,
) {
    #[cfg(target_arch = "x86_64")]
    if crate::dp::has_avx() {
        // (checked: the processor has AVX)
        return unsafe { matches_of_avx(i, a, tf, quick, (quick_tol, tol2), afps) };
    }
    matches_from(0, i, a, tf, (quick_tol, tol2), afps)
}

/// `matches_of` for the target windows from `j0` on, one at a time.
#[inline]
fn matches_from(
    j0: usize,
    i: usize,
    a: &[f32; FRAG_D],
    tf: &[[f32; FRAG_D]],
    (quick_tol, tol2): (f32, f32),
    afps: &mut Vec<(i32, u32)>,
) {
    for (j, b) in tf.iter().enumerate().skip(j0) {
        if quick_reject(a, b, quick_tol) {
            continue;
        }
        if drms2(a, b) <= tol2 {
            afps.push((j as i32 - i as i32, i as u32));
        }
    }
}

/// `matches_of`, the quick test for eight target windows at a time: a window is rejected when
/// one of its four distances differs from the query window's by more than the tolerance (the
/// same differences and comparisons as `quick_reject`); the others go to the full test, in
/// order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn matches_of_avx(
    i: usize,
    a: &[f32; FRAG_D],
    tf: &[[f32; FRAG_D]],
    quick: &[Vec<f32>; 4],
    (quick_tol, tol2): (f32, f32),
    afps: &mut Vec<(i32, u32)>,
) {
    use std::arch::x86_64::*;
    let n = tf.len();
    assert!(quick.iter().all(|q| q.len() >= n));
    let magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let tol = _mm256_set1_ps(quick_tol);
    let av = [
        _mm256_set1_ps(a[QUICK[0]]),
        _mm256_set1_ps(a[QUICK[1]]),
        _mm256_set1_ps(a[QUICK[2]]),
        _mm256_set1_ps(a[QUICK[3]]),
    ];
    let mut j = 0;
    while j + 8 <= n {
        let mut out = _mm256_setzero_ps();
        for k in 0..4 {
            let d = _mm256_sub_ps(av[k], _mm256_loadu_ps(quick[k].as_ptr().add(j)));
            out = _mm256_or_ps(
                out,
                _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_and_ps(d, magnitude), tol),
            );
        }
        let mut pass = !(_mm256_movemask_ps(out) as u32) & 0xFF;
        while pass != 0 {
            let jj = j + pass.trailing_zeros() as usize;
            pass &= pass - 1;
            if drms2(a, &tf[jj]) <= tol2 {
                afps.push((jj as i32 - i as i32, i as u32));
            }
        }
        j += 8;
    }
    matches_from(j, i, a, tf, (quick_tol, tol2), afps)
}

/// Find gapless blocks of similar local structure between query and target.
pub fn find_blocks(
    qf: &[[f32; FRAG_D]],
    tf: &[[f32; FRAG_D]],
    q_stride: usize,
    tol: f32,
) -> Vec<Block> {
    let tol2 = tol * tol;
    let quick_tol = 3.0 * tol;
    let mut afps: Vec<(i32, u32)> = Vec::new(); // (diagonal j - i, i)
    let stride = q_stride.max(1);
    // the four distances of the quick test of every target window, side by side
    let quick: [Vec<f32>; 4] = std::array::from_fn(|k| tf.iter().map(|b| b[QUICK[k]]).collect());
    for i in (0..qf.len()).step_by(stride) {
        matches_of(i, &qf[i], tf, &quick, (quick_tol, tol2), &mut afps);
    }
    afps.sort_unstable();
    let mut blocks = Vec::new();
    let mut k = 0;
    while k < afps.len() {
        let (diag, i0) = afps[k];
        let mut last = i0;
        let mut k2 = k + 1;
        while k2 < afps.len() && afps[k2].0 == diag && afps[k2].1 <= last + stride as u32 {
            last = afps[k2].1;
            k2 += 1;
        }
        let len = last - i0 + FRAG as u32;
        blocks.push(Block {
            qi: i0,
            tj: (i0 as i32 + diag) as u32,
            len,
        });
        k = k2;
    }
    blocks
}

/// Keep at most `max` blocks, longest first, with a quota per query region so
/// that every part of the query keeps some seeds.
pub fn select_blocks(mut blocks: Vec<Block>, qlen: usize, max: usize) -> Vec<Block> {
    if blocks.len() <= max {
        return blocks;
    }
    blocks.sort_unstable_by(|a, b| b.len.cmp(&a.len).then(a.qi.cmp(&b.qi)));
    let bin = 10usize;
    let nbins = qlen / bin + 1;
    let quota = ((max * 2) / nbins).max(8);
    let mut count = vec![0usize; nbins];
    let mut out = Vec::with_capacity(max);
    for b in blocks {
        let c = &mut count[b.qi as usize / bin];
        if *c < quota {
            *c += 1;
            out.push(b);
            if out.len() >= max {
                break;
            }
        }
    }
    out
}

/// Superposition of the block residues (query onto target).
pub fn block_transform(q: &[V3], t: &[V3], b: &Block) -> Transform {
    let (qi, tj, l) = (b.qi as usize, b.tj as usize, b.len as usize);
    superpose(&q[qi..qi + l], &t[tj..tj + l], None).0
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_quick_test_is_the_same_eight_windows_at_a_time() {
        use super::*;
        // fragments of chains that wander and of a chain against itself (many matches):
        // the matches found eight target windows at a time are those found one at a time
        for (trial, (m, n)) in [(40, 57), (90, 8), (8, 90), (130, 131), (64, 64), (33, 9)]
            .into_iter()
            .enumerate()
        {
            let (x, y) = crate::dp::tests_support::chains(m, n, 77 + trial as u64);
            let (qf, mut tf) = (
                crate::prep::fragment_signatures(&x),
                crate::prep::fragment_signatures(&y),
            );
            if trial % 2 == 1 {
                tf = qf.clone();
            }
            let quick: [Vec<f32>; 4] =
                std::array::from_fn(|k| tf.iter().map(|b| b[QUICK[k]]).collect());
            for tol in [0.5f32, 1.0, 2.5] {
                let (mut got, mut want) = (Vec::new(), Vec::new());
                for (i, a) in qf.iter().enumerate() {
                    matches_of(i, a, &tf, &quick, (3.0 * tol, tol * tol), &mut got);
                    matches_from(0, i, a, &tf, (3.0 * tol, tol * tol), &mut want);
                }
                assert_eq!(got, want, "trial {trial}, tolerance {tol}");
                if trial % 2 == 1 {
                    assert!(got.len() >= qf.len());
                }
            }
        }
    }

    #[test]
    fn quick_indices_are_long_range_pairs() {
        // packed index of pair (a,b), a<b, in an 8-residue fragment
        let idx =
            |a: usize, b: usize| (0..a).map(|k| super::FRAG - 1 - k).sum::<usize>() + (b - a - 1);
        assert_eq!(super::QUICK, [idx(0, 7), idx(0, 4), idx(3, 7), idx(2, 6)]);
        assert_eq!(idx(6, 7), super::FRAG_D - 1);
    }
}
