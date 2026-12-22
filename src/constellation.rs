//! Constellation hashing: the fingerprint and the score of ICARUS's prefilter (`icarus prefilter`, `icarus search
//! --fast` and its default level).
//!
//! An idea from music retrieval (Shazam, Wang 2003: pairs of spectrogram peaks are hashed, and a song is found by
//! the time offset on which its matching hashes agree), carried over to protein structures:
//! - the landmarks are the contacts where two segments of the chain come closest: local minima of the C-alpha
//!   distance map (j - i >= 6, d < 9 A, smaller than its 8 neighbours);
//! - a hash is a pair of landmarks close in space (each landmark with its F nearest, midpoints within 18 A): four
//!   residues, two contacts. Its key holds the secondary structure of the four residues, six distances (in
//!   classes), the order of the four along the chain, their chirality, the two sequence separations (in classes)
//!   and the two chain-direction cosines (in classes). No exact separation: an insertion does not change the key;
//! - in addition, intrinsic per-residue local backbone/sequence diagonal keys (marked by `DIAG_KEY_BIT`,
//!   weighted by `diag_weight = 0.42`) capture local geometric and sequence signal;
//! - a model is scored by the hits of the query's hashes on its own, voted in the plane of the offsets
//!   (i' - i, j' - j) of the anchor contact, in bins of 8 residues: two segments matched with a different insertion
//!   between them still give one peak, where a single diagonal (BLAST, Foldseek) splits them. A bin weighs the IDF
//!   of its distinct keys; the score combines the two tallest non-overlapping 3 x 3 blocks (centres >= 3 bins apart)
//!   after subtracting a clutter floor `b_bg = 0.5 * (w_2 + w_3)` estimated from the 3rd and 4th blocks
//!   (`max(w_0 - clutter_alpha * b_bg, 0.01 * w_0) + max(w_1 - b_bg, 0)`).
//!
//! Parameters were calibrated on development half A of the AlphaFold benchmark and evaluated once on half B;
//! single-precision arithmetic is used throughout for deterministic cross-platform scoring.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Bit 31 marks intrinsic local backbone/sequence diagonal keys (`(i, i)` anchors), disjoint from
/// two-landmark constellation keys (`< 2^30`).
pub const DIAG_KEY_BIT: u32 = 0x8000_0000;

/// The settings of the hashes and of the vote.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Params {
    /// Smallest sequence separation of a contact landmark.
    pub min_separation: u32,
    /// Largest C-alpha distance of a contact landmark (A).
    pub contact_max: f32,
    /// Largest distance between the midpoints of two landmarks hashed together (A).
    pub radius: f64,
    /// Each landmark of a database model is hashed with this many nearest landmarks.
    pub fanout: u32,
    /// Each landmark of a query is hashed with this many nearest landmarks.
    pub query_fanout: u32,
    /// Class edges of the two contact distances (A).
    pub contact_edges: [f32; 2],
    /// Class edges of the four cross distances (A).
    pub cross_edges: [f32; 3],
    /// Class edges of the two sequence separations.
    pub separation_edges: [i64; 2],
    /// Volume (A^3) beyond which the four residues have a handedness.
    pub chirality: f64,
    /// Class edges of the two chain-direction cosines.
    pub direction_edges: [f64; 2],
    /// Width of the offset bins of the vote (residues).
    pub offset_bin: i32,
    /// Posting lists longer than this share of the database are neither stored nor read (keys too common to tell
    /// models apart).
    pub common_share: f64,
    /// Relative IDF weight of intrinsic diagonal keys (`DIAG_KEY_BIT`) vs two-contact constellation keys.
    pub diag_weight: f32,
    /// Empirical clutter floor weight subtracted from the primary offset block using blocks 3 and 4.
    pub clutter_alpha: f32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            min_separation: 6,
            contact_max: 9.0,
            radius: 18.0,
            fanout: 22,
            query_fanout: 32,
            contact_edges: [5.5, 7.0],
            cross_edges: [6.5, 10.0, 13.5],
            separation_edges: [8, 31],
            chirality: 2.0,
            direction_edges: [-0.5, 0.5],
            offset_bin: 8,
            common_share: 0.025,
            diag_weight: 0.42,
            clutter_alpha: 0.75,
        }
    }
}

impl Params {
    /// The longest posting list stored and read in a database of `models` models.
    pub fn max_postings(&self, models: u64) -> u64 {
        (self.common_share * models as f64).round() as u64
    }
}

/// One hash of a structure: its key and its anchor contact (i, j), 0-based residue positions, i < j.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hash {
    pub key: u32,
    pub i: u16,
    pub j: u16,
}

/// Secondary structure in three states from DSSP letters: helix (H, G, I) 0, strand (E, B) 1, other 2.
pub fn sse3(ss: impl IntoIterator<Item = char>) -> Vec<u8> {
    ss.into_iter()
        .map(|c| match c {
            'H' | 'G' | 'I' => 0,
            'E' | 'B' => 1,
            _ => 2,
        })
        .collect()
}

/// Longest chain the hashes handle (anchors are stored on 16 bits).
pub const MAX_RESIDUES: usize = u16::MAX as usize;

/// Reusable buffers of `hashes`.
#[derive(Default)]
pub struct HashWork {
    rows: [Vec<f32>; 3],
    li: Vec<u32>,
    lj: Vec<u32>,
    mid: Vec<[f32; 3]>,
    cand: Vec<(f32, u32)>,
    cell: Vec<u32>,
    cell_start: Vec<u32>,
    by_cell: Vec<u32>,
    dir: Vec<[f32; 3]>,
    dir_len: Vec<f32>,
    pk: Vec<u64>,
}

#[inline]
fn dist(x: &[[f32; 3]], a: usize, b: usize) -> f32 {
    let dx = x[a][0] - x[b][0];
    let dy = x[a][1] - x[b][1];
    let dz = x[a][2] - x[b][2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Number of edges at or below `x` (the class of `x`).
#[inline]
fn class_f(x: f64, edges: &[f32]) -> u32 {
    edges.iter().filter(|&&e| x >= e as f64).count() as u32
}

#[inline]
fn class_d(x: f64, edges: &[f64]) -> u32 {
    edges.iter().filter(|&&e| x >= e).count() as u32
}

#[inline]
fn class_i(x: i64, edges: &[i64]) -> u32 {
    edges.iter().filter(|&&e| x >= e).count() as u32
}

/// The chain direction at every residue (C-alpha of the next residue minus the previous one) and its length.
fn directions(x: &[[f32; 3]], dir: &mut Vec<[f32; 3]>, len: &mut Vec<f32>) {
    let n = x.len();
    dir.clear();
    len.clear();
    for p in 0..n {
        let (a0, a1) = (p.saturating_sub(1), (p + 1).min(n - 1));
        let u = [
            x[a1][0] - x[a0][0],
            x[a1][1] - x[a0][1],
            x[a1][2] - x[a0][2],
        ];
        len.push((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());
        dir.push(u);
    }
}

/// Cosine of the chain directions at residues p and q (`directions`).
#[inline]
fn cos_dir(dir: &[[f32; 3]], len: &[f32], p: usize, q: usize) -> f64 {
    let (u, v) = (dir[p], dir[q]);
    let nu = len[p] * len[q];
    if nu == 0.0 {
        return 0.0;
    }
    ((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / nu) as f64
}

/// The key of the pair of contacts (p0, p1), (p2, p3), p0 <= p2.
#[allow(clippy::too_many_arguments)]
fn key_of(
    x: &[[f32; 3]],
    s3: &[u8],
    dir: (&[[f32; 3]], &[f32]),
    p: &Params,
    p0: usize,
    p1: usize,
    p2: usize,
    p3: usize,
) -> u32 {
    let s = ((s3[p0] as u32 * 3 + s3[p1] as u32) * 3 + s3[p2] as u32) * 3 + s3[p3] as u32;
    let c0 = u32::from(p0 == p2);
    let c1 = match p1.cmp(&p2) {
        Ordering::Less => 0,
        Ordering::Equal => 1,
        Ordering::Greater => 2,
    };
    let c2 = match p1.cmp(&p3) {
        Ordering::Less => 0,
        Ordering::Equal => 1,
        Ordering::Greater => 2,
    };
    let pat = c0 * 9 + c1 * 3 + c2;
    let mut ch = 1;
    if p0 != p2 && p1 != p2 && p1 != p3 && p0 != p3 {
        let (ux, uy, uz) = (
            x[p1][0] - x[p0][0],
            x[p1][1] - x[p0][1],
            x[p1][2] - x[p0][2],
        );
        let (vx, vy, vz) = (
            x[p2][0] - x[p0][0],
            x[p2][1] - x[p0][1],
            x[p2][2] - x[p0][2],
        );
        let (wx, wy, wz) = (
            x[p3][0] - x[p0][0],
            x[p3][1] - x[p0][1],
            x[p3][2] - x[p0][2],
        );
        let vol32 = ux * (vy * wz - vz * wy) - uy * (vx * wz - vz * wx) + uz * (vx * wy - vy * wx);
        let vol = vol32 as f64 / 6.0;
        if vol > p.chirality {
            ch = 2;
        } else if vol < -p.chirality {
            ch = 0;
        }
    }
    let d = [
        dist(x, p0, p1),
        dist(x, p2, p3),
        dist(x, p0, p2),
        dist(x, p1, p3),
        dist(x, p0, p3),
        dist(x, p1, p2),
    ];
    let na = p.contact_edges.len() as u32 + 1;
    let nx = p.cross_edges.len() as u32 + 1;
    let ns = p.separation_edges.len() as u32 + 1;
    let no = p.direction_edges.len() as u32 + 1;
    let sa = class_i(p1 as i64 - p0 as i64, &p.separation_edges);
    let sb = class_i(p3 as i64 - p2 as i64, &p.separation_edges);
    let mut key = s;
    key = key * na + class_f(d[0] as f64, &p.contact_edges);
    key = key * na + class_f(d[1] as f64, &p.contact_edges);
    for &dk in &d[2..6] {
        key = key * nx + class_f(dk as f64, &p.cross_edges);
    }
    key = key * 18 + pat;
    key = key * 3 + ch;
    key = key * ns + sa;
    key = key * ns + sb;
    key = key * no + class_d(cos_dir(dir.0, dir.1, p0, p1), &p.direction_edges);
    key = key * no + class_d(cos_dir(dir.0, dir.1, p2, p3), &p.direction_edges);
    key
}

/// The hashes of a structure (C-alpha in single precision, secondary structure in three states, `sse3`), each
/// landmark paired with its `fanout` nearest; appended to `out` in the order of the pairs (lower landmark, then
/// upper). Panics if the chain is longer than `MAX_RESIDUES` (checked by callers).
pub fn hashes(
    x: &[[f32; 3]],
    s3: &[u8],
    p: &Params,
    fanout: usize,
    out: &mut Vec<Hash>,
    w: &mut HashWork,
) {
    let n = x.len();
    assert!(n <= MAX_RESIDUES && s3.len() == n);
    let minsep = p.min_separation as usize;
    let dmax = p.contact_max;
    // landmarks: local minima of the distance map among their 8 neighbours (exact ties broken towards the
    // earlier cell); the map is computed three rows at a time, from the columns a landmark test reads
    w.li.clear();
    w.lj.clear();
    let first = |r: usize| (r + minsep).saturating_sub(2);
    // (only the columns a test reads are written: no clearing)
    let fill = |row: &mut Vec<f32>, r: usize| {
        row.resize(n, 0.0);
        for c in first(r)..n {
            row[c] = if c == r { 0.0 } else { dist(x, r, c) };
        }
    };
    if n > minsep {
        let [r0, r1, r2] = &mut w.rows;
        let (mut prev, mut cur, mut next) = (r0, r1, r2);
        fill(cur, 0);
        if n > 1 {
            fill(next, 1);
        }
        for i in 0..n {
            if i + minsep >= n {
                break;
            }
            for j in i + minsep..n {
                let d = cur[j];
                if d >= dmax {
                    continue;
                }
                let mut ok = true;
                'nb: for di in -1i64..=1 {
                    let ii = i as i64 + di;
                    if ii < 0 || ii >= n as i64 {
                        continue;
                    }
                    let row: &Vec<f32> = match di {
                        -1 => prev,
                        0 => cur,
                        _ => next,
                    };
                    for dj in -1i64..=1 {
                        if di == 0 && dj == 0 {
                            continue;
                        }
                        let jj = j as i64 + dj;
                        if jj < 0 || jj >= n as i64 {
                            continue;
                        }
                        let v = row[jj as usize];
                        if v < d || (v == d && (di < 0 || (di == 0 && dj < 0))) {
                            ok = false;
                            break 'nb;
                        }
                    }
                }
                if ok {
                    w.li.push(i as u32);
                    w.lj.push(j as u32);
                }
            }
            // rotate: prev <- cur <- next <- row i + 2
            std::mem::swap(&mut prev, &mut cur);
            std::mem::swap(&mut cur, &mut next);
            if i + 2 < n {
                fill(next, i + 2);
            }
        }
    }
    let l = w.li.len();
    if l < 2 {
        return;
    }
    w.mid.clear();
    for a in 0..l {
        let (u, v) = (w.li[a] as usize, w.lj[a] as usize);
        w.mid.push([
            (x[u][0] + x[v][0]) * 0.5,
            (x[u][1] + x[v][1]) * 0.5,
            (x[u][2] + x[v][2]) * 0.5,
        ]);
    }
    // each landmark's `fanout` nearest landmarks within the radius, not its next point on the same ridge: the
    // `fanout` smallest by (squared distance, number), which is what the prototype's insertion kept (a later equal
    // distance never displaced an earlier one). Candidates come from a grid of cells as wide as the radius.
    let f = fanout;
    let r2 = p.radius * p.radius;
    let rr = p.radius as f32;
    let mut lo = [f32::INFINITY; 3];
    for m in &w.mid {
        for c in 0..3 {
            lo[c] = lo[c].min(m[c]);
        }
    }
    let cell_of = |m: &[f32; 3]| -> [usize; 3] {
        [
            ((m[0] - lo[0]) / rr) as usize,
            ((m[1] - lo[1]) / rr) as usize,
            ((m[2] - lo[2]) / rr) as usize,
        ]
    };
    let mut dims = [1usize; 3];
    for m in &w.mid {
        let c = cell_of(m);
        for k in 0..3 {
            dims[k] = dims[k].max(c[k] + 1);
        }
    }
    let ncell = dims[0] * dims[1] * dims[2];
    let id = |c: [usize; 3]| (c[0] * dims[1] + c[1]) * dims[2] + c[2];
    w.cell.clear();
    w.cell.extend(w.mid.iter().map(|m| id(cell_of(m)) as u32));
    w.cell_start.clear();
    w.cell_start.resize(ncell + 1, 0);
    for &c in &w.cell {
        w.cell_start[c as usize + 1] += 1;
    }
    for c in 0..ncell {
        w.cell_start[c + 1] += w.cell_start[c];
    }
    w.by_cell.clear();
    w.by_cell.resize(l, 0);
    {
        let mut at: Vec<u32> = w.cell_start[..ncell].to_vec();
        for (a, &c) in w.cell.iter().enumerate() {
            w.by_cell[at[c as usize] as usize] = a as u32;
            at[c as usize] += 1;
        }
    }
    w.pk.clear();
    for a in 0..l {
        w.cand.clear();
        let (ia, ja, ma) = (w.li[a] as i64, w.lj[a] as i64, w.mid[a]);
        let ca = cell_of(&ma);
        for x0 in ca[0].saturating_sub(1)..(ca[0] + 2).min(dims[0]) {
            for y0 in ca[1].saturating_sub(1)..(ca[1] + 2).min(dims[1]) {
                for z0 in ca[2].saturating_sub(1)..(ca[2] + 2).min(dims[2]) {
                    let c = id([x0, y0, z0]);
                    for &b in &w.by_cell[w.cell_start[c] as usize..w.cell_start[c + 1] as usize] {
                        let b = b as usize;
                        if b == a {
                            continue;
                        }
                        if (ia - w.li[b] as i64).abs() <= 2 && (ja - w.lj[b] as i64).abs() <= 2 {
                            continue;
                        }
                        let mb = w.mid[b];
                        let dx = ma[0] - mb[0];
                        let dy = ma[1] - mb[1];
                        let dz = ma[2] - mb[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 as f64 >= r2 {
                            continue;
                        }
                        w.cand.push((d2, b as u32));
                    }
                }
            }
        }
        let by = |x: &(f32, u32), y: &(f32, u32)| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1));
        if w.cand.len() > f {
            w.cand.select_nth_unstable_by(f - 1, by);
            w.cand.truncate(f);
        }
        for &(_, b) in &w.cand {
            let b = b as u64;
            let (lo, hi) = if (a as u64) < b {
                (a as u64, b)
            } else {
                (b, a as u64)
            };
            w.pk.push(lo * l as u64 + hi);
        }
    }
    w.pk.sort_unstable();
    w.pk.dedup();
    directions(x, &mut w.dir, &mut w.dir_len);
    for &h in &w.pk {
        let (a, b) = ((h / l as u64) as usize, (h % l as u64) as usize);
        let (p0, p1, p2, p3) = (
            w.li[a] as usize,
            w.lj[a] as usize,
            w.li[b] as usize,
            w.lj[b] as usize,
        );
        out.push(Hash {
            key: key_of(x, s3, (&w.dir, &w.dir_len), p, p0, p1, p2, p3),
            i: p0 as u16,
            j: p1 as u16,
        });
    }
}

/// Balanced 9-class evolutionary amino-acid alphabet (`0..9`) for buried SSE core-face matching.
#[inline]
fn aa9(b: u8) -> u32 {
    match b.to_ascii_uppercase() {
        b'L' | b'I' | b'V' | b'M' => 0,
        b'F' | b'Y' | b'W' => 1,
        b'A' | b'G' => 2,
        b'S' | b'T' => 3,
        b'D' | b'E' => 4,
        b'N' | b'Q' => 5,
        b'K' | b'R' | b'H' => 6,
        b'P' => 7,
        _ => 8,
    }
}

/// Coarse 8-class physicochemical amino-acid alphabet (`LVIM` unified for remote strand/turn homology).
#[inline]
fn aa8(b: u8) -> u32 {
    match b.to_ascii_uppercase() {
        b'L' | b'V' | b'I' | b'M' => 0,
        b'F' | b'Y' | b'W' => 1,
        b'A' | b'G' => 2,
        b'S' | b'T' => 3,
        b'P' => 4,
        b'D' | b'N' => 5,
        b'E' | b'Q' => 6,
        _ => 7,
    }
}

/// Intrinsic local C-alpha differential geometry + buried core-face amino-acid diagonal hashes (`(i, i)` anchors).
/// Uses a compact collision-free `< 4.9M` key space (avoiding singleton dictionary bloat) and optional stride-2
/// target indexing on chains `>= 64` aa (every alignment register `d = tj - qi` hits even `tj` every 2 residues
/// because queries emit at stride 1).
pub fn diag_hashes_side(
    x: &[[f32; 3]],
    s3: &[u8],
    seq: &[u8],
    target_side: bool,
    out: &mut Vec<Hash>,
) {
    let n = x.len();
    if seq.len() != n || s3.len() != n {
        return;
    }
    if n >= 9 {
        let stride2 = target_side && n >= 64;
        for i in 4..(n - 4) {
            if stride2 && (i & 1) != 0 {
                continue;
            }
            let u = [
                x[i - 3][0] - x[i - 4][0],
                x[i - 3][1] - x[i - 4][1],
                x[i - 3][2] - x[i - 4][2],
            ];
            let v = [
                x[i + 1][0] - x[i - 3][0],
                x[i + 1][1] - x[i - 3][1],
                x[i + 1][2] - x[i - 3][2],
            ];
            let wv = [
                x[i + 4][0] - x[i + 1][0],
                x[i + 4][1] - x[i + 1][1],
                x[i + 4][2] - x[i + 1][2],
            ];
            let vol = (u[0] * (v[1] * wv[2] - v[2] * wv[1]) - u[1] * (v[0] * wv[2] - v[2] * wv[0])
                + u[2] * (v[0] * wv[1] - v[1] * wv[0])) as f64
                / 6.0;
            let ch = if vol > 4.0 {
                2
            } else if vol < -4.0 {
                0
            } else {
                1
            };
            let ss = s3[i].min(2) as u32;
            // Key 1 (0x8000_0000 .. +3,188,646): buried SSE core-face 4-mer (amphipathic heptad ridge
            // i-4, i-1, i, i+3 on helices; alternating pleat face i-3, i-1, i+1, i+3 on strands/coils)
            // paired with 486-state 9-residue 3D backbone geometry.
            let w_core = if ss == 0 {
                ((aa9(seq[i - 4]) * 9 + aa9(seq[i - 1])) * 9 + aa9(seq[i])) * 9 + aa9(seq[i + 3])
            } else {
                ((aa9(seq[i - 3]) * 9 + aa9(seq[i - 1])) * 9 + aa9(seq[i + 1])) * 9
                    + aa9(seq[i + 3])
            };
            let d44 = dist(x, i - 4, i + 4) as f64;
            let d_l = dist(x, i - 3, i + 1) as f64;
            let d_r = dist(x, i - 1, i + 3) as f64;
            let g_core = (((ss * 6 + class_f(d44, &[9.5, 12.0, 14.5, 18.0, 22.0])) * 3
                + class_f(d_l, &[6.8, 10.2]))
                * 3
                + class_f(d_r, &[6.8, 10.2]))
                * 3
                + ch;
            out.push(Hash {
                key: DIAG_KEY_BIT | (w_core * 486 + g_core),
                i: i as u16,
                j: i as u16,
            });
            // Key 2 (0x8040_0000 .. +884,736): contiguous 5-mer active-site/loop motif + 27-state geometry.
            let w_mot = (((aa8(seq[i - 2]) * 8 + aa8(seq[i - 1])) * 8 + aa8(seq[i])) * 8
                + aa8(seq[i + 1]))
                * 8
                + aa8(seq[i + 2]);
            let d33 = dist(x, i - 3, i + 3) as f64;
            let g_mot = (ss * 3 + class_f(d33, &[8.2, 11.2])) * 3 + ch;
            out.push(Hash {
                key: 0x8040_0000 | (w_mot * 27 + g_mot),
                i: i as u16,
                j: i as u16,
            });
        }
    } else if n >= 3 {
        for i in 1..(n - 1) {
            let a0 = crate::verify::aa_code(seq[i - 1]) as u32;
            let a1 = crate::verify::aa_code(seq[i]) as u32;
            let a2 = crate::verify::aa_code(seq[i + 1]) as u32;
            let w3 = (a0 * 21 + a1) * 21 + a2;
            let ss3 =
                (s3[i - 1].min(2) as u32 * 3 + s3[i].min(2) as u32) * 3 + s3[i + 1].min(2) as u32;
            let d11 = dist(x, i - 1, i + 1) as f64;
            let g3 = ss3 * 3 + class_f(d11, &[5.8, 6.6]);
            out.push(Hash {
                key: 0x8050_0000 | (w3 * 81 + g3),
                i: i as u16,
                j: i as u16,
            });
        }
    }
}

pub fn diag_hashes(x: &[[f32; 3]], s3: &[u8], seq: &[u8], out: &mut Vec<Hash>) {
    diag_hashes_side(x, s3, seq, false, out);
}

/// Full Stage-1 hash extraction: two-contact constellation hashes plus (when `p.diag_weight > 0`)
/// intrinsic diagonal backbone/sequence hashes.
pub fn hashes_with_seq(
    x: &[[f32; 3]],
    s3: &[u8],
    seq: &[u8],
    p: &Params,
    fanout: usize,
    out: &mut Vec<Hash>,
    w: &mut HashWork,
) {
    hashes(x, s3, p, fanout, out, w);
    if p.diag_weight > 0.0 {
        diag_hashes_side(x, s3, seq, fanout < p.query_fanout as usize, out);
    }
}

/// Maximum models per index slice (14 bits in `Posting`: `16,384` models).
pub const SLICE_MODELS: u32 = 1 << 14;
/// Maximum stored anchor bin coordinate in `Posting` (9 bits: `0..511`, covering `0..4,088` residues at `bin = 8`).
pub const POST_COORD_MAX: u16 = (1 << 9) - 1;

/// One 4-byte posting of the index: `[model: 14 | ib: 9 | jb: 9]`.
/// Natural `u32` order sorts by `(model, ib, jb)` ascending.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct Posting(pub u32);

impl Posting {
    #[inline]
    pub fn new(model: u32, ib: u16, jb: u16) -> Self {
        debug_assert!(model < SLICE_MODELS);
        Posting(
            (model << 18)
                | ((ib.min(POST_COORD_MAX) as u32) << 9)
                | (jb.min(POST_COORD_MAX) as u32),
        )
    }

    #[inline]
    pub fn from_anchor(model: u32, i: u16, j: u16, bin: i32) -> Self {
        let b = bin.max(1);
        let ib = ((i as i32).div_euclid(b) as u16).min(POST_COORD_MAX);
        let jb = ((j as i32).div_euclid(b) as u16).min(POST_COORD_MAX);
        Self::new(model, ib, jb)
    }

    #[inline]
    pub fn model(self) -> u32 {
        self.0 >> 18
    }

    #[inline]
    pub fn ib(self) -> u16 {
        ((self.0 >> 9) & 0x1ff) as u16
    }

    #[inline]
    pub fn jb(self) -> u16 {
        (self.0 & 0x1ff) as u16
    }
}

/// The query side of a search: its distinct keys found in the index (ascending), their IDF, and the anchors of
/// each key.
#[derive(Default, Clone)]
pub struct Query {
    pub keys: Vec<u32>,
    pub idf: Vec<f32>,
    /// `anchors[starts[k]..starts[k + 1]]` are the anchors of key k.
    pub starts: Vec<u32>,
    pub anchors: Vec<(u16, u16)>,
    /// Hashes of the query (all, before the lookup).
    pub hashes: usize,
}

impl Query {
    /// From the query's hashes: the keys `idf_of` knows (it gives the IDF of a stored key, None for a key the
    /// index does not hold).
    pub fn new(mut hs: Vec<Hash>, idf_of: impl Fn(u32) -> Option<f32>) -> Query {
        let n = hs.len();
        hs.sort_by_key(|h| h.key);
        let mut q = Query {
            hashes: n,
            ..Default::default()
        };
        q.starts.push(0);
        let mut a = 0;
        while a < hs.len() {
            let key = hs[a].key;
            let mut b = a;
            while b < hs.len() && hs[b].key == key {
                b += 1;
            }
            if let Some(w) = idf_of(key) {
                q.keys.push(key);
                q.idf.push(w);
                q.anchors.extend(hs[a..b].iter().map(|h| (h.i, h.j)));
                q.starts.push(q.anchors.len() as u32);
            }
            a = b;
        }
        q
    }
}

/// A slice of the index: models `model0..model0 + models`, the keys it holds (ascending) and their postings
/// (`postings[starts[k]..starts[k + 1]]` for key k, models ascending).
pub struct Slice<'a> {
    pub model0: u32,
    pub models: u32,
    pub keys: &'a [u32],
    pub starts: &'a [u32],
    pub postings: &'a [Posting],
}

/// A candidate model: its score, database model index, and up to two Stage-1 offset-plane peak centres `(di, dj)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cand {
    pub score: f32,
    pub model: u32,
    pub peaks: [(i16, i16); 2],
    pub n_peaks: u8,
}

impl Cand {
    #[inline]
    pub fn new(score: f32, model: u32) -> Self {
        Cand {
            score,
            model,
            peaks: [(0, 0); 2],
            n_peaks: 0,
        }
    }

    /// Better: higher score, then lower model number (the prototype's order).
    fn better(&self, o: &Cand) -> bool {
        match self.score.total_cmp(&o.score) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => self.model < o.model,
        }
    }
}

/// Max-heap order by how bad a candidate is: the worst kept candidate on top.
#[derive(Clone, Copy, Debug)]
struct Worst(Cand);

impl PartialEq for Worst {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Worst {}
impl PartialOrd for Worst {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Worst {
    fn cmp(&self, o: &Self) -> Ordering {
        // a is "greater" (worse) than b when b is better
        o.0.score
            .total_cmp(&self.0.score)
            .then(self.0.model.cmp(&o.0.model))
    }
}

/// The `k` best candidates seen (among the models `allow` lets in, when it is given).
#[derive(Clone, Debug)]
pub struct TopK {
    k: usize,
    heap: BinaryHeap<Worst>,
    /// Per model of the index: may it enter the list? (None: every model may.)
    allow: Option<Arc<[bool]>>,
}

impl TopK {
    pub fn new(k: usize) -> TopK {
        TopK::allowing(k, None)
    }

    /// The `k` best candidates among the models whose entry of `allow` is true.
    pub fn allowing(k: usize, allow: Option<Arc<[bool]>>) -> TopK {
        TopK {
            k,
            heap: BinaryHeap::with_capacity(k.min(1 << 20) + 1),
            allow,
        }
    }

    /// May this model (its number in the index) enter the list?
    #[inline]
    pub fn allows(&self, model: u32) -> bool {
        self.allow
            .as_ref()
            .is_none_or(|a| a.get(model as usize).copied().unwrap_or(false))
    }

    pub fn push(&mut self, c: Cand) {
        if self.k == 0 || !self.allows(c.model) {
            return;
        }
        if self.heap.len() < self.k {
            self.heap.push(Worst(c));
        } else if c.better(&self.heap.peek().expect("full").0) {
            self.heap.pop();
            self.heap.push(Worst(c));
        }
    }

    /// The lowest score that can still enter (None while not full).
    pub fn floor(&self) -> Option<f32> {
        (self.heap.len() >= self.k)
            .then(|| self.heap.peek().map_or(f32::NEG_INFINITY, |w| w.0.score))
    }

    pub fn merge(&mut self, o: TopK) {
        for w in o.heap {
            self.push(w.0);
        }
    }

    /// Best first.
    pub fn into_sorted(self) -> Vec<Cand> {
        let mut v: Vec<Cand> = self.heap.into_iter().map(|w| w.0).collect();
        v.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.model.cmp(&b.model)));
        v
    }
}

/// Reusable buffers of `score_slice`.
#[derive(Default)]
pub struct ScoreWork {
    /// The hits of the models being scored, model after model; those of one model.
    sorted: Vec<Hit>,
    one: Vec<Hit>,
    cells: Vec<u32>,
    uw: Vec<f32>,
    bw: Vec<f32>,
    order: Vec<u32>,
    neg: Vec<f32>,
    at: Vec<u32>,
    /// The keys of the query that the slice holds: (key of the query, key of the slice).
    found: Vec<(u32, u32)>,
    /// Per model of the slice: the bound of its score (the IDF of its hits) and its number of hits.
    tot: Vec<f64>,
    nhit: Vec<u32>,
    /// The models that may enter the list, by bound; the place of a model among those being scored, and where
    /// the hits of each of them begin.
    cand: Vec<u32>,
    slot: Vec<u32>,
    begin: Vec<u32>,
    /// Postings read (the work of the vote), summed over calls.
    pub hits: u64,
}

/// A hit of a model: its bin (the two offsets, 16 bits each) and the key of the query.
#[derive(Clone, Copy, Default)]
struct Hit {
    off: u32,
    key: u32,
}

/// The buffers of `score_slice_reference`.
#[cfg(test)]
#[derive(Default)]
struct ReferenceWork {
    entries: Vec<Entry>,
    sorted: Vec<Entry>,
    counts: Vec<u32>,
    one: Vec<Entry>,
    cells: Vec<u32>,
    uw: Vec<f32>,
    bw: Vec<f32>,
    order: Vec<u32>,
    neg: Vec<f32>,
    at: Vec<u32>,
    hits: u64,
}

#[cfg(test)]
#[derive(Clone, Copy, Default)]
struct Entry {
    model: u32,
    off: u32,
    key: u32,
}

/// The argsort of numba 0.62 (`np.argsort`, quicksort: median of three, insertion sort below 16 elements),
/// reproduced because the prototype chose among equal blocks in its order: `r` = the indices of `a`, ascending.
fn argsort_numba(a: &[f32], r: &mut Vec<u32>) {
    let n = a.len();
    r.clear();
    r.extend(0..n as u32);
    if n < 2 {
        return;
    }
    let v = |r: &[u32], k: i64| a[r[k as usize] as usize];
    let mut stack: Vec<(i64, i64)> = vec![(0, n as i64 - 1)];
    while let Some((mut low, mut high)) = stack.pop() {
        while high - low >= 15 {
            let mid = (low + high) >> 1;
            if v(r, mid) < v(r, low) {
                r.swap(low as usize, mid as usize);
            }
            if v(r, high) < v(r, mid) {
                r.swap(high as usize, mid as usize);
            }
            if v(r, mid) < v(r, low) {
                r.swap(low as usize, mid as usize);
            }
            let pivot = v(r, mid);
            r.swap(high as usize, mid as usize);
            let (mut i, mut j) = (low, high - 1);
            loop {
                while i < high && v(r, i) < pivot {
                    i += 1;
                }
                while j >= low && pivot < v(r, j) {
                    j -= 1;
                }
                if i >= j {
                    break;
                }
                r.swap(i as usize, j as usize);
                i += 1;
                j -= 1;
            }
            r.swap(i as usize, high as usize);
            if high - i > i - low {
                if high > i {
                    stack.push((i + 1, high));
                }
                high = i - 1;
            } else {
                if i > low {
                    stack.push((low, i - 1));
                }
                low = i + 1;
            }
        }
        if high > low {
            for i in low + 1..=high {
                let k = r[i as usize];
                let x = a[k as usize];
                let mut j = i;
                while j > low && x < v(r, j - 1) {
                    r[j as usize] = r[j as usize - 1];
                    j -= 1;
                }
                r[j as usize] = k;
            }
        }
    }
}

/// Offset of the encoded bins (16 bits each; bins of 8 residues reach +-4,096 with 15 bits).
const OFF: i32 = 1 << 15;

/// Scores of the models of `s` for query `q`, pushed into `keep` (models without a hit get none). Bins of `bin`
/// residues.
///
/// A model's score cannot be above the summed IDF of its hits (the bound: the two blocks kept share no bin, so
/// together they hold every hit at most once), with a margin for the rounding of the single-precision sums the
/// score is made of: at most one part in 2^24 for each addition, so one part in 2^23 for each hit covers any
/// order of adding them (and never less than 1e-5, enough for up to 83 hits). A score below the floor of `keep`
/// cannot enter it. So the models are taken by bound, highest first: the list fills with the most promising ones,
/// its floor rises at once, and the first model whose bound is below the floor ends the slice (the bounds after it
/// are lower, and the floor does not come down). `keep` holds the best k of all the models whatever the order they
/// are scored in (ties go to the lower model): the same list as scoring every model in the order of the index.
///   1. one pass over the hits: each model's bound (the IDF of its hits, added in their order) and its number of
///      hits;
///   2. the models that have hits and whose bound reaches the floor `keep` came with, by bound, a few at a time;
///   3. their hits, model after model (one more pass over the postings, skipping the other models), and their
///      scores.
fn score_blocks(
    cells: &[u32],
    bw: &[f32],
    order: &[u32],
    clutter_alpha: f32,
) -> (f32, [(i16, i16); 2], u8) {
    let mut taken: [(i64, i64); 4] = [(0, 0); 4];
    let mut pk_w = [0.0f32; 4];
    let mut nt = 0usize;
    for &z in order.iter() {
        let c = cells[z as usize];
        let (di, dj) = ((c >> 16) as i64, (c & 0xffff) as i64);
        if taken[..nt]
            .iter()
            .any(|&(pi, pj)| (pi - di).abs() <= 2 && (pj - dj).abs() <= 2)
        {
            continue;
        }
        taken[nt] = (di, dj);
        pk_w[nt] = bw[z as usize];
        nt += 1;
        if nt == 4 {
            break;
        }
    }
    let mut peaks = [(0i16, 0i16); 2];
    let n_peaks = nt.min(2) as u8;
    for r in 0..n_peaks as usize {
        peaks[r] = (
            (taken[r].0 as i32 - OFF).clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            (taken[r].1 as i32 - OFF).clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        );
    }
    let acc = if clutter_alpha <= 0.0 {
        pk_w[0] + pk_w[1]
    } else {
        let b_bg = 0.5 * (pk_w[2] + pk_w[3]);
        let s1 = (pk_w[0] - clutter_alpha * b_bg).max(0.01 * pk_w[0]);
        let s2 = if nt >= 2 {
            (pk_w[1] - b_bg).max(0.0)
        } else {
            0.0
        };
        s1 + s2
    };
    (acc, peaks, n_peaks)
}

pub fn score_slice(
    q: &Query,
    s: &Slice,
    bin: i32,
    clutter_alpha: f32,
    keep: &mut TopK,
    w: &mut ScoreWork,
) {
    // floor division by the bin width: a shift when it is a power of two (the same numbers)
    let shift = (bin > 0 && (bin as u32).is_power_of_two()).then(|| bin.trailing_zeros());
    let m = s.models as usize;
    let ScoreWork {
        sorted,
        one,
        cells,
        uw,
        bw,
        order,
        neg,
        at,
        found,
        tot,
        nhit,
        cand,
        slot,
        begin,
        hits,
    } = w;
    found.clear();
    tot.clear();
    tot.resize(m, 0.0);
    nhit.clear();
    nhit.resize(m, 0);
    for (k, &key) in q.keys.iter().enumerate() {
        let Ok(si) = s.keys.binary_search(&key) else {
            continue;
        };
        let (pa, pz) = (s.starts[si] as usize, s.starts[si + 1] as usize);
        let Some(posts) = s.postings.get(pa..pz) else {
            continue;
        };
        let na = q.starts[k + 1] - q.starts[k];
        *hits += posts.len() as u64 * na as u64;
        if na == 0 || posts.is_empty() {
            continue;
        }
        found.push((k as u32, si as u32));
        // (a hit for each anchor of the key: the same IDF added as many times)
        let v = q.idf[k] as f64;
        for p in posts {
            let t = p.model() as usize;
            if t >= m {
                continue;
            }
            nhit[t] += na;
            for _ in 0..na {
                tot[t] += v;
            }
        }
    }
    let ub = |t: usize| {
        let margin = (nhit[t] as f64 / 8_388_608.0).max(1e-5);
        tot[t] * (1.0 + margin)
    };
    let below = |t: usize, floor: Option<f32>| floor.is_some_and(|f| ub(t) < f as f64);
    cand.clear();
    let floor0 = keep.floor();
    cand.extend((0..m as u32).filter(|&t| {
        nhit[t as usize] > 0 && !below(t as usize, floor0) && keep.allows(s.model0 + t)
    }));
    if cand.is_empty() {
        return;
    }
    // higher upper bound first (matches `below` so early-stop is exact); ties: lower model
    let higher = |a: &u32, b: &u32| ub(*b as usize).total_cmp(&ub(*a as usize)).then(a.cmp(b));
    slot.clear();
    slot.resize(m, u32::MAX);
    let mut done = 0;
    let mut chunk = (2 * keep.k).max(64);
    while done < cand.len() {
        let rest = &mut cand[done..];
        let c = chunk.min(rest.len());
        if c < rest.len() {
            rest.select_nth_unstable_by(c, higher);
        }
        let now = &mut rest[..c];
        now.sort_unstable_by(higher);
        // the hits of these models, model after model, the keys in order
        begin.clear();
        let mut total = 0u32;
        for (z, &t) in now.iter().enumerate() {
            slot[t as usize] = z as u32;
            begin.push(total);
            total += nhit[t as usize];
        }
        begin.push(total);
        at.clear();
        at.extend_from_slice(&begin[..c]);
        sorted.clear();
        sorted.resize(total as usize, Hit::default());
        for &(k, si) in found.iter() {
            let (pa, pz) = (
                s.starts[si as usize] as usize,
                s.starts[si as usize + 1] as usize,
            );
            let Some(posts) = s.postings.get(pa..pz) else {
                continue;
            };
            let anchors =
                &q.anchors[q.starts[k as usize] as usize..q.starts[k as usize + 1] as usize];
            for p in posts {
                let t = p.model() as usize;
                if t >= m {
                    continue;
                }
                let z = slot[t];
                if z == u32::MAX {
                    continue;
                }
                let (pib, pjb) = (p.ib() as i32, p.jb() as i32);
                let to = &mut at[z as usize];
                for &(qi, qj) in anchors {
                    let (qib, qjb) = match shift {
                        Some(sh) => ((qi as i32) >> sh, (qj as i32) >> sh),
                        None => ((qi as i32).div_euclid(bin), (qj as i32).div_euclid(bin)),
                    };
                    let (di, dj) = ((pib - qib) + OFF, (pjb - qjb) + OFF);
                    sorted[*to as usize] = Hit {
                        off: ((di as u32) << 16) | dj as u32,
                        key: k,
                    };
                    *to += 1;
                }
            }
        }
        let mut cut = false;
        for (z, &t) in now.iter().enumerate() {
            if below(t as usize, keep.floor()) {
                cut = true;
                break;
            }
            one.clear();
            one.extend_from_slice(&sorted[begin[z] as usize..begin[z + 1] as usize]);
            // by bin, keeping the order of the keys within a bin
            one.sort_by_key(|e| e.off);
            // bins and their weights: the IDF of each distinct key, summed in the order of the keys
            cells.clear();
            uw.clear();
            for (x, e) in one.iter().enumerate() {
                if x == 0 || e.off != one[x - 1].off {
                    cells.push(e.off);
                    uw.push(0.0);
                    *uw.last_mut().expect("pushed") += q.idf[e.key as usize];
                } else if e.key != one[x - 1].key {
                    *uw.last_mut().expect("pushed") += q.idf[e.key as usize];
                }
            }
            // 3 x 3 blocks: the neighbours of each bin, row above, own row, row below, each left to right (the
            // cells are sorted, so one pointer per row sweeps them once)
            bw.clear();
            let nc = cells.len();
            let mut ptr = [0usize; 3];
            for y in 0..nc {
                let c = cells[y] as i64;
                let mut v = 0.0f32;
                for (r, ddi) in (-1i64..=1).enumerate() {
                    let lo = c + (ddi << 16) - 1;
                    let p = &mut ptr[r];
                    while *p < nc && (cells[*p] as i64) < lo {
                        *p += 1;
                    }
                    let mut q = *p;
                    while q < nc && (cells[q] as i64) <= lo + 2 {
                        v += uw[q];
                        q += 1;
                    }
                }
                bw.push(v);
            }
            neg.clear();
            neg.extend(bw.iter().map(|v| -v));
            argsort_numba(neg, order);
            let (acc, peaks, n_peaks) = score_blocks(cells, bw, order, clutter_alpha);
            keep.push(Cand {
                score: acc,
                model: s.model0 + t,
                peaks,
                n_peaks,
            });
        }
        for &t in now.iter() {
            slot[t as usize] = u32::MAX;
        }
        if cut {
            break;
        }
        done += c;
        chunk *= 2;
    }
}

/// `score_slice` as first written (tests): every hit of every model moved and sorted by model, the models scored
/// in the order of the index.
#[cfg(test)]
fn score_slice_reference(
    q: &Query,
    s: &Slice,
    bin: i32,
    clutter_alpha: f32,
    keep: &mut TopK,
    w: &mut ReferenceWork,
) {
    // floor division by the bin width: a shift when it is a power of two (the same numbers)
    let shift = (bin > 0 && (bin as u32).is_power_of_two()).then(|| bin.trailing_zeros());
    w.entries.clear();
    for (k, &key) in q.keys.iter().enumerate() {
        let Ok(si) = s.keys.binary_search(&key) else {
            continue;
        };
        let posts = &s.postings[s.starts[si] as usize..s.starts[si + 1] as usize];
        let anchors = &q.anchors[q.starts[k] as usize..q.starts[k + 1] as usize];
        w.hits += (posts.len() * anchors.len()) as u64;
        for &(qi, qj) in anchors {
            let (qib, qjb) = match shift {
                Some(sh) => ((qi as i32) >> sh, (qj as i32) >> sh),
                None => ((qi as i32).div_euclid(bin), (qj as i32).div_euclid(bin)),
            };
            w.entries.extend(posts.iter().map(|p| {
                let di = (p.ib() as i32 - qib) + OFF;
                let dj = (p.jb() as i32 - qjb) + OFF;
                Entry {
                    model: p.model(),
                    off: ((di as u32) << 16) | dj as u32,
                    key: k as u32,
                }
            }));
        }
    }
    if w.entries.is_empty() {
        return;
    }
    // by model, keeping the order of the keys (counting sort)
    let m = s.models as usize;
    w.counts.clear();
    w.counts.resize(m + 1, 0);
    for e in &w.entries {
        w.counts[e.model as usize + 1] += 1;
    }
    for t in 0..m {
        w.counts[t + 1] += w.counts[t];
    }
    w.sorted.clear();
    w.sorted.resize(w.entries.len(), Entry::default());
    w.at.clear();
    w.at.extend_from_slice(&w.counts[..m]);
    for e in &w.entries {
        let p = &mut w.at[e.model as usize];
        w.sorted[*p as usize] = *e;
        *p += 1;
    }
    for t in 0..m {
        let (a, b) = (w.counts[t] as usize, w.counts[t + 1] as usize);
        if a == b || !keep.allows(s.model0 + t as u32) {
            continue;
        }
        // an upper bound of the score: the two blocks kept share no bin (their centres are 3 bins apart or more),
        // so together they hold every hit at most once (margin for the single-precision sums)
        if let Some(floor) = keep.floor() {
            let tot: f64 = w.sorted[a..b]
                .iter()
                .map(|e| q.idf[e.key as usize] as f64)
                .sum();
            let margin = ((b - a) as f64 / 8_388_608.0).max(1e-5);
            if tot * (1.0 + margin) < floor as f64 {
                continue;
            }
        }
        w.one.clear();
        w.one.extend_from_slice(&w.sorted[a..b]);
        // by bin, keeping the order of the keys within a bin
        w.one.sort_by_key(|e| e.off);
        // bins and their weights: the IDF of each distinct key, summed in the order of the keys
        w.cells.clear();
        w.uw.clear();
        for (x, e) in w.one.iter().enumerate() {
            if x == 0 || e.off != w.one[x - 1].off {
                w.cells.push(e.off);
                w.uw.push(0.0);
                *w.uw.last_mut().expect("pushed") += q.idf[e.key as usize];
            } else if e.key != w.one[x - 1].key {
                *w.uw.last_mut().expect("pushed") += q.idf[e.key as usize];
            }
        }
        // 3 x 3 blocks: the neighbours of each bin, row above, own row, row below, each left to right (the cells
        // are sorted, so one pointer per row sweeps them once)
        w.bw.clear();
        let nc = w.cells.len();
        let mut ptr = [0usize; 3];
        for y in 0..nc {
            let c = w.cells[y] as i64;
            let mut v = 0.0f32;
            for (r, ddi) in (-1i64..=1).enumerate() {
                let lo = c + (ddi << 16) - 1;
                let p = &mut ptr[r];
                while *p < nc && (w.cells[*p] as i64) < lo {
                    *p += 1;
                }
                let mut q = *p;
                while q < nc && (w.cells[q] as i64) <= lo + 2 {
                    v += w.uw[q];
                    q += 1;
                }
            }
            w.bw.push(v);
        }
        w.neg.clear();
        w.neg.extend(w.bw.iter().map(|v| -v));
        argsort_numba(&w.neg, &mut w.order);
        let (acc, peaks, n_peaks) = score_blocks(&w.cells, &w.bw, &w.order, clutter_alpha);
        keep.push(Cand {
            score: acc,
            model: s.model0 + t as u32,
            peaks,
            n_peaks,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn helix(n: usize) -> Vec<[f32; 3]> {
        (0..n)
            .map(|k| {
                let t = k as f32 * 100f32.to_radians();
                [2.3 * t.cos(), 2.3 * t.sin(), 1.5 * k as f32]
            })
            .collect()
    }

    /// Two helices packed side by side: contacts between them, so landmarks and hashes.
    fn hairpin(n: usize) -> Vec<[f32; 3]> {
        let h = helix(n / 2);
        let mut x = h.clone();
        for p in h.iter().rev() {
            x.push([p[0] + 9.5, p[1], p[2]]);
        }
        x
    }

    #[test]
    fn hashes_are_found_and_reproducible() {
        let x = hairpin(60);
        let s3 = vec![0u8; x.len()];
        let p = Params::default();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        hashes(&x, &s3, &p, 32, &mut a, &mut HashWork::default());
        hashes(&x, &s3, &p, 32, &mut b, &mut HashWork::default());
        assert!(!a.is_empty());
        assert_eq!(a, b);
        assert!(a.iter().all(|h| h.j as usize >= h.i as usize + 6));
        // a smaller fan-out gives a subset of the pairs
        let mut c = Vec::new();
        hashes(&x, &s3, &p, 4, &mut c, &mut HashWork::default());
        assert!(c.len() < a.len());
    }

    #[test]
    fn diag_hashes_cover_contactless_helices_and_short_peptides() {
        let p = Params::default();
        let h40 = helix(40);
        let s40 = vec![0u8; 40];
        let seq40 = b"ACDEFGHIKLMNPQRSTVWY".repeat(2);
        let mut only_cst = Vec::new();
        hashes(&h40, &s40, &p, 32, &mut only_cst, &mut HashWork::default());
        assert!(only_cst.is_empty());
        let mut with_diag = Vec::new();
        hashes_with_seq(
            &h40,
            &s40,
            &seq40,
            &p,
            32,
            &mut with_diag,
            &mut HashWork::default(),
        );
        assert!(!with_diag.is_empty());
        assert!(with_diag
            .iter()
            .all(|h| (h.key & DIAG_KEY_BIT) != 0 && h.i == h.j));

        let pep = helix(6);
        let mut pep_h = Vec::new();
        hashes_with_seq(
            &pep,
            &[2u8; 6],
            b"ACDEFG",
            &p,
            32,
            &mut pep_h,
            &mut HashWork::default(),
        );
        assert_eq!(pep_h.len(), 4);
    }

    #[test]
    fn a_structure_finds_itself_first() {
        let p = Params::default();
        let models: Vec<Vec<[f32; 3]>> = vec![hairpin(60), helix(60), hairpin(80)];
        let mut work = HashWork::default();
        let mut all: Vec<(u32, Hash)> = Vec::new();
        for (m, x) in models.iter().enumerate() {
            let mut hs = Vec::new();
            hashes(x, &vec![0u8; x.len()], &p, 32, &mut hs, &mut work);
            all.extend(hs.into_iter().map(|h| (m as u32, h)));
        }
        all.sort_by_key(|(m, h)| (h.key, *m));
        let mut keys = Vec::new();
        let mut starts = vec![0u32];
        let mut postings = Vec::new();
        let mut df = Vec::new();
        let mut a = 0;
        while a < all.len() {
            let mut b = a;
            while b < all.len() && all[b].1.key == all[a].1.key {
                b += 1;
            }
            keys.push(all[a].1.key);
            let mut ms: Vec<u32> = all[a..b].iter().map(|(m, _)| *m).collect();
            postings.extend(
                all[a..b]
                    .iter()
                    .map(|(m, h)| Posting::from_anchor(*m, h.i, h.j, 8)),
            );
            starts.push(postings.len() as u32);
            ms.dedup();
            df.push(ms.len());
            a = b;
        }
        let mut hq = Vec::new();
        hashes(&models[0], &[0u8; 60], &p, 32, &mut hq, &mut work);
        let q = Query::new(hq, |k| {
            keys.binary_search(&k)
                .ok()
                .map(|z| (3.0f64 / df[z] as f64).ln() as f32)
        });
        let s = Slice {
            model0: 0,
            models: 3,
            keys: &keys,
            starts: &starts,
            postings: &postings,
        };
        let mut keep = TopK::new(3);
        score_slice(
            &q,
            &s,
            8,
            p.clutter_alpha,
            &mut keep,
            &mut ScoreWork::default(),
        );
        let top = keep.into_sorted();
        assert_eq!(top[0].model, 0);
    }

    #[test]
    fn the_models_by_bound_give_the_list_of_the_index_order() {
        let mut seed = 5u64;
        let mut rnd = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for trial in 0..120 {
            // a slice: keys 0, 3, 6, ...; each key's postings by model, several for a model
            let models = 1 + rnd(400) as u32;
            let nkeys = 1 + rnd(60) as usize;
            let keys: Vec<u32> = (0..nkeys as u32).map(|k| 3 * k).collect();
            let mut starts = vec![0u32];
            let mut postings: Vec<Posting> = Vec::new();
            for _ in 0..nkeys {
                let mut list: Vec<Posting> = (0..rnd(3 * models as u64 + 1))
                    .map(|_| {
                        Posting::new(rnd(models as u64) as u32, rnd(300) as u16, rnd(300) as u16)
                    })
                    .collect();
                list.sort();
                postings.extend(list);
                starts.push(postings.len() as u32);
            }
            let s = Slice {
                model0: 1000,
                models,
                keys: &keys,
                starts: &starts,
                postings: &postings,
            };
            // a query: some of the keys and some the slice does not hold; IDF with ties and zeros
            let mut q = Query::default();
            q.starts.push(0);
            for k in 0..nkeys as u32 + 5 {
                if rnd(3) == 0 {
                    continue;
                }
                q.keys.push(if k % 7 == 6 { 3 * k + 1 } else { 3 * k });
                q.idf.push([0.0, 0.5, 1.0, 1.0, 2.25, 3.5][rnd(6) as usize]);
                for _ in 0..1 + rnd(3) {
                    q.anchors.push((rnd(300) as u16, rnd(300) as u16));
                }
                q.starts.push(q.anchors.len() as u32);
            }
            let alpha = if trial % 2 == 0 { 0.75 } else { 0.0 };
            for k in [1usize, 2, 5, 40, 1000] {
                for bin in [8, 5] {
                    // the list empty on entry, or holding the models of a slice before
                    for carried in [false, true] {
                        let (mut got, mut want) = (TopK::new(k), TopK::new(k));
                        if carried {
                            for z in 0..k.min(30) as u32 {
                                let c = Cand::new([0.0, 1.0, 2.25, 4.5, 7.0][(z % 5) as usize], z);
                                got.push(c);
                                want.push(c);
                            }
                        }
                        let (mut w, mut r) = (ScoreWork::default(), ReferenceWork::default());
                        score_slice(&q, &s, bin, alpha, &mut got, &mut w);
                        score_slice_reference(&q, &s, bin, alpha, &mut want, &mut r);
                        assert_eq!(w.hits, r.hits, "trial {trial}");
                        assert_eq!(
                            got.into_sorted(),
                            want.into_sorted(),
                            "trial {trial}, k {k}, bin {bin}, carried {carried}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_list_is_the_best_k_of_every_score() {
        // Models with thousands of hits of the same IDF, where single-precision sums run above
        // the sum of the IDF by more than 1e-5: the list of k is still the first k of the list
        // that keeps every model (no model left out by its bound).
        let mut seed = 77u64;
        let mut rnd = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for trial in 0..40 {
            let models = 2 + rnd(6) as u32;
            let nkeys = 2600 + rnd(900) as usize;
            let keys: Vec<u32> = (0..nkeys as u32).collect();
            let mut starts = vec![0u32];
            let mut postings: Vec<Posting> = Vec::new();
            for k in 0..nkeys {
                // most keys in every model, at the same place (one block of hits each)
                let mut list: Vec<Posting> = (0..models)
                    .filter(|_| rnd(40) != 0)
                    .map(|model| {
                        Posting::from_anchor(model, 100 + (k % 3) as u16, 100 + (k % 5) as u16, 8)
                    })
                    .collect();
                list.sort();
                postings.extend(list);
                starts.push(postings.len() as u32);
            }
            let s = Slice {
                model0: 0,
                models,
                keys: &keys,
                starts: &starts,
                postings: &postings,
            };
            let mut q = Query::default();
            q.starts.push(0);
            let idf = [0.1f32, 0.3, 0.7, 1.1][trial % 4];
            for k in 0..nkeys as u32 {
                q.keys.push(k);
                q.idf.push(idf);
                q.anchors.push((100, 100));
                q.starts.push(q.anchors.len() as u32);
            }
            let mut all = TopK::new(models as usize);
            score_slice(&q, &s, 8, 0.75, &mut all, &mut ScoreWork::default());
            let all = all.into_sorted();
            assert_eq!(all.len(), models as usize);
            for k in 1..models as usize {
                let mut got = TopK::new(k);
                score_slice(&q, &s, 8, 0.75, &mut got, &mut ScoreWork::default());
                assert_eq!(got.into_sorted(), all[..k], "trial {trial}, k {k}");
            }
        }
    }

    #[test]
    fn top_k_keeps_the_best_and_breaks_ties_by_model() {
        let mut t = TopK::new(2);
        for (s, m) in [(1.0, 5), (3.0, 1), (3.0, 0), (2.0, 2)] {
            t.push(Cand::new(s, m));
        }
        let v = t.into_sorted();
        assert_eq!(v.iter().map(|c| c.model).collect::<Vec<_>>(), vec![0, 1]);
    }
}
