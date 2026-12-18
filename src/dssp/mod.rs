//! Clean-room backbone secondary-structure assignment following Kabsch & Sander (1983).
//!
//! Computes electrostatic backbone hydrogen bonds, beta-bridges/ladders/bulges,
//! and 3/4/5-turns directly from the definitions in:
//!   Kabsch, W., & Sander, C. (1983). Dictionary of protein secondary structure:
//!   pattern recognition of hydrogen-bonded and geometrical features.
//!   *Biopolymers*, 22(12), 2577–2637.
//!
//! Returns one DSSP symbol per residue (`'H'`, `'G'`, `'I'`, `'E'`, `'B'`, `'T'`,
//! or `' '`). Solvent accessibility and bend angles are omitted because Protein
//! Peeling only uses helix and strand segments (E-value descriptors use Cα-only
//! geometry in `crate::descriptors`).

use std::collections::HashMap;

/// Maximum peptide C–N bond distance before inserting a chain break (Å).
const BREAK_DIST: f64 = 2.5;
/// Cα–Cα distance cutoff for H-bond candidate pairs (Å).
const CA_CUTOFF: f64 = 9.0;
const CA_CUTOFF_SQ: f64 = CA_CUTOFF * CA_CUTOFF;
/// Electrostatic coupling constant `q1 * q2 * f = 0.084 * 332` (kcal·Å/mol).
const Q_KCAL: f64 = 27.888;
/// H-bond energy threshold (kcal/mol); pairs strictly below this form an H-bond.
const HB_CUTOFF: f64 = -0.5;
/// Lower clamp on H-bond energy (kcal/mol) when atoms approach closer than `MIN_DIST`.
const HB_FLOOR: f64 = -9.9;
/// Minimum interatomic distance before clamping energy to `HB_FLOOR` (Å).
const MIN_DIST: f64 = 0.5;

/// Backbone atoms of one residue (any may be missing).
#[derive(Debug, Clone, Copy, Default)]
pub struct Backbone {
    pub n: Option<[f64; 3]>,
    pub ca: Option<[f64; 3]>,
    pub c: Option<[f64; 3]>,
    pub o: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Copy)]
struct HBond {
    partner: usize,
    energy: f64,
}

impl Default for HBond {
    fn default() -> Self {
        Self {
            partner: usize::MAX,
            energy: 0.0,
        }
    }
}

struct Residue {
    source_index: usize,
    segment: u32,
    n: [f64; 3],
    ca: [f64; 3],
    c: [f64; 3],
    o: [f64; 3],
    h: [f64; 3],
    has_h: bool,
    /// Two strongest H-bonds donated by this residue's NH to partner CO atoms.
    acceptors: [HBond; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BridgeKind {
    Parallel,
    Antiparallel,
}

#[derive(Debug, Clone)]
struct Ladder {
    kind: BridgeKind,
    i_start: usize,
    i_end: usize,
    j_start: usize,
    j_end: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

#[inline]
fn dist_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    dist_sq(a, b).sqrt()
}

#[inline]
fn finite3(p: [f64; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

#[inline]
fn cell_key(ca: [f64; 3]) -> (i32, i32, i32) {
    let quant = |v: f64| -> i32 {
        let q = (v / CA_CUTOFF).floor();
        if !q.is_finite() {
            0
        } else {
            q.clamp((i32::MIN + 2) as f64, (i32::MAX - 2) as f64) as i32
        }
    };
    (quant(ca[0]), quant(ca[1]), quant(ca[2]))
}

#[inline]
fn hbond_energy(donor: &Residue, acceptor: &Residue) -> f64 {
    if !donor.has_h {
        return 0.0;
    }
    let d_on = dist(acceptor.o, donor.n);
    let d_ch = dist(acceptor.c, donor.h);
    let d_oh = dist(acceptor.o, donor.h);
    let d_cn = dist(acceptor.c, donor.n);
    if d_on < MIN_DIST || d_ch < MIN_DIST || d_oh < MIN_DIST || d_cn < MIN_DIST {
        return HB_FLOOR;
    }
    let e = Q_KCAL * (1.0 / d_on + 1.0 / d_ch - 1.0 / d_oh - 1.0 / d_cn);
    e.max(HB_FLOOR)
}

#[inline]
fn record_acceptor(slots: &mut [HBond; 2], partner: usize, energy: f64) {
    if !energy.is_finite() || energy >= HB_CUTOFF {
        return;
    }
    let better = |a_e: f64, a_p: usize, b: HBond| -> bool {
        a_e < b.energy || (a_e == b.energy && a_p < b.partner)
    };
    if better(energy, partner, slots[0]) {
        slots[1] = slots[0];
        slots[0] = HBond { partner, energy };
    } else if better(energy, partner, slots[1]) {
        slots[1] = HBond { partner, energy };
    }
}

#[inline]
fn has_hbond(residues: &[Residue], donor: usize, acceptor: usize) -> bool {
    let acc = &residues[donor].acceptors;
    (acc[0].partner == acceptor && acc[0].energy < HB_CUTOFF)
        || (acc[1].partner == acceptor && acc[1].energy < HB_CUTOFF)
}

fn find_hbonds(residues: &mut [Residue]) {
    let n = residues.len();
    if n < 2 {
        return;
    }
    // Spatial hash grid avoids unbounded 3D array allocations on huge or corrupted spans.
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(n);
    for (i, r) in residues.iter().enumerate() {
        grid.entry(cell_key(r.ca)).or_default().push(i);
    }

    let mut neighbors = Vec::new();
    for i in 0..n {
        let ca_i = residues[i].ca;
        let seg_i = residues[i].segment;
        let (cx, cy, cz) = cell_key(ca_i);
        neighbors.clear();
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &j in bucket {
                            if j > i {
                                neighbors.push(j);
                            }
                        }
                    }
                }
            }
        }
        // Sort neighbor indices for deterministic tie-breaking independent of HashMap order.
        neighbors.sort_unstable();
        for &j in &neighbors {
            // Skip covalently adjacent residues in both directions symmetrically.
            if j == i + 1 && residues[j].segment == seg_i {
                continue;
            }
            if dist_sq(ca_i, residues[j].ca) >= CA_CUTOFF_SQ {
                continue;
            }
            let e_ij = hbond_energy(&residues[i], &residues[j]);
            let e_ji = hbond_energy(&residues[j], &residues[i]);
            if e_ij < HB_CUTOFF {
                record_acceptor(&mut residues[i].acceptors, j, e_ij);
            }
            if e_ji < HB_CUTOFF {
                record_acceptor(&mut residues[j].acceptors, i, e_ji);
            }
        }
    }
}

#[inline]
fn test_bridge(residues: &[Residue], i: usize, j: usize) -> Option<BridgeKind> {
    let n = residues.len();
    if i == 0 || j == 0 || i + 1 >= n || j + 1 >= n {
        return None;
    }
    // Parallel: (i+1 -> j & j -> i-1) OR (j+1 -> i & i -> j-1)
    if (has_hbond(residues, i + 1, j) && has_hbond(residues, j, i - 1))
        || (has_hbond(residues, j + 1, i) && has_hbond(residues, i, j - 1))
    {
        return Some(BridgeKind::Parallel);
    }
    // Antiparallel: (i+1 -> j-1 & j+1 -> i-1) OR (j -> i & i -> j)
    if (has_hbond(residues, i + 1, j - 1) && has_hbond(residues, j + 1, i - 1))
        || (has_hbond(residues, j, i) && has_hbond(residues, i, j))
    {
        return Some(BridgeKind::Antiparallel);
    }
    None
}

fn assign_sheets(residues: &[Residue], ss: &mut [char]) {
    let n = residues.len();
    if n < 5 {
        return;
    }

    let mut ladders: Vec<Ladder> = Vec::new();
    let mut cand_j: Vec<usize> = Vec::with_capacity(8);

    for i in 1..(n - 1) {
        if residues[i - 1].segment != residues[i + 1].segment {
            continue;
        }
        // Any bridge (i, j) requires an H-bond from i or i+1 to j or j-1,
        // so j must be `acc` or `acc + 1` of one of i's or (i+1)'s <= 2 acceptors.
        cand_j.clear();
        for donor in [i, i + 1] {
            for hb in residues[donor].acceptors {
                if hb.partner != usize::MAX && hb.energy < HB_CUTOFF {
                    if hb.partner >= i + 3 && hb.partner + 1 < n {
                        cand_j.push(hb.partner);
                    }
                    let next = hb.partner + 1;
                    if next >= i + 3 && next + 1 < n {
                        cand_j.push(next);
                    }
                }
            }
        }
        cand_j.sort_unstable();
        cand_j.dedup();

        let mut found = 0usize;
        for &j in &cand_j {
            if found >= 2 {
                break;
            }
            if residues[j - 1].segment != residues[j + 1].segment {
                continue;
            }
            let Some(kind) = test_bridge(residues, i, j) else {
                continue;
            };
            found += 1;

            // Extend an existing ladder if adjacent on both strands with no chain break.
            let mut extended = false;
            for l in &mut ladders {
                if l.kind != kind
                    || i != l.i_end + 1
                    || residues[l.i_end].segment != residues[i].segment
                {
                    continue;
                }
                match kind {
                    BridgeKind::Parallel
                        if j == l.j_end + 1 && residues[l.j_end].segment == residues[j].segment =>
                    {
                        l.i_end = i;
                        l.j_end = j;
                        extended = true;
                        break;
                    }
                    BridgeKind::Antiparallel
                        if j + 1 == l.j_start
                            && residues[j].segment == residues[l.j_start].segment =>
                    {
                        l.i_end = i;
                        l.j_start = j;
                        extended = true;
                        break;
                    }
                    _ => {}
                }
            }
            if !extended {
                ladders.push(Ladder {
                    kind,
                    i_start: i,
                    i_end: i,
                    j_start: j,
                    j_end: j,
                    prev: None,
                    next: None,
                });
            }
        }
    }

    if ladders.is_empty() {
        return;
    }

    // Link ladders across beta-bulges (Kabsch & Sander 1983):
    // gap < 3 on one strand and < 6 on the other, with no chain break.
    let m = ladders.len();
    for a in 0..m {
        if ladders[a].next.is_some() {
            continue;
        }
        for b in (a + 1)..m {
            if ladders[b].prev.is_some() || ladders[b].kind != ladders[a].kind {
                continue;
            }
            if ladders[b].i_start < ladders[a].i_end {
                continue;
            }
            let di = ladders[b].i_start - ladders[a].i_end;
            if di >= 6 || residues[ladders[a].i_end].segment != residues[ladders[b].i_start].segment
            {
                continue;
            }
            let bulge = match ladders[a].kind {
                BridgeKind::Parallel => {
                    ladders[b].j_start >= ladders[a].j_end
                        && residues[ladders[a].j_end].segment
                            == residues[ladders[b].j_start].segment
                        && {
                            let dj = ladders[b].j_start - ladders[a].j_end;
                            (dj < 6 && di < 3) || dj < 3
                        }
                }
                BridgeKind::Antiparallel => {
                    ladders[a].j_start >= ladders[b].j_end
                        && residues[ladders[b].j_end].segment
                            == residues[ladders[a].j_start].segment
                        && {
                            let dj = ladders[a].j_start - ladders[b].j_end;
                            (dj < 6 && di < 3) || dj < 3
                        }
                }
            };
            if bulge {
                ladders[a].next = Some(b);
                ladders[b].prev = Some(a);
                break;
            }
        }
    }

    // Mark 'E' for extended ladders (length > 1 or bulge-linked) and 'B' for isolated bridges.
    for head in 0..m {
        if ladders[head].prev.is_some() {
            continue;
        }
        let mut i_min = ladders[head].i_start;
        let mut i_max = ladders[head].i_end;
        let mut j_min = ladders[head].j_start;
        let mut j_max = ladders[head].j_end;
        let mut cur = ladders[head].next;
        while let Some(idx) = cur {
            i_min = i_min.min(ladders[idx].i_start);
            i_max = i_max.max(ladders[idx].i_end);
            j_min = j_min.min(ladders[idx].j_start);
            j_max = j_max.max(ladders[idx].j_end);
            cur = ladders[idx].next;
        }
        let ci = if i_min == i_max { 'B' } else { 'E' };
        for s in &mut ss[i_min..=i_max] {
            if *s != 'E' {
                *s = ci;
            }
        }
        let cj = if j_min == j_max { 'B' } else { 'E' };
        for s in &mut ss[j_min..=j_max] {
            if *s != 'E' {
                *s = cj;
            }
        }
    }
}

fn assign_helices_and_turns(residues: &[Residue], ss: &mut [char]) {
    let n = residues.len();
    let mut turn3 = vec![false; n];
    let mut turn4 = vec![false; n];
    let mut turn5 = vec![false; n];

    for (k, flags) in [(3usize, &mut turn3), (4, &mut turn4), (5, &mut turn5)] {
        if n <= k {
            continue;
        }
        for i in 0..(n - k) {
            if residues[i].segment == residues[i + k].segment && has_hbond(residues, i + k, i) {
                flags[i] = true;
            }
        }
    }

    // Alpha-helix ('H'): two consecutive 4-turns, highest priority per Kabsch & Sander (1983).
    if n >= 5 {
        for i in 1..=(n - 4) {
            if turn4[i - 1] && turn4[i] {
                for s in &mut ss[i..=(i + 3)] {
                    *s = 'H';
                }
            }
        }
    }

    // 3_10-helix ('G'): two consecutive 3-turns, only into unoccupied residues.
    if n >= 4 {
        for i in 1..=(n - 3) {
            if turn3[i - 1] && turn3[i] && ss[i..=(i + 2)].iter().all(|&c| c == ' ' || c == 'G') {
                for s in &mut ss[i..=(i + 2)] {
                    *s = 'G';
                }
            }
        }
    }

    // Pi-helix ('I'): two consecutive 5-turns, only into unoccupied residues.
    if n >= 6 {
        for i in 1..=(n - 5) {
            if turn5[i - 1] && turn5[i] && ss[i..=(i + 4)].iter().all(|&c| c == ' ' || c == 'I') {
                for s in &mut ss[i..=(i + 4)] {
                    *s = 'I';
                }
            }
        }
    }

    // Hydrogen-bonded turns ('T') for interior residues of any 3/4/5-turn not already assigned.
    for i in 1..n.saturating_sub(1) {
        if ss[i] != ' ' {
            continue;
        }
        let in_turn = (1..=2).any(|d| i >= d && turn3[i - d])
            || (1..=3).any(|d| i >= d && turn4[i - d])
            || (1..=4).any(|d| i >= d && turn5[i - d]);
        if in_turn {
            ss[i] = 'T';
        }
    }
}

/// Assign DSSP symbols (`'H'`, `'G'`, `'I'`, `'E'`, `'B'`, `'T'`, `' '`) to each residue.
/// Residues with an incomplete or non-finite backbone get `' '` and introduce a chain break.
pub fn assign(backbone: &[Backbone], aa: &[u8]) -> Vec<char> {
    let mut residues: Vec<Residue> = Vec::with_capacity(backbone.len());
    let mut seg: u32 = 0;
    let mut skipped = false;

    for (idx, bb) in backbone.iter().enumerate() {
        let (Some(n), Some(ca), Some(c), Some(o)) = (bb.n, bb.ca, bb.c, bb.o) else {
            skipped = true;
            continue;
        };
        if !finite3(n) || !finite3(ca) || !finite3(c) || !finite3(o) {
            skipped = true;
            continue;
        }
        let mut has_h = false;
        let mut h = n;
        if let Some(prev) = residues.last() {
            if skipped || dist(prev.c, n) > BREAK_DIST {
                seg += 1;
            } else if aa.get(idx).copied().unwrap_or(b'X') != b'P' {
                let co = [
                    prev.c[0] - prev.o[0],
                    prev.c[1] - prev.o[1],
                    prev.c[2] - prev.o[2],
                ];
                let len = (co[0] * co[0] + co[1] * co[1] + co[2] * co[2]).sqrt();
                if len > 1e-12 {
                    h = [n[0] + co[0] / len, n[1] + co[1] / len, n[2] + co[2] / len];
                    has_h = true;
                }
            }
        }
        skipped = false;
        residues.push(Residue {
            source_index: idx,
            segment: seg,
            n,
            ca,
            c,
            o,
            h,
            has_h,
            acceptors: [HBond::default(); 2],
        });
    }

    let mut out = vec![' '; backbone.len()];
    if residues.is_empty() {
        return out;
    }

    find_hbonds(&mut residues);
    let mut ss = vec![' '; residues.len()];
    assign_sheets(&residues, &mut ss);
    assign_helices_and_turns(&residues, &mut ss);

    for (r, &sym) in residues.iter().zip(ss.iter()) {
        out[r.source_index] = sym;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_empty_incomplete_and_extreme_coordinates_without_oom() {
        assert!(assign(&[], &[]).is_empty());
        let far = Backbone {
            n: Some([0.0, 0.0, 0.0]),
            ca: Some([1.0, 0.0, 0.0]),
            c: Some([2.0, 0.0, 0.0]),
            o: Some([2.0, 1.0, 0.0]),
        };
        let huge = Backbone {
            n: Some([1e7, 0.0, 0.0]),
            ca: Some([1e7 + 1.0, 0.0, 0.0]),
            c: Some([1e7 + 2.0, 0.0, 0.0]),
            o: Some([1e7 + 2.0, 1.0, 0.0]),
        };
        let out = assign(&[far, Backbone::default(), huge], b"AAA");
        assert_eq!(out, vec![' ', ' ', ' ']);
    }
}
