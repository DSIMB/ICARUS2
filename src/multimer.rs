//! Alignment of two complexes (`icarus multimer`): each a set of chains held
//! in one frame.
//!
//! A complex is one more level of the hierarchy ICARUS aligns: the complex,
//! its chains, their Protein Units.
//!  1. every chain of one complex is aligned with every chain of the other by
//!     the pairwise engine (`align_pair`). Each chain pair gives rigid pieces,
//!     the bodies of its flexible alignment: residue pairs and a
//!     superposition. Chains that are copies of one another are aligned once;
//!  2. the chains of a complex do not move against each other, so the
//!     superposition of any piece is a candidate superposition of the whole
//!     complex. Every candidate is scored on the residue pairs of all chain
//!     pairs, and the chains are paired one to one by an exact assignment
//!     that maximises the summed score;
//!  3. the best candidates are fitted again on the pairs they keep, and the
//!     chains that meet are aligned again under the superposition of the
//!     complex: the rigid solution, with the TM-score of the complex;
//!  4. further rigid groups are opened one at a time, each with the
//!     superposition of a piece, as long as the summed score less the chance
//!     score of every group grows. A group of chains, or a piece of a chain,
//!     moves on its own only if it pays for itself, as a body does within a
//!     chain; the chains are paired again at every step.

use std::ops::Range;

use rayon::prelude::*;

use crate::align::{align_pair, chance_of, irls, AlignParams, Mode, PairResult, LOCAL_D0_LEN};
use crate::dp::{DpWork, SoA};
use crate::geom::{dist2, superpose, Transform, V3};
use crate::prep::{prepare, PrepParams, Prepared};
use crate::structure::Structure;
use crate::tm;

/// Chains shorter than this are not aligned; their residues count in the
/// length of the complex.
pub const MIN_CHAIN: usize = 3;
/// A chain pair counts as paired (`ComplexResult::paired`) when it holds this many residue pairs
/// within d8, or half its shorter chain when that is fewer: the size at which a body counts in the
/// report of a pair of chains.
pub const MIN_PAIRED: usize = crate::summary::TOPO_MIN_CORE;
/// Two chains of a complex with the same sequence that superpose within this
/// RMSD (Å) are copies: one of them is aligned, and the alignment is carried
/// to the other with the superposition between the two.
pub const SAME_CHAIN_RMSD: f64 = 1.0;
/// Candidate superpositions of the complex that are fitted again.
const TOP_CANDIDATES: usize = 3;
/// The candidates are ranked on one residue pair in this many.
const RANK_STRIDE: usize = 4;
/// More candidates than this are first ranked on one residue pair in `COARSE_STRIDE`, and the
/// `COARSE_KEPT` best of that ranking are ranked as above.
const COARSE_ABOVE: usize = 64;
const COARSE_STRIDE: usize = 32;
const COARSE_KEPT: usize = 32;
/// Rounds of fit and chain assignment on the pairs of the pieces.
const FIT_ROUNDS: usize = 8;
/// Rounds of alignment of the chains under the superposition of the complex,
/// at most: they stop when the score no longer grows (at once for complexes
/// that are alike; unrelated ones use them all).
const POLISH_ROUNDS: usize = 12;
/// Chains are aligned under a superposition when their centres are closer
/// than the sum of their radii plus this (Å).
const REACH: f64 = 8.0;
/// … and when the pieces they have in common score, under that superposition, at least this
/// share of what the pieces of the best partner of either chain score (`refine`).
const POLISH_SHARE: f64 = 0.1;
/// Superpositions of pieces tried as a further rigid group at each step.
const GROUP_CANDIDATES: usize = 512;
/// A piece offers its superposition as a further group when it would gain
/// more than this by it (kernel sum: one residue pair superposed exactly).
/// No group pays for itself with less: the chance score of the smallest
/// piece is several times that.
const MIN_GROUP_GAIN: f64 = 1.0;
/// Two descriptions of the groups are equal when their objectives differ by
/// less than this share of the kernel sum (`least_motion`).
const SAME_WORTH: f64 = 0.002;
/// A description of equal worth is taken when it moves a group less by at
/// least this much (Å, root mean square over the residues of the group).
const LESS_MOTION: f64 = 0.5;
/// A search stops at the chains when they stay under this share of the TM-score asked
/// (`MultimerParams::min_tm`). One superposition of the complex gives a chain pair no more than
/// the best superposition of that chain pair alone, but the quick alignment of the chains a search
/// uses may not have found that one, and the chains are aligned again under the superposition
/// of the complex: hence a margin. On 56,776 candidate pairs of development complexes,
/// no hit at 0.5 or at 0.65 has its chains under 0.8 of the threshold; 0.7 leaves room.
const STOP_SHARE: f64 = 0.7;
/// Rounds of opening groups, taking the description of least motion and
/// closing groups, at most (the rounds stop when a round changes nothing).
const DESCRIPTION_PASSES: usize = 3;
/// Rigid groups at most.
pub const MAX_GROUPS: usize = 32;

/// A complex: its chains, in the frame of its file.
pub struct Complex {
    pub name: String,
    /// The chains (C-alpha atoms in single precision, as `prepare` rounds them).
    pub chains: Vec<Structure>,
    /// First residue of each chain in the concatenation of the chains, then
    /// the length of the complex.
    pub offset: Vec<usize>,
    /// The C-alpha atoms of the chains, one chain after the other.
    pub ca: Vec<V3>,
    /// The first chain each chain is a copy of (itself when it is none's):
    /// identical sequence AND within `SAME_CHAIN_RMSD` (used to skip redundant
    /// pairwise alignments).
    pub rep: Vec<usize>,
    /// The first chain each chain has the same protein sequence as (itself when
    /// it is none's): same sequence or >= 90 % contiguous subsequence, regardless
    /// of conformation.
    pub seq_rep: Vec<usize>,
    /// The superposition of each chain onto the chain it is a copy of.
    to_rep: Vec<Transform>,
    /// The chains that are aligned (not copies, long enough), with their
    /// Protein Units.
    prepared: Vec<Option<Prepared>>,
    soa: Vec<SoA>,
    centre: Vec<V3>,
    radius: Vec<f64>,
}

/// The chains of a complex that are copies of an earlier one: for every chain, the first chain
/// it is a copy of (itself when it is none's) and its superposition onto that chain. A copy has
/// the same sequence and lies within `SAME_CHAIN_RMSD` of the chain once superposed.
pub fn copies_of(chains: &[Structure]) -> (Vec<usize>, Vec<Transform>) {
    let n = chains.len();
    let mut rep: Vec<usize> = (0..n).collect();
    let mut to_rep = vec![Transform::identity(); n];
    for k in 1..n {
        if chains[k].len() < MIN_CHAIN {
            continue;
        }
        for r in 0..k {
            if rep[r] != r || chains[r].seq != chains[k].seq {
                continue;
            }
            let (tr, rmsd) = superpose(&chains[k].ca, &chains[r].ca, None);
            if rmsd <= SAME_CHAIN_RMSD {
                rep[k] = r;
                to_rep[k] = tr;
                break;
            }
        }
    }
    (rep, to_rep)
}

fn same_sequence(a: &[u8], b: &[u8]) -> bool {
    if a == b {
        return true;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if short.is_empty() || short.len() * 10 < long.len() * 9 {
        return false;
    }
    if long.windows(short.len()).any(|w| w == short) {
        return true;
    }
    // Opposite-terminus truncations (e.g. one chain missing N-term residues and
    // the other missing C-term residues): require an exact prefix/suffix overlap
    // covering at least 90 % of the longer chain.
    let min_ov = (long.len() * 9).div_ceil(10);
    for ov in min_ov..short.len() {
        if a[a.len() - ov..] == b[..ov] || b[b.len() - ov..] == a[..ov] {
            return true;
        }
    }
    false
}

/// The chains of a complex that are the same protein sequence as an earlier one:
/// identical sequence, or contiguous/terminal-overlap match covering at least
/// 90 % of the longer chain (e.g. minor missing terminal residues), clustered
/// transitively regardless of chain order or conformation.
pub fn sequence_copies_of(chains: &[Structure]) -> Vec<usize> {
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let n = chains.len();
    let mut parent: Vec<usize> = (0..n).collect();
    for k in 1..n {
        if chains[k].len() < MIN_CHAIN {
            continue;
        }
        for r in 0..k {
            if chains[r].len() < MIN_CHAIN {
                continue;
            }
            if same_sequence(&chains[r].seq, &chains[k].seq) {
                let (ra, rb) = (find(&mut parent, r), find(&mut parent, k));
                if ra != rb {
                    let lo = ra.min(rb);
                    let hi = ra.max(rb);
                    parent[hi] = lo;
                }
            }
        }
    }
    (0..n).map(|i| find(&mut parent, i)).collect()
}

impl Complex {
    /// `copies`: chains that are copies of another one are not aligned again
    /// (`SAME_CHAIN_RMSD`).
    pub fn new(name: String, mut chains: Vec<Structure>, pp: &PrepParams, copies: bool) -> Self {
        for s in chains.iter_mut() {
            for c in s.ca.iter_mut() {
                *c = c.map(|v| v as f32 as f64);
            }
        }
        let n = chains.len();
        let (rep, to_rep) = if copies {
            copies_of(&chains)
        } else {
            ((0..n).collect(), vec![Transform::identity(); n])
        };
        let prepared: Vec<Option<Prepared>> = chains
            .par_iter()
            .enumerate()
            .map(|(k, s)| {
                (rep[k] == k && s.len() >= MIN_CHAIN).then(|| {
                    let mut c = s.clone();
                    c.atoms = Vec::new();
                    prepare(c, pp)
                })
            })
            .collect();
        Self::assemble(name, chains, rep, to_rep, prepared)
    }

    /// A complex from its chains as a database holds them (`complexdb`): prepared once, when the
    /// database was made. The chains that are copies of another are found again.
    pub fn from_prepared(name: String, items: Vec<Prepared>) -> Self {
        let chains: Vec<Structure> = items.iter().map(|p| p.s.clone()).collect();
        let (rep, to_rep) = copies_of(&chains);
        let prepared = items
            .into_iter()
            .enumerate()
            .map(|(k, p)| (rep[k] == k && p.len() >= MIN_CHAIN).then_some(p))
            .collect();
        Self::assemble(name, chains, rep, to_rep, prepared)
    }

    fn assemble(
        name: String,
        chains: Vec<Structure>,
        rep: Vec<usize>,
        to_rep: Vec<Transform>,
        prepared: Vec<Option<Prepared>>,
    ) -> Self {
        let n = chains.len();
        let mut offset = Vec::with_capacity(n + 1);
        let mut ca = Vec::new();
        for s in &chains {
            offset.push(ca.len());
            ca.extend_from_slice(&s.ca);
        }
        offset.push(ca.len());
        let soa = chains.iter().map(|s| SoA::new(&s.ca)).collect();
        let centre: Vec<V3> = chains.iter().map(|s| centroid(&s.ca)).collect();
        let radius = chains
            .iter()
            .zip(&centre)
            .map(|(s, c)| s.ca.iter().map(|x| dist2(x, c)).fold(0.0, f64::max).sqrt())
            .collect();
        let seq_rep = sequence_copies_of(&chains);
        Self {
            name,
            chains,
            offset,
            ca,
            rep,
            seq_rep,
            to_rep,
            prepared,
            soa,
            centre,
            radius,
        }
    }

    /// Number of distinct protein sequences among the chains.
    pub fn distinct_sequences(&self) -> usize {
        self.seq_rep
            .iter()
            .enumerate()
            .filter(|&(k, &r)| k == r)
            .count()
    }

    /// The chains that are not copies of another, with what `prepare` made of them (the chains
    /// the prefilter is asked about).
    pub fn distinct_chains(&self) -> impl Iterator<Item = (usize, &Prepared)> {
        self.prepared
            .iter()
            .enumerate()
            .filter_map(|(k, p)| Some((k, p.as_ref()?)))
    }

    /// Residues of all chains.
    pub fn len(&self) -> usize {
        self.ca.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ca.is_empty()
    }

    /// The chain of a residue of the concatenation.
    pub fn chain_of(&self, res: usize) -> usize {
        self.offset.partition_point(|&o| o <= res) - 1
    }

    /// Chains aligned by the pairwise engine (the others are copies or too short).
    pub fn aligned_chains(&self) -> usize {
        self.prepared.iter().filter(|p| p.is_some()).count()
    }

    /// Chains long enough to be paired (`MIN_CHAIN` residues), copies included.
    pub fn pairable_chains(&self) -> usize {
        self.chains.iter().filter(|c| c.len() >= MIN_CHAIN).count()
    }
}

/// Residue pairs farther apart than this under their superposition are no part of an alignment:
/// the rule of TM-align and US-align, 1.5 Lmin^0.3 + 3.5 Å with Lmin the length of the smaller
/// complex. Applied to every solution as it is reported, and to its TM-scores.
pub fn d8(lmin: usize) -> f64 {
    1.5 * (lmin as f64).powf(0.3) + 3.5
}

/// The superposition that maximises the kernel sum of the pairs lying within `cut2` (a square
/// distance) of each other, a pair farther counting nothing; reweighted fits from `tr0`. Returns
/// it and that sum.
fn fit_within(
    q: &[V3],
    t: &[V3],
    pairs: &[(u32, u32)],
    tr0: Transform,
    inv_d02: f64,
    cut2: f64,
    iters: usize,
) -> (Transform, f64) {
    let xs: Vec<V3> = pairs.iter().map(|&(i, _)| q[i as usize]).collect();
    let ys: Vec<V3> = pairs.iter().map(|&(_, j)| t[j as usize]).collect();
    let kernels = |tr: &Transform, k: &mut Vec<f64>| -> f64 {
        k.clear();
        k.extend(xs.iter().zip(&ys).map(|(x, y)| {
            let d2 = dist2(&tr.apply(x), y);
            if d2 <= cut2 {
                tm::kernel(d2, inv_d02)
            } else {
                0.0
            }
        }));
        k.iter().sum::<f64>() + 0.0
    };
    let mut k = Vec::with_capacity(pairs.len());
    let (mut best_tr, mut best) = (tr0, kernels(&tr0, &mut k));
    let mut w = Vec::with_capacity(pairs.len());
    for _ in 0..iters {
        w.clear();
        w.extend(k.iter().map(|v| v * v));
        if w.iter().filter(|&&v| v > 0.0).count() < 3 {
            break;
        }
        let (nt, _) = superpose(&xs, &ys, Some(&w));
        let s = kernels(&nt, &mut k);
        if s > best + 1e-9 {
            best = s;
            best_tr = nt;
        } else {
            break;
        }
    }
    (best_tr, best)
}

/// The residue pairs of a solution that lie within `cut2` of each other under the superposition
/// of their group (the others leave the alignment, a chain pair left without pairs leaves the
/// solution, and any group left without pairs is pruned with `pair_group`, `sizes`, and `chance`
/// updated); `raw` and each chain pair's `raw` become the kernel sums of what stays, at `inv_d02`.
fn keep_within(
    s: &mut Solution,
    q: &Complex,
    t: &Complex,
    cut2: f64,
    inv_d02: f64,
    chance_lnorm: usize,
    chance_mode: Mode,
) {
    let groups = s.groups.clone();
    let mut group_counts = vec![0usize; groups.len()];
    for c in &mut s.matches {
        let (mut pairs, mut pair_group) = (Vec::new(), Vec::new());
        let mut raw = 0.0;
        for (&(i, j), &g) in c.pairs.iter().zip(&c.pair_group) {
            let d2 = dist2(
                &groups[g as usize].apply(&q.ca[i as usize]),
                &t.ca[j as usize],
            );
            if d2 <= cut2 {
                pairs.push((i, j));
                pair_group.push(g);
                group_counts[g as usize] += 1;
                raw += tm::kernel(d2, inv_d02);
            }
        }
        c.pairs = pairs;
        c.pair_group = pair_group;
        c.raw = raw;
    }
    s.matches.retain(|c| !c.pairs.is_empty());
    if groups.len() > 1 && group_counts.contains(&0) {
        let mut remap = vec![u16::MAX; groups.len()];
        let mut new_groups = Vec::with_capacity(groups.len());
        let mut new_sizes = Vec::with_capacity(s.sizes.len());
        for (old, &cnt) in group_counts.iter().enumerate() {
            if cnt > 0 {
                remap[old] = new_groups.len() as u16;
                new_groups.push(groups[old]);
                new_sizes.push(s.sizes.get(old).copied().unwrap_or(cnt));
            }
        }
        for c in &mut s.matches {
            for g in &mut c.pair_group {
                *g = remap[*g as usize];
            }
        }
        s.groups = new_groups;
        s.sizes = new_sizes;
        s.chance = s
            .sizes
            .iter()
            .filter(|&&sz| sz > 0)
            .map(|&sz| chance_of(sz, chance_lnorm, t.len(), chance_mode))
            .sum();
    }
    // (+ 0.0: an empty sum is -0.0)
    s.raw = s.matches.iter().map(|c| c.raw).sum::<f64>() + 0.0;
}

fn centroid(x: &[V3]) -> V3 {
    let n = x.len().max(1) as f64;
    let mut c = [0.0; 3];
    for p in x {
        for d in 0..3 {
            c[d] += p[d];
        }
    }
    [c[0] / n, c[1] / n, c[2] / n]
}

/// A rigid piece of the alignment of a query chain with a target chain: a
/// body of their flexible alignment.
#[derive(Clone, Debug)]
pub struct Unit {
    pub q: usize,
    pub t: usize,
    /// Its residue pairs (query, target): indices in the concatenated chains.
    pub pairs: Vec<(u32, u32)>,
    /// Its superposition: the query onto the target.
    pub tr: Transform,
    /// Residues of the piece in the chain that was cut (its size for the
    /// chance score).
    pub size: usize,
    xs: Vec<V3>,
    ys: Vec<V3>,
}

impl Unit {
    fn new(
        q: usize,
        t: usize,
        pairs: Vec<(u32, u32)>,
        tr: Transform,
        size: usize,
        a: &Complex,
        b: &Complex,
    ) -> Self {
        let xs = pairs.iter().map(|&(i, _)| a.ca[i as usize]).collect();
        let ys = pairs.iter().map(|&(_, j)| b.ca[j as usize]).collect();
        Self {
            q,
            t,
            pairs,
            tr,
            size,
            xs,
            ys,
        }
    }

    /// Kernel sum of its pairs when the query is moved by `tr`.
    fn score(&self, tr: &Transform, inv_d02: f64) -> f64 {
        self.xs
            .iter()
            .zip(&self.ys)
            .map(|(x, y)| tm::kernel(dist2(&tr.apply(x), y), inv_d02))
            .sum()
    }

    /// `score` on one pair in `stride`, times `stride`: enough to rank the
    /// candidate superpositions of the complex.
    fn rough_score(&self, tr: &Transform, inv_d02: f64, stride: usize) -> f64 {
        let sum: f64 = self
            .xs
            .iter()
            .zip(&self.ys)
            .step_by(stride)
            .map(|(x, y)| tm::kernel(dist2(&tr.apply(x), y), inv_d02))
            .sum();
        sum * stride as f64
    }
}

/// Pieces of every chain pair.
#[derive(Default)]
struct PieceSet {
    units: Vec<Unit>,
    /// The pieces of chain pair (i, j): `units[cell[i * n + j]]`.
    cell: Vec<Range<usize>>,
}

/// The alignments of the chain pairs.
struct Pairwise {
    /// The pieces as the pairwise engine gives them: those of a chain pair
    /// need not follow each other in the same order in the two chains (a
    /// chain that is a circular permutation of its partner).
    all: PieceSet,
    /// The same with, in every chain pair, only its longest set of residue
    /// pairs in sequence order in both chains (`in_order`): what an
    /// alignment in sequence order can hold. The rigid solution is built on
    /// these, so that its TM-score is the quantity US-align defines.
    ordered: PieceSet,
    /// The rigid superposition of each chain pair.
    rigid: Vec<Option<Transform>>,
    /// Standalone chain-pair rigid TM-scores (shorter chain, longer chain) from Step 1.
    chain_tm: Vec<(f64, f64)>,
    /// Size of each chain pair for the chance score.
    size: Vec<usize>,
    /// Pairwise alignments computed.
    aligned: usize,
}

/// For residue pairs (query, target) of one chain pair, whether each belongs
/// to the longest set of pairs that is in order in both chains (among sets of
/// that length, the one ending on the last pair, in the query's order, that
/// can end one).
fn in_order(pairs: &[(u32, u32)]) -> Vec<bool> {
    let mut by_q: Vec<usize> = (0..pairs.len()).collect();
    by_q.sort_by_key(|&k| pairs[k]);
    // the longest increasing run of target residues: `tails[l]` is the pair that ends the
    // best run of length l + 1 so far, `prev` the pair before each pair in its run
    let mut tails: Vec<usize> = Vec::new();
    let mut prev = vec![usize::MAX; pairs.len()];
    for &k in &by_q {
        let pos = tails.partition_point(|&e| pairs[e].1 < pairs[k].1);
        if pos > 0 {
            prev[k] = tails[pos - 1];
        }
        if pos == tails.len() {
            tails.push(k);
        } else {
            tails[pos] = k;
        }
    }
    let mut keep = vec![false; pairs.len()];
    let mut k = tails.last().copied().unwrap_or(usize::MAX);
    while k != usize::MAX {
        keep[k] = true;
        k = prev[k];
    }
    keep
}

fn pairwise(q: &Complex, t: &Complex, p: &AlignParams) -> Pairwise {
    let (m, n) = (q.chains.len(), t.chains.len());
    let mut jobs: Vec<(usize, usize)> = Vec::new();
    for i in (0..m).filter(|&i| q.prepared[i].is_some()) {
        for j in (0..n).filter(|&j| t.prepared[j].is_some()) {
            jobs.push((i, j));
        }
    }
    let done: Vec<(PairResult, (f64, f64))> = jobs
        .par_iter()
        .map_init(DpWork::default, |w, &(i, j)| {
            let (a, b) = (
                q.prepared[i].as_ref().unwrap(),
                t.prepared[j].as_ref().unwrap(),
            );
            let r = align_pair(a, b, p, w);
            let tms = (r.tm_rigid(), crate::output::tm_rigid_max(&r, a, b));
            (r, tms)
        })
        .collect();
    let mut at = vec![usize::MAX; m * n];
    for (k, &(i, j)) in jobs.iter().enumerate() {
        at[i * n + j] = k;
    }
    let mut units: Vec<Unit> = Vec::new();
    let mut cell = Vec::with_capacity(m * n);
    let mut ordered = PieceSet::default();
    let mut rigid = Vec::with_capacity(m * n);
    let mut chain_tm = Vec::with_capacity(m * n);
    let mut size = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            let start = units.len();
            let ordered_start = ordered.units.len();
            let k = at[q.rep[i] * n + t.rep[j]];
            let short = q.chains[i].len().min(t.chains[j].len());
            if k == usize::MAX || short < MIN_CHAIN {
                cell.push(start..start);
                ordered.cell.push(ordered_start..ordered_start);
                rigid.push(None);
                chain_tm.push((0.0, 0.0));
                size.push(short);
                continue;
            }
            let (r, tms) = &done[k];
            chain_tm.push(*tms);
            // from chain i to the chain it copies, the alignment of the two chains aligned,
            // and from the chain that chain j copies to chain j
            let (into, out) = (q.to_rep[i], t.to_rep[j].inverse());
            let place = |tr: &Transform| into.then(tr).then(&out);
            let (qo, to) = (q.offset[i] as u32, t.offset[j] as u32);
            let aln = &r.flex;
            let mut pairs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); aln.segs.len()];
            for (x, &(a, b)) in aln.pairs.iter().enumerate() {
                let (a, b) = if r.reversed { (b, a) } else { (a, b) };
                pairs[aln.pair_seg[x] as usize].push((qo + a, to + b));
            }
            let mut total = 0;
            for (s, prs) in aln.segs.iter().zip(pairs) {
                total += s.qe + 1 - s.qs;
                // (a piece without three pairs has no superposition to offer)
                if prs.len() < 3 {
                    continue;
                }
                let tr = if r.reversed { s.tr.inverse() } else { s.tr };
                units.push(Unit::new(i, j, prs, place(&tr), s.qe + 1 - s.qs, q, t));
            }
            cell.push(start..units.len());
            // the same pieces with the residue pairs that are in sequence order across them
            let pieces = &units[start..];
            let together: Vec<(u32, u32)> = pieces
                .iter()
                .flat_map(|u| u.pairs.iter().copied())
                .collect();
            let keep = in_order(&together);
            let mut at_pair = 0;
            for u in pieces {
                let kept: Vec<(u32, u32)> = u
                    .pairs
                    .iter()
                    .zip(&keep[at_pair..])
                    .filter(|(_, &k)| k)
                    .map(|(p, _)| *p)
                    .collect();
                at_pair += u.pairs.len();
                if kept.len() >= 3 {
                    ordered
                        .units
                        .push(Unit::new(i, j, kept, u.tr, u.size, q, t));
                }
            }
            ordered.cell.push(ordered_start..ordered.units.len());
            rigid.push(r.rigid.segs.first().map(|s| {
                place(&if r.rigid_reversed {
                    s.tr.inverse()
                } else {
                    s.tr
                })
            }));
            size.push(total.max(1));
        }
    }
    Pairwise {
        all: PieceSet { units, cell },
        ordered,
        rigid,
        chain_tm,
        size,
        aligned: jobs.len(),
    }
}

/// One-to-one pairing of rows with columns that maximises the sum of
/// `w[i * n + j]` (all >= 0): the Hungarian method, exact. Returns the column
/// of each row (`None`: left out, or paired at a score of 0) and the sum.
pub fn assign(w: &[f64], m: usize, n: usize) -> (Vec<Option<usize>>, f64) {
    if m == 0 || n == 0 {
        return (vec![None; m], 0.0);
    }
    if m > n {
        let mut wt = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                wt[j * m + i] = w[i * n + j];
            }
        }
        let (rows, total) = assign(&wt, n, m);
        let mut out = vec![None; m];
        for (j, r) in rows.iter().enumerate() {
            if let Some(i) = r {
                out[*i] = Some(j);
            }
        }
        return (out, total);
    }
    // rows <= columns: the costs -w (sanitized to finite >= 0 so NaN/-inf cannot stall)
    let weight = |r: usize, c: usize| -> f64 {
        let x = w[r * n + c];
        if x.is_finite() && x > 0.0 {
            x
        } else {
            0.0
        }
    };
    let inf = f64::INFINITY;
    let mut u = vec![0.0; m + 1];
    let mut v = vec![0.0; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    let mut minv = vec![inf; n + 1];
    let mut used = vec![false; n + 1];
    for i in 1..=m {
        p[0] = i;
        let mut j0 = 0;
        minv.fill(inf);
        used.fill(false);
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let (mut delta, mut j1) = (inf, 0);
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let cur = -weight(i0 - 1, j - 1) - u[i0] - v[j];
                if cur < minv[j] {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if minv[j] < delta {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut out = vec![None; m];
    let mut total = 0.0;
    for j in 1..=n {
        if p[j] > 0 {
            let x = weight(p[j] - 1, j - 1);
            if x > 0.0 {
                out[p[j] - 1] = Some(j - 1);
                total += x;
            }
        }
    }
    (out, total)
}

/// Score of every chain pair under one superposition of the complex: the
/// kernel sums of its pieces.
fn cell_scores(ps: &PieceSet, tr: &Transform, inv_d02: f64) -> Vec<f64> {
    ps.cell
        .iter()
        .map(|r| {
            ps.units[r.clone()]
                .iter()
                .map(|u| u.score(tr, inv_d02))
                .sum()
        })
        .collect()
}

/// The residue pairs of a chain pair aligned under a superposition of the
/// complex (gap-free dynamic programme at the scale of the search), and their
/// kernel sum at the reported scale.
#[allow(clippy::too_many_arguments)]
fn chain_pairs(
    q: &Complex,
    t: &Complex,
    i: usize,
    j: usize,
    tr: &Transform,
    inv_d02: f64,
    inv_d02s: f64,
    work: &mut DpWork,
) -> (Vec<(u32, u32)>, f64) {
    let x: Vec<V3> = q.chains[i].ca.iter().map(|p| tr.apply(p)).collect();
    let mut found = Vec::new();
    work.align_free_f(&x, &t.soa[j], inv_d02s as f32, &mut found);
    let (qo, to) = (q.offset[i] as u32, t.offset[j] as u32);
    let y = &t.chains[j].ca;
    let mut raw = 0.0;
    let pairs = found
        .iter()
        .map(|&(a, b)| {
            raw += tm::kernel(dist2(&x[a as usize], &y[b as usize]), inv_d02);
            (qo + a, to + b)
        })
        .collect();
    (pairs, raw)
}

/// The rigid solution: one superposition of the complex.
struct Rigid {
    tr: Transform,
    raw: f64,
    /// The chain pairs aligned again under `tr` where that scores more than
    /// their pieces do: their residue pairs.
    whole: Vec<Option<Vec<(u32, u32)>>>,
}

/// The pairs of the chain pairs of `map`: those of `whole` where it has them,
/// those of the pieces elsewhere.
fn mapped_pairs(
    ps: &PieceSet,
    map: &[Option<usize>],
    n: usize,
    whole: &[Option<Vec<(u32, u32)>>],
    out: &mut Vec<(u32, u32)>,
) {
    out.clear();
    for (i, j) in map.iter().enumerate().filter_map(|(i, j)| Some((i, (*j)?))) {
        let k = i * n + j;
        match &whole[k] {
            Some(prs) => out.extend_from_slice(prs),
            None => {
                for u in &ps.units[ps.cell[k].clone()] {
                    out.extend_from_slice(&u.pairs);
                }
            }
        }
    }
}

/// A candidate superposition of the complex, fitted on the pairs it keeps
/// and then on the chains aligned again under it.
fn refine(
    q: &Complex,
    t: &Complex,
    ps: &PieceSet,
    tr0: Transform,
    inv_d02: f64,
    inv_d02s: f64,
    work: &mut DpWork,
) -> Rigid {
    let (m, n) = (q.chains.len(), t.chains.len());
    let none: Vec<Option<Vec<(u32, u32)>>> = vec![None; m * n];
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    let mut tr = tr0;
    let mut best = f64::NEG_INFINITY;
    for _ in 0..FIT_ROUNDS {
        let (map, _) = assign(&cell_scores(ps, &tr, inv_d02), m, n);
        mapped_pairs(ps, &map, n, &none, &mut pairs);
        let (fitted, raw) = irls(&q.ca, &t.ca, &pairs, tr, inv_d02, 4, &mut work.fit);
        if raw <= best + 1e-6 {
            break;
        }
        best = raw;
        tr = fitted;
    }
    let mut sol: Option<Rigid> = None;
    for _ in 0..POLISH_ROUNDS {
        let mut w = cell_scores(ps, &tr, inv_d02);
        let mut whole = none.clone();
        // what the pieces of the best partner of each chain score under this superposition
        let row: Vec<f64> = (0..m)
            .map(|i| w[i * n..(i + 1) * n].iter().copied().fold(0.0, f64::max))
            .collect();
        let col: Vec<f64> = (0..n)
            .map(|j| (0..m).map(|i| w[i * n + j]).fold(0.0, f64::max))
            .collect();
        for i in (0..m).filter(|&i| q.chains[i].len() >= MIN_CHAIN) {
            let c = tr.apply(&q.centre[i]);
            for j in (0..n).filter(|&j| t.chains[j].len() >= MIN_CHAIN) {
                let reach = q.radius[i] + t.radius[j] + REACH;
                if dist2(&c, &t.centre[j]) > reach * reach {
                    continue;
                }
                // two chains that have pieces in common, and whose pieces score next to nothing
                // here beside what each scores with its best partner, do not lie on each other
                // under this superposition: nothing to align again (in a ring of copies every
                // chain is within reach of many, and lies on one)
                let k = i * n + j;
                if !ps.cell[k].is_empty() && w[k] < POLISH_SHARE * row[i].min(col[j]) {
                    continue;
                }
                let (prs, raw) = chain_pairs(q, t, i, j, &tr, inv_d02, inv_d02s, work);
                if raw > w[i * n + j] {
                    w[i * n + j] = raw;
                    whole[i * n + j] = Some(prs);
                }
            }
        }
        let (map, raw) = assign(&w, m, n);
        if sol.as_ref().is_some_and(|s| raw <= s.raw + 1e-6) {
            break;
        }
        mapped_pairs(ps, &map, n, &whole, &mut pairs);
        sol = Some(Rigid { tr, raw, whole });
        let (fitted, fit_raw) = irls(&q.ca, &t.ca, &pairs, tr, inv_d02, 4, &mut work.fit);
        if fit_raw <= raw + 1e-6 {
            break;
        }
        tr = fitted;
    }
    sol.unwrap_or(Rigid {
        tr,
        raw: 0.0,
        whole: none,
    })
}

/// The alignment of a query chain with a target chain in a solution.
#[derive(Clone, Debug)]
pub struct ChainMatch {
    pub q: usize,
    pub t: usize,
    /// Kernel sum of its pairs (d0 of `ComplexResult::lnorm`).
    pub raw: f64,
    /// Residue pairs (query, target): indices in the concatenated chains.
    pub pairs: Vec<(u32, u32)>,
    /// The rigid group of each pair.
    pub pair_group: Vec<u16>,
    /// Standalone chain-pair rigid TM-score from Step 1, normalised by the shorter chain.
    pub chain_tm_rigid: f64,
    /// Standalone chain-pair rigid TM-score from Step 1, normalised by the longer chain.
    pub chain_tm_rigid_max: f64,
}

/// Quality metrics of one paired chain pair in a solution.
#[derive(Clone, Copy, Debug)]
pub struct ChainMetrics {
    pub rmsd: f64,
    pub n_core: usize,
    pub rmsd_core: f64,
    /// Chain-level TM-score under the solution's superposition(s), at each chain's own d0.
    pub in_place_tm1: f64,
    pub in_place_tm2: f64,
    /// Whether the two chains independently share a fold (standalone chain TM >= 0.5, or
    /// short peptide within 3 Å).
    pub similar: bool,
}

/// Internal rigidity metrics of one rigid group in a solution.
#[derive(Clone, Copy, Debug)]
pub struct GroupMetrics {
    pub n_aligned: usize,
    pub n_core: usize,
    pub rmsd: f64,
    pub rmsd_core: f64,
}

/// How a rigid group moved against the first group: the motion that takes
/// the group from where the first group's superposition puts it to where its
/// own does, read as a turn about an axis and a slide along that axis.
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    /// Angle of the turn (degrees).
    pub turn: f64,
    /// Displacement along the axis of the turn (Å).
    pub along: f64,
    /// Distance between the two places of the centre of the residues the
    /// group holds (Å).
    pub shift: f64,
    /// Direction of the axis and its point nearest to that centre, in the
    /// frame of complex 2.
    pub axis: V3,
    pub point: V3,
}

/// A solution: rigid groups, each with one superposition of the query onto
/// the target, and the chain pairs they align.
#[derive(Clone, Debug, Default)]
pub struct Solution {
    /// The superposition of each rigid group, the largest group first.
    pub groups: Vec<Transform>,
    /// Residues of each group (as the chance score counts them).
    pub sizes: Vec<usize>,
    /// The chain pairs, in the order of the query chains.
    pub matches: Vec<ChainMatch>,
    /// Kernel sum of all pairs.
    pub raw: f64,
    /// Chance score of the groups.
    pub chance: f64,
}

impl Solution {
    /// The target chain of each query chain.
    pub fn map(&self, m: usize) -> Vec<Option<usize>> {
        let mut out = vec![None; m];
        for c in &self.matches {
            out[c.q] = Some(c.t);
        }
        out
    }

    /// How group `g` moved against the superposition `against` (see
    /// `Motion`): that of the first group, or that of the complex as one
    /// rigid body.
    pub fn motion(&self, q: &Complex, g: usize, against: &Transform) -> Motion {
        let held: Vec<V3> = self
            .matches
            .iter()
            .flat_map(|c| {
                c.pairs
                    .iter()
                    .zip(&c.pair_group)
                    .filter(move |(_, &pg)| pg as usize == g)
                    .map(|(&(i, _), _)| q.ca[i as usize])
            })
            .collect();
        let m = crate::geom::screw_motion(&self.groups[g], against, &held);
        Motion {
            turn: m.turn_deg,
            along: m.along_axis,
            shift: m.centre_shift,
            axis: m.axis,
            point: m.axis_point,
        }
    }
}

/// Result of aligning two complexes.
///
/// Two kernel scales are used. The rigid solution is found and scored at
/// d0 of the smaller complex, as the TM-score of a complex is defined: it
/// grows with the complex (8.4 Å for 574 residues, 13.8 Å for 2,000), and at
/// that scale a group of chains that turned by fifteen degrees still scores
/// nearly in full. The rigid groups are therefore chosen at the fixed scale
/// of the local mode (`LOCAL_D0_LEN`: 3.65 Å whatever the sizes), with the
/// chance model of that mode.
pub struct ComplexResult {
    /// One superposition for the whole complex, the residue pairs of every
    /// chain pair in sequence order (`raw`: d0 of `lnorm`): the alignment the
    /// TM-score of a complex is defined on.
    pub rigid: Solution,
    /// The same superposition with the pieces of a chain pair in any order:
    /// more than `rigid` only where a chain is a circular permutation of its
    /// partner (its pieces follow each other differently in the two chains).
    pub permuted: Solution,
    /// As many rigid groups as pay for themselves (`raw` and `chance`: the
    /// fixed scale of the groups).
    pub flex: Solution,
    pub len1: usize,
    pub len2: usize,
    /// The smaller complex: its d0 scales the kernel of the rigid solution.
    pub lnorm: usize,
    /// TM-score of the rigid solution normalised by complex 1 and by complex
    /// 2, each with its d0 and the superposition fitted for it.
    pub tm1: f64,
    pub tm2: f64,
    /// The same for `permuted` (`tm1` and `tm2` when no chain pair holds
    /// pieces out of sequence order).
    pub tm1_permuted: f64,
    pub tm2_permuted: f64,
    /// Kernel sum of the groups' solution at d0 of `lnorm`.
    pub flex_raw: f64,
    /// Kernel sums at the scale of the groups: one group (the superposition
    /// of the rigid solution fitted at that scale), and its chance score.
    pub one_raw: f64,
    pub one_chance: f64,
    /// Pairwise alignments computed (chain pairs less the copies).
    pub aligned: usize,
    /// TM-score by the smaller complex when every chain is superposed on its partner alone: the
    /// chains paired one to one, each chain pair with every one of its pieces under its own
    /// superposition. What the complexes share chain by chain, whatever the arrangement of the
    /// chains: the rigid solution adds the constraint of one superposition for all.
    pub tm_chains: f64,
    /// The complex was not superposed: its chains stay under the TM-score a search asks
    /// (`MultimerParams::min_tm`). Only `tm_chains`, the lengths and `aligned` are set.
    pub stopped: bool,
}

impl ComplexResult {
    /// Whether `c` meets the minimum paired-residue threshold of `paired`.
    pub fn is_paired_chain(&self, c: &ChainMatch, q: &Complex, t: &Complex) -> bool {
        let short = q.chains[c.q].len().min(t.chains[c.t].len());
        c.pairs.len() >= MIN_PAIRED.min(short.div_ceil(2))
    }

    /// Chain pairs of the rigid solution superposed for good: holding `MIN_PAIRED` residue pairs
    /// (within d8), or half the shorter chain when that is fewer. What "chains paired" counts.
    pub fn paired(&self, q: &Complex, t: &Complex) -> usize {
        self.rigid
            .matches
            .iter()
            .filter(|c| self.is_paired_chain(c, q, t))
            .count()
    }

    /// Per-chain structural quality metrics of `c` inside solution `s`.
    pub fn chain_metrics(
        &self,
        s: &Solution,
        c: &ChainMatch,
        q: &Complex,
        t: &Complex,
    ) -> ChainMetrics {
        let l1 = q.chains[c.q].len().max(1);
        let l2 = t.chains[c.t].len().max(1);
        let inv1 = 1.0 / tm::d0(l1).powi(2);
        let inv2 = 1.0 / tm::d0(l2).powi(2);
        let (mut sum, mut core, mut core_sum, mut k1, mut k2) = (0.0, 0usize, 0.0, 0.0, 0.0);
        for (&(i, j), &g) in c.pairs.iter().zip(&c.pair_group) {
            let Some(tr) = s.groups.get(g as usize) else {
                continue;
            };
            let d2 = dist2(&tr.apply(&q.ca[i as usize]), &t.ca[j as usize]);
            sum += d2;
            k1 += tm::kernel(d2, inv1);
            k2 += tm::kernel(d2, inv2);
            if d2 <= 25.0 {
                core += 1;
                core_sum += d2;
            }
        }
        let n = c.pairs.len();
        let rmsd = if n > 0 { (sum / n as f64).sqrt() } else { 0.0 };
        let rmsd_core = if core > 0 {
            (core_sum / core as f64).sqrt()
        } else {
            0.0
        };
        let short = l1.min(l2);
        let similar = c.chain_tm_rigid >= 0.5
            || c.chain_tm_rigid_max >= 0.5
            || (short < 20 && n >= MIN_PAIRED.min(short.div_ceil(2)) && rmsd <= 3.0);
        ChainMetrics {
            rmsd,
            n_core: core,
            rmsd_core,
            in_place_tm1: k1 / l1 as f64,
            in_place_tm2: k2 / l2 as f64,
            similar,
        }
    }

    /// Paired chains of the rigid solution that also independently resemble their partner.
    pub fn similar_paired(&self, q: &Complex, t: &Complex) -> usize {
        self.rigid
            .matches
            .iter()
            .filter(|c| {
                self.is_paired_chain(c, q, t) && self.chain_metrics(&self.rigid, c, q, t).similar
            })
            .count()
    }

    /// Internal rigidity metrics of group `g` in solution `s`.
    pub fn group_metrics(&self, s: &Solution, g: usize, q: &Complex, t: &Complex) -> GroupMetrics {
        let Some(tr) = s.groups.get(g) else {
            return GroupMetrics {
                n_aligned: 0,
                n_core: 0,
                rmsd: 0.0,
                rmsd_core: 0.0,
            };
        };
        let (mut n, mut sum, mut core, mut core_sum) = (0usize, 0.0, 0usize, 0.0);
        for c in &s.matches {
            for (&(i, j), &pg) in c.pairs.iter().zip(&c.pair_group) {
                if pg as usize != g {
                    continue;
                }
                let d2 = dist2(&tr.apply(&q.ca[i as usize]), &t.ca[j as usize]);
                n += 1;
                sum += d2;
                if d2 <= 25.0 {
                    core += 1;
                    core_sum += d2;
                }
            }
        }
        GroupMetrics {
            n_aligned: n,
            n_core: core,
            rmsd: if n > 0 { (sum / n as f64).sqrt() } else { 0.0 },
            rmsd_core: if core > 0 {
                (core_sum / core as f64).sqrt()
            } else {
                0.0
            },
        }
    }

    /// Rotation (degrees) and RMSD (Å) of chain pair `c`'s own optimal superposition
    /// relative to group `g` in solution `s` (flags chains that rotated inside their group).
    pub fn chain_turn_from_group(
        &self,
        s: &Solution,
        c: &ChainMatch,
        g: usize,
        q: &Complex,
        t: &Complex,
    ) -> Option<(f64, f64)> {
        let gtr = s.groups.get(g)?;
        let prs: Vec<(u32, u32)> = c
            .pairs
            .iter()
            .zip(&c.pair_group)
            .filter(|(_, &pg)| pg as usize == g)
            .map(|(&p, _)| p)
            .collect();
        if prs.len() < 3 {
            return None;
        }
        let inv = 1.0 / tm::d0(LOCAL_D0_LEN).powi(2);
        let mut fit = crate::dp::FitWork::default();
        let (own_tr, _) = irls(&q.ca, &t.ca, &prs, *gtr, inv, 6, &mut fit);
        let turn = own_tr.rotation_angle_to(gtr).to_degrees();
        let sq: f64 = prs
            .iter()
            .map(|&(i, j)| dist2(&own_tr.apply(&q.ca[i as usize]), &t.ca[j as usize]))
            .sum();
        Some((turn, (sq / prs.len() as f64).sqrt()))
    }

    /// TM-score of the rigid solution by the smaller complex.
    pub fn tm_rigid(&self) -> f64 {
        self.rigid.raw / self.lnorm.max(1) as f64
    }
    /// TM-score of the groups' solution by the smaller complex: every residue
    /// pair under the superposition of its group.
    pub fn tm_flex(&self) -> f64 {
        self.flex_raw / self.lnorm.max(1) as f64
    }
    /// Score per residue of the smaller complex at the scale of the groups:
    /// one group, and the groups chosen.
    pub fn fine(&self) -> (f64, f64) {
        let l = self.lnorm.max(1) as f64;
        (self.one_raw / l, self.flex.raw / l)
    }
}

/// The pieces as the rigid groups see them: the pieces of every chain pair
/// and, for the chain pairs aligned again under the rigid solution, those
/// pairs as one more piece that stands for the whole chain pair.
struct Pieces<'a> {
    set: &'a PieceSet,
    size: &'a [usize],
    whole: &'a [Option<Unit>],
    chain_tm: &'a [(f64, f64)],
    m: usize,
    n: usize,
    /// The chance score of a group: the length whose d0 scales the kernel,
    /// the length of the target complex, and the model (`chance_of`).
    lnorm: usize,
    lt: usize,
    mode: Mode,
}

/// Where the pieces stand with a set of groups: the best score of each piece
/// among the groups and the group that gives it.
#[derive(Clone)]
struct Standing {
    unit: Vec<(f64, u16)>,
    whole: Vec<(f64, u16)>,
}

/// What a set of groups is worth: the chains paired, the kernel sum, the
/// chance score of the groups.
struct Worth {
    map: Vec<Option<usize>>,
    raw: f64,
    chance: f64,
    sizes: Vec<usize>,
    /// The chain pairs that count as one piece (`Pieces::whole`).
    as_whole: Vec<bool>,
}

impl Worth {
    fn objective(&self) -> f64 {
        self.raw - self.chance
    }
}

impl Pieces<'_> {
    /// Scores of every piece under one superposition.
    fn scores(&self, tr: &Transform, inv_d02: f64) -> (Vec<f64>, Vec<f64>) {
        let unit = self
            .set
            .units
            .iter()
            .map(|u| u.score(tr, inv_d02))
            .collect();
        let whole = self
            .whole
            .iter()
            .map(|w| w.as_ref().map_or(0.0, |u| u.score(tr, inv_d02)))
            .collect();
        (unit, whole)
    }

    /// `st` with one more group, number `g`, of scores `extra`: each piece
    /// goes to it when it scores more there.
    fn with(&self, st: &Standing, extra: &(Vec<f64>, Vec<f64>), g: u16) -> Standing {
        let join = |cur: &[(f64, u16)], new: &[f64]| -> Vec<(f64, u16)> {
            cur.iter()
                .zip(new)
                .map(|(&(s, at), &x)| if x > s { (x, g) } else { (s, at) })
                .collect()
        };
        Standing {
            unit: join(&st.unit, &extra.0),
            whole: join(&st.whole, &extra.1),
        }
    }

    /// The chains paired with `groups` groups at the standing `st`, and what
    /// the solution is worth.
    fn worth(&self, st: &Standing, groups: usize) -> Worth {
        let (m, n) = (self.m, self.n);
        let mut val = vec![0.0; m * n];
        let mut as_whole = vec![false; m * n];
        for k in 0..m * n {
            let body: f64 = st.unit[self.set.cell[k].clone()].iter().map(|x| x.0).sum();
            let whole = st.whole[k].0;
            as_whole[k] = whole > body;
            val[k] = body.max(whole);
        }
        let (map, raw) = assign(&val, m, n);
        let mut sizes = vec![0usize; groups];
        for (i, j) in map.iter().enumerate().filter_map(|(i, j)| Some((i, (*j)?))) {
            let k = i * n + j;
            if as_whole[k] {
                sizes[st.whole[k].1 as usize] += self.size[k];
            } else {
                for u in self.set.cell[k].clone() {
                    sizes[st.unit[u].1 as usize] += self.set.units[u].size;
                }
            }
        }
        let chance = sizes
            .iter()
            .filter(|&&s| s > 0)
            .map(|&s| chance_of(s, self.lnorm, self.lt, self.mode))
            .sum();
        Worth {
            map,
            raw,
            chance,
            sizes,
            as_whole,
        }
    }

    /// The pairs each group holds in the solution `w`.
    fn group_pairs(&self, st: &Standing, w: &Worth, groups: usize) -> Vec<Vec<(u32, u32)>> {
        let mut out = vec![Vec::new(); groups];
        for (i, j) in w
            .map
            .iter()
            .enumerate()
            .filter_map(|(i, j)| Some((i, (*j)?)))
        {
            let k = i * self.n + j;
            if w.as_whole[k] {
                if let Some(u) = &self.whole[k] {
                    out[st.whole[k].1 as usize].extend_from_slice(&u.pairs);
                }
            } else {
                for u in self.set.cell[k].clone() {
                    out[st.unit[u].1 as usize].extend_from_slice(&self.set.units[u].pairs);
                }
            }
        }
        out
    }

    /// The solution `w` as it is reported.
    fn solution(&self, st: &Standing, w: &Worth, groups: &[Transform], inv_d02: f64) -> Solution {
        // the groups that hold pieces, the largest first
        let mut order: Vec<usize> = (0..groups.len()).filter(|&g| w.sizes[g] > 0).collect();
        order.sort_by_key(|&g| (std::cmp::Reverse(w.sizes[g]), g));
        let mut rank = vec![u16::MAX; groups.len()];
        for (r, &g) in order.iter().enumerate() {
            rank[g] = r as u16;
        }
        let mut matches = Vec::new();
        for (i, j) in w
            .map
            .iter()
            .enumerate()
            .filter_map(|(i, j)| Some((i, (*j)?)))
        {
            let k = i * self.n + j;
            let (chain_tm_rigid, chain_tm_rigid_max) = self.chain_tm[k];
            let mut c = ChainMatch {
                q: i,
                t: j,
                raw: 0.0,
                pairs: Vec::new(),
                pair_group: Vec::new(),
                chain_tm_rigid,
                chain_tm_rigid_max,
            };
            let mut take = |u: &Unit, g: u16| {
                c.raw += u.score(&groups[g as usize], inv_d02);
                c.pairs.extend_from_slice(&u.pairs);
                c.pair_group
                    .extend(std::iter::repeat_n(rank[g as usize], u.pairs.len()));
            };
            if w.as_whole[k] {
                if let Some(u) = &self.whole[k] {
                    take(u, st.whole[k].1);
                }
            } else {
                for u in self.set.cell[k].clone() {
                    take(&self.set.units[u], st.unit[u].1);
                }
            }
            matches.push(c);
        }
        Solution {
            groups: order.iter().map(|&g| groups[g]).collect(),
            sizes: order.iter().map(|&g| w.sizes[g]).collect(),
            matches,
            raw: w.raw,
            chance: w.chance,
        }
    }
}

/// The standing of the pieces with the groups of scores `scores`.
fn standing(scores: &[(Vec<f64>, Vec<f64>)]) -> Standing {
    let best = |pick: fn(&(Vec<f64>, Vec<f64>)) -> &Vec<f64>| -> Vec<(f64, u16)> {
        (0..pick(&scores[0]).len())
            .map(|x| {
                let mut b = (pick(&scores[0])[x], 0u16);
                for (g, s) in scores.iter().enumerate().skip(1) {
                    if pick(s)[x] > b.0 {
                        b = (pick(s)[x], g as u16);
                    }
                }
                b
            })
            .collect()
    };
    Standing {
        unit: best(|s| &s.0),
        whole: best(|s| &s.1),
    }
}

/// Parameters of the alignment of complexes.
#[derive(Clone, Debug)]
pub struct MultimerParams {
    /// The alignment of the chain pairs.
    pub align: AlignParams,
    /// Rigid groups at most (1: the rigid solution only).
    pub max_groups: usize,
    /// A search stops at the chains (0: never, the default): when the chain pairs, each under
    /// its own superposition (`ComplexResult::tm_chains`), stay under `STOP_SHARE` of this
    /// TM-score, the complex is not superposed (`ComplexResult::stopped`).
    pub min_tm: f64,
}

impl Default for MultimerParams {
    fn default() -> Self {
        Self {
            align: AlignParams::default(),
            max_groups: MAX_GROUPS,
            min_tm: 0.0,
        }
    }
}

/// Align the complex `q` (query) with the complex `t` (target).
pub fn align_complexes(q: &Complex, t: &Complex, p: &MultimerParams) -> ComplexResult {
    let (m, n) = (q.chains.len(), t.chains.len());
    let (len1, len2) = (q.len(), t.len());
    let lnorm = len1.min(len2).max(1);
    let inv_d02 = 1.0 / tm::d0(lnorm).powi(2);
    let inv_d02s = 1.0 / tm::d0_search(lnorm).powi(2);
    let stages = std::env::var_os("ICARUS_MULTIMER_STAGES").is_some();
    let clock = std::time::Instant::now();
    let pw = pairwise(q, t, &p.align);
    if stages {
        eprintln!(
            "stages: pairwise {:.1} ms ({} alignments, {} pieces)",
            clock.elapsed().as_secs_f64() * 1e3,
            pw.aligned,
            pw.all.units.len()
        );
    }
    // the chains superposed one by one: every chain pair with each of its pieces under its own
    // superposition, the chains paired one to one
    let tm_chains = {
        let val: Vec<f64> = pw
            .ordered
            .cell
            .iter()
            .map(|r| {
                pw.ordered.units[r.clone()]
                    .iter()
                    .map(|u| u.score(&u.tr, inv_d02))
                    .sum()
            })
            .collect();
        assign(&val, m, n).1 / lnorm as f64
    };
    if p.min_tm > 0.0 && tm_chains < STOP_SHARE * p.min_tm {
        return ComplexResult {
            rigid: Solution::default(),
            permuted: Solution::default(),
            flex: Solution::default(),
            len1,
            len2,
            lnorm,
            tm1: 0.0,
            tm2: 0.0,
            tm1_permuted: 0.0,
            tm2_permuted: 0.0,
            flex_raw: 0.0,
            one_raw: 0.0,
            one_chance: 0.0,
            aligned: pw.aligned,
            tm_chains,
            stopped: true,
        };
    }

    // every superposition found for a chain pair is a candidate for the complex: those of its
    // pieces and, when it has several pieces, that of its rigid alignment. They are ranked on
    // one residue pair in `RANK_STRIDE`, on the pairs in sequence order
    let mut cands: Vec<Transform> = pw.all.units.iter().map(|u| u.tr).collect();
    cands.extend(
        pw.rigid
            .iter()
            .zip(&pw.all.cell)
            .filter(|(_, cell)| cell.len() != 1)
            .filter_map(|(tr, _)| *tr),
    );
    if cands.is_empty() && q.pairable_chains() > 0 && t.pairable_chains() > 0 {
        // Fallback centroid superposition so `refine` still runs when no chain pair produced seeds.
        let cq = centroid(&q.ca);
        let ct = centroid(&t.ca);
        cands.push(Transform {
            r: Transform::identity().r,
            t: [ct[0] - cq[0], ct[1] - cq[1], ct[2] - cq[2]],
        });
    }
    let rank = |list: &[usize], stride: usize| -> Vec<(f64, usize)> {
        let mut r: Vec<(f64, usize)> = list
            .par_iter()
            .map(|&c| {
                let w: Vec<f64> = pw
                    .ordered
                    .cell
                    .iter()
                    .map(|r| {
                        pw.ordered.units[r.clone()]
                            .iter()
                            .map(|u| u.rough_score(&cands[c], inv_d02, stride))
                            .sum()
                    })
                    .collect();
                (assign(&w, m, n).1, c)
            })
            .collect();
        r.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        r
    };
    let every: Vec<usize> = (0..cands.len()).collect();
    // (many candidates, as between two rings of copies, where every chain pair proposes one: a
    // first ranking on fewer residue pairs, then the best of it as the others are ranked)
    let mut ranked = if cands.len() > COARSE_ABOVE {
        let kept: Vec<usize> = rank(&every, COARSE_STRIDE)
            .iter()
            .take(COARSE_KEPT)
            .map(|x| x.1)
            .collect();
        rank(&kept, RANK_STRIDE)
    } else {
        rank(&every, RANK_STRIDE)
    };
    ranked.truncate(TOP_CANDIDATES);
    if stages {
        eprintln!(
            "stages: {} candidates ranked at {:.1} ms",
            cands.len(),
            clock.elapsed().as_secs_f64() * 1e3
        );
    }
    let rigid = ranked
        .par_iter()
        .map_init(DpWork::default, |w, &(_, c)| {
            refine(q, t, &pw.ordered, cands[c], inv_d02, inv_d02s, w)
        })
        .collect::<Vec<Rigid>>()
        .into_iter()
        // (the first of equal ones, as they are ranked)
        .reduce(|a, b| if b.raw > a.raw { b } else { a })
        .unwrap_or(Rigid {
            tr: Transform::identity(),
            raw: 0.0,
            whole: vec![None; m * n],
        });

    if stages {
        eprintln!(
            "stages: rigid solution at {:.1} ms",
            clock.elapsed().as_secs_f64() * 1e3
        );
    }
    let mut work = DpWork::default();
    let whole: Vec<Option<Unit>> = rigid
        .whole
        .iter()
        .enumerate()
        .map(|(k, w)| {
            w.as_ref()
                .map(|prs| Unit::new(k / n, k % n, prs.clone(), rigid.tr, pw.size[k], q, t))
        })
        .collect();
    // the rigid solution as it is reported, at the scale of the complex: residue pairs in
    // sequence order
    let coarse = Pieces {
        set: &pw.ordered,
        size: &pw.size,
        whole: &whole,
        chain_tm: &pw.chain_tm,
        m,
        n,
        lnorm,
        lt: len2,
        mode: Mode::Global,
    };
    let st = standing(&[coarse.scores(&rigid.tr, inv_d02)]);
    let mut rigid_sol = coarse.solution(&st, &coarse.worth(&st, 1), &[rigid.tr], inv_d02);
    // the same superposition with the pieces in any order: more only where a chain pair holds
    // pieces out of sequence order (a permuted chain)
    let any_order = Pieces {
        set: &pw.all,
        ..coarse
    };
    let st = standing(&[any_order.scores(&rigid.tr, inv_d02)]);
    let mut permuted = any_order.solution(&st, &any_order.worth(&st, 1), &[rigid.tr], inv_d02);

    let pairs_of = |s: &Solution| -> Vec<(u32, u32)> {
        s.matches
            .iter()
            .flat_map(|c| c.pairs.iter().copied())
            .collect()
    };
    // (the rigid groups start from the pairs of the rigid solution as they stand here: a part
    // that moved lies far from its partner under the one superposition)
    let in_seq = pairs_of(&rigid_sol);
    // Pairs farther apart than d8 under the superposition are no part of an alignment (TM-align's
    // and US-align's rule): each solution's superposition is fitted again on the pairs within d8,
    // the pairs beyond leave the solution, and its TM-scores count the pairs within d8 of the
    // superposition fitted for each.
    let cut2 = d8(lnorm).powi(2);
    let cut = |s: &mut Solution| {
        let (tr, _) = fit_within(&q.ca, &t.ca, &pairs_of(s), rigid.tr, inv_d02, cut2, 8);
        s.groups = vec![tr];
        keep_within(s, q, t, cut2, inv_d02, lnorm, Mode::Global);
    };
    cut(&mut rigid_sol);
    cut(&mut permuted);
    // TM-scores of both by each complex
    let tm_by = |s: &Solution, len: usize| -> f64 {
        let inv = 1.0 / tm::d0(len.max(1)).powi(2);
        let tr0 = s
            .groups
            .first()
            .copied()
            .unwrap_or_else(Transform::identity);
        fit_within(&q.ca, &t.ca, &pairs_of(s), tr0, inv, cut2, 8).1 / len.max(1) as f64
    };
    let (tm1, tm2) = (tm_by(&rigid_sol, len1), tm_by(&rigid_sol, len2));
    let (tm1_permuted, tm2_permuted) = if permuted.raw > rigid_sol.raw + 1e-9 {
        (tm_by(&permuted, len1), tm_by(&permuted, len2))
    } else {
        (tm1, tm2)
    };

    // the rigid groups, at their fixed scale: the first is the rigid solution fitted at that
    // scale, the others are opened one at a time
    let inv = 1.0 / tm::d0(LOCAL_D0_LEN).powi(2);
    let pieces = Pieces {
        lnorm: LOCAL_D0_LEN,
        mode: Mode::Local,
        ..coarse
    };
    let mut groups = vec![irls(&q.ca, &t.ca, &in_seq, rigid.tr, inv, 8, &mut work.fit).0];
    let mut scores = vec![pieces.scores(&groups[0], inv)];
    let mut st = standing(&scores);
    let mut worth = pieces.worth(&st, 1);
    let (one_raw, one_chance) = (worth.raw, worth.chance);
    // the superposition of every piece fitted at the scale of the groups, and its score there:
    // what the piece would score in a group of its own
    // (not computed when one group is asked: a search, `--rigid`)
    let one_group = p.max_groups <= 1;
    let own: Vec<(Transform, f64)> = if one_group {
        Vec::new()
    } else {
        pw.ordered
            .units
            .par_iter()
            .map_init(DpWork::default, |w, u| {
                irls(&q.ca, &t.ca, &u.pairs, u.tr, inv, 4, &mut w.fit)
            })
            .collect()
    };
    // what no set of groups can exceed: every chain pair with each of its pieces at its own
    // best. When that is not above the one group by what the cheapest second group costs (the
    // smallest piece leaving it), there is no second group to look for: most pairs of complexes
    let fee = |s: usize| chance_of(s, LOCAL_D0_LEN, len2, Mode::Local);
    let ceiling = if one_group {
        0.0
    } else {
        let val: Vec<f64> = (0..m * n)
            .map(|k| {
                let body: f64 = own[pw.ordered.cell[k].clone()].iter().map(|x| x.1).sum();
                let one = whole[k].as_ref().map_or(0.0, |u| {
                    irls(&q.ca, &t.ca, &u.pairs, u.tr, inv, 4, &mut work.fit).1
                });
                body.max(one)
            })
            .collect();
        assign(&val, m, n).1
    };
    let (all_size, least) = (
        worth.sizes[0],
        pw.ordered.units.iter().map(|u| u.size).min().unwrap_or(0),
    );
    let cheapest = if least > 0 && all_size > least {
        fee(least) + fee(all_size - least) - fee(all_size)
    } else {
        f64::INFINITY
    };
    let most = if !one_group && ceiling - worth.raw > cheapest {
        p.max_groups
    } else {
        1
    };
    // The chains each group holds, and their residues: what a group moves.
    let held_chains = |st: &Standing, worth: &Worth, k: usize| -> Vec<Vec<V3>> {
        let mut chains: Vec<Vec<usize>> = vec![Vec::new(); k];
        for (i, j) in worth
            .map
            .iter()
            .enumerate()
            .filter_map(|(i, j)| Some((i, (*j)?)))
        {
            let cell = i * n + j;
            let mut put = |g: u16| {
                if !chains[g as usize].contains(&i) {
                    chains[g as usize].push(i);
                }
            };
            if worth.as_whole[cell] {
                put(st.whole[cell].1);
            } else {
                for u in pw.ordered.cell[cell].clone() {
                    put(st.unit[u].1);
                }
            }
        }
        chains
            .iter()
            .map(|cs| {
                cs.iter()
                    .flat_map(|&c| q.chains[c].ca.iter().copied())
                    .collect()
            })
            .collect()
    };
    // Sum over the residues of a group of their square distance between two superpositions.
    let apart = |res: &[V3], a: &Transform, b: &Transform| -> f64 {
        res.iter().map(|x| dist2(&a.apply(x), &b.apply(x))).sum()
    };
    // The first group of a description, as it is reported: the largest.
    let first_of = |worth: &Worth| -> usize {
        (0..worth.sizes.len())
            .max_by_key(|&g| (worth.sizes[g], std::cmp::Reverse(g)))
            .unwrap_or(0)
    };

    // Multi-round Lloyd refit: fit every group on the pairs it holds until objective converges.
    let refit_all = |groups: &mut Vec<Transform>,
                     scores: &mut Vec<(Vec<f64>, Vec<f64>)>,
                     st: &mut Standing,
                     worth: &mut Worth,
                     fit: &mut crate::dp::FitWork| {
        for _ in 0..4 {
            let held = pieces.group_pairs(st, worth, groups.len());
            let fitted: Vec<Transform> = groups
                .iter()
                .zip(&held)
                .map(|(tr, prs)| irls(&q.ca, &t.ca, prs, *tr, inv, 4, fit).0)
                .collect();
            let fit_scores: Vec<(Vec<f64>, Vec<f64>)> =
                fitted.iter().map(|tr| pieces.scores(tr, inv)).collect();
            let fit_st = standing(&fit_scores);
            let fit_worth = pieces.worth(&fit_st, groups.len());
            if fit_worth.objective() > worth.objective() + 1e-6 {
                *groups = fitted;
                *scores = fit_scores;
                *st = fit_st;
                *worth = fit_worth;
            } else {
                break;
            }
        }
    };

    // Hartigan-Wong single-chain reassignment: test moving a chain from a multi-chain group `g`
    // to another group `h`, refitting both `g` and `h` together. This escapes Lloyd local optima
    // where a chain (e.g. a regulatory subunit of an oligomeric dimer) only gains after its
    // destination group is refitted to include it.
    let reassign_chains = |groups: &mut Vec<Transform>,
                           scores: &mut Vec<(Vec<f64>, Vec<f64>)>,
                           st: &mut Standing,
                           worth: &mut Worth,
                           fit: &mut crate::dp::FitWork|
     -> usize {
        let mut moves = 0usize;
        for _ in 0..2 * m {
            let k = groups.len();
            if k < 2 {
                break;
            }
            // Identify chains held as a whole by a single group.
            let mut chain_group: Vec<Option<usize>> = vec![None; m];
            let mut chain_prs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); m];
            let mut chains_in_group = vec![0usize; k];
            for (i, j) in worth
                .map
                .iter()
                .enumerate()
                .filter_map(|(i, j)| Some((i, (*j)?)))
            {
                let cell = i * n + j;
                if worth.as_whole[cell] {
                    if let Some(u) = &whole[cell] {
                        let g = st.whole[cell].1 as usize;
                        chain_group[i] = Some(g);
                        chain_prs[i].extend_from_slice(&u.pairs);
                        chains_in_group[g] += 1;
                    }
                } else {
                    let r = pw.ordered.cell[cell].clone();
                    if let Some(first_u) = r.clone().next() {
                        let g = st.unit[first_u].1 as usize;
                        if r.clone().all(|u| st.unit[u].1 as usize == g) {
                            chain_group[i] = Some(g);
                            for u in r {
                                chain_prs[i].extend_from_slice(&pw.ordered.units[u].pairs);
                            }
                            chains_in_group[g] += 1;
                        }
                    }
                }
            }
            let held = pieces.group_pairs(st, worth, k);
            let cur_obj = worth.objective();
            let mut best: Option<(
                f64,
                usize,
                usize,
                Transform,
                Transform,
                (Vec<f64>, Vec<f64>),
                (Vec<f64>, Vec<f64>),
                Standing,
                Worth,
            )> = None;
            let chain_score_in = |i: usize, g: usize, scores: &[(Vec<f64>, Vec<f64>)]| -> f64 {
                let Some(j) = worth.map[i] else { return 0.0 };
                let cell = i * n + j;
                if worth.as_whole[cell] {
                    scores[g].1[cell]
                } else {
                    pw.ordered.cell[cell].clone().map(|u| scores[g].0[u]).sum()
                }
            };
            for i in 0..m {
                let Some(g) = chain_group[i] else { continue };
                if chains_in_group[g] < 2 || chain_prs[i].len() < 3 {
                    continue;
                }
                let sc_g = chain_score_in(i, g, scores);
                // Pairs of group `g` without chain `i`.
                let mut g_without: Vec<(u32, u32)> = Vec::new();
                for (ci, cj) in worth
                    .map
                    .iter()
                    .enumerate()
                    .filter_map(|(ci, cj)| Some((ci, (*cj)?)))
                {
                    if ci == i {
                        continue;
                    }
                    let cell = ci * n + cj;
                    if worth.as_whole[cell] {
                        if st.whole[cell].1 as usize == g {
                            if let Some(u) = &whole[cell] {
                                g_without.extend_from_slice(&u.pairs);
                            }
                        }
                    } else {
                        for u in pw.ordered.cell[cell].clone() {
                            if st.unit[u].1 as usize == g {
                                g_without.extend_from_slice(&pw.ordered.units[u].pairs);
                            }
                        }
                    }
                }
                if g_without.len() < 3 {
                    continue;
                }
                let tr_g = irls(&q.ca, &t.ca, &g_without, groups[g], inv, 6, fit).0;
                let new_sc_g = pieces.scores(&tr_g, inv);
                for h in 0..k {
                    if h == g || held[h].len() < 3 {
                        continue;
                    }
                    if chain_score_in(i, h, scores) < 0.2 * sc_g {
                        continue;
                    }
                    let mut h_with = held[h].clone();
                    h_with.extend_from_slice(&chain_prs[i]);
                    let tr_h = irls(&q.ca, &t.ca, &h_with, groups[h], inv, 6, fit).0;
                    let new_sc_h = pieces.scores(&tr_h, inv);
                    let mut trial_scores = scores.clone();
                    trial_scores[g] = new_sc_g.clone();
                    trial_scores[h] = new_sc_h.clone();
                    let trial_st = standing(&trial_scores);
                    let trial_worth = pieces.worth(&trial_st, k);
                    let obj = trial_worth.objective();
                    if obj > cur_obj + 1e-4 && best.as_ref().is_none_or(|b| obj > b.0) {
                        best = Some((
                            obj,
                            g,
                            h,
                            tr_g,
                            tr_h,
                            new_sc_g.clone(),
                            new_sc_h,
                            trial_st,
                            trial_worth,
                        ));
                    }
                }
            }
            let Some((_, g, h, tr_g, tr_h, new_sc_g, new_sc_h, trial_st, trial_worth)) = best
            else {
                break;
            };
            groups[g] = tr_g;
            groups[h] = tr_h;
            scores[g] = new_sc_g;
            scores[h] = new_sc_h;
            *st = trial_st;
            *worth = trial_worth;
            refit_all(groups, scores, st, worth, fit);
            moves += 1;
        }
        moves
    };

    // Groups are opened while one more pays for itself; chains are reassigned between groups
    // when refitting both improves the objective; of the descriptions the score cannot tell apart,
    // the one of least motion is taken; groups that no longer pay are closed or merged. Again
    // when those steps changed the description (groups may then pay that did not).
    let (mut relabelled, mut closed, mut reassigned) = (0, 0, 0);
    for _pass in 0..DESCRIPTION_PASSES {
        let (relabelled_before, closed_before, reassigned_before) =
            (relabelled, closed, reassigned);
        while groups.len() < most {
            // the pieces that gain most by their own superposition: each offers it as a group
            let mut gains: Vec<(f64, usize)> = (0..pw.ordered.units.len())
                .map(|u| (own[u].1 - st.unit[u].0, u))
                .filter(|g| g.0 > MIN_GROUP_GAIN)
                .collect();
            gains.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            gains.truncate(GROUP_CANDIDATES);
            let g = groups.len() as u16;
            let best = gains
                .par_iter()
                .map(|&(_, u)| {
                    let extra = pieces.scores(&own[u].0, inv);
                    let w = pieces.worth(&pieces.with(&st, &extra, g), groups.len() + 1);
                    (w.objective(), u)
                })
                .reduce_with(|a, b| {
                    // (the first of equal ones)
                    if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) {
                        b
                    } else {
                        a
                    }
                });
            let Some((obj, u)) = best else { break };
            if obj <= worth.objective() + 1e-6 {
                break;
            }
            groups.push(own[u].0);
            scores.push(pieces.scores(&own[u].0, inv));
            st = standing(&scores);
            worth = pieces.worth(&st, groups.len());
            refit_all(&mut groups, &mut scores, &mut st, &mut worth, &mut work.fit);
        }
        reassigned += reassign_chains(&mut groups, &mut scores, &mut st, &mut worth, &mut work.fit);
        // The score cannot tell apart two descriptions that differ by a symmetry of complex 2: a
        // ring of identical chains fits its partner as well one chain further round, and so do
        // several groups moved together onto the next copies. Of the descriptions it cannot tell
        // apart, the one reported moves the groups least from where the first group would put them.
        // A motion of complex 2 onto itself is read from a piece: the superposition of a chain of a
        // group onto another chain of complex 2, after the inverse of the group's own. Every group
        // that it would move less takes it; each is fitted again on the pairs it then holds; the
        // description is kept when it is worth the same and moves less. Repeated until none is.
        let equal_worth = worth.objective() - SAME_WORTH * worth.raw;
        for _round in 0..2 * groups.len() {
            let k = groups.len();
            if k < 2 {
                break;
            }
            let first = first_of(&worth);
            let res = held_chains(&st, &worth, k);
            let cur: Vec<f64> = (0..k)
                .map(|g| apart(&res[g], &groups[g], &groups[first]))
                .collect();
            let total: f64 = cur.iter().sum();
            // (a group moves less when its residues do by `LESS_MOTION` in root mean square)
            let less = |g: usize, now: f64| -> bool {
                let len = res[g].len().max(1) as f64;
                (now / len).sqrt() < (cur[g] / len).sqrt() - LESS_MOTION
            };
            type Trial = (
                f64,
                Vec<Transform>,
                Vec<(Vec<f64>, Vec<f64>)>,
                Standing,
                Worth,
            );
            let mut best: Option<Trial> = None;
            for g in (0..k).filter(|&g| g != first && !res[g].is_empty()) {
                let mut tried: Vec<Transform> = Vec::new();
                for (u, unit) in pw.ordered.units.iter().enumerate() {
                    // a piece of a chain of the group with another chain than its partner
                    if st.unit[u].1 as usize == g && worth.map[unit.q] == Some(unit.t) {
                        continue;
                    }
                    let Some(partner) = worth.map[unit.q] else {
                        continue;
                    };
                    if partner == unit.t
                        || !pw.ordered.cell[unit.q * n + partner]
                            .clone()
                            .any(|v| st.unit[v].1 as usize == g)
                        || !less(g, apart(&res[g], &own[u].0, &groups[first]))
                    {
                        continue;
                    }
                    let sym = groups[g].inverse().then(&own[u].0);
                    // (the same motion again, read from another piece)
                    if tried.iter().any(|s| {
                        s.rotation_angle_to(&sym) < 0.05 && dist2(&s.t, &sym.t).sqrt() < 2.0
                    }) {
                        continue;
                    }
                    tried.push(sym);
                    let mut trial = groups.clone();
                    let moved: Vec<usize> = (0..k)
                        .filter(|&h| h != first && !res[h].is_empty())
                        .filter(|&h| {
                            h == g || less(h, apart(&res[h], &groups[h].then(&sym), &groups[first]))
                        })
                        .collect();
                    let mut trial_scores = scores.clone();
                    for &h in &moved {
                        trial[h] = groups[h].then(&sym);
                        trial_scores[h] = pieces.scores(&trial[h], inv);
                    }
                    let trial_st = standing(&trial_scores);
                    let trial_worth = pieces.worth(&trial_st, k);
                    let held = pieces.group_pairs(&trial_st, &trial_worth, k);
                    for &h in &moved {
                        trial[h] = irls(&q.ca, &t.ca, &held[h], trial[h], inv, 6, &mut work.fit).0;
                        trial_scores[h] = pieces.scores(&trial[h], inv);
                    }
                    let trial_st = standing(&trial_scores);
                    let trial_worth = pieces.worth(&trial_st, k);
                    if trial_worth.objective() < equal_worth {
                        continue;
                    }
                    let then = held_chains(&trial_st, &trial_worth, k);
                    let ref_group = first_of(&trial_worth);
                    let now: f64 = (0..k)
                        .map(|h| apart(&then[h], &trial[h], &trial[ref_group]))
                        .sum();
                    if now < best.as_ref().map_or(total, |b| b.0) {
                        best = Some((now, trial, trial_scores, trial_st, trial_worth));
                    }
                }
            }
            // (the whole description moves less by `LESS_MOTION` over the residues of one group)
            let Some((now, trial, trial_scores, trial_st, trial_worth)) = best else {
                break;
            };
            let smallest = res
                .iter()
                .map(|r| r.len())
                .filter(|&l| l > 0)
                .min()
                .unwrap_or(1) as f64;
            if total - now < LESS_MOTION * LESS_MOTION * smallest {
                break;
            }
            groups = trial;
            scores = trial_scores;
            st = trial_st;
            worth = trial_worth;
            relabelled += 1;
        }
        reassigned += reassign_chains(&mut groups, &mut scores, &mut st, &mut worth, &mut work.fit);

        // A group is closed (or two groups merged) when the description is worth as much without it
        // (its pieces then go to the groups left, which are fitted again): groups opened early may
        // have lost their pieces to later ones, or have become copies of another once moved above.
        while groups.len() > 1 {
            let k = groups.len();
            let held_cur = pieces.group_pairs(&st, &worth, k);
            enum CloseAction {
                Drop(usize),
                Merge(usize, usize, Transform),
            }
            let mut best: Option<(f64, CloseAction)> = None;
            for g in 0..k {
                let rest: Vec<(Vec<f64>, Vec<f64>)> = (0..k)
                    .filter(|&h| h != g)
                    .map(|h| scores[h].clone())
                    .collect();
                let st2 = standing(&rest);
                let mut obj = pieces.worth(&st2, k - 1).objective();
                // (with the groups left fitted on what they then hold)
                let w2 = pieces.worth(&st2, k - 1);
                let held = pieces.group_pairs(&st2, &w2, k - 1);
                let fitted: Vec<(Vec<f64>, Vec<f64>)> = (0..k)
                    .filter(|&h| h != g)
                    .zip(&held)
                    .map(|(h, prs)| {
                        let tr = irls(&q.ca, &t.ca, prs, groups[h], inv, 4, &mut work.fit).0;
                        pieces.scores(&tr, inv)
                    })
                    .collect();
                let st3 = standing(&fitted);
                obj = obj.max(pieces.worth(&st3, k - 1).objective());
                if obj >= worth.objective() && best.as_ref().is_none_or(|b| obj > b.0) {
                    best = Some((obj, CloseAction::Drop(g)));
                }
            }
            for g in 0..k {
                for h in g + 1..k {
                    if held_cur[g].is_empty() || held_cur[h].is_empty() {
                        continue;
                    }
                    let mut both = held_cur[g].clone();
                    both.extend_from_slice(&held_cur[h]);
                    let seed = if held_cur[h].len() > held_cur[g].len() {
                        groups[h]
                    } else {
                        groups[g]
                    };
                    let tr_gh = irls(&q.ca, &t.ca, &both, seed, inv, 6, &mut work.fit).0;
                    let mut merged_scores: Vec<(Vec<f64>, Vec<f64>)> = (0..k)
                        .filter(|&x| x != g && x != h)
                        .map(|x| scores[x].clone())
                        .collect();
                    merged_scores.push(pieces.scores(&tr_gh, inv));
                    let st_m = standing(&merged_scores);
                    let obj = pieces.worth(&st_m, k - 1).objective();
                    if obj >= worth.objective() && best.as_ref().is_none_or(|b| obj > b.0) {
                        best = Some((obj, CloseAction::Merge(g, h, tr_gh)));
                    }
                }
            }
            let Some((_, action)) = best else { break };
            match action {
                CloseAction::Drop(g) => {
                    groups.remove(g);
                    scores.remove(g);
                }
                CloseAction::Merge(g, h, tr_gh) => {
                    groups.remove(h);
                    groups.remove(g);
                    scores.remove(h);
                    scores.remove(g);
                    groups.push(tr_gh);
                    scores.push(pieces.scores(&tr_gh, inv));
                }
            }
            st = standing(&scores);
            worth = pieces.worth(&st, groups.len());
            refit_all(&mut groups, &mut scores, &mut st, &mut worth, &mut work.fit);
            closed += 1;
        }
        if (relabelled, closed, reassigned) == (relabelled_before, closed_before, reassigned_before)
        {
            break;
        }
    }
    if stages {
        eprintln!(
            "stages: {relabelled} descriptions of less motion adopted, {reassigned} chain moves, {closed} groups closed"
        );
    }
    let mut flex = pieces.solution(&st, &worth, &groups, inv);
    if stages {
        eprintln!(
            "stages: {} groups at {:.1} ms",
            groups.len(),
            clock.elapsed().as_secs_f64() * 1e3
        );
    }
    // the pairs farther than d8 under the superposition of their group leave it, as above
    keep_within(&mut flex, q, t, cut2, inv, LOCAL_D0_LEN, Mode::Local);
    // one group is the complex as one rigid body: its pairs and superposition are those of the rigid
    // solution (fitted at the scale of the complex, not at the fine scale of the groups), so that its
    // score is the rigid score; `raw` and `chance` stay those of the groups' objective
    if flex.groups.len() <= 1 {
        let (raw, chance) = (flex.raw, flex.chance);
        flex = rigid_sol.clone();
        flex.raw = raw;
        flex.chance = chance;
    }
    // the same pairs under the same superpositions, at the scale of the complex
    let flex_raw = flex
        .matches
        .iter()
        .flat_map(|c| c.pairs.iter().zip(&c.pair_group))
        .map(|(&(i, j), &g)| {
            let x = flex.groups[g as usize].apply(&q.ca[i as usize]);
            tm::kernel(dist2(&x, &t.ca[j as usize]), inv_d02)
        })
        .sum::<f64>()
        + 0.0;
    // (one group: the rigid score itself, summed in the same order)
    let flex_raw = if flex.groups.len() <= 1 {
        rigid_sol.raw
    } else {
        flex_raw
    };
    ComplexResult {
        rigid: rigid_sol,
        permuted,
        flex,
        len1,
        len2,
        lnorm,
        tm1,
        tm2,
        tm1_permuted,
        tm2_permuted,
        flex_raw,
        one_raw,
        one_chance,
        aligned: pw.aligned,
        tm_chains,
        stopped: false,
    }
}

#[cfg(test)]
mod tests {
    use super::assign;

    /// Every one-to-one pairing of the rows of a small table, the best sum.
    fn brute(w: &[f64], m: usize, n: usize) -> f64 {
        fn go(w: &[f64], m: usize, n: usize, i: usize, used: &mut Vec<bool>) -> f64 {
            if i == m {
                return 0.0;
            }
            let mut best = go(w, m, n, i + 1, used);
            for j in 0..n {
                if !used[j] {
                    used[j] = true;
                    best = best.max(w[i * n + j] + go(w, m, n, i + 1, used));
                    used[j] = false;
                }
            }
            best
        }
        go(w, m, n, 0, &mut vec![false; n])
    }

    #[test]
    fn the_assignment_is_the_best_of_all_pairings() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for (m, n) in [(1, 1), (2, 3), (3, 2), (4, 4), (5, 3), (3, 6), (6, 6)] {
            for _ in 0..40 {
                // (zeros too: chain pairs that share nothing)
                let w: Vec<f64> = (0..m * n)
                    .map(|_| {
                        let x = next();
                        if x < 0.3 {
                            0.0
                        } else {
                            10.0 * x
                        }
                    })
                    .collect();
                let (map, total) = assign(&w, m, n);
                assert!((total - brute(&w, m, n)).abs() < 1e-9, "{m}x{n}: {w:?}");
                let mut seen = vec![false; n];
                let mut sum = 0.0;
                for (i, j) in map.iter().enumerate() {
                    if let Some(j) = *j {
                        assert!(!seen[j]);
                        seen[j] = true;
                        sum += w[i * n + j];
                    }
                }
                assert!((sum - total).abs() < 1e-9);
            }
        }
    }
}
