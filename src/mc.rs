//! The default method of `icarus msa`: multiple alignment by consensus model and
//! consistency.
//!
//! Two structures get their pairwise alignment, re-decided (`direct_pair`).
//! More: seeds are chosen by amino-acid 3-mer sketches (farthest first;
//! every structure when there are few). Every pair of seeds is aligned with
//! the flexible pairwise engine (once, the longer one peeled) and re-decided
//! (`realign_result`) on one of its two superpositions, the flexible
//! solution when it pays for its bodies, else the rigid one of a thorough
//! search: an exact dynamic programme in sequence order over the superposed
//! coordinates with a sequence term, then once more with an LDDT term that
//! needs no superposition (`realign`). A 3D consensus model is grown from
//! the seed that covers the others best (`grow_model`): each seed is aligned
//! onto the model so far, its paired residues join their positions
//! (centroid, amino-acid profile) and its other residues become positions
//! of their own, so that every seed residue has one. The model is a rigid
//! target (peeled only for the two-way alignment of a weak pair); one
//! refinement round re-aligns the seeds to it and rebuilds it. Every
//! structure is then aligned to the model (peeled onto it, both ways when
//! that alignment is weak; re-aligned with the profile). A seed's pairs are
//! re-decided by votes through every other seed (`vote`): a residue the
//! votes leave without a position costs `pair_bonus` votes, so that weak
//! votes do not scatter residues over columns of their own. A structure
//! that is no seed keeps its alignment to the model. The model is the
//! center of the alignment (`msa::build_on_model`): its positions define the
//! columns, but it is not a row of the output and the scores leave it out.
//! Above `MsaOptions::full_rows` structures the members are aligned and
//! written in chunks (`mc_large`).

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::align::{
    self, align_pair, align_pair_with, chance_cost, AlignParams, Alignment, Mode, PairResult,
    Segment, Target,
};
use crate::descriptors::Descriptors;
use crate::dp::DpWork;
use crate::dssp::Backbone;
use crate::evalue::{self, PValue};
use crate::geom::{dist, superpose, Transform, V3};
use crate::msa::{self, CenterChoice, Closest, MemberSig, Msa, MsaOptions, SigBy};
use crate::output;
use crate::prep::{prepare, prepare_target, PrepParams, Prepared};
use crate::resources::stage;
use crate::structure::{ResId, Structure};
use crate::summary;
use crate::tm;

/// Amino acids in the order of `BLOSUM62`.
pub const AA: &[u8; 20] = b"ARNDCQEGHILKMFPSTWYV";

/// BLOSUM62 (Henikoff & Henikoff 1992), rows and columns in `AA` order.
const BLOSUM62: [[i8; 20]; 20] = [
    [
        4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0,
    ],
    [
        -1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3,
    ],
    [
        -2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3,
    ],
    [
        -2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3,
    ],
    [
        0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1,
    ],
    [
        -1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2,
    ],
    [
        -1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2,
    ],
    [
        0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3,
    ],
    [
        -2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3,
    ],
    [
        -1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3,
    ],
    [
        -1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1,
    ],
    [
        -1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2,
    ],
    [
        -1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1,
    ],
    [
        -2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1,
    ],
    [
        -1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2,
    ],
    [
        1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2,
    ],
    [
        0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0,
    ],
    [
        -3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3,
    ],
    [
        -2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1,
    ],
    [
        0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4,
    ],
];

const THREE: [&[u8; 3]; 20] = [
    b"ALA", b"ARG", b"ASN", b"ASP", b"CYS", b"GLN", b"GLU", b"GLY", b"HIS", b"ILE", b"LEU", b"LYS",
    b"MET", b"PHE", b"PRO", b"SER", b"THR", b"TRP", b"TYR", b"VAL",
];

/// Gap opening of the re-alignment (TM-align's), no extension cost.
const GAP_OPEN: f64 = -0.6;
/// Weight of the direct alignment against one vote through an intermediate.
const W_DIRECT: f32 = 2.0;
/// MinHash functions of a sketch.
pub const SKETCH: usize = 64;
/// Structures of the fixed sample the first seed is the most typical of.
const FIRST_SEED_SAMPLE: usize = 256;
/// Fewer model positions than this: the center seed is the model.
const MIN_MODEL: usize = 10;
/// Space (Å) between the positions of a model of another fold and the
/// others (`Others::join`): beyond any distance an alignment looks at.
const BLOCK_GAP: f64 = 100.0;
/// TM-score from which two structures share a fold (Xu & Zhang 2010).
const SAME_FOLD: f64 = 0.5;
/// Inclusion radius (Å) of the LDDT term of the re-alignment (MSA-LDDT's).
const LDDT_RADIUS: f32 = 15.0;
/// The LDDT term is computed this many residues around the first alignment.
const LDDT_BAND: usize = 32;

pub fn aa_index(c: u8) -> Option<usize> {
    AA.iter().position(|&x| x == c.to_ascii_uppercase())
}

/// How `icarus msa` aligns the structures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Method {
    /// Consensus model of seed structures, consistency votes, re-alignment
    /// with a sequence term
    Consensus,
    /// Every structure aligned to the medoid (or --center)
    Star,
}

/// Settings of the consensus method.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct McParams {
    /// Seeds the model is built from when there are more than `all_seeds`
    /// structures, chosen by sketch (`choose_seeds`). With the positions
    /// half of them hold (`occupancy`), 16 seeds find more reference pairs
    /// than 8 or 32 on reference families at scale.
    pub seeds: usize,
    /// Up to this many structures, each of them is a seed, and each seed
    /// residue a position of the model. On development families of 33 to 64
    /// structures, using every structure as a seed finds 93.7 % of reference
    /// pairs against 92.5 % with 16 seeds (keeping 84.2 % of reference columns
    /// whole against 80.1 %). The pairs of seeds grow quadratically.
    pub all_seeds: usize,
    /// Structures the first model does not describe that are aligned pair
    /// by pair to found the other models (`others`): all of them up to this
    /// many, that many chosen by sketch otherwise. 32: the bound of the
    /// binary the other models were confirmed with, when it was also
    /// `all_seeds`; it stays 32.
    pub founders: usize,
    /// Model positions when some structures are no seeds: the columns
    /// occupied by at least this share of the seeds (0: every one). A model
    /// of every seed residue holds several versions of the regions that
    /// vary, and structures that only follow it take different ones. When
    /// every structure is a seed, every seed residue is a position, so that
    /// regions two seeds share are aligned by the model and not left to the
    /// stacking of insertions.
    pub occupancy: f64,
    /// Weight of the amino-acid term of the re-alignment (BLOSUM62 / 4).
    pub seq_weight: f64,
    /// Refinement rounds of the model (seeds re-aligned to it, model rebuilt).
    pub rounds: usize,
    /// Evidence of homology: the amino-acid term weighs up to this many
    /// times more (1 + it) as the mean amino-acid score of the pairs of a
    /// first re-alignment goes from 0 (no sequence signal) to 1 (0: fixed
    /// weight).
    pub seq_homology: f64,
    /// Thorough rigid search of the pairwise engine: Protein Unit placements
    /// tried as superpositions of the whole chain
    /// (`AlignParams::rigid_search`; 0: the engine's own rigid solution).
    pub rigid_search: usize,
    /// Price of flexibility: a pair keeps its flexible solution when,
    /// re-aligned, it scores more than the rigid one by this many times the
    /// chance score of its extra bodies; otherwise its rigid solution is
    /// re-aligned (0: flexible whenever it scores more; infinite: rigid).
    pub flex_cost: f64,
    /// Weight of the LDDT term of the re-alignment (0: none).
    pub lddt_weight: f64,
    /// A structure peeled onto the model with a TM-score (shorter of the
    /// two) below this is aligned to it again both ways, the model peeled
    /// too (0: never; 1: every structure both ways). Not with the fast
    /// preset, which peels one structure only.
    pub two_way: f64,
    /// Early exit of every alignment whose rigid superposition is good
    /// enough (`AlignParams::rigid_exit`, `exit_screen`, `exit_sure`); 0: off.
    pub rigid_exit: f64,
    pub exit_screen: f64,
    pub exit_sure: f64,
    /// Rounds of votes on the alignments to the model: each round votes
    /// through the maps the previous one decided.
    pub vote_rounds: usize,
    /// Votes each pair counts more in the votes (`vote`): what leaving a
    /// residue without a position costs.
    pub pair_bonus: f64,
    /// Models of their own (`others`): a structure the model fits with a
    /// TM-score (normalised by its own length) below this is not described
    /// by it. Such structures are aligned among themselves, group by group
    /// of one fold, each group around a model of its own, and the positions
    /// of those models that the first one lacks become columns (0: one
    /// model for all). The default is the TM-score from which two
    /// structures are taken to be of one fold: in a family at scale next to
    /// none lies below it (0 or 1 of 1,000 on twelve families), and a group
    /// of another kind does, whole.
    pub own_model: f64,
    /// A structure its model fits below this is also aligned to the other
    /// models, when there are some, and follows the one its alignment scores
    /// highest above chance on (`net`; the worst fitted first, until none of
    /// a batch follows: `Others::candidates`). 0.8: where a structure that is no seed starts
    /// to lose reference pairs (HOMSTRAD dev families aligned with 2 seeds:
    /// 96 % found at a fit above 0.9, 91 % at 0.8-0.9, 85 % at 0.7-0.8).
    pub follow: f64,
}

impl Default for McParams {
    fn default() -> Self {
        Self {
            seeds: 16,
            all_seeds: 64,
            founders: 32,
            occupancy: 0.5,
            seq_weight: 0.1,
            rounds: 1,
            vote_rounds: 1,
            pair_bonus: 4.0,
            rigid_exit: align::RIGID_EXIT,
            exit_screen: align::EXIT_SCREEN,
            exit_sure: align::EXIT_SURE,
            seq_homology: 1.0,
            rigid_search: 8,
            flex_cost: 1.3,
            lddt_weight: 3.0,
            two_way: 0.6,
            own_model: SAME_FOLD,
            follow: 0.8,
        }
    }
}

impl McParams {
    /// Seeds of `n` structures chosen by sketch.
    pub fn sketch_seeds(&self, n: usize) -> usize {
        if n <= self.all_seeds {
            n
        } else {
            n.min(self.seeds.max(2))
        }
    }

    fn pairwise(&self) -> Pairwise {
        Pairwise {
            seq: self.seq_weight,
            seq_homology: self.seq_homology,
            lddt: self.lddt_weight,
            flex_cost: self.flex_cost,
            two_way: self.two_way,
        }
    }
}

/// MinHash sketch of the amino-acid 3-mers of a sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Sketch(pub [u32; SKETCH]);

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub fn sketch(seq: &[u8]) -> Sketch {
    let mut s = [u32::MAX; SKETCH];
    let salt: Vec<u64> = (0..SKETCH as u64).map(|k| mix(k + 1)).collect();
    for w in seq.windows(3) {
        let code = (w[0] as u64) << 16 | (w[1] as u64) << 8 | w[2] as u64;
        for (x, &t) in s.iter_mut().zip(&salt) {
            let h = (mix(code ^ t) >> 32) as u32;
            if h < *x {
                *x = h;
            }
        }
    }
    Sketch(s)
}

/// Estimated Jaccard similarity of the 3-mer sets.
pub fn similarity(a: &Sketch, b: &Sketch) -> f64 {
    if a.0[0] == u32::MAX || b.0[0] == u32::MAX {
        return 0.0;
    }
    a.0.iter().zip(&b.0).filter(|(x, y)| x == y).count() as f64 / SKETCH as f64
}

/// `s` seeds chosen farthest first: the first is the structure most similar
/// on average to a fixed sample, each next one the least similar to the
/// seeds chosen so far (ties: lowest index). Every structure when `s` >=
/// their number.
pub fn choose_seeds(sk: &[Sketch], s: usize) -> Vec<usize> {
    let n = sk.len();
    if n <= s {
        return (0..n).collect();
    }
    // (the medoid sample is sorted: every k-th of it, not its head)
    let all = msa::medoid_sample(n);
    let step = all.len().div_ceil(FIRST_SEED_SAMPLE).max(1);
    let sample: Vec<usize> = all.into_iter().step_by(step).collect();
    let typical: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| sample.iter().map(|&j| similarity(&sk[i], &sk[j])).sum())
        .collect();
    let first = (0..n)
        .max_by(|&a, &b| typical[a].total_cmp(&typical[b]).then(b.cmp(&a)))
        .unwrap_or(0);
    let mut seeds = vec![first];
    let mut is_seed = vec![false; n];
    is_seed[first] = true;
    let mut near: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| similarity(&sk[i], &sk[first]))
        .collect();
    while seeds.len() < s {
        let next = (0..n)
            .filter(|&i| !is_seed[i])
            .min_by(|&a, &b| {
                near[a]
                    .total_cmp(&near[b])
                    .then(typical[b].total_cmp(&typical[a]))
                    .then(a.cmp(&b))
            })
            .expect("structures left");
        seeds.push(next);
        is_seed[next] = true;
        near.par_iter_mut().enumerate().for_each(|(i, x)| {
            *x = x.max(similarity(&sk[i], &sk[next]));
        });
    }
    seeds
}

/// Residue pairs (structure 1, structure 2) of a pairwise result, in the
/// order of the flexible alignment.
pub fn residue_pairs(r: &PairResult) -> Vec<(usize, usize)> {
    r.flex
        .pairs
        .iter()
        .map(|&(q, t)| {
            if r.reversed {
                (t as usize, q as usize)
            } else {
                (q as usize, t as usize)
            }
        })
        .collect()
}

/// Peeled-structure coordinates moved by their bodies (None outside bodies).
fn moved(aln: &Alignment, q: &Prepared) -> Vec<Option<V3>> {
    let mut x = vec![None; q.len()];
    for sg in &aln.segs {
        for (i, v) in x.iter_mut().enumerate().take(sg.qe + 1).skip(sg.qs) {
            *v = Some(sg.tr.apply(&q.s.ca[i]));
        }
    }
    x
}

/// Replace the residue pairs of `aln` (query `q` peeled onto `t`) by `map`
/// (pairs of a query residue outside every body dropped), sorted by query
/// residue, and recompute `raw` with d0(`lnorm`). `map` must be monotone and
/// the bodies sequential.
pub fn apply_map(
    aln: &mut Alignment,
    map: &[(usize, usize)],
    q: &Prepared,
    t: &Prepared,
    lnorm: usize,
) {
    let x = moved(aln, q);
    let mut seg_of = vec![None; q.len()];
    for (s, sg) in aln.segs.iter().enumerate() {
        for v in &mut seg_of[sg.qs..=sg.qe] {
            *v = Some(s);
        }
    }
    let inv = 1.0 / tm::d0(lnorm).powi(2);
    let mut m: Vec<(usize, usize)> = map.to_vec();
    m.sort_unstable();
    aln.pairs.clear();
    aln.pair_seg.clear();
    aln.raw = 0.0;
    for (i, j) in m {
        if let (Some(s), Some(p)) = (seg_of[i], x[i]) {
            aln.pairs.push((i as u32, j as u32));
            aln.pair_seg.push(s as u16);
            let d = dist(&p, &t.s.ca[j]);
            aln.raw += tm::kernel(d * d, inv);
        }
    }
}

/// Monotone path through an n x m matrix maximising the sum of `score(i, j)`
/// over its matched cells plus `gap` for every gap opened after a match (a
/// gap that follows a gap costs nothing: TM-align's objective). Solved
/// exactly, with two states per cell (the path arrives matched, or with a
/// residue unmatched); TM-align's own recurrence keeps one score per cell
/// and loses the paths that are better only after a gap. Unmatched ends,
/// leading and trailing, are free on both chains. With `positive_only`,
/// cells scoring <= 0 cannot be matched. Returns the matched (i, j) cells in
/// order.
fn dp_path(
    n: usize,
    m: usize,
    score: impl Fn(usize, usize) -> f64,
    gap: f64,
    positive_only: bool,
) -> Vec<(usize, usize)> {
    let w = m + 1;
    let neg = f64::NEG_INFINITY;
    // best score of a path that ends matched in the cell (`mat`) and of one
    // that reaches it with a residue unmatched (`open`): rows i - 1 and i
    let (mut mat_prev, mut mat_cur) = (vec![neg; w], vec![neg; w]);
    let (mut open_prev, mut open_cur) = (vec![0.0f64; w], vec![0.0f64; w]);
    // per cell: bits 0-1, where the unmatched state comes from (0: a match
    // above, 1: unmatched above, 2: a match on the left, 3: unmatched on the
    // left); bit 2, the match follows an unmatched state
    let mut back = vec![0u8; (n + 1) * w];
    // the end of the path (a matched cell) and its score
    let (mut end, mut best) = ((0usize, 0usize), 0.0f64);
    for i in 1..=n {
        mat_cur[0] = neg;
        open_cur[0] = 0.0;
        let row = i * w;
        for j in 1..=m {
            let s = score(i - 1, j - 1);
            let mut b = 0u8;
            mat_cur[j] = if positive_only && s <= 0.0 {
                neg
            } else if mat_prev[j - 1] >= open_prev[j - 1] {
                mat_prev[j - 1] + s
            } else {
                b = 4;
                open_prev[j - 1] + s
            };
            let from = [
                mat_prev[j] + gap,
                open_prev[j],
                mat_cur[j - 1] + gap,
                open_cur[j - 1],
            ];
            let mut k = 0;
            for c in 1..4 {
                if from[c] > from[k] {
                    k = c;
                }
            }
            open_cur[j] = from[k];
            back[row + j] = b | k as u8;
            if mat_cur[j] > best {
                (end, best) = ((i, j), mat_cur[j]);
            }
        }
        std::mem::swap(&mut mat_prev, &mut mat_cur);
        std::mem::swap(&mut open_prev, &mut open_cur);
    }
    let ((mut i, mut j), mut matched) = (end, true);
    let mut out = Vec::new();
    while i > 0 && j > 0 {
        let b = back[i * w + j];
        if matched {
            out.push((i - 1, j - 1));
            matched = b & 4 == 0;
            i -= 1;
            j -= 1;
        } else {
            match b & 3 {
                0 => {
                    matched = true;
                    i -= 1;
                }
                1 => i -= 1,
                2 => {
                    matched = true;
                    j -= 1;
                }
                _ => j -= 1,
            }
        }
    }
    out.reverse();
    out
}

/// Amino-acid score of each residue type at each target position: BLOSUM62
/// against the target residue, or its expectation over a profile.
pub struct SeqScore(pub Vec<[f32; 20]>);

impl SeqScore {
    pub fn of_sequence(seq: &[u8]) -> Self {
        Self(
            seq.iter()
                .map(|&c| {
                    let mut v = [-1.0f32; 20];
                    if let Some(b) = aa_index(c) {
                        for (a, x) in v.iter_mut().enumerate() {
                            *x = BLOSUM62[a][b] as f32;
                        }
                    }
                    v
                })
                .collect(),
        )
    }

    /// From amino-acid counts per position: the mean BLOSUM62 score against
    /// the residues counted (the target residue's row for one residue; -1
    /// without residue).
    pub fn of_counts(counts: &[[f32; 20]]) -> Self {
        Self(
            counts
                .iter()
                .map(|c| {
                    let tot: f32 = c.iter().sum();
                    let mut v = [-1.0f32; 20];
                    if tot > 0.0 {
                        for (a, x) in v.iter_mut().enumerate() {
                            *x = (0..20).map(|b| c[b] * BLOSUM62[a][b] as f32).sum::<f32>() / tot;
                        }
                    }
                    v
                })
                .collect(),
        )
    }

    /// Score of amino acid `a` (an index of `AA`; None: unknown, -1) at
    /// position `j`.
    fn at(&self, a: Option<usize>, j: usize) -> f64 {
        a.map_or(-1.0, |a| self.0[j][a] as f64)
    }
}

/// The amino-acid score of residue `i` of a moving structure on residue `j`
/// of a fixed one, as the re-alignment asks for it (`at`) or for a whole row
/// of fixed residues at once (`row`).
#[derive(Clone, Copy)]
pub enum SeqView<'a> {
    /// The scores of the fixed structure's positions (`s`), the types of
    /// the moving one's residues (`a`): `s.at(a[i], j)`.
    Fixed {
        s: &'a SeqScore,
        a: &'a [Option<usize>],
    },
    /// The same table with the roles of the two structures exchanged (the
    /// moving structure holds the positions): `s.at(a[j], i)`.
    Moving {
        s: &'a SeqScore,
        a: &'a [Option<usize>],
    },
    /// Any function of (i, j).
    Fn(&'a dyn Fn(usize, usize) -> f64),
}

impl SeqView<'_> {
    fn at(&self, i: usize, j: usize) -> f64 {
        match *self {
            SeqView::Fixed { s, a } => s.at(a[i], j),
            SeqView::Moving { s, a } => s.at(a[j], i),
            SeqView::Fn(f) => f(i, j),
        }
    }

    /// The scores of moving residue `i` on every fixed residue (`out`, as
    /// long as the fixed structure).
    fn row(&self, i: usize, out: &mut [f64]) {
        match *self {
            SeqView::Fixed { s, a } => match a[i] {
                Some(a) => {
                    for (o, p) in out.iter_mut().zip(&s.0) {
                        *o = p[a] as f64;
                    }
                }
                None => out.fill(-1.0),
            },
            SeqView::Moving { s, a } => {
                let p = &s.0[i];
                for (o, aj) in out.iter_mut().zip(a) {
                    *o = aj.map_or(-1.0, |aj| p[aj] as f64);
                }
            }
            SeqView::Fn(f) => {
                for (j, o) in out.iter_mut().enumerate() {
                    *o = f(i, j);
                }
            }
        }
    }

    /// Seen from the other structure.
    fn swapped(self) -> Option<Self> {
        match self {
            SeqView::Fixed { s, a } => Some(SeqView::Moving { s, a }),
            SeqView::Moving { s, a } => Some(SeqView::Fixed { s, a }),
            SeqView::Fn(_) => None,
        }
    }
}

/// What the pairwise alignments take from `McParams`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pairwise {
    /// Weight of the amino-acid term of the re-alignment (BLOSUM62 / 4).
    pub seq: f64,
    /// How much more it weighs for homologs (`McParams::seq_homology`).
    pub seq_homology: f64,
    /// Weight of its LDDT term.
    pub lddt: f64,
    /// Price of the flexible solution (`McParams::flex_cost`).
    pub flex_cost: f64,
    /// TM-score below which `align_to` aligns both ways (`McParams::two_way`).
    pub two_way: f64,
}

/// C-alpha distances of a structure as the LDDT term of the re-alignment
/// compares them (single precision): the whole matrix, and the neighbours of
/// each residue within `LDDT_RADIUS` (itself left out), in increasing order.
/// They depend on the structure only: built once and used by all its
/// re-alignments (a consensus model is the target of every member).
pub struct Geometry {
    n: usize,
    d: Vec<f32>,
    /// Neighbours of residue i: `near[start[i]..start[i + 1]]`.
    start: Vec<u32>,
    near: Vec<u32>,
}

impl Geometry {
    pub fn of(x: &[V3]) -> Self {
        let n = x.len();
        let mut d = vec![0f32; n * n];
        for a in 0..n {
            for b in a + 1..n {
                let v = dist(&x[a], &x[b]) as f32;
                d[a * n + b] = v;
                d[b * n + a] = v;
            }
        }
        let mut start = Vec::with_capacity(n + 1);
        let mut near = Vec::new();
        start.push(0);
        for i in 0..n {
            let row = &d[i * n..(i + 1) * n];
            near.extend(
                (0..n)
                    .filter(|&k| k != i && row[k] < LDDT_RADIUS)
                    .map(|k| k as u32),
            );
            start.push(near.len() as u32);
        }
        Self { n, d, start, near }
    }

    fn neighbours(&self, i: usize) -> &[u32] {
        &self.near[self.start[i] as usize..self.start[i + 1] as usize]
    }

    /// Distances of residue `i` to every residue (the matrix is symmetric).
    fn row(&self, i: usize) -> &[f32] {
        &self.d[i * self.n..(i + 1) * self.n]
    }
}

/// Add to `cnt[j]` how many of the thresholds 0.5, 1, 2 and 4 Å the
/// difference `|d - row[j]|` is under: whole numbers, exact in single
/// precision (with AVX, eight cells at a time).
#[inline]
fn add_quarters(d: f32, row: &[f32], cnt: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::dp::has_avx() {
        // (checked: the processor has AVX)
        return unsafe { add_quarters_avx(d, row, cnt) };
    }
    add_quarters_body(d, row, cnt)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn add_quarters_avx(d: f32, row: &[f32], cnt: &mut [f32]) {
    add_quarters_body(d, row, cnt)
}

#[inline(always)]
fn add_quarters_body(d: f32, row: &[f32], cnt: &mut [f32]) {
    let one = |c: bool| if c { 1.0f32 } else { 0.0 };
    for (c, &x) in cnt.iter_mut().zip(row) {
        let diff = (d - x).abs();
        *c += one(diff < 0.5) + one(diff < 1.0) + one(diff < 2.0) + one(diff < 4.0);
    }
}

/// The geometry of a structure (`Geometry`), given or built the first time
/// it is needed.
struct Geo<'a> {
    ca: &'a [V3],
    given: Option<&'a Geometry>,
    built: std::cell::OnceCell<Geometry>,
}

impl<'a> Geo<'a> {
    fn new(ca: &'a [V3], given: Option<&'a Geometry>) -> Self {
        Self {
            ca,
            given,
            built: std::cell::OnceCell::new(),
        }
    }

    fn get(&self) -> &Geometry {
        self.given
            .unwrap_or_else(|| self.built.get_or_init(|| Geometry::of(self.ca)))
    }
}

/// LDDT of the candidate pairs (i, j) given the alignment `pairs`, as
/// MSA-LDDT scores an aligned residue: of the neighbours of i within
/// `LDDT_RADIUS` in `q`, the share that is aligned and whose distance to i
/// is kept between their partners and j (mean over the thresholds 0.5, 1, 2
/// and 4 Å); averaged with the same seen from j in `t`. Computed for the
/// cells within `band` residues of the path of `pairs` (a pair far from it
/// keeps few distances to the partners of its neighbours), 0 elsewhere.
/// Row-major n x m, in `out`.
///
/// The share is counted in quarters, as integers: a sum of quarters is exact
/// in single precision, so this gives the very numbers of a sum of the
/// thresholds' quarters residue by residue. The cells of a row lie in one
/// stretch of the other chain (the path is monotone), whose distances to the
/// partner of a neighbour are a contiguous row of the other matrix.
fn lddt_matrix(
    gq: &Geometry,
    gt: &Geometry,
    pairs: &[(u32, u32)],
    band: usize,
    out: &mut Vec<f32>,
) {
    let (n, m) = (gq.n, gt.n);
    out.clear();
    out.resize(n * m, 0.0);
    if pairs.is_empty() {
        return;
    }
    let mut pq = vec![u32::MAX; n];
    let mut pt = vec![u32::MAX; m];
    for &(i, j) in pairs {
        pq[i as usize] = j;
        pt[j as usize] = i;
    }
    // the path: the partner of an aligned residue, between those of its
    // aligned neighbours otherwise (the diagonal beyond the ends)
    let mut center = vec![0i64; n];
    let mut k = 0;
    for (i, c) in center.iter_mut().enumerate() {
        while k + 1 < pairs.len() && (pairs[k + 1].0 as usize) <= i {
            k += 1;
        }
        let (a, ja) = (pairs[k].0 as i64, pairs[k].1 as i64);
        let i = i as i64;
        *c = match pairs.get(k + 1) {
            Some(&(b, jb)) if i > a => ja + (jb as i64 - ja) * (i - a) / (b as i64 - a),
            _ => ja + i - a,
        };
    }
    let band = band as i64;
    let near = |i: usize, j: usize| (j as i64 - center[i]).abs() <= band;
    // (pairs in sequence order give a path that never goes back: the
    // residues of q near a residue of t are then one stretch)
    let monotone = center.windows(2).all(|w| w[0] <= w[1]);
    let mut count = vec![0f32; n.max(m)];
    // one side: residues i of `ga` against those of `gb` (`cols(i)`: the
    // stretch of them to look at, `keep(i, j)`: the cells kept in it, `cell`:
    // the index in `out`); partner[k]: the residue of b aligned to residue
    // k of a
    let mut side = |ga: &Geometry,
                    gb: &Geometry,
                    partner: &[u32],
                    cols: &dyn Fn(usize) -> (usize, usize),
                    keep: &dyn Fn(usize, usize) -> bool,
                    cell: &dyn Fn(usize, usize) -> usize| {
        for i in 0..ga.n {
            let nb = ga.neighbours(i);
            if nb.iter().all(|&k| partner[k as usize] == u32::MAX) {
                continue;
            }
            let (lo, hi) = cols(i);
            if lo >= hi {
                continue;
            }
            let cnt = &mut count[..hi - lo];
            cnt.fill(0.0);
            let di = ga.row(i);
            for &k in nb {
                let l = partner[k as usize];
                if l == u32::MAX {
                    continue;
                }
                add_quarters(di[k as usize], &gb.row(l as usize)[lo..hi], cnt);
            }
            let norm = 0.5 / nb.len() as f32;
            for (j, &c) in (lo..hi).zip(cnt.iter()) {
                if keep(i, j) {
                    out[cell(i, j)] += norm * (0.25 * c);
                }
            }
        }
    };
    let q_cols = |i: usize| {
        let lo = (center[i] - band).clamp(0, m as i64) as usize;
        let hi = (center[i] + band + 1).clamp(0, m as i64) as usize;
        (lo, hi)
    };
    side(gq, gt, &pq, &q_cols, &|_, _| true, &|i, j| i * m + j);
    if monotone {
        let t_cols = |i: usize| {
            let i = i as i64;
            (
                center.partition_point(|&c| c < i - band),
                center.partition_point(|&c| c <= i + band),
            )
        };
        side(gt, gq, &pt, &t_cols, &|_, _| true, &|i, j| j * m + i);
    } else {
        side(gt, gq, &pt, &|_| (0, n), &|i, j| near(j, i), &|i, j| {
            j * m + i
        });
    }
}

/// First pass of `realign`: the pairs of `aln` re-decided on its
/// superpositions, twice when they score like those of homologs (the
/// amino-acid term then weighs more). Returns the score of the alignment
/// (kernel sum + amino-acid term) and the score of every pair (row-major
/// n x m), for the second pass.
fn realign_kernel(
    aln: &mut Alignment,
    q: &Prepared,
    t: &Prepared,
    seq: SeqView,
    w: &Pairwise,
    lnorm: usize,
) -> (f64, Vec<f64>) {
    let (n, m) = (q.len(), t.len());
    if aln.segs.is_empty() {
        return (aln.raw, Vec::new());
    }
    let inv = 1.0 / tm::d0(lnorm.max(1)).powi(2);
    let mut order = std::mem::take(&mut aln.order);
    order.sort_by_key(|&s| aln.segs[s].qs);
    aln.order = order;
    let x = moved(aln, q);
    let mut base = vec![-1.0f64; n * m];
    let mut sr = vec![0.0f64; m];
    for (i, p) in x.iter().enumerate() {
        let Some(p) = p else { continue };
        seq.row(i, &mut sr);
        let row = &mut base[i * m..(i + 1) * m];
        for ((b, c), &a) in row.iter_mut().zip(&t.s.ca).zip(&sr) {
            let d = dist(p, c);
            *b = tm::kernel(d * d, inv) + w.seq * a / 4.0;
        }
    }
    let path = dp_path(n, m, |i, j| base[i * m + j], GAP_OPEN, false);
    apply_map(aln, &path, q, t, lnorm);
    let sum = |aln: &Alignment| -> f64 {
        aln.pairs
            .iter()
            .map(|&(i, j)| seq.at(i as usize, j as usize) / 4.0)
            .sum()
    };
    // evidence of homology: when the pairs score like those of homologs
    // (mean amino-acid score from 0 to 1), the amino-acid term weighs more
    let mean = 4.0 * sum(aln) / aln.pairs.len().max(1) as f64;
    let more = w.seq * w.seq_homology * mean.clamp(0.0, 1.0);
    if more > 0.0 {
        for (i, _) in x.iter().enumerate().filter(|(_, p)| p.is_some()) {
            seq.row(i, &mut sr);
            for (b, &a) in base[i * m..(i + 1) * m].iter_mut().zip(&sr) {
                *b += more * a / 4.0;
            }
        }
        let path = dp_path(n, m, |i, j| base[i * m + j], GAP_OPEN, false);
        apply_map(aln, &path, q, t, lnorm);
    }
    (aln.raw + (w.seq + more) * sum(aln), base)
}

/// Second pass of `realign`: the pairs re-decided once more with the LDDT
/// each pair would have given those of the first pass (`base`: its scores).
fn realign_lddt(
    aln: &mut Alignment,
    base: &[f64],
    q: &Prepared,
    t: &Prepared,
    gq: &Geo,
    gt: &Geo,
    w: &Pairwise,
    lnorm: usize,
) {
    if w.lddt <= 0.0 || aln.pairs.is_empty() {
        return;
    }
    let (n, m) = (q.len(), t.len());
    let mut l = Vec::new();
    lddt_matrix(gq.get(), gt.get(), &aln.pairs, LDDT_BAND, &mut l);
    let mut inside = vec![false; n];
    for sg in &aln.segs {
        inside[sg.qs..=sg.qe].fill(true);
    }
    let score = |i: usize, j: usize| {
        if inside[i] {
            base[i * m + j] + w.lddt * l[i * m + j] as f64
        } else {
            base[i * m + j]
        }
    };
    let path = dp_path(n, m, score, GAP_OPEN, false);
    apply_map(aln, &path, q, t, lnorm);
}

/// Re-decide the residue pairs of `aln` (query `q` peeled onto `t`) by
/// dynamic programming over the superposed coordinates: TM kernel (d0 of the
/// shorter structure) + `w.seq` x amino-acid score / 4 (`seq(i, j)`: query
/// residue `i` on target residue `j`), gap opening `GAP_OPEN`; the weight
/// of the amino-acid term grows by up to `w.seq_homology` times with the
/// mean amino-acid score of the pairs found (0 to 1: analogs keep `w.seq`,
/// which is all they stand, homologs get the weight that suits them). Then
/// once more with `w.lddt` x the LDDT each pair would have given the first
/// alignment (`lddt_matrix`), which needs no superposition: residues whose
/// surroundings agree are paired where the superposition drifts. The pairs
/// follow the sequence order of both chains: bodies out of sequence order
/// keep their superpositions, but only those the path goes through keep
/// pairs. Returns the score of the first pass (kernel sum + amino-acid
/// term), by which solutions are compared.
pub fn realign(
    aln: &mut Alignment,
    q: &Prepared,
    t: &Prepared,
    seq: &dyn Fn(usize, usize) -> f64,
    w: &Pairwise,
    lnorm: usize,
) -> f64 {
    let (s, base) = realign_kernel(aln, q, t, SeqView::Fn(seq), w, lnorm);
    let (gq, gt) = (Geo::new(&q.s.ca, None), Geo::new(&t.s.ca, None));
    realign_lddt(aln, &base, q, t, &gq, &gt, w, lnorm);
    s
}

/// The pairs of a result re-aligned (`realign`), on the better of its two
/// superpositions: the flexible solution when its score after the first
/// pass exceeds the rigid one's by more than `w.flex_cost` times the chance
/// score of its extra bodies (`chance_cost`: what the pairwise engine
/// charges them once), the rigid solution otherwise, which then replaces
/// the flexible one in `r`. Remote pairs are where it matters: free bodies
/// accept chance placements there, often out of sequence order. `x`, `y`:
/// the two structures of the result; `seq(i, j)`: the amino-acid score of
/// residue `i` of `x` on residue `j` of `y`.
fn realign_result(
    r: &mut PairResult,
    x: &Prepared,
    y: &Prepared,
    gx: &Geo,
    gy: &Geo,
    seq: SeqView,
    w: &Pairwise,
) {
    let lnorm = r.lnorm;
    let swapped = seq.swapped().expect("the scores of a table");
    let side = |rev: bool| -> (&Prepared, &Prepared, SeqView) {
        if rev {
            (y, x, swapped)
        } else {
            (x, y, seq)
        }
    };
    // (the geometries of the moving and of the fixed structure)
    let geo = |rev: bool| if rev { (gy, gx) } else { (gx, gy) };
    // one superposition returned as both solutions (an early exit, a chain
    // that stays whole): re-aligned once
    let one = |a: &Alignment| a.segs.len() == 1;
    if r.reversed == r.rigid_reversed
        && one(&r.flex)
        && one(&r.rigid)
        && r.flex.segs[0].tr == r.rigid.segs[0].tr
        && (r.flex.segs[0].qs, r.flex.segs[0].qe) == (r.rigid.segs[0].qs, r.rigid.segs[0].qe)
    {
        let (mv, fx, sq) = side(r.rigid_reversed);
        let (gm, gf) = geo(r.rigid_reversed);
        let mut rg = r.rigid.clone();
        let (_, br) = realign_kernel(&mut rg, mv, fx, sq, w, lnorm);
        realign_lddt(&mut rg, &br, mv, fx, gm, gf, w, lnorm);
        r.flex = rg;
        return;
    }
    let (mv, fx, sq) = side(r.reversed);
    let cf = chance_cost(&r.flex, &mv.s.ca, lnorm, fx.len(), r.mode);
    let mut fl = r.flex.clone();
    let (sf, bf) = realign_kernel(&mut fl, mv, fx, sq, w, lnorm);
    let (mv, fx, sq) = side(r.rigid_reversed);
    let cr = chance_cost(&r.rigid, &mv.s.ca, lnorm, fx.len(), r.mode);
    let mut rg = r.rigid.clone();
    let (sr, br) = realign_kernel(&mut rg, mv, fx, sq, w, lnorm);
    // (a single body costs more or less with the direction: never a credit)
    // (an infinite price: rigid whenever there is a rigid solution)
    let rigid = !rg.segs.is_empty()
        && (w.flex_cost.is_infinite() || sf - sr <= w.flex_cost * (cf - cr).max(0.0));
    if rigid {
        let (gm, gf) = geo(r.rigid_reversed);
        realign_lddt(&mut rg, &br, mv, fx, gm, gf, w, lnorm);
        r.flex = rg;
        r.reversed = r.rigid_reversed;
        // (the chance score of the solution kept, which `net` compares)
        r.chance_flex = cr;
    } else {
        let (mv, fx, _) = side(r.reversed);
        let (gm, gf) = geo(r.reversed);
        realign_lddt(&mut fl, &bf, mv, fx, gm, gf, w, lnorm);
        r.flex = fl;
    }
}

/// `realign_result` of a pairwise result of two structures.
/// `gx`, `gy`: the geometries of `x` and `y`, where they were built.
fn realign_pair(
    r: &mut PairResult,
    x: &Prepared,
    y: &Prepared,
    gx: Option<&Geometry>,
    gy: Option<&Geometry>,
    w: &Pairwise,
) {
    let sy = SeqScore::of_sequence(&y.s.seq);
    let ax: Vec<Option<usize>> = x.s.seq.iter().map(|&c| aa_index(c)).collect();
    let (gx, gy) = (Geo::new(&x.s.ca, gx), Geo::new(&y.s.ca, gy));
    let seq = SeqView::Fixed { s: &sy, a: &ax };
    realign_result(r, x, y, &gx, &gy, seq, w);
}

/// An alignment of `q` peeled onto `t`, in sequence order, seen from the
/// other side: `t` (of `tlen` residues) is cut where the path passes from
/// one body to the next (the unpaired residues in between shared out), and
/// each piece moves by the inverse superposition of its body. The pairs and
/// their distances are unchanged.
fn flip(aln: &Alignment, tlen: usize) -> Alignment {
    let piece = |b: u16, qs: usize| Segment {
        qs,
        qe: tlen - 1,
        tr: aln.segs[b as usize].tr.inverse(),
    };
    let mut segs: Vec<Segment> = Vec::new();
    let mut pairs = Vec::with_capacity(aln.pairs.len());
    let mut pair_seg = Vec::with_capacity(aln.pairs.len());
    let mut last: Option<(u16, u32)> = None;
    for (&(i, j), &b) in aln.pairs.iter().zip(&aln.pair_seg) {
        match last {
            Some((pb, _)) if pb == b => {}
            Some((_, pj)) => {
                let cut = (pj + j).div_ceil(2) as usize;
                segs.last_mut().expect("a piece").qe = cut - 1;
                segs.push(piece(b, cut));
            }
            None => segs.push(piece(b, 0)),
        }
        last = Some((b, j));
        pairs.push((j, i));
        pair_seg.push((segs.len() - 1) as u16);
    }
    if segs.is_empty() && !aln.segs.is_empty() {
        segs.push(piece(0, 0));
    }
    Alignment {
        order: (0..segs.len()).collect(),
        segs,
        pairs,
        pair_seg,
        raw: aln.raw,
    }
}

/// A member -> target alignment re-decided by votes: the direct pairs
/// (weight `W_DIRECT`) and the pairs reached through intermediates (weight
/// 1 each); the monotone path of highest total vote, each pair counting
/// `bonus` more (what leaving a residue without a partner costs, in votes).
/// Returns its pairs.
pub fn vote(
    direct: &[(usize, usize)],
    through: &[Vec<(usize, usize)>],
    n: usize,
    m: usize,
    bonus: f32,
) -> Vec<(usize, usize)> {
    let mut votes = vec![0.0f32; n * m];
    for &(i, j) in direct {
        votes[i * m + j] += W_DIRECT;
    }
    for v in through {
        for &(i, j) in v {
            votes[i * m + j] += 1.0;
        }
    }
    dp_path(
        n,
        m,
        |i, j| {
            let v = votes[i * m + j];
            if v > 0.0 {
                (v + bonus) as f64
            } else {
                0.0
            }
        },
        0.0,
        true,
    )
}

/// Compose a -> b with b -> c.
fn compose(ab: &[(usize, usize)], bc: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let m: HashMap<usize, usize> = bc.iter().copied().collect();
    ab.iter()
        .filter_map(|&(a, b)| m.get(&b).map(|&c| (a, c)))
        .collect()
}

/// Flexible TM-scores of a result of (x, y) normalised by x and by y.
fn tm_by(r: &PairResult, x: &Prepared, y: &Prepared) -> (f64, f64) {
    let (mv, fx) = if r.reversed { (y, x) } else { (x, y) };
    let st = output::stats(&r.flex, mv, fx, r.lnorm);
    if r.reversed {
        (st.tm_t, st.tm_q)
    } else {
        (st.tm_q, st.tm_t)
    }
}

/// What an alignment of `x` to a model (`r`) scores above chance, by the
/// length of `x`: its kernel sum less the median score its bodies reach on
/// an unrelated structure (`PairResult::chance_flex`). This is the objective
/// that chooses the number of bodies of an alignment and which of the two
/// structures is peeled (`align::align_pair_with`); between two models it
/// chooses the one that describes `x` better (`Others::follow`). The
/// TM-score alone would not: it grows with every body an alignment is cut
/// in, and a structure one model describes whole would leave it for a model
/// it fits in three pieces.
pub fn net(r: &PairResult, x: &Prepared) -> f64 {
    (r.flex.raw - r.chance_flex) / x.len().max(1) as f64
}

/// A consensus model: a C-alpha pseudo-structure and its amino-acid scores.
pub struct Model {
    /// Prepared as a target only (`prepare_target`: no Protein Units).
    pub prepared: Prepared,
    pub seq: SeqScore,
    /// With its Protein Units, computed when an alignment first peels the
    /// model (`align_to` on a weak alignment).
    peeled: OnceLock<Prepared>,
    /// Its distances, for the re-alignment of every structure aligned to
    /// it (the same coordinates as `peeled`'s).
    geometry: OnceLock<Geometry>,
}

impl Model {
    fn new(prepared: Prepared, seq: SeqScore) -> Self {
        Self {
            prepared,
            seq,
            peeled: OnceLock::new(),
            geometry: OnceLock::new(),
        }
    }

    /// A model of positions at `ca`, named `seq` and `resn`, with B-factors
    /// `bfac` and amino-acid scores `scores`.
    fn of(ca: Vec<V3>, seq: Vec<u8>, resn: Vec<[u8; 3]>, bfac: Vec<f32>, scores: SeqScore) -> Self {
        let s = Structure {
            name: "consensus".into(),
            chain: "A".into(),
            seq,
            resn,
            resid: (1..=ca.len() as i32)
                .map(|num| ResId { num, icode: b' ' })
                .collect(),
            bfac,
            backbone: ca
                .iter()
                .map(|&p| Backbone {
                    n: None,
                    ca: Some(p),
                    c: None,
                    o: None,
                })
                .collect(),
            ca,
            ..Default::default()
        };
        Self::new(prepare_target(s), scores)
    }

    /// The model of some positions taken from models: `src` gives each one's
    /// model and index in it, `at` its coordinates.
    fn pick(src: &[(&Model, usize)], at: impl Fn(usize) -> V3) -> Self {
        let st = |k: usize| &src[k].0.prepared.s;
        Self::of(
            (0..src.len()).map(&at).collect(),
            (0..src.len()).map(|k| st(k).seq[src[k].1]).collect(),
            (0..src.len()).map(|k| st(k).resn[src[k].1]).collect(),
            (0..src.len()).map(|k| st(k).bfac[src[k].1]).collect(),
            SeqScore(src.iter().map(|&(m, q)| m.seq.0[q]).collect()),
        )
    }

    /// The model prepared in full (Protein Peeling), for the alignments
    /// that peel it.
    fn peeled(&self) -> &Prepared {
        self.peeled
            .get_or_init(|| prepare(self.prepared.s.clone(), &PrepParams::default()))
    }

    fn geometry(&self) -> &Geometry {
        self.geometry
            .get_or_init(|| Geometry::of(&self.prepared.s.ca))
    }

    /// A seed as the model (fewer than `MIN_MODEL` positions held by
    /// enough seeds).
    fn seed(x: &Prepared) -> Self {
        Model {
            prepared: x.clone(),
            seq: SeqScore::of_sequence(&x.s.seq),
            peeled: OnceLock::from(x.clone()),
            geometry: OnceLock::new(),
        }
    }
}

/// A model position under construction: the residues placed on it.
#[derive(Debug, Clone)]
struct Pos {
    /// Coordinates of its residues (model frame).
    xs: Vec<V3>,
    aa: [f32; 20],
}

/// Structures tried at a time on the other models (`Others::candidates`).
pub const FOLLOW_BATCH: usize = 32;

/// The candidates `rest` tried batch by batch (`FOLLOW_BATCH`), in order,
/// until a batch from which none follows another model (`take` returns
/// false; it is given every batch up to that one). Several batches are
/// aligned at a time (`try_some`: those of a window, in parallel), so that
/// every thread has work; those after the stop are dropped, so the result
/// is that of one batch at a time.
pub fn for_batches<T>(
    rest: &[usize],
    try_some: impl Fn(&[usize]) -> anyhow::Result<Vec<T>>,
    mut take: impl FnMut(Vec<T>) -> bool,
) -> anyhow::Result<()> {
    // (about two candidates per thread; one batch on few threads)
    let window = FOLLOW_BATCH
        * (2 * rayon::current_num_threads())
            .div_ceil(FOLLOW_BATCH)
            .max(1);
    for w in rest.chunks(window) {
        let mut tried = try_some(w)?.into_iter();
        for b in w.chunks(FOLLOW_BATCH) {
            if !take(tried.by_ref().take(b.len()).collect()) {
                return Ok(());
            }
        }
    }
    Ok(())
}

impl Pos {
    /// A position made by a residue at `x`.
    fn new(x: V3, c: u8) -> Self {
        let mut p = Pos::empty();
        p.add(x, c);
        p
    }

    fn empty() -> Self {
        Pos {
            xs: Vec::new(),
            aa: [0.0; 20],
        }
    }

    fn add(&mut self, x: V3, c: u8) {
        self.xs.push(x);
        if let Some(a) = aa_index(c) {
            self.aa[a] += 1.0;
        }
    }

    fn n(&self) -> u32 {
        self.xs.len() as u32
    }

    fn centroid(&self) -> V3 {
        let n = self.xs.len().max(1) as f64;
        let mut s = [0.0; 3];
        for x in &self.xs {
            for d in 0..3 {
                s[d] += x[d];
            }
        }
        [s[0] / n, s[1] / n, s[2] / n]
    }
}

/// The model of positions holding at least `min_n` residues: their
/// coordinates (the centroid of their residues), named after their most
/// frequent amino acid (B-factor: 100 x residues / `total`), with their
/// amino-acid profile. None below `MIN_MODEL` positions.
fn model_of(pos: &[Pos], min_n: u32, total: usize) -> Option<Model> {
    let kept: Vec<&Pos> = pos.iter().filter(|p| p.n() >= min_n.max(1)).collect();
    if kept.len() < MIN_MODEL {
        return None;
    }
    let best = |c: &[f32; 20]| {
        (0..20)
            .max_by(|&a, &b| c[a].total_cmp(&c[b]).then(b.cmp(&a)))
            .unwrap_or(7)
    };
    let ca: Vec<V3> = kept.iter().map(|p| p.centroid()).collect();
    let counts: Vec<[f32; 20]> = kept.iter().map(|p| p.aa).collect();
    Some(Model::of(
        ca,
        counts.iter().map(|c| AA[best(c)]).collect(),
        counts.iter().map(|c| *THREE[best(c)]).collect(),
        kept.iter()
            .map(|p| (100.0 * p.n() as f64 / total.max(1) as f64) as f32)
            .collect(),
        SeqScore::of_counts(&counts),
    ))
}

/// The model of an alignment of seeds (rows `first..`) around a model (row
/// 0, with `first` 1): the columns holding residues of at least `occupancy`
/// of those rows (`model_of`).
fn model_from(m: &Msa, ext: &[Prepared], first: usize, occupancy: f64) -> Option<Model> {
    let ns = m.rows.len() - first;
    let pos: Vec<Pos> = m
        .columns
        .iter()
        .filter_map(|col| {
            let mut p = Pos::empty();
            for &(k, i) in col.cells.iter().filter(|&&(k, _)| k >= first) {
                p.add(m.rows[k].xyz[i], ext[m.rows[k].input].s.seq[i]);
            }
            (p.n() > 0).then_some(p)
        })
        .collect();
    let min_n = (occupancy * ns as f64 - 1e-9).ceil().max(1.0) as u32;
    model_of(&pos, min_n, ns)
}

/// A model grown seed by seed (`order`: the first is the start): each seed
/// is aligned onto the model so far (`q`, re-aligned with its profile); its
/// residues paired to positions join them, its other residues become new
/// positions right after the position they follow in the alignment (as
/// insertions are laid out by `msa::build`), at their coordinates in the
/// model's frame. Regions that several seeds share but the start lacks
/// thus become positions. Returns every position.
fn grow_model(
    si: &[Prepared],
    order: &[usize],
    q: &AlignParams,
    w: &Pairwise,
    tick: &(dyn Fn() + Sync),
) -> Vec<Pos> {
    let c = &si[order[0]];
    let mut pos: Vec<Pos> = (0..c.len())
        .map(|i| Pos::new(c.s.ca[i], c.s.seq[i]))
        .collect();
    let mut wk = DpWork::default();
    for &k in &order[1..] {
        let Some(model) = model_of(&pos, 1, order.len()) else {
            break;
        };
        let x = &si[k];
        let r = align_to(x, &model, None, q, w, &mut wk);
        tick();
        let s = summary::build_no_prob(&r, x, &model.prepared, [None, None]);
        let row = msa::member_row(k, &s, x, pos.len());
        let mut next = Vec::with_capacity(pos.len() + x.len());
        for anchor in 0..=pos.len() {
            if anchor > 0 {
                let j = anchor - 1;
                let mut p = pos[j].clone();
                if let Some(i) = row.matched[j] {
                    p.add(row.xyz[i], x.s.seq[i]);
                }
                next.push(p);
            }
            for &i in &row.inserts[anchor] {
                if !row.outside[i] {
                    next.push(Pos::new(row.xyz[i], x.s.seq[i]));
                }
            }
        }
        pos = next;
    }
    pos
}

/// Align `member` onto the model (`tg`: its `Target`, if built) with `q`,
/// then re-align its pairs with the model's amino-acid scores. When `q`
/// peels the member only and the alignment is weak (TM-score below
/// `w.two_way`), the pair is aligned again both ways, the model peeled too
/// (`Model::peeled`): on remote pairs the search finds different
/// superpositions from each side. The member is the moving structure of the
/// result: an alignment that peeled the model is flipped (`flip`).
fn align_to(
    member: &Prepared,
    model: &Model,
    tg: Option<&Target>,
    q: &AlignParams,
    w: &Pairwise,
    work: &mut DpWork,
) -> PairResult {
    let am: Vec<Option<usize>> = member.s.seq.iter().map(|&c| aa_index(c)).collect();
    let sq = SeqView::Fixed {
        s: &model.seq,
        a: &am,
    };
    let target = if q.both_directions {
        model.peeled()
    } else {
        &model.prepared
    };
    // (the model peeled has the coordinates of the model)
    let (gm, gt) = (
        Geo::new(&member.s.ca, None),
        Geo::new(&target.s.ca, Some(model.geometry())),
    );
    let d1 = align::first_direction(member, target, tg, q, work);
    let again = !q.both_directions;
    let mut r = align::align_pair_from(member, target, None, d1.clone(), q, work);
    realign_result(&mut r, member, target, &gm, &gt, sq, w);
    if again && r.flex.raw < w.two_way * r.lnorm as f64 {
        let both = AlignParams {
            both_directions: true,
            ..q.clone()
        };
        // (the member peeled onto the model is the alignment just made: the
        // model peeled has its coordinates and fragments)
        let target = model.peeled();
        r = align::align_pair_from(member, target, None, d1, &both, work);
        realign_result(&mut r, member, target, &gm, &gt, sq, w);
    }
    if r.reversed {
        r.flex = flip(&r.flex, member.len());
        r.reversed = false;
        r.chance_flex =
            align::chance_cost(&r.flex, &member.s.ca, r.lnorm, model.prepared.len(), r.mode);
    }
    r
}

/// The seeds (`ext[..ns]`) aligned onto `ext[target]` (a seed or the model
/// after them), each alignment re-decided by votes through the other seeds
/// (`maps`: seed -> seed residue pairs); None for the target.
fn seeds_onto(
    ext: &[Prepared],
    ns: usize,
    target: usize,
    md: &Model,
    maps: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    q: &AlignParams,
    w: &Pairwise,
    bonus: f32,
    tick: &(dyn Fn() + Sync),
) -> Vec<Option<PairResult>> {
    let tg = Target::of(&ext[target], q);
    let mut res: Vec<Option<PairResult>> = (0..ext.len())
        .into_par_iter()
        .map_init(DpWork::default, |wk, a| {
            (a != target).then(|| {
                let r = align_to(&ext[a], md, Some(&tg), q, w, wk);
                tick();
                r
            })
        })
        .collect();
    let direct: Vec<Vec<(usize, usize)>> = res
        .iter()
        .map(|r| r.as_ref().map(residue_pairs).unwrap_or_default())
        .collect();
    res.par_iter_mut().enumerate().for_each(|(a, r)| {
        let Some(r) = r else { return };
        if a >= ns {
            return;
        }
        let through: Vec<Vec<(usize, usize)>> = (0..ns)
            .filter(|&k| k != a && k != target)
            .map(|k| compose(&maps[&(a, k)], &direct[k]))
            .collect();
        if through.is_empty() {
            return;
        }
        let v = vote(&direct[a], &through, ext[a].len(), ext[target].len(), bonus);
        let lnorm = r.lnorm;
        apply_map(&mut r.flex, &v, &ext[a], &ext[target], lnorm);
    });
    res
}

/// How structures are aligned onto a model (`align_to`), from the tuned
/// parameters `p`: peeled onto it, and both ways when that is weak, unless
/// the preset peels one only.
fn member_settings(p: &AlignParams, mc: &McParams) -> (AlignParams, Pairwise) {
    let w = mc.pairwise();
    let mut qm = msa::member_params(p);
    qm.both_directions = mc.two_way >= 1.0 && p.both_directions;
    let wm = if p.both_directions {
        w
    } else {
        Pairwise { two_way: 0.0, ..w }
    };
    (qm, wm)
}

/// The alignment parameters with the consensus method's settings of the pairwise
/// engine (early exit, thorough rigid search), every alignment searched in
/// the frame of the principal axes of the structure that is not peeled
/// (`AlignParams::canonical`), so that the result does not depend on the
/// orientation of the inputs.
fn tuned(p: &AlignParams, mc: &McParams) -> AlignParams {
    AlignParams {
        rigid_exit: mc.rigid_exit,
        exit_screen: mc.exit_screen,
        exit_sure: mc.exit_sure,
        rigid_search: mc.rigid_search,
        canonical: true,
        ..p.clone()
    }
}

/// Two structures: their re-aligned pairwise alignment, as a star around
/// the one that was not peeled. `p`: the tuned parameters; `plain`: those
/// of the command line, with which the pair is aligned once more for its
/// significance and its probability of homology, as `icarus align` scores
/// them: the nulls of the pairwise commands are those of their settings,
/// and the probability is given with the settings it was learned with only
/// (`AlignParams::learned_for_prob`; never the tuned, re-aligned alignment).
fn direct_pair(
    inputs: &[Prepared],
    p: &AlignParams,
    plain: &AlignParams,
    w: &Pairwise,
    o: &MsaOptions,
    tick: &(dyn Fn() + Sync),
) -> (Msa, CenterChoice) {
    let mut r = align_pair(&inputs[0], &inputs[1], p, &mut DpWork::default());
    realign_pair(&mut r, &inputs[0], &inputs[1], None, None, w);
    tick();
    let center = if r.reversed { 0 } else { 1 };
    if r.reversed {
        // a member of a star is structure 1 of its result
        r.reversed = false;
        r.rigid_reversed = !r.rigid_reversed;
        r.conn_reversed = !r.conn_reversed;
        std::mem::swap(&mut r.len1, &mut r.len2);
    }
    let mut results = vec![None, None];
    results[1 - center] = Some(r);
    let mut m = msa::build(inputs, center, p.mode, results, o);
    let again = align_pair(&inputs[0], &inputs[1], plain, &mut DpWork::default());
    let g = output::significance(&again, &inputs[0], &inputs[1]);
    let pv = PValue {
        ln_p: g.ln_p_rigid,
        ln_upper: g.ln_p_upper,
        basis: g.basis,
    };
    m.set_members(vec![MemberSig::of(
        pv,
        1,
        SigBy::Pair,
        Closest::Structure(center),
    )]);
    // and its probability of homology, as `icarus align` gives it
    if plain.learned_for_prob() {
        let s = summary::build_with(&again, &inputs[0], &inputs[1], [None, None], Some(g), true);
        let sc = &mut m.summaries[0].scores;
        sc.prob = s.scores.prob;
        sc.prob_logodds = s.scores.prob_logodds;
        sc.prob_gate = s.scores.prob_gate;
    }
    (m, CenterChoice::Pair)
}

/// The alignments of each input that its significance counts (`MemberSig`):
/// with another structure, as two seeds are aligned, or with a consensus
/// model built without it.
pub struct Tested {
    /// Per input: the P-value, and what it was aligned with.
    per: Vec<Vec<(PValue, Closest)>>,
    pairs: std::collections::HashSet<(usize, usize)>,
    /// False: these alignments have no null (`MemberSig::unfitted`).
    fitted: bool,
}

impl Tested {
    /// For `n` inputs aligned in `mode`: the two nulls of the consensus
    /// method were fitted for global mode only, the one it is validated in.
    pub fn new(n: usize, mode: Mode) -> Self {
        Self {
            per: vec![Vec::new(); n],
            pairs: Default::default(),
            fitted: mode == Mode::Global,
        }
    }

    /// Pairs of inputs aligned as seeds; a pair aligned twice counts once.
    pub fn pairs(&mut self, tests: &[PairTest]) {
        for &(a, b, p) in tests {
            if self.pairs.insert((a.min(b), a.max(b))) {
                self.per[a].push((p, Closest::Structure(b)));
                self.per[b].push((p, Closest::Structure(a)));
            }
        }
    }

    /// Input `k` aligned to consensus model `g` (0: the first), which was
    /// built without it.
    pub fn model(&mut self, k: usize, g: usize, p: PValue) {
        self.per[k].push((p, Closest::Model(g)));
    }

    /// Input `k` tried on the other models (`Others::follow`): model `g + 1`
    /// for the g-th P-value.
    pub fn others(&mut self, k: usize, tried: &[PValue]) {
        for (g, &p) in tried.iter().enumerate() {
            self.model(k, g + 1, p);
        }
    }

    /// The significance of input `k`: the smallest of its P-values, times
    /// their number.
    pub fn sig(&self, k: usize) -> MemberSig {
        if !self.fitted {
            return MemberSig::unfitted();
        }
        let t = &self.per[k];
        let best = t.iter().min_by(|a, b| a.0.ln_p.total_cmp(&b.0.ln_p));
        match best {
            None => MemberSig::none(),
            Some(&(p, with)) => {
                let by = match with {
                    Closest::Structure(_) => SigBy::Pairs,
                    _ => SigBy::Model,
                };
                MemberSig::of(p, t.len() as u32, by, with)
            }
        }
    }
}

/// The seeds aligned with each other and the consensus model built from
/// them: what every structure is then aligned with (`member`).
pub struct Seeded {
    /// Input index of each seed.
    pub seeds: Vec<usize>,
    /// The seed (index in `seeds`) the model was grown from.
    pub center: usize,
    pub model: Model,
    /// The model is that seed itself (too few positions held by enough
    /// seeds).
    model_is_seed: bool,
    /// The model as a target, built once.
    tg: Target,
    seed_of: HashMap<usize, usize>,
    /// Each seed's alignment onto the model, and the pairs the votes of the
    /// seeds decided for it, which are also those that carry its vote.
    onto: Vec<PairResult>,
    carried: Vec<Vec<(usize, usize)>>,
    /// Parameters of the alignments onto the model; `w`: the re-alignment
    /// weights of the method, with which another model is aligned onto this
    /// one (`Others::join`).
    q_members: AlignParams,
    w_members: Pairwise,
    w: Pairwise,
    /// The inputs that were aligned pair by pair for this model, each pair
    /// with its P-value: its seeds, and the structures chosen with them that
    /// are not of their fold (`seeded`).
    pub tests: Vec<PairTest>,
    /// Descriptors of the model.
    pub desc: Descriptors,
}

/// The alignments of every pair of `n` seeds (indices among them).
#[derive(Clone, Default)]
pub struct SeedPairs {
    n: usize,
    /// Their residue pairs, both ways.
    maps: HashMap<(usize, usize), Vec<(usize, usize)>>,
    /// For a < b, their TM-scores normalised by a and by b.
    tm: HashMap<(usize, usize), (f64, f64)>,
    /// P-value of the engine's alignment of the pair, a < b, by the null of
    /// seed pairs (`evalue::seed_pair`): what the significance of the
    /// members counts.
    sig: HashMap<(usize, usize), PValue>,
}

impl SeedPairs {
    /// The pairs of the seeds `idx` (increasing), numbered among them.
    fn subset(&self, idx: &[usize]) -> SeedPairs {
        let mut out = SeedPairs {
            n: idx.len(),
            ..Default::default()
        };
        for (a, &x) in idx.iter().enumerate() {
            for (b, &y) in idx.iter().enumerate().skip(a + 1) {
                out.tm.insert((a, b), self.tm[&(x, y)]);
                if let Some(s) = self.sig.get(&(x, y)) {
                    out.sig.insert((a, b), *s);
                }
                out.maps.insert((a, b), self.maps[&(x, y)].clone());
                out.maps.insert((b, a), self.maps[&(y, x)].clone());
            }
        }
        out
    }

    /// The seeds in groups of one fold: two seeds are of one group when a
    /// chain of pairs with a TM-score (normalised by the shorter of the two)
    /// of `SAME_FOLD` or more leads from one to the other. Largest first.
    fn folds(&self) -> Vec<Vec<usize>> {
        fn root(of: &mut [usize], mut x: usize) -> usize {
            while of[x] != x {
                of[x] = of[of[x]];
                x = of[x];
            }
            x
        }
        let mut of: Vec<usize> = (0..self.n).collect();
        for a in 0..self.n {
            for b in a + 1..self.n {
                let (by_a, by_b) = self.tm[&(a, b)];
                if by_a.max(by_b) >= SAME_FOLD {
                    let (x, y) = (root(&mut of, a), root(&mut of, b));
                    of[x.max(y)] = x.min(y);
                }
            }
        }
        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); self.n];
        for a in 0..self.n {
            let r = root(&mut of, a);
            groups[r].push(a);
        }
        groups.retain(|g| !g.is_empty());
        groups.sort_by_key(|g| (std::cmp::Reverse(g.len()), g[0]));
        groups
    }

    /// The pairs as tests of the inputs `of` (the input of each seed).
    fn tests(&self, of: &[usize]) -> Vec<PairTest> {
        let mut v: Vec<PairTest> = self
            .sig
            .iter()
            .map(|(&(a, b), &p)| (of[a], of[b], p))
            .collect();
        v.sort_by_key(|t| (t.0, t.1));
        v
    }
}

/// Two inputs aligned as two seeds are, and the P-value of that alignment.
pub type PairTest = (usize, usize, PValue);

/// The engine's alignment of two seeds `x` and `y`, seen from (`x`, `y`): in
/// global and local modes one direction, the longer structure peeled (half
/// the cost of the seed pairs, and the same accuracy as both directions on
/// the HOMSTRAD dev families), both directions otherwise. `p`: the tuned
/// parameters; `tx`, `ty`: the structures as targets, where they were built.
fn seed_pair(
    x: &Prepared,
    y: &Prepared,
    tx: Option<&Target>,
    ty: Option<&Target>,
    p: &AlignParams,
    wk: &mut DpWork,
) -> PairResult {
    if !matches!(p.mode, Mode::Global | Mode::Local) {
        return align_pair_with(x, y, tx, ty, p, wk);
    }
    // one direction, whatever `two_way`
    let q1 = msa::member_params(p);
    if x.len() >= y.len() {
        align_pair_with(x, y, None, ty, &q1, wk)
    } else {
        // `y` peeled onto `x`: the result of (y, x), seen from (x, y)
        let mut r = align_pair_with(y, x, None, tx, &q1, wk);
        r.reversed = true;
        r.rigid_reversed = true;
        r.conn_reversed = true;
        (r.len1, r.len2) = (r.len2, r.len1);
        r
    }
}

/// Every pair of the seeds `si` (`st`: each as a target) aligned and
/// re-aligned, one direction only where the two structures have the same
/// role (`seed_pair`). `p`: the tuned parameters. `prior`:
/// the pairs of the first of these seeds, which are not aligned again.
fn seed_pairs(
    si: &[Prepared],
    st: &[Target],
    p: &AlignParams,
    mc: &McParams,
    prior: Option<&SeedPairs>,
    tick: &(dyn Fn() + Sync),
) -> SeedPairs {
    let ns = si.len();
    let w = &mc.pairwise();
    let known = prior.map_or(0, |s| s.n);
    let jobs: Vec<(usize, usize)> = (0..ns)
        .flat_map(|a| (a + 1..ns).map(move |b| (a, b)))
        .filter(|&(_, b)| b >= known)
        .collect();
    let desc: Vec<Descriptors> = si.iter().map(|x| Descriptors::of(&x.s.ca)).collect();
    // (each seed is in many pairs)
    let geo: Vec<Geometry> = si.par_iter().map(|x| Geometry::of(&x.s.ca)).collect();
    let pair_res: Vec<(PairResult, PValue)> = jobs
        .par_iter()
        .map_init(DpWork::default, |wk, &(a, b)| {
            let (ta, tb) = (Some(&st[a]), Some(&st[b]));
            let mut r = seed_pair(&si[a], &si[b], ta, tb, p, wk);
            // (of the engine's alignment, as the null of seed pairs is)
            let sig = evalue::seed_pair(&desc[a], &desc[b], r.rigid.raw);
            realign_pair(&mut r, &si[a], &si[b], Some(&geo[a]), Some(&geo[b]), w);
            tick();
            (r, sig)
        })
        .collect();
    let mut out = prior.cloned().unwrap_or_default();
    out.n = ns;
    for (&(a, b), (r, sig)) in jobs.iter().zip(&pair_res) {
        out.sig.insert((a, b), *sig);
        out.tm.insert((a, b), tm_by(r, &si[a], &si[b]));
        let m = residue_pairs(r);
        out.maps
            .insert((b, a), m.iter().map(|&(i, j)| (j, i)).collect());
        out.maps.insert((a, b), m);
    }
    out
}

impl Seeded {
    /// `si`: the seeds (inputs `seeds`), prepared. `p`: the alignment
    /// parameters (mode, preset); `tick` is called after each pairwise
    /// alignment. `prior`: the pairs of the first of these seeds, which are
    /// not aligned again.
    pub fn build(
        si: Vec<Prepared>,
        seeds: Vec<usize>,
        p: &AlignParams,
        mc: &McParams,
        o: &MsaOptions,
        prior: Option<&SeedPairs>,
        tick: &(dyn Fn() + Sync),
    ) -> Self {
        let ns = si.len();
        let w = &mc.pairwise();
        let bonus = mc.pair_bonus as f32;
        let p = &tuned(p, mc);
        let (qm, wm) = &member_settings(p, mc);
        // the seeds' insertions are merged however many they are: the
        // columns they share become model positions
        let o = &MsaOptions {
            full_rows: usize::MAX,
            ..*o
        };
        // every seed is the target of many alignments
        let st_seeds: Vec<Target> = si.par_iter().map(|x| Target::of(x, p)).collect();

        // all seed pairs, re-aligned; the center seed covers the others
        // best
        let pairs = seed_pairs(&si, &st_seeds, p, mc, prior, tick);
        let (maps, pair_tm) = (&pairs.maps, &pairs.tm);
        let mut cover = vec![0.0f64; ns];
        for a in 0..ns {
            for b in a + 1..ns {
                let (by_a, by_b) = pair_tm[&(a, b)];
                cover[a] += by_b;
                cover[b] += by_a;
            }
        }
        stage("consensus: seed pairs");
        let c = (0..ns)
            .max_by(|&x, &y| cover[x].total_cmp(&cover[y]).then(y.cmp(&x)))
            .unwrap_or(0);

        // the model: grown from the center seed (the others by decreasing
        // coverage), positions held by enough seeds, then refined
        let mut order: Vec<usize> = (0..ns).collect();
        order.sort_by(|&x, &y| cover[y].total_cmp(&cover[x]).then(x.cmp(&y)));
        debug_assert_eq!(order[0], c);
        let grown = grow_model(&si, &order, qm, wm, tick);
        stage("consensus: model grown");
        let min_n = (mc.occupancy * ns as f64 - 1e-9).ceil().max(1.0) as u32;
        let mut model = model_of(&grown, min_n, ns);
        for _ in 0..mc.rounds {
            let next = {
                let Some(md) = &model else { break };
                let mut ext = si.clone();
                ext.push(md.prepared.clone());
                let res = seeds_onto(&ext, ns, ns, md, maps, qm, wm, bonus, tick);
                let m2 = msa::build(&ext, ns, p.mode, res, o);
                model_from(&m2, &ext, 1, mc.occupancy)
            };
            if next.is_some() {
                model = next;
            }
        }
        let model_is_seed = model.is_none();
        let model = model.unwrap_or_else(|| Model::seed(&si[c]));
        let mlen = model.prepared.len();
        stage("consensus: model refined");

        // the seeds onto the model, then their votes among themselves: each
        // round through the maps the previous one decided
        let (q_members, w_members) = (qm.clone(), *wm);
        let tg = Target::of(&model.prepared, p);
        let onto: Vec<PairResult> = si
            .par_iter()
            .map_init(DpWork::default, |wk, x| {
                let r = align_to(x, &model, Some(&tg), &q_members, &w_members, wk);
                tick();
                r
            })
            .collect();
        let direct: Vec<Vec<(usize, usize)>> = onto.iter().map(residue_pairs).collect();
        let seed_vote = |a: usize, carried: &[Vec<(usize, usize)>]| {
            if ns < 2 {
                return direct[a].clone();
            }
            let through: Vec<Vec<(usize, usize)>> = (0..ns)
                .filter(|&b| b != a)
                .map(|b| compose(&maps[&(a, b)], &carried[b]))
                .collect();
            vote(&direct[a], &through, si[a].len(), mlen, bonus)
        };
        let mut carried = direct.clone();
        for _ in 0..mc.vote_rounds.max(1) {
            carried = (0..ns)
                .into_par_iter()
                .map(|a| seed_vote(a, &carried))
                .collect();
        }
        stage("consensus: seeds onto the model, votes");
        Seeded {
            seed_of: seeds.iter().enumerate().map(|(a, &s)| (s, a)).collect(),
            tests: pairs.tests(&seeds),
            desc: Descriptors::of(&model.prepared.s.ca),
            seeds,
            center: c,
            model,
            model_is_seed,
            tg,
            onto,
            carried,
            q_members,
            w_members,
            w: *w,
        }
    }

    /// Input `k` (`x`) aligned onto the model (peeled onto it, re-aligned
    /// with its profile): a seed takes the pairs the votes of the seeds
    /// decided for it; another structure keeps its alignment.
    pub fn member(
        &self,
        k: usize,
        x: &Prepared,
        wk: &mut DpWork,
        tick: &(dyn Fn() + Sync),
    ) -> PairResult {
        let mp = &self.model.prepared;
        if let Some(&a) = self.seed_of.get(&k) {
            assert!(
                a < self.onto.len(),
                "the alignment of a seed is made where the model is built"
            );
            let mut r = self.onto[a].clone();
            let lnorm = r.lnorm;
            apply_map(&mut r.flex, &self.carried[a], x, mp, lnorm);
            return r;
        }
        let r = align_to(
            x,
            &self.model,
            Some(&self.tg),
            &self.q_members,
            &self.w_members,
            wk,
        );
        tick();
        r
    }

    /// More pairs that were aligned for this model (`tests`).
    fn add_tests(&mut self, more: Vec<PairTest>) {
        self.tests.extend(more);
        self.tests.sort_by_key(|t| (t.0, t.1));
        self.tests.dedup_by_key(|t| (t.0, t.1));
    }

    /// Input `k` is one of the seeds of the model.
    pub fn is_seed(&self, k: usize) -> bool {
        self.seed_of.contains_key(&k)
    }

    /// P-value of the alignment `r` of `x` to the model, for a structure the
    /// model was built without (`evalue::onto_model`, or `evalue::seed_pair`
    /// when the model fell back to a real seed structure).
    pub fn onto(&self, r: &PairResult, x: &Prepared) -> PValue {
        let dx = Descriptors::of(&x.s.ca);
        if self.model_is_seed {
            evalue::seed_pair(&dx, &self.desc, r.rigid.raw)
        } else {
            evalue::onto_model(&dx, &self.desc, r.rigid.raw)
        }
    }

    /// How well the model describes `x`, aligned to it (`r`): the TM-score
    /// of the alignment normalised by the length of `x`.
    pub fn fit(&self, r: &PairResult, x: &Prepared) -> f64 {
        tm_by(r, x, &self.model.prepared).0
    }

    /// The name of the model when it is one of several (`Others::join`).
    fn rename(&mut self, name: String) {
        self.model.prepared.s.name = name;
    }

    /// The model's name: "consensus", or "consensus_2"… when `taken`.
    pub fn name_model(&mut self, taken: impl Fn(&str) -> bool) {
        let mut name = "consensus".to_string();
        let mut k = 2;
        while taken(&name) {
            name = format!("consensus_{k}");
            k += 1;
        }
        self.model.prepared.s.name = name;
    }

    pub fn choice(&self) -> CenterChoice {
        CenterChoice::Model {
            seeds: self.seeds.clone(),
            center_seed: self.seeds[self.center],
            positions: self.model.prepared.len(),
            models: vec![self.seeds.len()],
        }
    }
}

/// A consensus model and its seeds as a split alignment keeps them
/// (`Seeded::plan`): what the parts need to align members onto the model,
/// and the join to build the other models (`Seeded::from_plan`). The
/// alignments of the seeds onto the model are not kept: their rows are made
/// where the model is built.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct SeededPlan {
    /// The model's positions; None when the model is the center seed.
    model: Option<ModelPlan>,
    name: String,
    seeds: Vec<usize>,
    center: usize,
    tests: Vec<PairTest>,
}

/// The positions of a model, as `Model::of` builds it from them.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct ModelPlan {
    ca: Vec<V3>,
    seq: Vec<u8>,
    resn: Vec<[u8; 3]>,
    bfac: Vec<f32>,
    scores: Vec<[f32; 20]>,
}

impl Seeded {
    pub fn plan(&self) -> SeededPlan {
        let m = &self.model;
        SeededPlan {
            model: (!self.model_is_seed).then(|| ModelPlan {
                ca: m.prepared.s.ca.clone(),
                seq: m.prepared.s.seq.clone(),
                resn: m.prepared.s.resn.clone(),
                bfac: m.prepared.s.bfac.clone(),
                scores: m.seq.0.clone(),
            }),
            name: m.prepared.s.name.clone(),
            seeds: self.seeds.clone(),
            center: self.center,
            tests: self.tests.clone(),
        }
    }

    /// The model of `plan` with `p` and `mc`, the parameters it was built
    /// with: it aligns a structure that is no seed as the model it was
    /// built as does (the same coordinates, profile, target and settings).
    /// `prepared`: input `k`, prepared (the center seed, when it is the
    /// model).
    pub fn from_plan<'a>(
        plan: SeededPlan,
        p: &AlignParams,
        mc: &McParams,
        prepared: &dyn Fn(usize) -> anyhow::Result<Cow<'a, Prepared>>,
    ) -> anyhow::Result<Seeded> {
        let model_is_seed = plan.model.is_none();
        let mut model = match plan.model {
            Some(m) => Model::of(m.ca, m.seq, m.resn, m.bfac, SeqScore(m.scores)),
            None => Model::seed(&*prepared(plan.seeds[plan.center])?),
        };
        model.prepared.s.name = plan.name;
        let pt = tuned(p, mc);
        let (q_members, w_members) = member_settings(&pt, mc);
        Ok(Seeded {
            seed_of: plan
                .seeds
                .iter()
                .enumerate()
                .map(|(a, &s)| (s, a))
                .collect(),
            tg: Target::of(&model.prepared, &pt),
            desc: Descriptors::of(&model.prepared.s.ca),
            seeds: plan.seeds,
            center: plan.center,
            model,
            model_is_seed,
            onto: Vec::new(),
            carried: Vec::new(),
            q_members,
            w_members,
            w: mc.pairwise(),
            tests: plan.tests,
        })
    }
}

/// The seeds of `n` structures, chosen by sketch (`choose_seeds`), and the
/// model built from them. `prepared`: input `k`, prepared.
pub fn seeded<'a>(
    n: usize,
    sk: &[Sketch],
    prepared: &(dyn Fn(usize) -> anyhow::Result<Cow<'a, Prepared>> + Sync),
    p: &AlignParams,
    mc: &McParams,
    o: &MsaOptions,
    tick: &(dyn Fn() + Sync),
) -> anyhow::Result<Seeded> {
    let get = |seeds: &[usize]| -> anyhow::Result<Vec<Prepared>> {
        seeds
            .par_iter()
            .map(|&s| prepared(s).map(Cow::into_owned))
            .collect()
    };
    let build = |seeds: Vec<usize>, prior: Option<&SeedPairs>| -> anyhow::Result<Seeded> {
        let si = get(&seeds)?;
        // every structure a seed: every seed residue a position
        let occupancy = if seeds.len() < n { mc.occupancy } else { 0.0 };
        let mc = &McParams { occupancy, ..*mc };
        Ok(Seeded::build(si, seeds, p, mc, o, prior, tick))
    };
    let mut seeds = choose_seeds(sk, mc.sketch_seeds(n));
    // seeds of several folds, among structures that are no seeds: the model
    // is of the largest group of one fold (two seeds at least); the other
    // seeds are structures it does not describe (`others`)
    let mut pairs = None;
    // (their pairs were aligned all the same: `Seeded::tests`)
    let mut aligned = Vec::new();
    if seeds.len() < n && mc.own_model > 0.0 && p.mode == Mode::Global {
        let si = get(&seeds)?;
        let pt = tuned(p, mc);
        let st: Vec<Target> = si.par_iter().map(|x| Target::of(x, &pt)).collect();
        let all = seed_pairs(&si, &st, &pt, mc, None, tick);
        aligned = all.tests(&seeds);
        let g = all.folds().swap_remove(0);
        if (2..seeds.len()).contains(&g.len()) {
            seeds = g.iter().map(|&a| seeds[a]).collect();
            pairs = Some(all.subset(&g));
        } else {
            pairs = Some(all);
        }
    }
    let mut sd = build(seeds, pairs.as_ref())?;
    sd.add_tests(aligned);
    Ok(sd)
}

/// Models of their own for the structures the first model does not
/// describe (`McParams::own_model`), and the positions of all the models
/// together: what the columns of the alignment follow. Each structure is
/// aligned to one model only, a consensus of structures like it, and the
/// models are aligned with each other once, consensus on consensus.
pub struct Others {
    /// Every position: those of the first model and, among them or after
    /// them, those the other models hold and it lacks.
    pub root: Model,
    /// Position in `root` of each position of the first model.
    first: Vec<usize>,
    groups: Vec<Group>,
    /// Input -> the model (index in `groups`) it is a seed of.
    seed_of: HashMap<usize, usize>,
}

/// What `others` found: the other models, when there are some, and the
/// pairs of structures it aligned to look for them (`Seeded::tests`), which
/// count for their significance whether or not a model came of them.
pub struct Found {
    pub others: Option<Others>,
    pub tests: Vec<PairTest>,
}

struct Group {
    sd: Seeded,
    /// Position in the root of each position of its model.
    to_root: Vec<usize>,
    /// From the frame of its model to the root's.
    frame: Transform,
}

/// The other models of a set whose first model is that of `first`.
/// `fits[k]`: how well it describes input `k` (`Seeded::fit`). The
/// structures it does not describe (all of them up to `McParams::founders`,
/// that many chosen by sketch otherwise) are aligned pair by pair; those
/// that are of one fold (`SeedPairs::folds`) and two or more get a model,
/// every one of them a seed and every seed residue a position, as for a
/// set that small; when they were chosen among more, a consensus of
/// `McParams::seeds` of them at most, as for a set of many. None when there
/// is no such group. `sk`, `prepared`: the sketch of each input, and the
/// input prepared.
pub fn others<'a>(
    first: &Seeded,
    fits: &[f64],
    sk: &[Sketch],
    prepared: &(dyn Fn(usize) -> anyhow::Result<Cow<'a, Prepared>> + Sync),
    p: &AlignParams,
    mc: &McParams,
    o: &MsaOptions,
    tick: &(dyn Fn() + Sync),
) -> anyhow::Result<Found> {
    let none = Found {
        others: None,
        tests: Vec::new(),
    };
    if mc.own_model <= 0.0 || p.mode != Mode::Global {
        return Ok(none);
    }
    let rest: Vec<usize> = (0..fits.len())
        .filter(|&k| fits[k] < mc.own_model)
        .collect();
    if rest.len() < 2 {
        return Ok(none);
    }
    let most = mc.founders.max(2);
    // more of them than founders: each group is then aligned as a set of
    // many structures is, around a consensus of some of its founders, which
    // its other structures follow
    let many = rest.len() > most;
    let founders: Vec<usize> = if !many {
        rest
    } else {
        let sk_rest: Vec<Sketch> = rest.iter().map(|&k| sk[k].clone()).collect();
        let mut some: Vec<usize> = choose_seeds(&sk_rest, most)
            .into_iter()
            .map(|i| rest[i])
            .collect();
        some.sort_unstable();
        some
    };
    let si: Vec<Prepared> = founders
        .par_iter()
        .map(|&k| prepared(k).map(Cow::into_owned))
        .collect::<anyhow::Result<_>>()?;
    let pairs = {
        let pt = tuned(p, mc);
        let st: Vec<Target> = si.par_iter().map(|x| Target::of(x, &pt)).collect();
        seed_pairs(&si, &st, &pt, mc, None, tick)
    };
    let own = McParams {
        occupancy: if many { mc.occupancy } else { 0.0 },
        ..*mc
    };
    let groups: Vec<Seeded> = pairs
        .folds()
        .into_iter()
        .filter(|g| g.len() >= 2)
        .map(|g| {
            let g = if many && g.len() > mc.seeds.max(2) {
                let sk_g: Vec<Sketch> = g.iter().map(|&a| sk[founders[a]].clone()).collect();
                let mut some: Vec<usize> = choose_seeds(&sk_g, mc.seeds.max(2))
                    .into_iter()
                    .map(|i| g[i])
                    .collect();
                some.sort_unstable();
                some
            } else {
                g
            };
            let sub: Vec<Prepared> = g.iter().map(|&a| si[a].clone()).collect();
            let seeds: Vec<usize> = g.iter().map(|&a| founders[a]).collect();
            Seeded::build(sub, seeds, p, &own, o, Some(&pairs.subset(&g)), tick)
        })
        .collect();
    stage("consensus: other models");
    Ok(Found {
        tests: pairs.tests(&founders),
        others: (!groups.is_empty()).then(|| Others::join(first, groups)),
    })
}

impl Others {
    /// The models joined: each other model is aligned onto the first one,
    /// consensus on consensus (its positions that half of its seeds hold).
    /// Of one fold (TM-score of `SAME_FOLD`, normalised by the shorter),
    /// its positions paired to positions of the first model are those
    /// positions, and its others take place after the one they follow;
    /// otherwise all its positions come after all the others, and
    /// `BLOCK_GAP` away in space.
    fn join(first: &Seeded, groups: Vec<Seeded>) -> Others {
        let m0 = &first.model.prepared;
        let l0 = m0.len();
        let mut wk = DpWork::default();
        // the positions the first model lacks, by the place they take: before
        // its position a (at[a]), after its last (at[l0]), apart (at[l0 + 1])
        let mut at: Vec<Vec<(usize, usize)>> = vec![Vec::new(); l0 + 2];
        let mut links: Vec<(Vec<Option<usize>>, Transform)> = Vec::new();
        let x_of = |m: &Prepared, f: fn(f64, f64) -> f64, start: f64| {
            m.s.ca.iter().map(|c| c[0]).fold(start, f)
        };
        let mut edge = x_of(m0, f64::max, f64::NEG_INFINITY);
        for (g, sd) in groups.iter().enumerate() {
            let mg = &sd.model;
            let lg = mg.prepared.len();
            let held: Vec<usize> = (0..lg)
                .filter(|&q| mg.prepared.s.bfac[q] >= 50.0 - 1e-3)
                .collect();
            let keep: Vec<usize> = if held.len() >= MIN_MODEL {
                held
            } else {
                (0..lg).collect()
            };
            let src: Vec<(&Model, usize)> = keep.iter().map(|&q| (mg, q)).collect();
            let core = Model::pick(&src, |k| mg.prepared.s.ca[keep[k]]);
            let x = core.peeled();
            // one alignment per model: searched in full, both ways
            let q = AlignParams {
                rigid_exit: 0.0,
                both_directions: true,
                ..first.q_members.clone()
            };
            let r = align_to(x, &first.model, None, &q, &first.w, &mut wk);
            let (by_g, by_first) = tm_by(&r, x, m0);
            let mut partner: Vec<Option<usize>> = vec![None; lg];
            let frame = if by_g.max(by_first) >= SAME_FOLD {
                let pairs = residue_pairs(&r);
                for &(i, j) in &pairs {
                    partner[keep[i]] = Some(j);
                }
                let xs: Vec<V3> = pairs.iter().map(|&(i, _)| x.s.ca[i]).collect();
                let ys: Vec<V3> = pairs.iter().map(|&(_, j)| m0.s.ca[j]).collect();
                if pairs.len() >= 3 {
                    superpose(&xs, &ys, None).0
                } else {
                    Transform::identity()
                }
            } else {
                let near = x_of(&mg.prepared, f64::min, f64::INFINITY);
                let far = x_of(&mg.prepared, f64::max, f64::NEG_INFINITY);
                let shift = edge - near + BLOCK_GAP;
                edge = far + shift;
                Transform {
                    t: [shift, 0.0, 0.0],
                    ..Transform::identity()
                }
            };
            let mut anchor = partner.iter().flatten().next().map_or(l0 + 1, |&j| j);
            for (q, j) in partner.iter().enumerate() {
                match j {
                    Some(j) => anchor = j + 1,
                    None => at[anchor].push((g, q)),
                }
            }
            links.push((partner, frame));
        }
        let mut first_to: Vec<usize> = vec![0; l0];
        let mut to_root: Vec<Vec<usize>> = groups
            .iter()
            .map(|sd| vec![0; sd.model.prepared.len()])
            .collect();
        let mut src: Vec<(&Model, usize)> = Vec::new();
        let mut frames: Vec<Transform> = Vec::new();
        for (a, here) in at.iter().enumerate() {
            for &(g, q) in here {
                to_root[g][q] = src.len();
                src.push((&groups[g].model, q));
                frames.push(links[g].1);
            }
            if a < l0 {
                first_to[a] = src.len();
                src.push((&first.model, a));
                frames.push(Transform::identity());
            }
        }
        for (g, (partner, _)) in links.iter().enumerate() {
            for (q, j) in partner.iter().enumerate() {
                if let Some(j) = j {
                    to_root[g][q] = first_to[*j];
                }
            }
        }
        let mut root = Model::pick(&src, |k| frames[k].apply(&src[k].0.prepared.s.ca[src[k].1]));
        root.prepared.s.name.clone_from(&m0.s.name);
        let mut seed_of = HashMap::new();
        for (g, sd) in groups.iter().enumerate() {
            for &k in &sd.seeds {
                seed_of.insert(k, g);
            }
        }
        let groups = groups
            .into_iter()
            .zip(to_root)
            .zip(links)
            .enumerate()
            .map(|(g, ((mut sd, to_root), (_, frame)))| {
                sd.rename(format!("{}.{}", m0.s.name, g + 2));
                Group { sd, to_root, frame }
            })
            .collect();
        Others {
            root,
            first: first_to,
            groups,
            seed_of,
        }
    }

    /// The models the structures are aligned to: the first (`first`), then
    /// the others, named after it (consensus, consensus.2, consensus.3…).
    pub fn targets(&self, first: &Seeded) -> Vec<Prepared> {
        std::iter::once(&first.model.prepared)
            .chain(self.groups.iter().map(|g| &g.sd.model.prepared))
            .cloned()
            .collect()
    }

    /// Another model (index in the order they were built).
    pub fn model(&self, g: usize) -> &Prepared {
        &self.groups[g].sd.model.prepared
    }

    /// Position in the root of each position of the first model (`g` None)
    /// or of another.
    pub fn to_root(&self, g: Option<usize>) -> &[usize] {
        g.map_or(&self.first, |g| &self.groups[g].to_root)
    }

    /// The first model (`g` None) or another in the root: where its
    /// positions are, and from its frame to the root's.
    pub fn place(&self, g: Option<usize>) -> msa::Place<'_> {
        msa::Place {
            of: self.to_root(g),
            frame: g.map_or(Transform::identity(), |g| self.groups[g].frame),
        }
    }

    /// A row of a structure aligned to the first model (`g` None) or to
    /// another (`msa::member_row`) as its row on the root (`msa::Row::place`).
    /// The scores of a structure stay those of its alignment to its own
    /// model: where two models share a position, the root holds the
    /// coordinates of the first.
    pub fn root_row(&self, g: Option<usize>, row: &mut msa::Row) {
        row.place(&self.place(g), self.root.prepared.len());
    }

    /// The structures that may follow another model, in the order they are
    /// tried, `FOLLOW_BATCH` at a time: the seeds of the other models, then
    /// the structures the first model fits (`fits`) under
    /// `McParams::follow`, the worst fitted first. The trial stops at the
    /// first batch after the seeds from which none follows: those the model
    /// fits better are less likely still, and in a family where it fits
    /// most structures under that mark they are most of the set.
    pub fn candidates(&self, fits: &[f64], mc: &McParams) -> (Vec<usize>, Vec<usize>) {
        let mut seeds: Vec<usize> = self.seed_of.keys().copied().collect();
        seeds.sort_unstable();
        let mark = mc.follow.max(mc.own_model);
        let mut rest: Vec<usize> = (0..fits.len())
            .filter(|k| fits[*k] < mark && !self.seed_of.contains_key(k))
            .collect();
        rest.sort_by(|&a, &b| fits[a].partial_cmp(&fits[b]).unwrap().then(a.cmp(&b)));
        (seeds, rest)
    }

    /// The other model input `k` (`x`) follows, with its alignment to it:
    /// the one it is a seed of; otherwise the one its alignment to scores
    /// highest above chance (`net`), when higher than its alignment to the
    /// first model does (`first`). With it, the P-value of the alignment of
    /// `x` to each other model that was built without it (`Seeded::onto`):
    /// none for a seed of one of them, which is not tried on the others.
    pub fn follow(
        &self,
        k: usize,
        x: &Prepared,
        first: f64,
        wk: &mut DpWork,
        tick: &(dyn Fn() + Sync),
    ) -> (Option<(usize, PairResult)>, Vec<PValue>) {
        if let Some(&g) = self.seed_of.get(&k) {
            let own = (g, self.groups[g].sd.member(k, x, wk, tick));
            return (Some(own), Vec::new());
        }
        let mut best: Option<(f64, usize, PairResult)> = None;
        let mut tried = Vec::with_capacity(self.groups.len());
        for (g, gr) in self.groups.iter().enumerate() {
            let r = gr.sd.member(k, x, wk, tick);
            tried.push(gr.sd.onto(&r, x));
            let f = net(&r, x);
            if f > first && best.as_ref().is_none_or(|b| f > b.0) {
                best = Some((f, g, r));
            }
        }
        (best.map(|(_, g, r)| (g, r)), tried)
    }

    /// How the root was built, for the outputs: the seeds of every model.
    pub fn choice(&self, first: &Seeded) -> CenterChoice {
        let mut seeds = first.seeds.clone();
        let mut models = vec![seeds.len()];
        for g in &self.groups {
            seeds.extend(&g.sd.seeds);
            models.push(g.sd.seeds.len());
        }
        CenterChoice::Model {
            seeds,
            center_seed: first.seeds[first.center],
            positions: self.root.prepared.len(),
            models,
        }
    }
}

/// The consensus method on `inputs`; the model is appended to them and is the center
/// of the returned alignment (two structures in global or local mode: one
/// of them is, `direct_pair`). `p`: the alignment parameters (mode, preset);
/// `tick` is called after each pairwise alignment.
pub fn align(
    inputs: &mut Vec<Prepared>,
    p: &AlignParams,
    mc: &McParams,
    o: &MsaOptions,
    tick: &(dyn Fn() + Sync),
) -> (Msa, CenterChoice) {
    let n = inputs.len();
    if n == 2 && matches!(p.mode, Mode::Global | Mode::Local) {
        return direct_pair(inputs, &tuned(p, mc), p, &mc.pairwise(), o, tick);
    }
    let sk: Vec<Sketch> = inputs.par_iter().map(|x| sketch(&x.s.seq)).collect();
    stage("consensus: sketches");
    let get = |k: usize| Ok(Cow::Borrowed(&inputs[k]));
    let mut sd = seeded(n, &sk, &get, p, mc, o, tick).expect("the inputs are in memory");

    // every structure onto the model, then votes
    let mut res: Vec<PairResult> = (0..n)
        .into_par_iter()
        .map_init(DpWork::default, |wk, k| sd.member(k, &inputs[k], wk, tick))
        .collect();
    stage("consensus: members onto the model, votes");
    sd.name_model(|name| inputs.iter().any(|x| x.s.name == name));

    // what the significance of each structure counts: its alignments with
    // other structures (pairs of seeds) and with models built without it
    let mut tested = Tested::new(n, p.mode);
    tested.pairs(&sd.tests);
    for k in (0..n).filter(|&k| !sd.is_seed(k)) {
        tested.model(k, 0, sd.onto(&res[k], &inputs[k]));
    }

    // the structures the model does not describe: models of their own, which
    // those it fits poorly may follow
    let quiet = || ();
    let ot = if n > sd.seeds.len() {
        let fits: Vec<f64> = (0..n).map(|k| sd.fit(&res[k], &inputs[k])).collect();
        let found =
            others(&sd, &fits, &sk, &get, p, mc, o, &quiet).expect("the inputs are in memory");
        tested.pairs(&found.tests);
        found.others.map(|ot| (ot, fits))
    } else {
        None
    };
    drop(sk);
    let Some((ot, fits)) = ot else {
        let choice = sd.choice();
        inputs.push(sd.model.prepared.clone());
        let mut results: Vec<Option<PairResult>> = res.into_iter().map(Some).collect();
        results.push(None);
        let mut m = msa::build_on_model(inputs, n, p.mode, results, o);
        m.set_members((0..n).map(|k| tested.sig(k)).collect());
        return (m, choice);
    };
    let (seeds, rest) = ot.candidates(&fits, mc);
    type Tried = (usize, Option<(usize, PairResult)>, Vec<PValue>);
    let follow = |batch: &[usize]| -> Vec<Tried> {
        batch
            .par_iter()
            .map_init(DpWork::default, |wk, &k| {
                let (to, tried) = ot.follow(k, &inputs[k], net(&res[k], &inputs[k]), wk, &quiet);
                (k, to, tried)
            })
            .collect()
    };
    let mut moved: Vec<(usize, (usize, PairResult))> = Vec::new();
    // (true when a structure of the batch follows another model)
    let mut take = |batch: Vec<Tried>, tested: &mut Tested| -> bool {
        let before = moved.len();
        for (k, to, tried) in batch {
            tested.others(k, &tried);
            moved.extend(to.map(|m| (k, m)));
        }
        moved.len() > before
    };
    take(follow(&seeds), &mut tested);
    for_batches(&rest, |w| Ok(follow(w)), |batch| take(batch, &mut tested))
        .expect("the inputs are in memory");
    // each structure with its own model (0: the first), its row on the root
    let mut on = vec![0; n];
    for (k, (g, r)) in moved {
        on[k] = g + 1;
        res[k] = r;
    }
    stage("consensus: other models, the structures that follow them");
    let choice = ot.choice(&sd);
    inputs.push(ot.root.prepared.clone());
    let places: Vec<msa::Place> = std::iter::once(None)
        .chain((0..ot.groups.len()).map(Some))
        .map(|g| ot.place(g))
        .collect();
    let mut m = msa::build_on_models(inputs, n, p.mode, res, ot.targets(&sd), &places, on, o);
    m.set_members((0..n).map(|k| tested.sig(k)).collect());
    (m, choice)
}

/// Pairwise alignments the consensus method computes for `n` structures (progress).
pub fn alignments(n: usize, mc: &McParams) -> u64 {
    if n == 2 {
        return 1;
    }
    let ns = mc.sketch_seeds(n) as u64;
    let n = n as u64;
    ns * (ns - 1) / 2 + (ns - 1) + mc.rounds as u64 * ns + n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_member_counts_every_alignment_that_is_not_with_itself() {
        use crate::evalue::Basis;
        let pv = |ln_p: f64| PValue {
            ln_p,
            ln_upper: ln_p + 0.5,
            basis: Basis::Table,
        };
        let mut t = Tested::new(5, Mode::Global);
        // pairs 0-1 and 0-2; the pair 1-0 again, which counts once
        t.pairs(&[(0, 1, pv(-9.0)), (0, 2, pv(-3.0))]);
        t.pairs(&[(1, 0, pv(-20.0))]);
        // input 2 on a model built without it, more significant than its pair
        t.model(2, 0, pv(-7.0));
        let g = t.sig(0);
        let with = Closest::Structure(1);
        assert_eq!((g.tests, g.by, g.closest), (2, SigBy::Pairs, with));
        assert!((g.ln_p - (-9.0 + 2f64.ln())).abs() < 1e-12);
        assert!((g.ln_upper - (-8.5 + 2f64.ln())).abs() < 1e-12);
        let g = t.sig(1);
        assert_eq!((g.tests, g.closest), (1, Closest::Structure(0)));
        assert_eq!(g.ln_p, -9.0);
        let g = t.sig(2);
        assert_eq!(
            (g.tests, g.by, g.closest),
            (2, SigBy::Model, Closest::Model(0))
        );
        assert!((g.ln_p - (-7.0 + 2f64.ln())).abs() < 1e-12);
        // nothing speaks for input 3: P = 1, and nothing is named
        let g = t.sig(3);
        assert_eq!((g.ln_p, g.ln_upper), (0.0, 0.0));
        assert_eq!((g.by, g.closest), (SigBy::Nothing, Closest::Nothing));
        // input 4 on the first model and tried on two others: the model of
        // its smallest P-value is the one named, not the one it is aligned to
        t.model(4, 0, pv(-2.0));
        t.others(4, &[pv(-1.0), pv(-12.0)]);
        let g = t.sig(4);
        assert_eq!(
            (g.tests, g.by, g.closest),
            (3, SigBy::Model, Closest::Model(2))
        );
        assert!((g.ln_p - (-12.0 + 3f64.ln())).abs() < 1e-12);
        // many weak alignments do not make a strong one: the P-value is at most 1
        let mut t = Tested::new(2, Mode::Global);
        t.pairs(&[(0, 1, pv(-0.1))]);
        t.model(0, 0, pv(-0.2));
        t.model(0, 1, pv(-0.3));
        assert_eq!(t.sig(0).ln_p, 0.0);
        assert_eq!(t.sig(0).tests, 3);
        // outside global mode the consensus method has no null: P = 1, marked
        let mut t = Tested::new(2, Mode::Local);
        t.pairs(&[(0, 1, pv(-30.0))]);
        let g = t.sig(0);
        assert_eq!(
            (g.ln_p, g.by, g.basis),
            (0.0, SigBy::Nothing, Basis::Unfitted)
        );
    }

    #[test]
    fn seeds_of_one_fold_are_one_group() {
        // 0-1 and 1-2 of one fold (by the shorter of each pair), 3-4 too, 5 alone
        let mut p = SeedPairs {
            n: 6,
            ..Default::default()
        };
        for a in 0..6 {
            for b in a + 1..6 {
                let tm = match (a, b) {
                    (0, 1) => (0.3, 0.7),
                    (1, 2) => (0.5, 0.2),
                    (3, 4) => (0.9, 0.9),
                    _ => (0.49, 0.3),
                };
                p.tm.insert((a, b), tm);
                p.maps.insert((a, b), vec![(a, b)]);
                p.maps.insert((b, a), vec![(b, a)]);
            }
        }
        assert_eq!(p.folds(), [vec![0, 1, 2], vec![3, 4], vec![5]]);
        let sub = p.subset(&[1, 3, 4]);
        assert_eq!(sub.n, 3);
        assert_eq!(sub.tm[&(1, 2)], (0.9, 0.9));
        assert_eq!(sub.maps[&(0, 2)], [(1, 4)]);
        assert_eq!(sub.maps[&(2, 0)], [(4, 1)]);
        assert_eq!(sub.folds(), [vec![1, 2], vec![0]]);
    }

    #[test]
    fn sketches_and_seeds() {
        let a = sketch(b"MKTAYIAKQRQISFVKSHFSRQ");
        let b = sketch(b"MKTAYIAKQRQISFVKSHFSRQ");
        let c = sketch(b"GGGGGGGGWWWWWWWPPPPPPP");
        assert_eq!(similarity(&a, &b), 1.0);
        assert!(similarity(&a, &c) < 0.2);
        let seeds = choose_seeds(&[a.clone(), b, c], 2);
        assert_eq!(seeds.len(), 2);
        assert!(
            seeds.contains(&2),
            "the farthest structure is a seed: {seeds:?}"
        );
        assert_eq!(choose_seeds(&[a.clone(), a], 5), vec![0, 1]);
    }

    #[test]
    fn dp_and_votes() {
        // the diagonal wins when it scores
        let p = dp_path(5, 5, |i, j| if i == j { 1.0 } else { 0.0 }, GAP_OPEN, false);
        assert_eq!(p, (0..5).map(|i| (i, i)).collect::<Vec<_>>());
        // a shifted block is reached through one gap
        let p = dp_path(
            6,
            6,
            |i, j| if j == i + 1 { 1.0 } else { -0.5 },
            GAP_OPEN,
            false,
        );
        assert_eq!(p, (0..5).map(|i| (i, i + 1)).collect::<Vec<_>>());
        // free end gaps: the path ends in the last column or in the last row
        let p = dp_path(
            4,
            2,
            |i, j| if i == j { 1.0 } else { -1.0 },
            GAP_OPEN,
            false,
        );
        assert_eq!(p, vec![(0, 0), (1, 1)]);
        let p = dp_path(
            2,
            4,
            |i, j| if j == i + 2 { 1.0 } else { -1.0 },
            GAP_OPEN,
            false,
        );
        assert_eq!(p, vec![(0, 2), (1, 3)]);
        // votes: three intermediates outvote a shifted direct alignment
        let direct: Vec<(usize, usize)> = (0..5).map(|i| (i, i + 1)).collect();
        let through = vec![(0..6).map(|i| (i, i)).collect::<Vec<_>>(); 3];
        let v = vote(&direct, &through, 6, 6, 0.0);
        assert_eq!(v, (0..6).map(|i| (i, i)).collect::<Vec<_>>());
        // composition
        assert_eq!(compose(&[(0, 1), (1, 2)], &[(2, 5)]), vec![(1, 5)]);
    }

    #[test]
    fn pair_bonus_keeps_residues_paired() {
        // five intermediates move residues 0 and 3 onto positions 1 and 2:
        // residues 1 and 2 are left without a position
        let direct: Vec<(usize, usize)> = (0..4).map(|i| (i, i)).collect();
        let through = vec![vec![(0, 1), (3, 2)]; 5];
        assert_eq!(vote(&direct, &through, 4, 4, 0.0), vec![(0, 1), (3, 2)]);
        // with a bonus per pair, the alignment that pairs every residue wins
        assert_eq!(vote(&direct, &through, 4, 4, 2.0), direct);
        // a shift that pairs as many residues is still voted in
        let shifted: Vec<(usize, usize)> = (0..4).map(|i| (i, i + 1)).collect();
        let through = vec![shifted.clone(); 3];
        assert_eq!(vote(&direct, &through, 4, 5, 2.0), shifted);
    }

    /// Objective of `dp_path` for a set of matched cells.
    fn objective(path: &[(usize, usize)], sc: &[Vec<f64>], gap: f64) -> f64 {
        let mut v: f64 = path.iter().map(|&(i, j)| sc[i][j]).sum();
        for w in path.windows(2) {
            if w[1] != (w[0].0 + 1, w[0].1 + 1) {
                v += gap;
            }
        }
        v
    }

    /// Best objective over every monotone set of matched cells.
    fn brute(sc: &[Vec<f64>], gap: f64) -> f64 {
        fn go(
            from: (usize, usize),
            path: &mut Vec<(usize, usize)>,
            sc: &[Vec<f64>],
            gap: f64,
            best: &mut f64,
        ) {
            *best = best.max(objective(path, sc, gap));
            for i in from.0..sc.len() {
                for j in from.1..sc[0].len() {
                    path.push((i, j));
                    go((i + 1, j + 1), path, sc, gap, best);
                    path.pop();
                }
            }
        }
        let mut best = f64::NEG_INFINITY;
        go((0, 0), &mut Vec::new(), sc, gap, &mut best);
        best
    }

    #[test]
    fn dp_path_is_optimal() {
        // random matrices up to 5 x 5 (a fixed xorshift stream), scores in
        // [-1, 1): the path found scores what the best path scores
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        for trial in 0..600 {
            let (n, m) = (1 + trial % 5, 1 + (trial / 5) % 5);
            let sc: Vec<Vec<f64>> = (0..n)
                .map(|_| (0..m).map(|_| 2.0 * next() - 1.0).collect())
                .collect();
            for gap in [GAP_OPEN, 0.0] {
                let path = dp_path(n, m, |i, j| sc[i][j], gap, false);
                assert!(path.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1));
                let (got, want) = (objective(&path, &sc, gap), brute(&sc, gap));
                assert!(
                    (got - want).abs() < 1e-12,
                    "{n} x {m}, gap {gap}: {got} < {want}"
                );
            }
        }
    }

    #[test]
    fn profile_scores() {
        let s = SeqScore::of_sequence(b"W");
        let w = aa_index(b'W');
        assert_eq!(s.at(w, 0), 11.0);
        assert_eq!(s.at(None, 0), -1.0);
        let mut c = [0.0f32; 20];
        c[aa_index(b'W').unwrap()] = 9.0;
        let p = SeqScore::of_counts(&[c]);
        assert_eq!(p.at(w, 0), 11.0);
        c[aa_index(b'A').unwrap()] = 9.0;
        let p = SeqScore::of_counts(&[c]);
        assert_eq!(p.at(w, 0), (11.0 - 3.0) / 2.0);
    }

    /// A C-alpha trace without symmetry: a spiral that widens.
    fn spiral(n: usize) -> Vec<V3> {
        (0..n)
            .map(|i| {
                let (a, r) = (0.6 * i as f64, 5.0 + 0.08 * i as f64);
                [r * a.cos(), r * a.sin(), 1.2 * i as f64]
            })
            .collect()
    }

    fn prepared(ca: Vec<V3>) -> Prepared {
        let s = Structure {
            name: "t".into(),
            chain: "A".into(),
            seq: vec![b'A'; ca.len()],
            resn: vec![*b"ALA"; ca.len()],
            resid: (1..=ca.len() as i32)
                .map(|num| ResId { num, icode: b' ' })
                .collect(),
            bfac: vec![0.0; ca.len()],
            backbone: ca
                .iter()
                .map(|&p| Backbone {
                    n: None,
                    ca: Some(p),
                    c: None,
                    o: None,
                })
                .collect(),
            ca,
            ..Default::default()
        };
        prepare(s, &PrepParams::default())
    }

    /// A quarter turn about z, then a shift.
    fn turn(shift: V3) -> crate::geom::Transform {
        crate::geom::Transform {
            r: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            t: shift,
        }
    }

    #[test]
    fn realign_follows_the_sequence() {
        // two bodies in place, listed out of sequence order, without pairs
        let p = prepared(spiral(40));
        let id = crate::geom::Transform::identity();
        let seg = |qs, qe| Segment { qs, qe, tr: id };
        let mut aln = Alignment {
            segs: vec![seg(0, 19), seg(20, 39)],
            order: vec![1, 0],
            ..Default::default()
        };
        let w = Pairwise {
            seq: 0.1,
            seq_homology: 0.0,
            lddt: 3.0,
            flex_cost: 1.3,
            two_way: 0.0,
        };
        let seq = |i: usize, j: usize| if i == j { 4.0 } else { -1.0 };
        let s = realign(&mut aln, &p, &p, &seq, &w, 40);
        assert_eq!(aln.order, vec![0, 1]);
        assert_eq!(aln.pairs, (0..40).map(|i| (i, i)).collect::<Vec<_>>());
        assert!(aln
            .pair_seg
            .iter()
            .enumerate()
            .all(|(i, &b)| b == (i >= 20) as u16));
        assert!(
            (aln.raw - 40.0).abs() < 1e-9 && (s - 44.0).abs() < 1e-9,
            "{s}"
        );
        // evidence of homology: the amino-acid term weighs twice as much
        // when the pairs score 1 or more on average, the same when they do not
        let homologs = Pairwise {
            seq_homology: 1.0,
            ..w
        };
        let s = realign(&mut aln, &p, &p, &seq, &homologs, 40);
        assert!((s - 48.0).abs() < 1e-9, "{s}");
        let s = realign(&mut aln, &p, &p, &|_, _| -1.0, &homologs, 40);
        assert!((s - 39.0).abs() < 1e-9, "{s}");
    }

    /// `lddt_matrix` of two chains, their geometries built here.
    fn lddt_of(q: &[V3], t: &[V3], pairs: &[(u32, u32)], band: usize) -> Vec<f32> {
        let mut out = Vec::new();
        lddt_matrix(&Geometry::of(q), &Geometry::of(t), pairs, band, &mut out);
        out
    }

    /// `lddt_matrix` written plainly: every cell of the matrix tested against
    /// the band, the share summed in quarters residue by residue. The fast one
    /// must give the very same numbers.
    fn lddt_reference(q: &[V3], t: &[V3], pairs: &[(u32, u32)], band: usize) -> Vec<f32> {
        let (n, m) = (q.len(), t.len());
        let mut out = vec![0f32; n * m];
        if pairs.is_empty() {
            return out;
        }
        let dists = |x: &[V3]| -> Vec<f32> {
            let l = x.len();
            let mut d = vec![0f32; l * l];
            for a in 0..l {
                for b in a + 1..l {
                    let v = dist(&x[a], &x[b]) as f32;
                    d[a * l + b] = v;
                    d[b * l + a] = v;
                }
            }
            d
        };
        let (dq, dt) = (dists(q), dists(t));
        let mut pq = vec![u32::MAX; n];
        let mut pt = vec![u32::MAX; m];
        for &(i, j) in pairs {
            pq[i as usize] = j;
            pt[j as usize] = i;
        }
        let mut center = vec![0i64; n];
        let mut k = 0;
        for (i, c) in center.iter_mut().enumerate() {
            while k + 1 < pairs.len() && (pairs[k + 1].0 as usize) <= i {
                k += 1;
            }
            let (a, ja) = (pairs[k].0 as i64, pairs[k].1 as i64);
            let i = i as i64;
            *c = match pairs.get(k + 1) {
                Some(&(b, jb)) if i > a => ja + (jb as i64 - ja) * (i - a) / (b as i64 - a),
                _ => ja + i - a,
            };
        }
        let near = |i: usize, j: usize| (j as i64 - center[i]).unsigned_abs() as usize <= band;
        let kept = |diff: f32| -> f32 {
            0.25 * ((diff < 0.5) as u8
                + (diff < 1.0) as u8
                + (diff < 2.0) as u8
                + (diff < 4.0) as u8) as f32
        };
        let mut side =
            |la: usize, lb: usize, da: &[f32], db: &[f32], partner: &[u32], swap: bool| {
                let mut around: Vec<(f32, usize)> = Vec::new();
                for i in 0..la {
                    around.clear();
                    let mut all = 0usize;
                    for k in 0..la {
                        let d = da[i * la + k];
                        if k != i && d < LDDT_RADIUS {
                            all += 1;
                            if partner[k] != u32::MAX {
                                around.push((d, partner[k] as usize));
                            }
                        }
                    }
                    if around.is_empty() {
                        continue;
                    }
                    let norm = 0.5 / all as f32;
                    for j in 0..lb {
                        let (iq, jt) = if swap { (j, i) } else { (i, j) };
                        if !near(iq, jt) {
                            continue;
                        }
                        let row = &db[j * lb..(j + 1) * lb];
                        let sc: f32 = around.iter().map(|&(d, l)| kept((d - row[l]).abs())).sum();
                        out[iq * m + jt] += norm * sc;
                    }
                }
            };
        side(n, m, &dq, &dt, &pq, false);
        side(m, n, &dt, &dq, &pt, true);
        out
    }

    #[test]
    fn lddt_matrix_gives_the_numbers_of_its_first_form() {
        // random chains (a fixed xorshift stream): compact random walks of
        // 1 to 90 residues, monotone pairs (as the re-alignment gives them)
        // and pairs out of order, bands of 0 to 40
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let walk = |l: usize, next: &mut dyn FnMut() -> f64| -> Vec<V3> {
            let mut p = [0.0f64; 3];
            (0..l)
                .map(|_| {
                    for c in &mut p {
                        *c += 4.0 * next() - 2.0;
                    }
                    // single precision, as prepared structures hold them
                    p.map(|v| v as f32 as f64)
                })
                .collect()
        };
        for trial in 0..300 {
            let (n, m) = (1 + trial % 90, 1 + (trial * 37) % 70);
            let q = walk(n, &mut next);
            let t = walk(m, &mut next);
            let band = (trial * 7) % 41;
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            let (mut i, mut j) = (0usize, 0usize);
            while i < n && j < m {
                if next() < 0.7 {
                    pairs.push((i as u32, j as u32));
                }
                i += 1 + (next() < 0.2) as usize;
                j += 1 + (next() < 0.2) as usize;
            }
            if trial % 5 == 4 && pairs.len() > 2 {
                // a pair out of order: the path then goes back
                let k = pairs.len() / 2;
                pairs[k].1 = pairs[0].1;
            }
            let got = lddt_of(&q, &t, &pairs, band);
            let want = lddt_reference(&q, &t, &pairs, band);
            assert_eq!(got.len(), want.len());
            for (k, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    a.to_bits() == b.to_bits(),
                    "trial {trial}, cell {k}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn lddt_needs_no_superposition() {
        let x = spiral(30);
        let moved: Vec<V3> = x.iter().map(|p| turn([7.0, -3.0, 2.0]).apply(p)).collect();
        let pairs: Vec<(u32, u32)> = (0..30).map(|i| (i, i)).collect();
        let l = lddt_of(&x, &moved, &pairs, 30);
        for i in 0..30 {
            // every neighbour is aligned and keeps its distance
            assert!((l[i * 30 + i] - 1.0).abs() < 1e-5, "{i}: {}", l[i * 30 + i]);
            assert!((0..30).all(|j| j == i || l[i * 30 + j] < 0.9));
        }
        // only the first half aligned: a residue scores the share of its
        // neighbours that is
        let half = lddt_of(&x, &moved, &pairs[..15], 30);
        assert!((half[0] - 1.0).abs() < 1e-5);
        assert!(half[14 * 30 + 14] > 0.2 && half[14 * 30 + 14] < 0.8);
        assert_eq!(half[29 * 30 + 29], 0.0);
        // a band: the same near the path (the diagonal, also beyond the
        // last pair), nothing far from it
        let band = lddt_of(&x, &moved, &pairs[..15], 2);
        for i in 0..30usize {
            for j in 0..30usize {
                let want = if i.abs_diff(j) <= 2 {
                    half[i * 30 + j]
                } else {
                    0.0
                };
                assert_eq!(band[i * 30 + j], want, "{i} {j}");
            }
        }
    }

    #[test]
    fn flip_swaps_the_sides() {
        let (a, b) = (turn([1.0, 2.0, 3.0]), turn([-4.0, 0.0, 9.0]));
        let pairs: Vec<(u32, u32)> = (0..12)
            .map(|i| (i, i + 1))
            .chain((15..28).map(|i| (i, i + 2)))
            .collect();
        let aln = Alignment {
            segs: vec![
                Segment {
                    qs: 0,
                    qe: 14,
                    tr: a,
                },
                Segment {
                    qs: 15,
                    qe: 29,
                    tr: b,
                },
            ],
            order: vec![0, 1],
            pair_seg: pairs.iter().map(|&(i, _)| (i >= 15) as u16).collect(),
            pairs,
            raw: 20.0,
        };
        let f = flip(&aln, 32);
        // the other chain is cut between the last pair of one body (residue
        // 12) and the first of the next (17)
        assert_eq!(
            f.segs.iter().map(|s| (s.qs, s.qe)).collect::<Vec<_>>(),
            vec![(0, 14), (15, 31)]
        );
        assert_eq!(f.order, vec![0, 1]);
        assert_eq!(f.pairs.len(), 25);
        assert!(f
            .pairs
            .iter()
            .zip(&aln.pairs)
            .all(|(&(j, i), &p)| (i, j) == p));
        assert_eq!(f.pair_seg, aln.pair_seg);
        assert_eq!(f.raw, 20.0);
        // each piece undoes the superposition of its body
        let x = [3.0, -1.0, 4.0];
        for (piece, tr) in f.segs.iter().zip([a, b]) {
            let y = piece.tr.apply(&tr.apply(&x));
            assert!(dist(&x, &y) < 1e-9);
        }
        // without pairs: one piece
        let empty = Alignment {
            segs: aln.segs.clone(),
            order: vec![0, 1],
            ..Default::default()
        };
        assert_eq!(flip(&empty, 32).segs.len(), 1);
    }
}
