//! Multiple flexible alignment (`icarus msa`): a star around one center
//! structure (`--method star`).
//!
//! The center is given or is the medoid of an all-vs-all with the fast
//! preset: the structure whose alignments cover the others best (highest
//! sum of flexible TM-scores normalised by the other structure; `medoid`).
//! Each member is then peeled and aligned to the rigid center in
//! the chosen mode, in that direction only: the center is never cut, so every
//! member body has a transform into the center's frame.
//!
//! Columns follow the center's residues. A member residue paired to center
//! residue `j` goes in column `j`; member residues without a partner go into
//! insertion columns right after the center residue they follow in the
//! pairwise alignment, where the insertions of different members are aligned
//! to each other by their positions in the center's frame (`merge_runs`).
//! Rows of permuted members are out of sequence order. In local modes,
//! member residues outside the hit are left out of the columns.
//!
//! Large alignments cost a time linear in their rows: above `FULL_ROWS` rows
//! the insertions are stacked instead of merged (`stack_runs`), and above
//! `EXACT_ROWS` rows the two scores of the whole alignment are means over
//! samples of rows (`score_samples`).

use rayon::prelude::*;

use crate::align::{align_pair, AlignParams, Mode, PairResult};
use crate::dp::DpWork;
use crate::evalue::{Basis, PValue, Significance};
use crate::geom::{dist, Transform, V3};
use crate::output;
use crate::prep::Prepared;
use crate::resources::stage;
use crate::summary::{self, Summary};
use crate::tm;

/// Structures sampled for the medoid of a larger set (all of them up to this).
pub const MEDOID_SAMPLE: usize = 1000;
/// Seed of that sample.
const MEDOID_SEED: u64 = 0x1CA2_05D5;
/// LDDT: inclusion radius (Å) and distance-difference thresholds (Å), as in
/// Foldseek and FoldMason.
const LDDT_RADIUS: f64 = 15.0;
const LDDT_THRESHOLDS: [f64; 4] = [0.5, 1.0, 2.0, 4.0];
/// Core column: at least half of the members within this distance (Å) of
/// the center residue.
pub const CORE_DIST: f64 = 5.0;
/// Kernel scale (Å) of the alignment of insertion runs (`merge_runs`).
const MERGE_D0: f64 = 4.0;
/// Rows up to which the alignment is held whole in memory, its insertions
/// are merged (`merge_runs`) and every format can be written.
pub const FULL_ROWS: usize = 10_000;
/// Rows up to which MSA-LDDT and the pairwise TM-score are exact; above,
/// they are means over `SAMPLES` samples of `SAMPLE_ROWS` rows: the scores
/// of sub-alignments, which then cost what 400 rows cost whatever the
/// number of rows (exact scores of 1,000 structures of 250 residues take 75
/// CPU seconds, four times the alignment itself).
pub const EXACT_ROWS: usize = 400;
pub const SAMPLES: usize = 4;
pub const SAMPLE_ROWS: usize = 200;
/// Seed of those samples.
const SAMPLE_SEED: u64 = 0x5A3F_1E57_0C0D_E5ED;

/// How the columns are laid out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MsaOptions {
    /// Insertions of different members at the same place share columns,
    /// aligned closest first, for residues within this distance (Å) of each
    /// other in the center's frame (default: no limit); 0: one column per member residue.
    pub merge_dist: f64,
    /// Members up to which the insertions are merged; above, they are
    /// stacked (`stack_runs`).
    pub full_rows: usize,
}

impl Default for MsaOptions {
    fn default() -> Self {
        Self {
            merge_dist: 10.0,
            full_rows: FULL_ROWS,
        }
    }
}

/// How the center was chosen.
#[derive(Debug, Clone)]
pub enum CenterChoice {
    /// `--center`.
    Given,
    /// Highest cover of the others (`medoid`); `score[k]`: the sum of input
    /// `k` (None when it was not sampled), over `pairs` alignments.
    Medoid {
        score: Vec<Option<f64>>,
        sampled: usize,
        pairs: usize,
    },
    /// Two structures aligned by `crate::mc`: the center is the one that was
    /// not peeled.
    Pair,
    /// A consensus model built from `seeds` (input indices) around the seed
    /// `center_seed` (`crate::mc`). With models of their own for the
    /// structures it does not describe (`crate::mc::others`): the seeds of
    /// every model, `models` of them each, the first model first.
    Model {
        seeds: Vec<usize>,
        center_seed: usize,
        positions: usize,
        models: Vec<usize>,
    },
}

/// Inputs `0..n` sampled for the medoid: all, or `MEDOID_SAMPLE` of them
/// drawn with a fixed seed (Fisher-Yates on a xorshift stream), sorted.
pub fn medoid_sample(n: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    if n <= MEDOID_SAMPLE {
        return idx;
    }
    let mut x = MEDOID_SEED;
    for i in 0..MEDOID_SAMPLE {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let j = i + (x % (n - i) as u64) as usize;
        idx.swap(i, j);
    }
    idx.truncate(MEDOID_SAMPLE);
    idx.sort_unstable();
    idx
}

/// The ordered pairs (member, candidate center) the medoid aligns: each
/// unordered pair once in global and local mode (one alignment gives the
/// cover of both structures), both orders in gloloc and locglo.
pub fn medoid_jobs(sample: &[usize], mode: Mode) -> Vec<(usize, usize)> {
    let symmetric = matches!(mode, Mode::Global | Mode::Local);
    let mut v = Vec::new();
    for (x, &a) in sample.iter().enumerate() {
        for (y, &b) in sample.iter().enumerate() {
            if x == y || (symmetric && y < x) {
                continue;
            }
            v.push((a, b));
        }
    }
    v
}

/// The medoid of `inputs` in `p.mode` (with the fast preset's budget): the
/// structure whose alignments cover the other sampled structures best
/// (highest sum of flexible TM-scores normalised by the other structure);
/// ties go to the first input. `tick` is called after each alignment.
pub fn medoid(
    inputs: &[Prepared],
    p: &AlignParams,
    tick: &(dyn Fn() + Sync),
) -> (usize, CenterChoice) {
    let sample = medoid_sample(inputs.len());
    let jobs = medoid_jobs(&sample, p.mode);
    // per job: (score of b as the center of a, score of a as the center of b)
    let scores: Vec<(f64, f64)> = jobs
        .par_iter()
        .map_init(DpWork::default, |w, &(a, b)| {
            let (x, y) = (&inputs[a], &inputs[b]);
            let r = align_pair(x, y, p, w);
            tick();
            let (mv, fx) = if r.reversed { (y, x) } else { (x, y) };
            let st = output::stats(&r.flex, mv, fx, r.lnorm);
            if r.reversed {
                (st.tm_t, st.tm_q)
            } else {
                (st.tm_q, st.tm_t)
            }
        })
        .collect();
    let symmetric = matches!(p.mode, Mode::Global | Mode::Local);
    let mut sum: Vec<Option<f64>> = vec![None; inputs.len()];
    for &k in &sample {
        sum[k] = Some(0.0);
    }
    for (&(a, b), &(sb, sa)) in jobs.iter().zip(&scores) {
        *sum[b].as_mut().expect("sampled") += sb;
        if symmetric {
            *sum[a].as_mut().expect("sampled") += sa;
        }
    }
    let best = sample
        .iter()
        .copied()
        .fold(None, |best: Option<usize>, k| match best {
            Some(b) if sum[b] >= sum[k] => Some(b),
            _ => Some(k),
        })
        .expect("at least one structure");
    (
        best,
        CenterChoice::Medoid {
            score: sum,
            sampled: sample.len(),
            pairs: jobs.len(),
        },
    )
}

/// Sequence name of a row: the structure's name, whitespace replaced by '_'.
pub fn row_name(name: &str) -> String {
    name.split_whitespace().collect::<Vec<_>>().join("_")
}

/// One row of the alignment: the center (row 0) or a member.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Row {
    /// Index of the structure in the inputs.
    pub input: usize,
    /// Center residue -> member residue (the center: itself).
    pub matched: Vec<Option<usize>>,
    /// Member residues after each center residue: `inserts[0]` before the
    /// first one, `inserts[j + 1]` after center residue `j`, in alignment
    /// order (residues outside a local hit included, flagged in `outside`).
    pub inserts: Vec<Vec<usize>>,
    /// Residues outside the hit of a local member, left out of the columns.
    pub outside: Vec<bool>,
    /// Body number of each residue (None for the center and outside bodies).
    pub body: Vec<Option<usize>>,
    /// C-alpha coordinates in the center's frame.
    pub xyz: Vec<V3>,
}

/// One of several consensus models in the center (`build_on_models`): the
/// position in the center of each of its positions, and the transform from
/// its frame to the center's.
pub struct Place<'a> {
    pub of: &'a [usize],
    pub frame: Transform,
}

impl Row {
    /// A row on a model (`member_row`) as its row on the center of `len`
    /// positions that holds the model's (`at`): the same residues on the
    /// same positions, an insertion after the position it follows, the
    /// coordinates in the center's frame.
    pub fn place(&mut self, at: &Place, len: usize) {
        let mut matched = vec![None; len];
        let mut inserts = vec![Vec::new(); len + 1];
        inserts[0] = std::mem::take(&mut self.inserts[0]);
        for (j, &f) in at.of.iter().enumerate() {
            matched[f] = self.matched[j];
            inserts[f + 1] = std::mem::take(&mut self.inserts[j + 1]);
        }
        self.matched = matched;
        self.inserts = inserts;
        for v in &mut self.xyz {
            *v = at.frame.apply(v);
        }
    }

    /// The residues inserted at `anchor` that take columns (those outside a
    /// local hit do not).
    fn columns_run(&self, anchor: usize) -> Vec<usize> {
        self.inserts[anchor]
            .iter()
            .copied()
            .filter(|&i| !self.outside[i])
            .collect()
    }

    /// The row in A3M: the center's columns in upper case or '-', the
    /// member's other residues in lower case after the column they follow;
    /// with `outside`, those outside a local hit too.
    pub fn a3m(&self, seq: &[u8], outside: bool) -> String {
        let mut s = String::with_capacity(self.matched.len() + seq.len());
        let insert = |s: &mut String, anchor: usize| {
            for &i in &self.inserts[anchor] {
                if outside || !self.outside[i] {
                    s.push((seq[i] as char).to_ascii_lowercase());
                }
            }
        };
        insert(&mut s, 0);
        for (j, m) in self.matched.iter().enumerate() {
            s.push(m.map_or('-', |i| seq[i] as char));
            insert(&mut s, j + 1);
        }
        s
    }
}

/// One column: the center residue it follows (None for an insertion) and
/// the (row, residue) cells it holds, by row.
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    pub center: Option<usize>,
    pub cells: Vec<(usize, usize)>,
}

impl Column {
    pub fn residue(&self, row: usize) -> Option<usize> {
        self.cells
            .binary_search_by_key(&row, |c| c.0)
            .ok()
            .map(|k| self.cells[k].1)
    }
}

/// How `MsaScores::lddt` and `pair_tm` were sampled: each is the mean over
/// `samples` samples of `rows` rows, with its standard deviation over them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampled {
    pub samples: usize,
    pub rows: usize,
    pub lddt_sd: f64,
    pub pair_tm_sd: f64,
}

/// Scores of the whole alignment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MsaScores {
    /// MSA-LDDT as FoldMason computes it (`msa_lddt`).
    pub lddt: f64,
    /// Mean TM-score of the induced pairs in the common frame (`pair_tm`).
    pub pair_tm: f64,
    /// Above `EXACT_ROWS` rows: the two scores above are sampled.
    pub sampled: Option<Sampled>,
    /// Center columns where at least half of the members lie within
    /// `CORE_DIST` of the center residue.
    pub core: usize,
    pub columns: usize,
    pub match_columns: usize,
}

/// A multiple alignment: rows (the center first, then the members in input
/// order), columns, and each member's pairwise alignment to the center.
pub struct Msa {
    pub mode: Mode,
    pub center: usize,
    pub rows: Vec<Row>,
    pub columns: Vec<Column>,
    /// Pairwise result and summary of each member (row `k` -> index `k - 1`);
    /// the member is structure 1 (peeled), the center structure 2 (rigid).
    pub results: Vec<PairResult>,
    pub summaries: Vec<Summary>,
    /// Core flag of each column.
    pub core: Vec<bool>,
    pub scores: MsaScores,
    /// Row 0 is a consensus model (`build_on_model`), not an input: it holds
    /// no cell of the columns, the scores leave it out and the sequence
    /// formats do not write it.
    pub model: bool,
    /// Members above which the insertions were stacked, not merged
    /// (`MsaOptions::full_rows`).
    pub full_rows: usize,
    /// Several consensus models (`build_on_models`): the models, and for
    /// each member the one its result and its summary are with. Empty: every
    /// member is aligned to the center.
    pub targets: Vec<Prepared>,
    pub on: Vec<usize>,
    /// Significance of each member (as `results`). Around a center it is
    /// that of the member's alignment with the center; around consensus
    /// models the method sets it (`set_members`), and the E-values of the
    /// summaries are then these.
    pub members: Vec<MemberSig>,
}

/// Which alignment the significance of a member rests on (`MemberSig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SigBy {
    /// Its alignment with another structure of the set, as two seeds are
    /// aligned (the consensus method).
    Pairs,
    /// Its alignment to a consensus model built without it.
    Model,
    /// A set of two structures: their alignment, as `icarus align` scores it.
    Pair,
    /// Its alignment with the center (`--method star`).
    Center,
    /// No alignment: the P-value is 1 (`MemberSig::none`, `unfitted`).
    Nothing,
}

impl SigBy {
    pub fn name(self) -> &'static str {
        match self {
            SigBy::Pairs => "pairs",
            SigBy::Model => "model",
            SigBy::Pair => "pair",
            SigBy::Center => "center",
            SigBy::Nothing => "none",
        }
    }
}

/// What the alignment of the smallest P-value of a member is with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Closest {
    /// Another structure of the set: its input.
    Structure(usize),
    /// A consensus model built without the member: 0 the first, g the g-th
    /// of the others (`Msa::model_name`).
    Model(usize),
    /// No alignment speaks for the member.
    Nothing,
}

/// Significance of a member of a multiple alignment: is this structure
/// related to at least one other structure of the set? It is the smallest
/// P-value among the alignments of the member with another structure or
/// with a consensus model built without it, times the number of these
/// alignments. A model that holds the member is never one of them.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemberSig {
    /// ln of the P-value, its alignments counted, and of its upper limit.
    pub ln_p: f64,
    pub ln_upper: f64,
    /// Alignments the P-value is the smallest of.
    pub tests: u32,
    /// The alignment of the smallest P-value, and what it is with.
    pub by: SigBy,
    pub closest: Closest,
    pub basis: Basis,
}

impl MemberSig {
    /// From the smallest P-value `p` of `tests` alignments.
    pub fn of(p: PValue, tests: u32, by: SigBy, closest: Closest) -> Self {
        let tests = tests.max(1);
        let k = (tests as f64).ln();
        Self {
            ln_p: (p.ln_p + k).min(0.0),
            ln_upper: (p.ln_upper + k).min(0.0),
            tests,
            by,
            closest,
            basis: p.basis,
        }
    }

    /// A member no alignment speaks for: P = 1.
    pub fn none() -> Self {
        Self {
            ln_p: 0.0,
            ln_upper: 0.0,
            tests: 1,
            by: SigBy::Nothing,
            closest: Closest::Nothing,
            basis: Basis::Table,
        }
    }

    /// A member whose alignments have no null: the consensus method outside
    /// global mode, where its two nulls were not fitted. P = 1, marked.
    pub fn unfitted() -> Self {
        Self {
            basis: Basis::Unfitted,
            ..Self::none()
        }
    }

    /// ln of the E-value printed in a set of `n` structures.
    pub fn ln_evalue(&self, n: u64) -> f64 {
        self.ln_p + (n.max(1) as f64).ln()
    }

    /// As the significance of a summary: the rigid, connected and combined
    /// P-values of a member are one.
    pub fn as_significance(&self) -> Significance {
        Significance {
            ln_p_rigid: self.ln_p,
            ln_p_conn: self.ln_p,
            ln_p_comb: self.ln_p,
            ln_p_upper: self.ln_upper,
            basis: self.basis,
            ln_p_conn_upper: self.ln_upper,
            basis_conn: self.basis,
            ln_p_model: [self.ln_p; 2],
        }
    }
}

/// The parameters of the member alignments: `p`, one direction only.
pub fn member_params(p: &AlignParams) -> AlignParams {
    let mut q = p.clone();
    q.both_directions = false;
    q
}

/// Align every member to the center (`q` from `member_params`); None for
/// the center itself.
pub fn align_members(
    inputs: &[Prepared],
    center: usize,
    q: &AlignParams,
    tick: &(dyn Fn() + Sync),
) -> Vec<Option<PairResult>> {
    (0..inputs.len())
        .into_par_iter()
        .map_init(DpWork::default, |w, k| {
            let r = (k != center).then(|| align_pair(&inputs[k], &inputs[center], q, w));
            tick();
            r
        })
        .collect()
}

/// A member's row from its pairwise summary (member = structure 1, peeled).
pub(crate) fn member_row(input: usize, s: &Summary, member: &Prepared, center_len: usize) -> Row {
    let n = member.len();
    let mut matched = vec![None; center_len];
    let mut inserts = vec![Vec::new(); center_len + 1];
    let mut anchor = 0;
    for c in &s.columns {
        match (c.p, c.r) {
            (Some(i), Some(j)) => {
                anchor = j + 1;
                matched[j] = Some(i);
            }
            (None, Some(j)) => anchor = j + 1,
            (Some(i), None) => inserts[anchor].push(i),
            (None, None) => {}
        }
    }
    let mut outside = vec![false; n];
    for g in s.gaps.iter().filter(|g| g.structure == 1 && g.outside_hit) {
        for x in &mut outside[g.s..=g.e] {
            *x = true;
        }
    }
    // each residue moves with its body; a residue outside every body (only
    // outside a local hit) with the nearest body before it, else after it
    let mut body = vec![None; n];
    let mut tr = vec![None; n];
    for b in &s.bodies {
        for i in b.s..=b.e {
            body[i] = Some(b.number);
            tr[i] = Some(b.tr);
        }
    }
    let mut last = None;
    for t in tr.iter_mut() {
        match t {
            Some(x) => last = Some(*x),
            None => *t = last,
        }
    }
    let mut next = None;
    for t in tr.iter_mut().rev() {
        match t {
            Some(x) => next = Some(*x),
            None => *t = next,
        }
    }
    let xyz = (0..n)
        .map(|i| tr[i].map_or(member.s.ca[i], |t| t.apply(&member.s.ca[i])))
        .collect();
    Row {
        input,
        matched,
        inserts,
        outside,
        body,
        xyz,
    }
}

/// Columns: each center residue, then the insertions anchored after it
/// (residues outside a local hit left out): one column per residue, or with
/// `merge_dist` the runs of different members merged (`merge_runs`; above
/// `full_rows` members, stacked: `stack_runs`).
fn layout(rows: &[Row], o: &MsaOptions, stack: bool) -> Vec<Column> {
    let l = rows[0].matched.len();
    let mut cols = Vec::new();
    for anchor in 0..=l {
        if anchor > 0 {
            let j = anchor - 1;
            cols.push(Column {
                center: Some(j),
                cells: rows
                    .iter()
                    .enumerate()
                    .filter_map(|(k, r)| r.matched[j].map(|i| (k, i)))
                    .collect(),
            });
        }
        let runs: Vec<(usize, Vec<usize>)> = rows
            .iter()
            .enumerate()
            .skip(1)
            .map(|(k, r)| (k, r.columns_run(anchor)))
            .filter(|(_, v)| !v.is_empty())
            .collect();
        if stack {
            cols.extend(stack_runs(&runs, anchor, l));
        } else if o.merge_dist > 0.0 && runs.len() > 1 {
            cols.extend(merge_runs(&runs, rows, o.merge_dist));
        } else {
            for (k, v) in runs {
                cols.extend(v.into_iter().map(|i| Column {
                    center: None,
                    cells: vec![(k, i)],
                }));
            }
        }
    }
    cols
}

/// Column, among the `width` insertion columns after an anchor, of residue
/// `t` of a run of `len` residues (`stack_runs`).
pub fn stacked_slot(anchor: usize, l: usize, width: usize, len: usize, t: usize) -> usize {
    let left = if anchor == 0 {
        0
    } else if anchor == l {
        len
    } else {
        len.div_ceil(2)
    };
    if t < left {
        t
    } else {
        width - len + t
    }
}

/// Insertion runs of several members at one place (`anchor` of 0..=`l`)
/// stacked into as many columns as the longest run has residues, without
/// comparing them (the layout of alignments too large for `merge_runs`, one
/// pass over the residues): a run before the first center residue is flush
/// right, a run after the last one flush left, and a run between two center
/// residues is split in two halves, flush left and flush right, so that
/// residues share a column with those as far from the same center residue.
/// The residues sharing a column do not depend on the other runs.
fn stack_runs(runs: &[(usize, Vec<usize>)], anchor: usize, l: usize) -> Vec<Column> {
    let width = runs.iter().map(|(_, v)| v.len()).max().unwrap_or(0);
    let mut cols = vec![
        Column {
            center: None,
            cells: Vec::new(),
        };
        width
    ];
    for (k, run) in runs {
        for (t, &i) in run.iter().enumerate() {
            cols[stacked_slot(anchor, l, width, run.len(), t)]
                .cells
                .push((*k, i));
        }
    }
    cols
}

/// The columns of `rows` (members of an alignment around a model of `l`
/// positions, none of them the model) with their insertions stacked: the
/// model positions any of them holds and the columns of `stack_runs`. They
/// are those the rows share in the alignment of any larger set of rows.
pub fn stacked_columns(rows: &[&Row], l: usize) -> Vec<Column> {
    let mut cols = Vec::new();
    for anchor in 0..=l {
        if anchor > 0 {
            let cells: Vec<(usize, usize)> = rows
                .iter()
                .enumerate()
                .filter_map(|(k, r)| r.matched[anchor - 1].map(|i| (k, i)))
                .collect();
            if !cells.is_empty() {
                cols.push(Column {
                    center: Some(anchor - 1),
                    cells,
                });
            }
        }
        let runs: Vec<(usize, Vec<usize>)> = rows
            .iter()
            .enumerate()
            .map(|(k, r)| (k, r.columns_run(anchor)))
            .filter(|(_, v)| !v.is_empty())
            .collect();
        cols.extend(stack_runs(&runs, anchor, l));
    }
    cols
}

/// Insertion runs of several members at one place, merged into shared
/// columns: the runs are added longest first; each is aligned to the columns
/// so far by a monotone dynamic programme over the pairs closer than
/// `max_d` (Å) in the center's frame (score: the TM kernel with d0 = `MERGE_D0`,
/// to the mean position of the column; gaps free); unmatched residues get
/// columns of their own, in order.
fn merge_runs(runs: &[(usize, Vec<usize>)], rows: &[Row], max_d: f64) -> Vec<Column> {
    let mut order: Vec<&(usize, Vec<usize>)> = runs.iter().collect();
    order.sort_by_key(|(k, v)| (std::cmp::Reverse(v.len()), *k));
    // columns: cells and the sum of their positions
    let mut cols: Vec<(Vec<(usize, usize)>, V3)> = Vec::new();
    let inv = 1.0 / MERGE_D0.powi(2);
    for &(k, run) in &order {
        let xs: Vec<V3> = run.iter().map(|&i| rows[*k].xyz[i]).collect();
        let (n, m) = (cols.len(), xs.len());
        let score = |c: usize, r: usize| -> Option<f64> {
            let (cells, sum) = &cols[c];
            let w = cells.len() as f64;
            let mean = [sum[0] / w, sum[1] / w, sum[2] / w];
            let d = dist(&mean, &xs[r]);
            (d <= max_d).then(|| tm::kernel(d * d, inv))
        };
        // best[c][r]: best score of the first c columns with the first r residues
        let mut best = vec![vec![0.0f64; m + 1]; n + 1];
        for c in 1..=n {
            for r in 1..=m {
                let mut b = best[c - 1][r].max(best[c][r - 1]);
                if let Some(s) = score(c - 1, r - 1) {
                    b = b.max(best[c - 1][r - 1] + s);
                }
                best[c][r] = b;
            }
        }
        // traceback: matched (column, residue) pairs
        let mut pairs = Vec::new();
        let (mut c, mut r) = (n, m);
        while c > 0 && r > 0 {
            if let Some(s) = score(c - 1, r - 1) {
                if (best[c][r] - (best[c - 1][r - 1] + s)).abs() < 1e-12 {
                    pairs.push((c - 1, r - 1));
                    c -= 1;
                    r -= 1;
                    continue;
                }
            }
            if best[c][r] == best[c - 1][r] {
                c -= 1;
            } else {
                r -= 1;
            }
        }
        pairs.reverse();
        // merge the run into the columns, keeping both orders
        let mut out = Vec::with_capacity(n + m);
        let (mut c, mut r) = (0, 0);
        let mut old = std::mem::take(&mut cols).into_iter();
        let push_res = |out: &mut Vec<(Vec<(usize, usize)>, V3)>, r: usize| {
            out.push((vec![(*k, run[r])], xs[r]));
        };
        for &(pc, pr) in &pairs {
            while c < pc {
                out.push(old.next().expect("column"));
                c += 1;
            }
            while r < pr {
                push_res(&mut out, r);
                r += 1;
            }
            let (mut cells, s) = old.next().expect("column");
            cells.push((*k, run[pr]));
            let x = xs[pr];
            out.push((cells, [s[0] + x[0], s[1] + x[1], s[2] + x[2]]));
            c += 1;
            r += 1;
        }
        out.extend(old);
        while r < m {
            push_res(&mut out, r);
            r += 1;
        }
        cols = out;
    }
    cols.into_iter()
        .map(|(mut cells, _)| {
            cells.sort_unstable();
            Column {
                center: None,
                cells,
            }
        })
        .collect()
}

/// Build the alignment of `inputs` around `center` from the member
/// alignments (`align_members`); E-values count the structures of the MSA.
/// The summaries carry no probability of homology: the members are aligned
/// in one direction (`member_params`) or with the settings of the consensus
/// method, never with those it was learned with
/// (`AlignParams::learned_for_prob`).
pub fn build(
    inputs: &[Prepared],
    center: usize,
    mode: Mode,
    results: Vec<Option<PairResult>>,
    o: &MsaOptions,
) -> Msa {
    assemble(inputs, center, mode, results, o, false)
}

/// `build` around a consensus model, input `model` (`crate::mc`): the
/// columns follow the model's positions, but the model's own residues are
/// left out of them (columns holding nothing else are dropped) and the
/// scores are those of the other rows. The summaries carry no probability
/// of homology: it was learned on pairs of structures, not of a structure
/// and a model.
pub fn build_on_model(
    inputs: &[Prepared],
    model: usize,
    mode: Mode,
    results: Vec<Option<PairResult>>,
    o: &MsaOptions,
) -> Msa {
    assemble(inputs, model, mode, results, o, true)
}

/// `build_on_model` when the members were aligned to several models
/// (`crate::mc::Others`), whose positions are positions of input `model`:
/// `results[k]` is the alignment of input `k` to the model `on[k]` of
/// `targets`, which `places` puts in `model`. The summary of a member is
/// that of its alignment to its own model, with the bodies' transforms
/// taken to the frame of `model` (the frame of the superposition) and no
/// probability of homology (as `build_on_model`), and a member counts for a
/// core column when it lies near the position of its own model.
pub fn build_on_models(
    inputs: &[Prepared],
    model: usize,
    mode: Mode,
    results: Vec<PairResult>,
    targets: Vec<Prepared>,
    places: &[Place],
    on: Vec<usize>,
    o: &MsaOptions,
) -> Msa {
    let n = inputs.len() as u64 - 1;
    let l = inputs[model].len();
    // each model as a row of `model`: where its positions are, in its frame
    let seen: Vec<Row> = targets
        .iter()
        .zip(places)
        .map(|(x, at)| {
            let mut row = center_row(model, x);
            row.place(at, l);
            row
        })
        .collect();
    let mut rows = vec![center_row(model, &inputs[model])];
    let mut sums = Vec::with_capacity(results.len());
    let mut near = vec![0u32; l];
    for (k, r) in results.iter().enumerate() {
        assert!(!r.reversed, "members are peeled onto their model");
        let (t, x) = (&targets[on[k]], &inputs[k]);
        let mut s = summary::build_no_prob(r, x, t, [None, None]).with_db_size(n);
        let mut row = member_row(k, &s, x, t.len());
        row.place(&places[on[k]], l);
        let frame = &places[on[k]].frame;
        let mat = |tr: &crate::geom::Transform| {
            [
                [tr.r[0][0], tr.r[0][1], tr.r[0][2], tr.t[0]],
                [tr.r[1][0], tr.r[1][1], tr.r[1][2], tr.t[1]],
                [tr.r[2][0], tr.r[2][1], tr.r[2][2], tr.t[2]],
            ]
        };
        for b in &mut s.bodies {
            b.tr = b.tr.then(frame);
            b.transform = mat(&b.tr);
        }
        for g in &mut s.rigid_groups {
            g.tr = g.tr.then(frame);
            g.transform = mat(&g.tr);
        }
        if let Some(tr) = s.rigid_tr.as_mut() {
            *tr = tr.then(frame);
            s.rigid_transform = Some(mat(tr));
        }
        let own = &seen[on[k]];
        for (j, c) in near.iter_mut().enumerate() {
            if let (Some(i), Some(q)) = (row.matched[j], own.matched[j]) {
                *c += (dist(&row.xyz[i], &own.xyz[q]) <= CORE_DIST) as u32;
            }
        }
        rows.push(row);
        sums.push(s);
    }
    stage("msa: member summaries and rows");
    let mut m = finish(
        inputs,
        model,
        mode,
        rows,
        results,
        sums,
        o,
        true,
        Some(&near),
    );
    m.targets = targets;
    m.on = on;
    m
}

/// The center's own row.
fn center_row(input: usize, c: &Prepared) -> Row {
    let l = c.len();
    Row {
        input,
        matched: (0..l).map(Some).collect(),
        inserts: vec![Vec::new(); l + 1],
        outside: vec![false; l],
        body: vec![None; l],
        xyz: c.s.ca.clone(),
    }
}

fn assemble(
    inputs: &[Prepared],
    center: usize,
    mode: Mode,
    results: Vec<Option<PairResult>>,
    o: &MsaOptions,
    model: bool,
) -> Msa {
    let c = &inputs[center];
    let l = c.len();
    let n = inputs.len() as u64 - model as u64;
    let mut rows = vec![center_row(center, c)];
    let mut res = Vec::new();
    let mut sums = Vec::new();
    for (k, r) in results.into_iter().enumerate() {
        let Some(r) = r else { continue };
        assert!(!r.reversed, "members are peeled onto the center");
        let s = summary::build_no_prob(&r, &inputs[k], c, [None, None]).with_db_size(n);
        rows.push(member_row(k, &s, &inputs[k], l));
        res.push(r);
        sums.push(s);
    }
    stage("msa: member summaries and rows");
    let mut m = finish(inputs, center, mode, rows, res, sums, o, model, None);
    if !model {
        // around a center: the pairwise alignment of each member with it
        m.members = m
            .summaries
            .iter()
            .map(|s| {
                let g = &s.scores.significance;
                let p = PValue {
                    ln_p: g.ln_p_rigid,
                    ln_upper: g.ln_p_upper,
                    basis: g.basis,
                };
                MemberSig::of(p, 1, SigBy::Center, Closest::Structure(center))
            })
            .collect();
    }
    m
}

/// The alignment from its rows (the center first), the results and the
/// summaries of the members. `near`: for each position of the center, the
/// members that lie near it (several models: near their own model's
/// position); None: counted here, against the center.
fn finish(
    inputs: &[Prepared],
    center: usize,
    mode: Mode,
    rows: Vec<Row>,
    res: Vec<PairResult>,
    sums: Vec<Summary>,
    o: &MsaOptions,
    model: bool,
    near: Option<&[u32]>,
) -> Msa {
    // around a consensus model the insertions are stacked whatever the
    // number of rows: merging them by distance gave more columns and no
    // better agreement with references (SDR family, 10,000 structures)
    let stacked = model || rows.len() - 1 > o.full_rows;
    let mut columns = layout(&rows, o, stacked);
    stage("msa: layout");
    if model {
        for c in &mut columns {
            c.cells.retain(|&(k, _)| k != 0);
        }
        columns.retain(|c| !c.cells.is_empty());
    }
    let core = match near {
        None => core_columns(&rows, &columns),
        Some(near) => {
            let members = rows.len() - 1;
            let is_core = |j: usize| near[j] > 0 && 2 * near[j] as usize >= members;
            columns
                .iter()
                .map(|c| c.center.is_some_and(is_core))
                .collect()
        }
    };
    let first = model as usize;
    let ca: Vec<&[V3]> = rows[first..]
        .iter()
        .map(|r| inputs[r.input].s.ca.as_slice())
        .collect();
    let scored: Vec<Column> = if model {
        columns
            .iter()
            .map(|c| Column {
                center: c.center,
                cells: c.cells.iter().map(|&(k, i)| (k - 1, i)).collect(),
            })
            .collect()
    } else {
        Vec::new()
    };
    let cols = if model { &scored } else { &columns };
    stage("msa: core columns");
    let xyz: Vec<&[V3]> = rows[first..].iter().map(|r| r.xyz.as_slice()).collect();
    let (lddt, pair_tm, sampled) = if ca.len() <= EXACT_ROWS {
        (msa_lddt(&ca, cols), pair_tm(&xyz, cols), None)
    } else {
        sampled_scores(ca.len(), |rows| {
            let sub = induced(cols, rows);
            let pick = |k: &usize| (ca[*k], xyz[*k]);
            let (ca, xyz): (Vec<&[V3]>, Vec<&[V3]>) = rows.iter().map(pick).unzip();
            (msa_lddt(&ca, &sub), pair_tm(&xyz, &sub))
        })
    };
    stage("msa: MSA-LDDT and pair TM-score");
    let scores = MsaScores {
        lddt,
        pair_tm,
        sampled,
        core: core.iter().filter(|&&x| x).count(),
        columns: columns.len(),
        match_columns: columns.iter().filter(|c| c.center.is_some()).count(),
    };
    Msa {
        mode,
        center,
        rows,
        columns,
        results: res,
        summaries: sums,
        core,
        scores,
        model,
        full_rows: o.full_rows,
        targets: Vec::new(),
        on: Vec::new(),
        members: Vec::new(),
    }
}

/// Core flags: center columns where at least half of the members (and at
/// least one) lie within `CORE_DIST` of the center residue.
fn core_columns(rows: &[Row], columns: &[Column]) -> Vec<bool> {
    let members = rows.len() - 1;
    columns
        .iter()
        .map(|col| {
            let Some(j) = col.center else { return false };
            let x = rows[0].xyz[j];
            let near = col
                .cells
                .iter()
                .filter(|&&(k, i)| k > 0 && dist(&rows[k].xyz[i], &x) <= CORE_DIST)
                .count();
            near > 0 && 2 * near >= members
        })
        .collect()
}

/// For each row, its (column, residue) cells in column order.
fn row_cells(nrow: usize, columns: &[Column]) -> Vec<Vec<(u32, u32)>> {
    let mut v = vec![Vec::new(); nrow];
    for (c, col) in columns.iter().enumerate() {
        for &(k, i) in &col.cells {
            v[k].push((c as u32, i as u32));
        }
    }
    v
}

/// The cells of two rows (`row_cells`) that share a column, in column
/// order: (column, residue of the first row, residue of the second).
fn shared_cells<'a>(
    a: &'a [(u32, u32)],
    b: &'a [(u32, u32)],
) -> impl Iterator<Item = (usize, usize, usize)> + 'a {
    let mut y = 0;
    a.iter().filter_map(move |&(c, i)| {
        while y < b.len() && b[y].0 < c {
            y += 1;
        }
        (y < b.len() && b[y].0 == c).then(|| (c as usize, i as usize, b[y].1 as usize))
    })
}

/// MSA-LDDT as FoldMason's `msa2lddt` computes it (no pair threshold, all
/// columns): for every ordered pair of rows (a, b), the LDDT of each residue
/// of `a` aligned to `b` (C-alpha, 15 Å inclusion radius in `a`, thresholds
/// 0.5, 1, 2 and 4 Å, normalised by all the neighbours of the residue in `a`);
/// per column, the mean of these residue scores (zeros left out) combined
/// with the column's occupancy by a harmonic mean; the mean over all columns.
/// `ca[k]`: the C-alpha coordinates of row `k` (any frame).
pub fn msa_lddt(ca: &[&[V3]], columns: &[Column]) -> f64 {
    let nrow = ca.len();
    if columns.is_empty() || nrow < 2 {
        return 0.0;
    }
    let cells = row_cells(nrow, columns);
    // neighbours within the radius, per row and residue: those after the
    // residue (each pair of neighbours is examined once), and their number
    let neigh: Vec<(Vec<Vec<(u32, f64)>>, Vec<u32>)> = ca
        .par_iter()
        .map(|x| {
            let mut after = vec![Vec::new(); x.len()];
            let mut number = vec![0u32; x.len()];
            for i in 0..x.len() {
                for j in i + 1..x.len() {
                    let d = dist(&x[i], &x[j]);
                    if d < LDDT_RADIUS {
                        after[i].push((j as u32, d));
                        number[i] += 1;
                        number[j] += 1;
                    }
                }
            }
            (after, number)
        })
        .collect();
    let ncol = columns.len();
    const NONE: u32 = u32::MAX;
    // per row a: the sums and counts of its residues' scores by column,
    // added in the order of the rows b it is compared with (as row a alone
    // would add them)
    let mut acc: Vec<(Vec<f64>, Vec<usize>)> = (0..nrow)
        .map(|_| (vec![0.0f64; ncol], vec![0usize; ncol]))
        .collect();
    // the rows b by blocks: the distances between the residues of each,
    // computed once (`dist`, as a pair of residues would compute it), then
    // every other row against the rows of the block, in order
    const BLOCK: usize = 16;
    for b0 in (0..nrow).step_by(BLOCK) {
        let block: Vec<usize> = (b0..nrow.min(b0 + BLOCK)).collect();
        let dbs: Vec<Vec<f64>> = block
            .par_iter()
            .map(|&b| {
                let xb = ca[b];
                let lb = xb.len();
                let mut d = vec![0.0f64; lb * lb];
                for p in 0..lb {
                    for q in p + 1..lb {
                        let v = dist(&xb[p], &xb[q]);
                        d[p * lb + q] = v;
                        d[q * lb + p] = v;
                    }
                }
                d
            })
            .collect();
        acc.par_iter_mut()
            .enumerate()
            .for_each(|(a, (sum, count))| {
                let (after, number) = &neigh[a];
                let n = ca[a].len();
                // per residue of `a`: its partner in `b` and its column, and the
                // thresholds its preserved distances pass (in quarters)
                let mut partner = vec![(NONE, 0usize); n];
                let mut passed = vec![0u32; n];
                for (&b, db) in block.iter().zip(&dbs) {
                    if b == a {
                        continue;
                    }
                    let lb = ca[b].len();
                    partner.fill((NONE, 0));
                    passed.fill(0);
                    for (c, i, ib) in shared_cells(&cells[a], &cells[b]) {
                        partner[i] = (ib as u32, c);
                    }
                    for i in 0..n {
                        let ib = partner[i].0;
                        if ib == NONE {
                            continue;
                        }
                        let row = &db[ib as usize * lb..(ib as usize + 1) * lb];
                        for &(j, d) in &after[i] {
                            let jb = partner[j as usize].0;
                            if jb != NONE {
                                let dl = (d - row[jb as usize]).abs();
                                let k = LDDT_THRESHOLDS.iter().filter(|&&t| dl < t).count() as u32;
                                passed[i] += k;
                                passed[j as usize] += k;
                            }
                        }
                    }
                    for i in 0..n {
                        let (ib, c) = partner[i];
                        if ib != NONE && passed[i] > 0 {
                            sum[c] += 0.25 * passed[i] as f64 / number[i] as f64;
                            count[c] += 1;
                        }
                    }
                }
            });
    }
    // (added in row order: the same sums whatever the threads)
    let (sum, count) = acc.into_iter().fold(
        (vec![0.0; ncol], vec![0; ncol]),
        |(mut s1, mut c1), (s2, c2)| {
            for k in 0..ncol {
                s1[k] += s2[k];
                c1[k] += c2[k];
            }
            (s1, c1)
        },
    );
    let mut total = 0.0;
    for (k, col) in columns.iter().enumerate() {
        if count[k] > 0 {
            let s = sum[k] / count[k] as f64;
            let occ = col.cells.len() as f64 / nrow as f64;
            total += 2.0 * s * occ / (s + occ);
        }
    }
    total / ncol as f64
}

/// Mean over pairs of rows of the TM-score of their induced alignment in the
/// common frame (no new superposition): kernel sum over the columns both rows
/// share, with d0 and the normalisation of the shorter structure. `xyz[k]`:
/// the C-alpha coordinates of row `k` in the common frame.
pub fn pair_tm(xyz: &[&[V3]], columns: &[Column]) -> f64 {
    let nrow = xyz.len();
    if nrow < 2 {
        return 0.0;
    }
    let cells = row_cells(nrow, columns);
    // (per row, then added in order: the same sum whatever the threads)
    let per_row: Vec<f64> = (0..nrow)
        .into_par_iter()
        .map(|a| {
            let mut s = 0.0;
            for b in a + 1..nrow {
                let l = xyz[a].len().min(xyz[b].len()).max(1);
                let inv = 1.0 / tm::d0(l).powi(2);
                let mut k = 0.0;
                for (_, i, j) in shared_cells(&cells[a], &cells[b]) {
                    let d = dist(&xyz[a][i], &xyz[b][j]);
                    k += tm::kernel(d * d, inv);
                }
                s += k / l as f64;
            }
            s
        })
        .collect();
    let total: f64 = per_row.iter().sum();
    total / (nrow * (nrow - 1) / 2) as f64
}

/// `SAMPLES` samples of `SAMPLE_ROWS` rows among `n` (each sorted, without
/// repeats), drawn from a xorshift stream with a fixed seed.
pub fn score_samples(n: usize) -> Vec<Vec<usize>> {
    let mut x = SAMPLE_SEED;
    (0..SAMPLES)
        .map(|_| {
            let mut seen = std::collections::HashSet::new();
            while seen.len() < SAMPLE_ROWS.min(n) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                seen.insert((x % n as u64) as usize);
            }
            let mut v: Vec<usize> = seen.into_iter().collect();
            v.sort_unstable();
            v
        })
        .collect()
}

/// The alignment `rows` (sorted) of `columns` induce: their cells, renumbered
/// by position in `rows`, in the columns that hold any.
fn induced(columns: &[Column], rows: &[usize]) -> Vec<Column> {
    columns
        .iter()
        .filter_map(|c| {
            let cells: Vec<(usize, usize)> = c
                .cells
                .iter()
                .filter_map(|&(k, i)| rows.binary_search(&k).ok().map(|p| (p, i)))
                .collect();
            (!cells.is_empty()).then_some(Column {
                center: c.center,
                cells,
            })
        })
        .collect()
}

/// MSA-LDDT and pairwise TM-score of an alignment of `n` rows as the means
/// of `score` (which returns the two scores of the alignment induced by a
/// sample of rows) over `score_samples`, with their standard deviations.
pub fn sampled_scores(
    n: usize,
    score: impl Fn(&[usize]) -> (f64, f64),
) -> (f64, f64, Option<Sampled>) {
    let v: Vec<(f64, f64)> = score_samples(n).iter().map(|s| score(s)).collect();
    let stat = |x: Vec<f64>| {
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (x.len() - 1).max(1) as f64;
        (mean, var.sqrt())
    };
    let (lddt, lddt_sd) = stat(v.iter().map(|x| x.0).collect());
    let (tm, pair_tm_sd) = stat(v.iter().map(|x| x.1).collect());
    let sampled = Sampled {
        samples: v.len(),
        rows: SAMPLE_ROWS.min(n),
        lddt_sd,
        pair_tm_sd,
    };
    (lddt, tm, Some(sampled))
}

impl Msa {
    /// The significance of the members (as `results`), which replaces the
    /// E-values of their summaries: those compared each member with the
    /// model, which may hold it.
    pub fn set_members(&mut self, sig: Vec<MemberSig>) {
        assert_eq!(sig.len(), self.summaries.len());
        for (s, g) in self.summaries.iter_mut().zip(&sig) {
            s.scores.significance = g.as_significance();
            let n = s.scores.db_size;
            s.scores.set_db_size(n);
        }
        self.members = sig;
    }

    /// The structure member `k` (row `k + 1`) is aligned to, which its
    /// result and its summary are with: the center, or with several
    /// consensus models its own.
    pub fn target<'a>(&'a self, k: usize, inputs: &'a [Prepared]) -> &'a Prepared {
        self.on
            .get(k)
            .map_or(&inputs[self.center], |&t| &self.targets[t])
    }

    /// The name of consensus model `g` (0: the first; `Closest::Model`).
    pub fn model_name<'a>(&'a self, g: usize, inputs: &'a [Prepared]) -> &'a str {
        &self.targets.get(g).unwrap_or(&inputs[self.center]).s.name
    }

    /// Row of input `k` (the center is row 0).
    pub fn row_of(&self, input: usize) -> Option<usize> {
        self.rows.iter().position(|r| r.input == input)
    }

    /// The rows of input structures (all but a consensus model).
    pub fn input_rows(&self) -> std::ops::Range<usize> {
        self.model as usize..self.rows.len()
    }

    /// Aligned row `k` as text: residues and '-' for gaps.
    pub fn text(&self, k: usize, seq: &[u8]) -> String {
        self.columns
            .iter()
            .map(|c| c.residue(k).map_or('-', |i| seq[i] as char))
            .collect()
    }

    /// Row `k` in A3M: the center's columns in upper case or '-', the
    /// member's other residues in lower case after the column they follow
    /// (residues outside a local hit included).
    pub fn a3m(&self, k: usize, seq: &[u8]) -> String {
        self.rows[k].a3m(seq, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn medoid_sample_is_fixed_and_bounded() {
        assert_eq!(medoid_sample(5), vec![0, 1, 2, 3, 4]);
        let s = medoid_sample(3000);
        assert_eq!(s.len(), MEDOID_SAMPLE);
        assert!(s.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(s, medoid_sample(3000));
    }

    #[test]
    fn medoid_jobs_per_mode() {
        let s = [0, 1, 2];
        assert_eq!(medoid_jobs(&s, Mode::Global), vec![(0, 1), (0, 2), (1, 2)]);
        assert_eq!(medoid_jobs(&s, Mode::Gloloc).len(), 6);
    }

    fn col(center: Option<usize>, cells: &[(usize, usize)]) -> Column {
        Column {
            center,
            cells: cells.to_vec(),
        }
    }

    #[test]
    fn lddt_of_identical_rows_is_one_and_insertions_count() {
        let x: Vec<V3> = (0..10).map(|i| [3.8 * i as f64, 0.0, 0.0]).collect();
        let cols: Vec<Column> = (0..10).map(|i| col(Some(i), &[(0, i), (1, i)])).collect();
        let ca = [x.as_slice(), x.as_slice()];
        assert!((msa_lddt(&ca, &cols) - 1.0).abs() < 1e-12);
        // one residue of row 1 in an insertion column instead: that column
        // and the gapped one score less, and every column counts
        let mut c2 = cols.clone();
        c2[9] = col(Some(9), &[(0, 9)]);
        c2.push(col(None, &[(1, 9)]));
        let v = msa_lddt(&ca, &c2);
        assert!(v < 1.0 && v > 0.7, "{v}");
    }

    /// `msa_lddt` written plainly (row by row, each distance in the other row
    /// computed where it is needed): the fast one must give the very same
    /// number.
    fn msa_lddt_former(ca: &[&[V3]], columns: &[Column]) -> f64 {
        let nrow = ca.len();
        if columns.is_empty() || nrow < 2 {
            return 0.0;
        }
        let cells = row_cells(nrow, columns);
        // neighbours within the radius, per row and residue: those after the
        // residue (each pair of neighbours is examined once), and their number
        let neigh: Vec<(Vec<Vec<(u32, f64)>>, Vec<u32>)> = ca
            .par_iter()
            .map(|x| {
                let mut after = vec![Vec::new(); x.len()];
                let mut number = vec![0u32; x.len()];
                for i in 0..x.len() {
                    for j in i + 1..x.len() {
                        let d = dist(&x[i], &x[j]);
                        if d < LDDT_RADIUS {
                            after[i].push((j as u32, d));
                            number[i] += 1;
                            number[j] += 1;
                        }
                    }
                }
                (after, number)
            })
            .collect();
        let ncol = columns.len();
        const NONE: u32 = u32::MAX;
        let (sum, count) = (0..nrow)
            .into_par_iter()
            .map(|a| {
                let mut sum = vec![0.0f64; ncol];
                let mut count = vec![0usize; ncol];
                let (after, number) = &neigh[a];
                let n = ca[a].len();
                // per residue of `a`: its partner in `b` and its column, and the
                // thresholds its preserved distances pass (in quarters)
                let mut partner = vec![(NONE, 0usize); n];
                let mut passed = vec![0u32; n];
                for b in (0..nrow).filter(|&b| b != a) {
                    partner.fill((NONE, 0));
                    passed.fill(0);
                    for (c, i, ib) in shared_cells(&cells[a], &cells[b]) {
                        partner[i] = (ib as u32, c);
                    }
                    let xb = ca[b];
                    for i in 0..n {
                        let ib = partner[i].0;
                        if ib == NONE {
                            continue;
                        }
                        for &(j, d) in &after[i] {
                            let jb = partner[j as usize].0;
                            if jb != NONE {
                                let dl = (d - dist(&xb[ib as usize], &xb[jb as usize])).abs();
                                let k = LDDT_THRESHOLDS.iter().filter(|&&t| dl < t).count() as u32;
                                passed[i] += k;
                                passed[j as usize] += k;
                            }
                        }
                    }
                    for i in 0..n {
                        let (ib, c) = partner[i];
                        if ib != NONE && passed[i] > 0 {
                            sum[c] += 0.25 * passed[i] as f64 / number[i] as f64;
                            count[c] += 1;
                        }
                    }
                }
                (sum, count)
            })
            .collect::<Vec<(Vec<f64>, Vec<usize>)>>()
            .into_iter()
            // (added in row order: the same sums whatever the threads)
            .fold(
                (vec![0.0; ncol], vec![0; ncol]),
                |(mut s1, mut c1), (s2, c2)| {
                    for k in 0..ncol {
                        s1[k] += s2[k];
                        c1[k] += c2[k];
                    }
                    (s1, c1)
                },
            );
        let mut total = 0.0;
        for (k, col) in columns.iter().enumerate() {
            if count[k] > 0 {
                let s = sum[k] / count[k] as f64;
                let occ = col.cells.len() as f64 / nrow as f64;
                total += 2.0 * s * occ / (s + occ);
            }
        }
        total / ncol as f64
    }

    /// `msa_lddt` written directly from its definition: every residue with
    /// every neighbour, partners looked up column by column.
    fn lddt_by_definition(ca: &[&[V3]], columns: &[Column]) -> f64 {
        let nrow = ca.len();
        let col_of = |a: usize, i: usize| columns.iter().position(|c| c.residue(a) == Some(i));
        let mut sum = vec![0.0f64; columns.len()];
        let mut count = vec![0usize; columns.len()];
        for a in 0..nrow {
            for b in (0..nrow).filter(|&b| b != a) {
                let partner = |i: usize| col_of(a, i).and_then(|c| columns[c].residue(b));
                for i in 0..ca[a].len() {
                    let Some(ib) = partner(i) else { continue };
                    let (mut s, mut n) = (0.0, 0);
                    for j in (0..ca[a].len()).filter(|&j| j != i) {
                        let d = dist(&ca[a][i], &ca[a][j]);
                        if d >= LDDT_RADIUS {
                            continue;
                        }
                        n += 1;
                        if let Some(jb) = partner(j) {
                            let dl = (d - dist(&ca[b][ib], &ca[b][jb])).abs();
                            s += 0.25 * LDDT_THRESHOLDS.iter().filter(|&&t| dl < t).count() as f64;
                        }
                    }
                    if n > 0 && s != 0.0 {
                        let c = col_of(a, i).unwrap();
                        sum[c] += s / n as f64;
                        count[c] += 1;
                    }
                }
            }
        }
        let mut total = 0.0;
        for (k, col) in columns.iter().enumerate() {
            if count[k] > 0 {
                let s = sum[k] / count[k] as f64;
                let occ = col.cells.len() as f64 / nrow as f64;
                total += 2.0 * s * occ / (s + occ);
            }
        }
        total / columns.len() as f64
    }

    #[test]
    fn lddt_matches_its_definition_on_gapped_rows() {
        // three chains that wander differently (a fixed pseudo-random walk),
        // aligned with a shift, a gap and an insertion column
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        };
        let mut chain = |n: usize| -> Vec<V3> {
            let mut x = vec![[0.0, 0.0, 0.0]];
            for i in 1..n {
                let p = x[i - 1];
                x.push([p[0] + 2.5 + rnd(), p[1] + 3.0 * rnd(), p[2] + 3.0 * rnd()]);
            }
            x
        };
        let (a, b, c) = (chain(30), chain(28), chain(33));
        let mut cols: Vec<Column> = (0..30)
            .map(|j| {
                let mut cells = vec![(0, j)];
                if (2..30).contains(&j) && j != 12 {
                    cells.push((1, j - 2));
                }
                if j < 20 {
                    cells.push((2, j + 3));
                }
                col(Some(j), &cells)
            })
            .collect();
        cols.push(col(None, &[(1, 10), (2, 25)]));
        cols.push(col(None, &[(2, 0)]));
        let ca = [a.as_slice(), b.as_slice(), c.as_slice()];
        let (fast, direct) = (msa_lddt(&ca, &cols), lddt_by_definition(&ca, &cols));
        assert!(direct > 0.05 && direct < 0.95, "{direct}");
        assert!((fast - direct).abs() < 1e-12, "{fast} vs {direct}");
    }

    #[test]
    fn msa_lddt_gives_the_number_of_2_5_0() {
        // random walks of 5 to 80 residues, 2 to 12 rows, aligned on random
        // columns with gaps and insertion columns: the same bits
        let mut seed = 0x5EED_1234u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        let mut scored = 0;
        for trial in 0..40 {
            // (up to 40 rows: blocks of rows b)
            let nrow = if trial % 4 == 3 {
                17 + trial
            } else {
                2 + trial % 11
            };
            let rows: Vec<Vec<V3>> = (0..nrow)
                .map(|_| {
                    let n = 5 + (rnd() * 75.0) as usize;
                    let mut x = vec![[0.0, 0.0, 0.0]];
                    for i in 1..n {
                        let p = x[i - 1];
                        x.push([
                            p[0] + 2.0 + rnd(),
                            p[1] + 4.0 * (rnd() - 0.5),
                            p[2] + 4.0 * (rnd() - 0.5),
                        ]);
                    }
                    x.iter().map(|p| p.map(|v| v as f32 as f64)).collect()
                })
                .collect();
            // columns: each row walks its residues, sometimes skipping a
            // column (a gap) or putting a residue in a column of its own
            let ncol = 90;
            let mut cols: Vec<Column> = (0..ncol).map(|j| col(Some(j), &[])).collect();
            for (k, x) in rows.iter().enumerate() {
                let mut j = (rnd() * 5.0) as usize;
                for i in 0..x.len() {
                    if rnd() < 0.1 {
                        cols.push(col(None, &[(k, i)]));
                        continue;
                    }
                    if j >= ncol {
                        break;
                    }
                    cols[j].cells.push((k, i));
                    j += 1 + (rnd() < 0.15) as usize;
                }
            }
            cols.retain(|c| !c.cells.is_empty());
            let ca: Vec<&[V3]> = rows.iter().map(|x| x.as_slice()).collect();
            let (now, then) = (msa_lddt(&ca, &cols), msa_lddt_former(&ca, &cols));
            assert_eq!(
                now.to_bits(),
                then.to_bits(),
                "trial {trial}: {now} vs {then}"
            );
            scored += (now > 0.01) as usize;
        }
        assert!(scored > 30, "{scored} alignments with a score");
    }

    #[test]
    fn cells_shared_by_two_rows() {
        let cols = [
            col(Some(0), &[(0, 0), (1, 4)]),
            col(Some(1), &[(0, 1)]),
            col(None, &[(1, 5)]),
            col(Some(2), &[(0, 2), (1, 6)]),
        ];
        let cells = row_cells(2, &cols);
        assert_eq!(cells[1], vec![(0, 4), (2, 5), (3, 6)]);
        let shared: Vec<_> = shared_cells(&cells[0], &cells[1]).collect();
        assert_eq!(shared, vec![(0, 0, 4), (3, 2, 6)]);
    }

    #[test]
    fn stacked_runs_share_columns_by_distance_to_the_center_residues() {
        // flush right before the first center residue, flush left after the
        // last one, split in two halves between two of them
        let slots = |anchor, len| -> Vec<usize> {
            (0..len)
                .map(|t| stacked_slot(anchor, 4, 5, len, t))
                .collect()
        };
        assert_eq!(slots(0, 2), [3, 4]);
        assert_eq!(slots(4, 2), [0, 1]);
        assert_eq!(slots(2, 3), [0, 1, 4]);
        assert_eq!(slots(2, 5), [0, 1, 2, 3, 4]);
        let runs = [(1, vec![7, 8, 9]), (2, vec![3]), (4, vec![0, 1])];
        let cols = stack_runs(&runs, 2, 4);
        let cells: Vec<&[(usize, usize)]> = cols.iter().map(|c| c.cells.as_slice()).collect();
        assert_eq!(
            cells,
            [
                &[(1, 7), (2, 3), (4, 0)][..],
                &[(1, 8)][..],
                &[(1, 9), (4, 1)][..]
            ]
        );
        // which residues share a column does not depend on the other runs
        let cols = stack_runs(&[runs[1].clone(), runs[2].clone()], 2, 4);
        assert_eq!(cols[0].cells, [(2, 3), (4, 0)]);
        assert_eq!(cols[1].cells, [(4, 1)]);
    }

    #[test]
    fn score_samples_are_fixed_and_induce_sub_alignments() {
        let s = score_samples(3000);
        assert_eq!(s.len(), SAMPLES);
        assert_eq!(s, score_samples(3000));
        assert!(s.iter().all(|v| v.len() == SAMPLE_ROWS));
        assert!(s.iter().all(|v| v.windows(2).all(|w| w[0] < w[1])));
        assert!(s.iter().all(|v| *v.last().unwrap() < 3000));
        assert_ne!(s[0], s[1]);
        // rows 1 and 3 of four: their cells renumbered, empty columns dropped
        let cols = [
            col(Some(0), &[(0, 0), (1, 0), (3, 2)]),
            col(None, &[(0, 1), (2, 0)]),
            col(Some(1), &[(3, 3)]),
        ];
        assert_eq!(
            induced(&cols, &[1, 3]),
            [col(Some(0), &[(0, 0), (1, 2)]), col(Some(1), &[(1, 3)])]
        );
        // the mean and the standard deviation over the samples
        let k = std::cell::Cell::new(0.0);
        let (lddt, tm, sampled) = sampled_scores(3000, |rows| {
            assert_eq!(rows.len(), SAMPLE_ROWS);
            k.set(k.get() + 1.0);
            (k.get(), 2.0)
        });
        let sampled = sampled.unwrap();
        // 1, 2, ..., SAMPLES
        let n = SAMPLES as f64;
        assert!((lddt - (n + 1.0) / 2.0).abs() < 1e-12 && tm == 2.0);
        assert!((sampled.lddt_sd - (n * (n + 1.0) / 12.0).sqrt()).abs() < 1e-12);
        assert_eq!((sampled.pair_tm_sd, sampled.samples), (0.0, SAMPLES));
    }

    #[test]
    fn pair_tm_is_the_mean_over_pairs_of_shared_columns() {
        let x: Vec<V3> = (0..10).map(|i| [3.8 * i as f64, 0.0, 0.0]).collect();
        let y: Vec<V3> = x.iter().map(|p| [p[0], 2.0, 0.0]).collect();
        // rows 0 and 1 share 8 columns at 2 Å, row 2 shares none
        let mut cols: Vec<Column> = (0..8).map(|i| col(Some(i), &[(0, i), (1, i)])).collect();
        cols.push(col(None, &[(2, 0)]));
        let xyz = [x.as_slice(), y.as_slice(), x.as_slice()];
        let expected = 8.0 * tm::kernel(4.0, 1.0 / tm::d0(10).powi(2)) / 10.0 / 3.0;
        assert!((pair_tm(&xyz, &cols) - expected).abs() < 1e-12);
    }

    #[test]
    fn residue_lookup_by_row() {
        let c = col(Some(3), &[(0, 3), (2, 7)]);
        assert_eq!(c.residue(2), Some(7));
        assert_eq!(c.residue(1), None);
    }
}
