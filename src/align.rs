//! Flexible structural alignment based on Protein Units.
//!
//! For a query whose PU hierarchy is known and a rigid target:
//!  1. candidate superpositions come from aligned fragment blocks (seeds.rs);
//!  2. every candidate is scored on every PU of the hierarchy at once, using
//!     a distance grid of the target and prefix sums over the query;
//!  3. the best diverse candidates of each PU are refined by windowed DP +
//!     iteratively reweighted superposition (which increases the TM objective
//!     monotonically for fixed residue pairs); placements of a PU are also
//!     tried for its children;
//!  4. an exact dynamic programme picks a set of disjoint PUs (from any level
//!     of the hierarchy) with non-overlapping target regions, maximising the
//!     summed score of the bodies minus the score each would reach by chance
//!     (automatic number of bodies, see `Chance`);
//!  5. the chosen rigid bodies are merged into a chimera ordered along the
//!     target, aligned by the gap-free DP ICARUS uses to score solutions,
//!     and each body is re-superposed on its aligned pairs until convergence;
//!  6. each body is then re-placed against the target residues left free by
//!     the others (the ICARUS "updated target" idea) when that improves the
//!     total score.
//!
//! The procedure runs in both directions (each protein peeled in turn) and the
//! best-scoring solution is kept, as in ICARUS.

use crate::dp::{DpWork, FitWork, RefineWork, SoA};
use crate::geom::{dist2, principal_frame, superpose, Transform, V3};
use crate::grid::{DistGrid, KernelLut, FAR};
use crate::prep::Prepared;
use crate::seeds::{block_transform, find_blocks, select_blocks, Block};
use crate::structure::Structure;
use crate::tm;

/// Default tolerance of shared transforms (Å RMS): bodies whose superpositions
/// agree within it form one rigid group, with one superposition and one chance
/// score (see `AlignParams::shared_bodies`).
pub const SHARED_BODIES: f64 = 3.0;

/// Early exit and screen of the Protein Units in the alignments of the consensus method of `icarus msa`
/// (`AlignParams::rigid_exit`, `exit_screen`, `exit_sure`),
/// chosen on the development splits of HOMSTRAD, MALIDUP and MALISAM.
pub const RIGID_EXIT: f64 = 0.5;
pub const EXIT_SCREEN: f64 = 0.25;
pub const EXIT_SURE: f64 = 0.85;

/// Local mode: the TM kernel scale is d0 of a chain of this length (3.65 Å),
/// whatever the lengths of the two chains, so that hits of every size are
/// scored alike. Hit placement is insensitive across 2.6–4.7 Å.
pub const LOCAL_D0_LEN: usize = 100;

/// Which chains are aligned end to end. A chain aligned end to end has every
/// residue in a rigid body when it is peeled, and normalises the TM-scores;
/// a local chain contributes only the Protein Units that score above chance,
/// and its unmatched flanks cost nothing.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    clap::ValueEnum,
    serde::Serialize,
    serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Both chains end to end
    #[default]
    Global,
    /// Neither chain end to end: the best matching Protein Units of both
    Local,
    /// Structure 1 (query) end to end, structure 2 (target) local
    Gloloc,
    /// Structure 1 (query) local, structure 2 (target) end to end
    Locglo,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Global => "global",
            Mode::Local => "local",
            Mode::Gloloc => "gloloc",
            Mode::Locglo => "locglo",
        }
    }

    /// Whether structures 1 and 2 are aligned end to end.
    pub fn end_to_end(self) -> [bool; 2] {
        match self {
            Mode::Global => [true, true],
            Mode::Local => [false, false],
            Mode::Gloloc => [true, false],
            Mode::Locglo => [false, true],
        }
    }

    /// Length whose d0 scales the TM kernel, for chains of `len1` and `len2`
    /// residues: the shorter chain (global), the chain aligned end to end
    /// (gloloc, locglo), or `LOCAL_D0_LEN` (local).
    pub fn scale_len(self, len1: usize, len2: usize) -> usize {
        match self {
            Mode::Global => len1.min(len2),
            Mode::Gloloc => len1,
            Mode::Locglo => len2,
            Mode::Local => LOCAL_D0_LEN,
        }
    }
}

/// Which structure is held fixed as the reference frame (the other is cut into
/// rigid bodies and moved onto it).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    clap::ValueEnum,
    serde::Serialize,
    serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Reference {
    /// Try both directions and keep the higher-scoring one (default)
    #[default]
    Auto,
    /// Hold structure 1 fixed; peel and move structure 2 onto it
    #[value(name = "1")]
    #[serde(rename = "1")]
    First,
    /// Hold structure 2 fixed; peel and move structure 1 onto it
    #[value(name = "2")]
    #[serde(rename = "2")]
    Second,
}

impl Reference {
    pub fn name(self) -> &'static str {
        match self {
            Reference::Auto => "auto",
            Reference::First => "1",
            Reference::Second => "2",
        }
    }
}

/// Summary of the alternative peeling direction when both directions were evaluated.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct DirectionScore {
    /// Structure peeled in this direction (1 or 2).
    pub peeled: usize,
    /// Rigid bodies in this direction's flexible solution.
    pub n_bodies: usize,
    /// Flexible TM-score (`raw / lnorm`) in this direction.
    pub tm_flex: f64,
    /// Selection objective (`raw - chance`) that chose between directions.
    pub objective: f64,
}

/// Parameters of the pairwise alignment.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AlignParams {
    /// Maximum number of rigid bodies (PUs) in a solution.
    pub max_segments: usize,
    /// Stride over query fragments when searching seeds.
    pub q_stride: usize,
    /// Maximum number of seed superpositions evaluated per direction.
    pub max_seeds: usize,
    /// Base number of candidate placements refined per PU (small PUs get more).
    pub per_node: usize,
    /// Fragment dRMS tolerance (Å) for aligned fragment pairs.
    pub frag_tol: f32,
    /// Peel and align in both directions (the ICARUS default).
    pub both_directions: bool,
    /// Automatic number of bodies: every rigid group must score above the
    /// score expected by chance for a group of its size (see `Chance`).
    /// Shared transforms (default `SHARED_BODIES`, 0 = off): bodies whose
    /// superpositions agree within this RMS displacement (Å) form one rigid
    /// group, which gets one superposition and pays the chance score once,
    /// for its combined size; the assembly also offers every PU placed with
    /// the superposition of a large placement. A permuted segment that keeps
    /// its place in 3D then costs little, while a body with a transform of its
    /// own still pays in full.
    pub shared_bodies: f64,
    /// Which chains are aligned end to end (see `Mode`).
    pub mode: Mode,
    /// Early exit (0 = off, the default; the consensus method of `icarus msa` turns it on): when the
    /// rigid superposition of the whole peeled chain reaches this TM-score
    /// (normalised by the shorter chain) and no Protein Unit has a seed that
    /// promises a placement of its own (`exit_screen`), the rigid solution
    /// is returned without placing the Protein Units, and `align_pair` does
    /// not peel the other structure. Only for a chain aligned end to end.
    pub rigid_exit: f64,
    /// Early exit: a Protein Unit promises a placement of its own when its
    /// best seed scores more than the rigid superposition does on its
    /// residues, by at least this share of what splitting it off costs
    /// (the chance scores of the two groups minus that of the whole chain).
    pub exit_screen: f64,
    /// Early exit: rigid TM-score from which the Protein Units are not
    /// screened.
    pub exit_sure: f64,
    /// Thorough rigid search (0 = off, the default): the refined placements
    /// of the Protein Units are also tried as superpositions of the whole
    /// chain: this many of them, the best by the whole chain's score on the
    /// target grid, are refined, and the best `RIGID_FINALIZED` whole-chain
    /// placements are finalised instead of one. It can only raise the score
    /// of the rigid solution; the candidates of the flexible one are
    /// unchanged (the consensus method, `crate::mc`). Not reached when the early exit
    /// returns the rigid solution.
    pub rigid_search: usize,
    /// Frame of the search (off by default; the consensus method of `icarus msa` turns it on): the
    /// distance grid of the structure that is not peeled is built along its
    /// principal axes (`geom::principal_frame`) instead of the axes its
    /// coordinates come in. The grid's cells make the search depend on the
    /// orientation of that structure: with this, an alignment no longer
    /// changes when the inputs are rotated (up to rounding).
    pub canonical: bool,
    /// Rounds of dynamic programme and reweighted superposition that refine
    /// a placement (`refine_placement`).
    #[serde(default = "default_refine_iters")]
    pub refine_iters: usize,
    /// Rounds that re-place every body against the target residues the
    /// others leave free (`refit_body`; 0: none).
    #[serde(default = "default_refit_rounds")]
    pub refit_rounds: usize,
    /// Candidate assemblies finalised, the best by objective.
    #[serde(default = "default_finalized")]
    pub finalized: usize,
    /// Superpositions the shared transforms offer to every Protein Unit.
    #[serde(default = "default_shared_anchors")]
    pub shared_anchors: usize,
    /// The seeds are scored on the grid every this many residues (0: every
    /// residue up to 200 residues, every second above).
    #[serde(default)]
    pub seed_stride: usize,
    /// Pin which structure is held fixed (`Reference::Auto`: try both directions).
    #[serde(default)]
    pub reference: Reference,
}

fn default_refine_iters() -> usize {
    REFINE_ITERS
}
fn default_refit_rounds() -> usize {
    REFIT_ROUNDS
}
fn default_finalized() -> usize {
    FINALIZED_SOLUTIONS
}
fn default_shared_anchors() -> usize {
    SHARED_ANCHORS
}

impl AlignParams {
    /// The settings the probability of homology was learned with (`homology`):
    /// the defaults, in global mode, and the quick first pass of a search
    /// (`quick_pass`, which ranks the development pairs almost as the
    /// defaults do). With any other, `prob` is not given.
    pub fn learned_for_prob(&self) -> bool {
        let d = AlignParams::default();
        *self == d || *self == d.quick_pass()
    }

    /// The lighter settings of the quick first pass of `icarus search` (a
    /// search of whole databases): 750 seeds scored every second residue, 2
    /// candidates per Protein Unit (small units more), 2 refinement rounds,
    /// one shared-transform anchor, no refit, one assembly finalised. The rest
    /// of the settings are kept. On development pairs it ranks pairs almost
    /// identically to the defaults in about half the time, while matching fewer
    /// reference pairs: the search realigns pairs that may be homologous with
    /// the full defaults.
    pub fn quick_pass(&self) -> Self {
        Self {
            max_seeds: 750,
            per_node: 2,
            refine_iters: 2,
            refit_rounds: 0,
            finalized: 1,
            shared_anchors: 1,
            seed_stride: 2,
            ..self.clone()
        }
    }
}

impl Default for AlignParams {
    fn default() -> Self {
        Self {
            max_segments: 6,
            q_stride: 2,
            max_seeds: 1500,
            per_node: 3,
            frag_tol: 1.0,
            both_directions: true,
            shared_bodies: SHARED_BODIES,
            mode: Mode::Global,
            rigid_exit: 0.0,
            exit_screen: EXIT_SCREEN,
            exit_sure: EXIT_SURE,
            rigid_search: 0,
            canonical: false,
            refine_iters: REFINE_ITERS,
            refit_rounds: REFIT_ROUNDS,
            finalized: FINALIZED_SOLUTIONS,
            shared_anchors: SHARED_ANCHORS,
            seed_stride: 0,
            reference: Reference::Auto,
        }
    }
}

impl AlignParams {
    /// Lighter settings for the search of the medoid of `icarus msa --method
    /// star`: one peeling direction, 800 seeds and 2 candidate placements per
    /// PU (~2.4x faster). The rest of the settings are kept.
    pub fn one_direction(&self) -> Self {
        Self {
            max_seeds: 800,
            per_node: 2,
            both_directions: false,
            ..self.clone()
        }
    }
}

/// One rigid body of a flexible alignment: query residues qs..=qe moved by `tr`.
#[derive(Debug, Clone)]
pub struct Segment {
    pub qs: usize,
    pub qe: usize,
    pub tr: Transform,
}

/// An alignment of a (possibly segmented) query onto a rigid target.
#[derive(Debug, Clone, Default)]
pub struct Alignment {
    pub segs: Vec<Segment>,
    /// Order of the segments along the target (chimera order).
    pub order: Vec<usize>,
    /// Aligned (query, target) residue indices, in chimera order.
    pub pairs: Vec<(u32, u32)>,
    /// Segment of each aligned pair.
    pub pair_seg: Vec<u16>,
    /// Sum of TM kernels over aligned pairs (d0 of the normalisation length).
    pub raw: f64,
}

/// Result of aligning two structures.
#[derive(Debug, Clone)]
pub struct PairResult {
    /// The flexible solution. If `reversed`, the segmented ("query") protein is
    /// the second input and residue indices in `flex` refer to (second, first).
    pub flex: Alignment,
    pub rigid: Alignment,
    pub reversed: bool,
    pub rigid_reversed: bool,
    pub len1: usize,
    pub len2: usize,
    /// Length whose d0 scales the kernel of `raw` scores (`Mode::scale_len`);
    /// it also normalises the TM-scores, except in local mode.
    pub lnorm: usize,
    /// Best connected run over all candidate solutions (see `ConnRun`).
    pub conn: ConnRun,
    /// The connected run comes from the second structure being peeled.
    pub conn_reversed: bool,
    pub mode: Mode,
    /// Median chance score (kernel sum, d0 of `lnorm`) of the flexible
    /// solution: the chance score of each rigid group (`Chance::raw`, the
    /// model of the mode), as in the objective that chooses the number of
    /// bodies.
    pub chance_flex: f64,
    /// Selection objective (`raw - chance`) of the chosen flexible direction.
    pub chosen_objective: f64,
    /// When both peeling directions were evaluated, the score of the alternative direction.
    pub other_direction: Option<DirectionScore>,
}

/// The best run of sequence-consecutive, chain-connected bodies found among
/// the candidate solutions of one direction. Runs are compared by their raw
/// score minus the chance score of their bodies, the criterion that also
/// chooses the number of bodies of the flexible solution.
#[derive(Debug, Clone, Default)]
pub struct ConnRun {
    /// Raw kernel sum (d0 of the longer chain) of the run.
    pub raw: f64,
    /// `raw` minus the chance scores of the bodies (selection criterion).
    pub score: f64,
    /// The solution the run belongs to and the indices of its bodies (in
    /// sequence order).
    pub aln: Alignment,
    pub segs: Vec<usize>,
}

impl PairResult {
    /// Connectivity-aware flexible TM-score, normalised by the longer chain
    /// (a detection score: never below the rigid TM-score of the longer chain).
    /// Global mode; `output::conn_solution` covers every mode.
    pub fn tm_conn(&self) -> f64 {
        self.conn.raw / self.len1.max(self.len2) as f64
    }
    pub fn tm_flex(&self) -> f64 {
        self.flex.raw / self.lnorm as f64
    }
    pub fn tm_rigid(&self) -> f64 {
        self.rigid.raw / self.lnorm as f64
    }
}

/// Refinement iterations (banded DP + reweighted superposition) per placement.
const REFINE_ITERS: usize = 4;
/// Stop refining a placement when the relative gain falls below this.
const REFINE_GAIN_STOP: f64 = 0.002;
/// Placements whose DP window has at most this many cells use a full DP.
const FULL_DP_CELLS: usize = 6000;
/// Half-width of the first-pass band (centred on the LIS of nearest residues).
const BAND_FIRST: usize = 20;
/// Squared distance (Å²) below which two candidate superpositions of a PU are
/// considered the same (3 reference residues all closer than this).
const SAME_CANDIDATE_D2: f64 = 9.0;
/// Placements scoring below this fraction of the best one of their PU are
/// not offered to the assembly.
const PRUNE_FRACTION: f64 = 0.5;
/// Chimera alignment / re-superposition cycles in finalisation.
const FINALIZE_ITERS: usize = 3;
/// Refit rounds and number of candidates DP-refined per body in a round.
const REFIT_ROUNDS: usize = 2;
const REFIT_CANDIDATES: usize = 3;
/// Candidate assemblies (best per body count) fully finalised / refitted.
const FINALIZED_SOLUTIONS: usize = 2;
const REFITTED_SOLUTIONS: usize = 1;
/// Thorough rigid search: whole-chain placements finalised.
const RIGID_FINALIZED: usize = 3;
/// Early exit before the seeds are scored (`quick_rigid`): longest blocks
/// tried; grid score per residue of the shorter chain that the best of them
/// must reach (below, 2 of 1,657 exits are missed on the HOMSTRAD dev
/// families of 10 members or more, and 86 % of the attempts are spared on
/// 100 remote Ig domains); candidate superpositions refined; and the share
/// of the kernel sum needed that the best placement must reach before it is
/// finalised (1 exit of 1,657 missed).
const QUICK_SEEDS: usize = 64;
const QUICK_SEED_SCORE: f64 = 0.75;
const QUICK_CANDIDATES: usize = 2;
const QUICK_MARGIN: f64 = 0.9;
/// Shared transforms: superpositions offered to every PU (the placements of
/// the whole chain, then the best placement of each of its children).
const SHARED_ANCHORS: usize = 3;

/// What an alignment needs of its rigid target whatever the peeled
/// structure: its coordinates for the dynamic programmes and its distance
/// grid. Built once for the target of many alignments (`align_pair_with`).
pub struct Target {
    soa: SoA,
    grid: DistGrid,
    /// The coordinates the search runs on when they are not the input's
    /// (`canonical`), and the transform from them back to the input's.
    ca: Option<Vec<V3>>,
    back: Transform,
    /// The contacts and neighbours of its residues (`Target::inputs`), made at the first request.
    inputs: std::sync::OnceLock<std::sync::Arc<crate::fold_inputs::StructInputs>>,
    /// Its copy for the GPU (feature `gpu`), made at the first request, freed with it.
    #[cfg(feature = "gpu")]
    gpu: std::sync::OnceLock<std::sync::Arc<crate::gpu::TargetData>>,
}

#[cfg(feature = "gpu")]
impl Target {
    /// Its copy for the GPU (`tca`: the coordinates the search runs on).
    fn gpu_data(&self, tca: &[V3]) -> std::sync::Arc<crate::gpu::TargetData> {
        self.gpu
            .get_or_init(|| {
                std::sync::Arc::new(crate::gpu::TargetData::new(tca, &self.soa, &self.grid))
            })
            .clone()
    }

    /// Its copy for the GPU from the target's input coordinates (`orig_ca`), using the canonical
    /// coordinates when `Target::canonical` was built.
    pub(crate) fn gpu_data_for(&self, orig_ca: &[V3]) -> std::sync::Arc<crate::gpu::TargetData> {
        let tca = self.ca.as_deref().unwrap_or(orig_ca);
        self.gpu_data(tca)
    }
}

#[cfg(feature = "gpu")]
impl Drop for Target {
    fn drop(&mut self) {
        if let Some(d) = self.gpu.get() {
            crate::gpu::release(d.key());
        }
    }
}

impl Target {
    /// In the frame of the input coordinates.
    pub fn new(t: &Prepared) -> Self {
        Self {
            soa: SoA::new(&t.s.ca),
            grid: DistGrid::build(&t.s.ca, 1.25, 7.5),
            ca: None,
            back: Transform::identity(),
            inputs: std::sync::OnceLock::new(),
            #[cfg(feature = "gpu")]
            gpu: std::sync::OnceLock::new(),
        }
    }

    /// In the frame of the principal axes of `t` (`AlignParams::canonical`).
    pub fn canonical(t: &Prepared) -> Self {
        let frame = principal_frame(&t.s.ca);
        let ca = frame.apply_all(&t.s.ca);
        Self {
            soa: SoA::new(&ca),
            grid: DistGrid::build(&ca, 1.25, 7.5),
            ca: Some(ca),
            back: frame.inverse(),
            inputs: std::sync::OnceLock::new(),
            #[cfg(feature = "gpu")]
            gpu: std::sync::OnceLock::new(),
        }
    }

    /// The contacts and neighbours of the residues of the structure this is the `Target` of
    /// (`fold_inputs::StructInputs::of` its C-alpha atoms `ca`, as the input gives them), made
    /// at the first request: the probability of homology reads them at every pair of the
    /// structure.
    pub fn inputs(&self, ca: &[V3]) -> &std::sync::Arc<crate::fold_inputs::StructInputs> {
        self.inputs
            .get_or_init(|| std::sync::Arc::new(crate::fold_inputs::StructInputs::of(ca)))
    }

    /// As `p` asks.
    pub fn of(t: &Prepared, p: &AlignParams) -> Self {
        if p.canonical {
            Self::canonical(t)
        } else {
            Self::new(t)
        }
    }
}

struct Ctx<'a> {
    q: &'a Prepared,
    t: &'a Prepared,
    /// Target coordinates in the frame of the search (`Target`).
    tca: &'a [V3],
    tsoa: &'a SoA,
    inv_d02: f64,
    inv_d02s: f64,
    grid: &'a DistGrid,
    lut: KernelLut,
    /// Shared-transform tolerance (Å); 0 when off.
    shared: f64,
    /// The peeled chain is aligned end to end: every residue joins a body.
    /// Otherwise only the selected Protein Units do (local coverage).
    end_to_end: bool,
    /// Local mode: the pairs of every body start and end on matches, within
    /// `trim_d2` (see `chimera_align`). Not in gloloc and locglo, whose
    /// TM-score normalised by the chain aligned end to end counts all pairs.
    trim_ends: bool,
    /// Squared distance of a match at the ends of a hit: within 5 Å (a core
    /// pair) or d0 (kernel at least 1/2), whichever is larger.
    trim_d2: f64,
    /// Chance model of the body cost (per mode).
    chance: Chance,
    /// The target (feature `gpu`: its copy on the GPU).
    #[cfg(feature = "gpu")]
    tg: &'a Target,
    /// Rounds of `refine_placement` (`AlignParams::refine_iters`).
    refine_iters: usize,
}

#[derive(Debug, Clone)]
struct Placement {
    node: usize,
    tr: Transform,
    raw: f64,
    /// Core target span (well superposed pairs).
    ta: u32,
    tb: u32,
}

#[inline]
fn cmp_desc(a: f64, b: f64) -> std::cmp::Ordering {
    b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal)
}

/// The kernels 1 / (1 + d²/d0²) of pairs of points, the first of each pair moved by `tr`,
/// into `kern`, and their sum in the order of the pairs. `rows`: the coordinates of the
/// points, a coordinate a row (x, y, z of the first points, then of the second ones), every
/// row `n4` long: the `n` pairs, then zeros to a multiple of four. With AVX, four pairs at a
/// time; on each pair, the operations of `tm::kernel(dist2(&tr.apply(x), y), inv_d02)`.
fn pair_kernels(
    rows: &[f64],
    n4: usize,
    n: usize,
    tr: &Transform,
    inv_d02: f64,
    kern: &mut [f64],
) -> f64 {
    assert!(n <= n4 && n4.is_multiple_of(4) && rows.len() >= 6 * n4 && kern.len() >= n4);
    #[cfg(target_arch = "x86_64")]
    let done = crate::dp::has_avx();
    #[cfg(not(target_arch = "x86_64"))]
    let done = false;
    if done {
        // (checked: the processor has AVX; the lengths above)
        #[cfg(target_arch = "x86_64")]
        unsafe {
            pair_kernels_avx(rows, n4, tr, inv_d02, kern)
        };
    } else {
        for (k, out) in kern[..n].iter_mut().enumerate() {
            let x = [rows[k], rows[n4 + k], rows[2 * n4 + k]];
            let y = [rows[3 * n4 + k], rows[4 * n4 + k], rows[5 * n4 + k]];
            *out = tm::kernel(dist2(&tr.apply(&x), &y), inv_d02);
        }
    }
    let mut sum = 0.0;
    for k in &kern[..n] {
        sum += *k;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn pair_kernels_avx(
    rows: &[f64],
    n4: usize,
    tr: &Transform,
    inv_d02: f64,
    kern: &mut [f64],
) {
    use std::arch::x86_64::*;
    let (p, out) = (rows.as_ptr(), kern.as_mut_ptr());
    let (one, inv) = (_mm256_set1_pd(1.0), _mm256_set1_pd(inv_d02));
    let mut k = 0;
    while k < n4 {
        let (x0, x1, x2) = (
            _mm256_loadu_pd(p.add(k)),
            _mm256_loadu_pd(p.add(n4 + k)),
            _mm256_loadu_pd(p.add(2 * n4 + k)),
        );
        // each coordinate of the moved point less that of the other point, and their squares
        // added from the first
        let mut d2 = _mm256_setzero_pd();
        for d in 0..3 {
            let r = &tr.r[d];
            let moved = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_add_pd(
                        _mm256_mul_pd(_mm256_set1_pd(r[0]), x0),
                        _mm256_mul_pd(_mm256_set1_pd(r[1]), x1),
                    ),
                    _mm256_mul_pd(_mm256_set1_pd(r[2]), x2),
                ),
                _mm256_set1_pd(tr.t[d]),
            );
            let diff = _mm256_sub_pd(moved, _mm256_loadu_pd(p.add((3 + d) * n4 + k)));
            let sq = _mm256_mul_pd(diff, diff);
            d2 = if d == 0 { sq } else { _mm256_add_pd(d2, sq) };
        }
        _mm256_storeu_pd(
            out.add(k),
            _mm256_div_pd(one, _mm256_add_pd(one, _mm256_mul_pd(d2, inv))),
        );
        k += 4;
    }
}

/// Iteratively reweighted superposition on fixed pairs: maximises
/// sum 1/(1+d²/d0²) (minorise-maximise with weights 1/(1+d²/d0²)²).
pub(crate) fn irls(
    q: &[V3],
    t: &[V3],
    pairs: &[(u32, u32)],
    tr0: Transform,
    inv_d02: f64,
    iters: usize,
    fit: &mut FitWork,
) -> (Transform, f64) {
    // the points of the pairs, as `superpose` reads them and a coordinate a row (`pair_kernels`)
    let n = pairs.len();
    let n4 = (n + 3) & !3;
    let FitWork {
        xs,
        ys,
        rows,
        kern,
        w,
    } = fit;
    xs.clear();
    xs.extend(pairs.iter().map(|&(i, _)| q[i as usize]));
    ys.clear();
    ys.extend(pairs.iter().map(|&(_, j)| t[j as usize]));
    rows.clear();
    rows.resize(6 * n4, 0.0);
    for (k, (x, y)) in xs.iter().zip(ys.iter()).enumerate() {
        for d in 0..3 {
            rows[d * n4 + k] = x[d];
            rows[(3 + d) * n4 + k] = y[d];
        }
    }
    // the kernel of every pair under a superposition, kept: the score is their sum in the order
    // of the pairs, and the next fit weighs each pair by the square of its kernel under the
    // superposition just scored
    kern.clear();
    kern.resize(n4, 0.0);
    let score =
        |tr: &Transform, kern: &mut [f64]| -> f64 { pair_kernels(rows, n4, n, tr, inv_d02, kern) };
    let mut best_tr = tr0;
    let mut best = score(&tr0, kern);
    crate::prof::count(crate::prof::C_IRLS, n);
    if n < 3 {
        return (best_tr, best);
    }
    w.clear();
    w.resize(n, 0.0);
    for _ in 0..iters {
        for (wk, k1) in w.iter_mut().zip(kern.iter()) {
            *wk = k1 * k1;
        }
        let (nt, _) = superpose(xs, ys, Some(w));
        let s = score(&nt, kern);
        if s > best + 1e-9 {
            best = s;
            best_tr = nt;
        } else {
            break;
        }
    }
    (best_tr, best)
}

/// Closest-point polishing of a candidate superposition of residues s..=e,
/// using the target grid (no sequence constraint). `occ` marks target
/// residues that may not be used. Returns (grid score, transform).
///
/// The residues are looked up once per superposition: its score (the grid
/// kernels of the residues whose nearest target residue is free, added in
/// order), then, if it is fitted again, the pairs of that fit.
fn quick_refine(
    ctx: &Ctx,
    s: usize,
    e: usize,
    tr0: Transform,
    occ: Option<&[bool]>,
) -> (f32, Transform) {
    let q = &ctx.q.s.ca;
    let t = ctx.tca;
    crate::prof::count(crate::prof::C_QUICK, e + 1 - s);
    // the nearest target residue of every residue under `tr` (FAR: none, or not a free one),
    // and the score
    let mut near: Vec<(u8, u32)> = Vec::with_capacity(e - s + 1);
    let mut found: Vec<(u8, u32)> = Vec::new();
    let mut look = |tr: &Transform, near: &mut Vec<(u8, u32)>| -> f32 {
        near.clear();
        ctx.grid.moved_nearest(tr, &q[s..=e], &mut found);
        let mut sc = 0f32;
        for &(d, j) in &found {
            if d != FAR && occ.is_none_or(|o| !o[j as usize]) {
                sc += ctx.lut.v[d as usize];
                near.push((d, j));
            } else {
                near.push((FAR, u32::MAX));
            }
        }
        sc
    };
    let mut best = (look(&tr0, &mut near), tr0);
    let mut xs = Vec::with_capacity(e - s + 1);
    let mut ys = Vec::with_capacity(e - s + 1);
    let mut ws = Vec::with_capacity(e - s + 1);
    for _ in 0..3 {
        xs.clear();
        ys.clear();
        ws.clear();
        for (x, &(d, j)) in q[s..=e].iter().zip(&near) {
            if d < 60 {
                let k = ctx.lut.v[d as usize] as f64;
                xs.push(*x);
                ys.push(t[j as usize]);
                ws.push(k * k);
            }
        }
        if xs.len() < 4 {
            break;
        }
        let (nt, _) = superpose(&xs, &ys, Some(&ws));
        let sc = look(&nt, &mut near);
        if sc > best.0 + 1e-3 {
            best = (sc, nt);
        } else {
            break;
        }
    }
    best
}

fn core_span(q: &[V3], t: &[V3], pairs: &[(u32, u32)], tr: &Transform) -> (u32, u32) {
    let mut lo = u32::MAX;
    let mut hi = 0;
    for &(i, j) in pairs {
        if dist2(&tr.apply(&q[i as usize]), &t[j as usize]) < 16.0 {
            lo = lo.min(j);
            hi = hi.max(j);
        }
    }
    if lo == u32::MAX {
        return (u32::MAX, 0);
    }
    // tolerate small overlaps between neighbouring bodies
    if hi - lo >= 10 {
        (lo + 2, hi - 2)
    } else {
        (lo, hi)
    }
}

/// Fill undefined (-1) band centres by linear interpolation/extrapolation.
fn fill_centers(c: &mut [i32]) -> bool {
    let n = c.len();
    let Some(f) = (0..n).find(|&i| c[i] >= 0) else {
        return false;
    };
    for i in 0..f {
        c[i] = c[f] - (f - i) as i32;
    }
    // `a`: the last defined centre met; the centres after it are untouched until the next
    // defined one, `b`, is met: those between the two are filled then
    let mut a = f;
    for b in f + 1..n {
        if c[b] >= 0 {
            for i in a + 1..b {
                c[i] =
                    c[a] + ((c[b] - c[a]) as f64 * (i - a) as f64 / (b - a) as f64).round() as i32;
            }
            a = b;
        }
    }
    for i in a + 1..n {
        c[i] = c[a] + (i - a) as i32;
    }
    true
}

/// Keep only a longest strictly increasing subsequence of the defined (>= 0)
/// centres (sequence-consistent nearest-residue map); others become -1.
fn lis_centers(c: &mut [i32]) {
    let idx: Vec<usize> = (0..c.len()).filter(|&i| c[i] >= 0).collect();
    if idx.is_empty() {
        return;
    }
    // patience sorting with predecessor links; `ends`: the centre at each tail, increasing.
    // Most centres go on from the longest run so far: they are above its last one.
    let mut tails: Vec<usize> = Vec::new(); // positions in idx
    let mut ends: Vec<i32> = Vec::new();
    let mut prev = vec![usize::MAX; idx.len()];
    for (k, &i) in idx.iter().enumerate() {
        let v = c[i];
        let pos = if ends.last().is_none_or(|&last| last < v) {
            ends.len()
        } else {
            ends.partition_point(|&t| t < v)
        };
        if pos > 0 {
            prev[k] = tails[pos - 1];
        }
        if pos == tails.len() {
            tails.push(k);
            ends.push(v);
        } else {
            tails[pos] = k;
            ends[pos] = v;
        }
    }
    let mut keep = vec![false; c.len()];
    let mut k = *tails.last().unwrap();
    loop {
        keep[idx[k]] = true;
        if prev[k] == usize::MAX {
            break;
        }
        k = prev[k];
    }
    for (i, v) in c.iter_mut().enumerate() {
        if !keep[i] {
            *v = -1;
        }
    }
}

/// The target window of the first round of `refine_placement`, from the
/// target grid: the whole stretch of target residues near the moved residues
/// (`Full(lo, hi)`, hi excluded) when its table is small enough, otherwise a
/// band around the sequence-consistent nearest residues; `None` when no
/// residue is near the target or no band can be drawn. The only step of the
/// refinement that reads the grid.
#[derive(Clone)]
pub enum FirstWindow {
    None,
    Full(usize, usize),
    Band(Vec<i32>),
}

fn first_window(
    ctx: &Ctx,
    s: usize,
    e: usize,
    tr0: &Transform,
    n: usize,
    near: &mut Vec<(u8, u32)>,
) -> FirstWindow {
    let q = &ctx.q.s.ca;
    let len = e - s + 1;
    crate::prof::count(crate::prof::C_WINDOW, len);
    let (mut jmin, mut jmax) = (u32::MAX, 0u32);
    ctx.grid.moved_nearest(tr0, &q[s..=e], near);
    let close = |d: u8| d != FAR && d < 70;
    for &(d, j) in near.iter() {
        if close(d) {
            jmin = jmin.min(j);
            jmax = jmax.max(j);
        }
    }
    if jmin == u32::MAX {
        return FirstWindow::None;
    }
    let pad = 8usize;
    let w0 = (jmin as usize).saturating_sub(pad);
    let w1 = (jmax as usize + pad).min(n - 1);
    if len * (w1 - w0 + 1) <= FULL_DP_CELLS {
        return FirstWindow::Full(w0, w1 + 1);
    }
    // a band around the nearest residues (-1: none within reach)
    let mut centers: Vec<i32> = near
        .iter()
        .map(|&(d, j)| if close(d) { j as i32 } else { -1 })
        .collect();
    lis_centers(&mut centers);
    if !fill_centers(&mut centers) {
        return FirstWindow::None;
    }
    FirstWindow::Band(centers)
}

/// Refine a candidate superposition of residues s..=e onto the target
/// (coordinates `t`, `tsoa`: possibly masked copies of the target). Without
/// `fit`, the superposition is kept as given: one alignment pass scores it.
#[allow(clippy::too_many_arguments)]
fn refine_placement(
    ctx: &Ctx,
    node: usize,
    s: usize,
    e: usize,
    tr0: Transform,
    t: &[V3],
    tsoa: &SoA,
    fit: bool,
    work: &mut DpWork,
) -> Option<Placement> {
    let first = first_window(ctx, s, e, &tr0, t.len(), &mut work.near);
    let got = refine_from(
        &ctx.q.s.ca,
        s,
        e,
        tr0,
        &first,
        t,
        tsoa,
        ctx.inv_d02,
        ctx.inv_d02s,
        ctx.refine_iters,
        fit,
        work,
    );
    let (tr, raw, ta, tb) = got?;
    Some(Placement {
        node,
        tr,
        raw,
        ta,
        tb,
    })
}

/// `refine_placement` from its first window on, without the grid, in at
/// most `iters` rounds (`AlignParams::refine_iters`): the transform, its
/// score and core target span (`core_span`), if any.
#[allow(clippy::too_many_arguments)]
pub fn refine_from(
    q: &[V3],
    s: usize,
    e: usize,
    tr0: Transform,
    first: &FirstWindow,
    t: &[V3],
    tsoa: &SoA,
    inv_d02: f64,
    inv_d02s: f64,
    iters: usize,
    fit: bool,
    work: &mut DpWork,
) -> Option<(Transform, f64, u32, u32)> {
    // (the buffers of the rounds, out of `work` while its DPs run)
    let mut scratch = std::mem::take(&mut work.refine);
    let got = refine_rounds(
        q,
        s,
        e,
        tr0,
        first,
        t,
        tsoa,
        inv_d02,
        inv_d02s,
        iters,
        fit,
        work,
        &mut scratch,
    );
    work.refine = scratch;
    got
}

#[allow(clippy::too_many_arguments)]
fn refine_rounds(
    q: &[V3],
    s: usize,
    e: usize,
    tr0: Transform,
    first: &FirstWindow,
    t: &[V3],
    tsoa: &SoA,
    inv_d02: f64,
    inv_d02s: f64,
    iters: usize,
    fit: bool,
    work: &mut DpWork,
    scratch: &mut RefineWork,
) -> Option<(Transform, f64, u32, u32)> {
    const BAND: usize = 14;
    let len = e - s + 1;
    let RefineWork {
        x,
        centers,
        pairs,
        best: best_pairs,
    } = scratch;
    let mut tr = tr0;
    // the best round so far: its superposition and score (its pairs in `best_pairs`)
    let mut best: Option<(Transform, f64)> = None;
    centers.clear();
    centers.resize(len, -1);
    for iter in 0..iters {
        x.clear();
        x.extend(q[s..=e].iter().map(|p| tr.apply(p)));
        if iter == 0 || best.is_none() {
            match first {
                FirstWindow::None => break,
                FirstWindow::Full(lo, hi) => {
                    work.align_gap_open_f(x, tsoa, *lo, *hi, inv_d02s as f32, -0.6, pairs);
                }
                FirstWindow::Band(c) => {
                    work.align_band_f(x, tsoa, c, BAND_FIRST, inv_d02s as f32, -0.6, pairs);
                }
            }
        } else {
            // band around the previous alignment path
            centers.iter_mut().for_each(|c| *c = -1);
            for &(i, j) in best_pairs.iter() {
                centers[i as usize - s] = j as i32;
            }
            if !fill_centers(centers) {
                break;
            }
            work.align_band_f(x, tsoa, centers, BAND, inv_d02s as f32, -0.6, pairs);
        }
        if pairs.len() < 3 {
            break;
        }
        for p in pairs.iter_mut() {
            p.0 += s as u32;
        }
        let (ntr, raw) = if fit {
            irls(q, t, pairs, tr, inv_d02, 3, &mut work.fit)
        } else {
            let raw = pairs
                .iter()
                .map(|&(i, j)| {
                    tm::kernel(dist2(&tr.apply(&q[i as usize]), &t[j as usize]), inv_d02)
                })
                .sum();
            (tr, raw)
        };
        let gain = best.as_ref().map_or(f64::INFINITY, |b| raw - b.1);
        tr = ntr;
        if gain > 1e-6 {
            best = Some((ntr, raw));
            best_pairs.clear();
            best_pairs.extend_from_slice(pairs);
        }
        if !fit || gain < REFINE_GAIN_STOP * raw.max(1.0) {
            break;
        }
    }
    let (tr, raw) = best?;
    let (ta, tb) = core_span(q, t, best_pairs, &tr);
    if ta == u32::MAX {
        return None;
    }
    Some((tr, raw, ta, tb))
}

/// Exact selection of disjoint PUs with non-overlapping target spans,
/// maximising the summed placement scores minus their chance scores.
/// Returns, for each number of bodies k = 1..=max_segments that admits a
/// solution, the best selection (indices into `cands`) with its proxy score.
///
/// The table f[i][k][mask] (the first i candidates by target end, k bodies,
/// the finest PUs `mask` covers) is kept as one current row: row i is row
/// i - 1 with the cells candidate i improves, and those read a row before
/// (`prev`: the candidates that end before it starts) or the row before
/// itself, its layers done downwards. The rows later candidates read are
/// kept with their cells that hold a value, and each row's changed cells
/// tell the path back: a row that did not change a cell did not take its
/// candidate there. The same sums and comparisons as a table of every row.
fn assemble(
    cands: &[Placement],
    chance: &[f32],
    tree_masks: &[u32],
    n_leaves: usize,
    max_segments: usize,
    w: &mut crate::dp::AsmWork,
) -> Vec<(f64, Vec<usize>)> {
    let nc = cands.len();
    if nc == 0 {
        return vec![];
    }
    let mut order: Vec<usize> = (0..nc).collect();
    order.sort_by_key(|&c| (cands[c].tb, cands[c].ta));
    let ends: Vec<u32> = order.iter().map(|&c| cands[c].tb).collect();
    // prev[k] = number of sorted candidates whose end is < start of candidate k
    let prev: Vec<usize> = order
        .iter()
        .map(|&c| ends.partition_point(|&b| b < cands[c].ta))
        .collect();
    let nm = 1usize << n_leaves;
    let ks = max_segments.max(1);
    let neg = f32::NEG_INFINITY;
    // the current row: layer k, mask m at k * nm + m
    let cur = &mut w.cur;
    cur.clear();
    cur.resize((ks + 1) * nm, neg);
    cur[0] = 0.0;
    let live = &mut w.live;
    live.iter_mut().for_each(Vec::clear);
    live.resize(ks + 1, Vec::new());
    live[0].push(0);
    // the rows a later candidate builds on: their layers 0..ks, the cells
    // that hold a value
    let mut needed = vec![false; nc + 1];
    for &p in &prev {
        needed[p] = true;
    }
    let snaps = &mut w.snaps;
    snaps.resize(nc + 1, Vec::new());
    let snap = |cur: &[f32], live: &[Vec<u32>], into: &mut Vec<Vec<(u32, f32)>>| {
        into.resize(ks, Vec::new());
        for (k, out) in into.iter_mut().enumerate() {
            out.clear();
            out.extend(live[k].iter().map(|&m| (m, cur[k * nm + m as usize])));
        }
    };
    if needed[0] {
        snap(cur, live, &mut snaps[0]);
    }
    // the cells each row changed
    let words = ((ks + 1) * nm).div_ceil(64);
    let changed = &mut w.changed;
    changed.clear();
    changed.resize((nc + 1) * words, 0);
    for i in 1..=nc {
        let c = order[i - 1];
        let mc = tree_masks[cands[c].node];
        let wt = cands[c].raw as f32 - chance[c];
        let p = prev[i - 1];
        let bits = &mut changed[i * words..(i + 1) * words];
        // a cell of layer k from a cell of layer k - 1 of row p (the row
        // before: its layer k - 1 is still that of the row before, the
        // layers being done downwards)
        for k in (1..=ks).rev() {
            let (lo, hi) = live.split_at_mut(k);
            let (src_live, dst_live) = (&lo[k - 1], &mut hi[0]);
            let (below, above) = cur.split_at_mut(k * nm);
            let (src, dst) = (&below[(k - 1) * nm..], &mut above[..nm]);
            let mut take = |sub: u32, v: f32| {
                if sub & mc != 0 {
                    return;
                }
                let t = (sub | mc) as usize;
                let nv = v + wt;
                let slot = &mut dst[t];
                if nv > *slot {
                    if *slot == neg {
                        dst_live.push(t as u32);
                    }
                    *slot = nv;
                    let cell = k * nm + t;
                    bits[cell / 64] |= 1u64 << (cell % 64);
                }
            };
            if p == i - 1 {
                for &sub in src_live.iter() {
                    take(sub, src[sub as usize]);
                }
            } else {
                for &(sub, v) in &snaps[p][k - 1] {
                    take(sub, v);
                }
            }
        }
        if needed[i] {
            snap(cur, live, &mut snaps[i]);
        }
    }
    let changed_at = |i: usize, cell: usize| changed[i * words + cell / 64] >> (cell % 64) & 1 == 1;
    let mut out = Vec::new();
    for kk in 1..=ks {
        let (mut bm, mut bv) = (usize::MAX, 0.0f32);
        for mask in 0..nm {
            let v = cur[kk * nm + mask];
            if v > bv {
                bv = v;
                bm = mask;
            }
        }
        if bm == usize::MAX {
            continue;
        }
        let mut chosen = Vec::new();
        let (mut i, mut k, mut mask) = (nc, kk, bm);
        while i > 0 && k > 0 {
            if !changed_at(i, k * nm + mask) {
                i -= 1;
                continue;
            }
            let c = order[i - 1];
            chosen.push(c);
            mask ^= tree_masks[cands[c].node] as usize;
            k -= 1;
            i = prev[i - 1];
        }
        out.push((bv as f64, chosen));
    }
    out
}

/// Shared transforms: offer every PU placed with the superposition of a large
/// placement (an anchor) and assemble again, charging these placements as
/// members of one rigid group. A member pays the marginal chance score of a
/// group spanning the whole chain (the slope of the concave chance score at
/// the chain length), not the chance score of an independent body. The
/// candidates are then ranked with the chance score of their actual groups.
fn shared_assemblies(
    ctx: &Ctx,
    p: &AlignParams,
    lnorm: usize,
    placements: &mut Vec<Placement>,
    node_placements: &[Vec<usize>],
    masks: &[u32],
    work: &mut DpWork,
) -> Vec<(f64, Vec<usize>)> {
    let q = &ctx.q.s.ca;
    let tree = &ctx.q.tree;
    let (m, lt) = (q.len(), ctx.t.len());
    let children = tree.nodes[0]
        .children
        .iter()
        .filter_map(|&c| node_placements[c].first());
    let mut anchors: Vec<Transform> = Vec::new();
    for &k in node_placements[0].iter().chain(children) {
        let tr = placements[k].tr;
        if anchors.len() < p.shared_anchors
            && anchors
                .iter()
                .all(|a| msd(q, a, &tr, 0, m - 1) >= ctx.shared * ctx.shared)
        {
            anchors.push(tr);
        }
    }
    let slope = ctx.chance.raw(m, lnorm, lt) - ctx.chance.raw(m - 1, lnorm, lt);
    let mut out = Vec::new();
    for anchor in anchors {
        let first = placements.len();
        for (ni, nd) in tree.nodes.iter().enumerate() {
            let (s, e) = (nd.start, nd.end);
            if let Some(pl) =
                refine_placement(ctx, ni, s, e, anchor, ctx.tca, ctx.tsoa, false, work)
            {
                placements.push(pl);
            }
        }
        let chance: Vec<f32> = placements
            .iter()
            .enumerate()
            .map(|(k, pl)| {
                let s = tree.nodes[pl.node].len();
                let c = if k >= first {
                    slope * s as f64
                } else {
                    ctx.chance.raw(s, lnorm, lt)
                };
                c as f32
            })
            .collect();
        out.extend(assemble(
            placements,
            &chance,
            masks,
            tree.leaves.len(),
            p.max_segments,
            &mut work.asm,
        ));
    }
    out
}

/// One pass: chimera of the bodies in target order, aligned by the gap-free DP
/// (kept for the pair: `DpWork::align_free_kept`, forgotten by `align_in_frame`).
fn chimera_align(ctx: &Ctx, segs: &[Segment], keys: &[f64], work: &mut DpWork) -> Alignment {
    let (order, chim, origin) = chimera_build(ctx, segs, keys);
    // the same chimera comes back (a finalisation starts from the bodies of an alignment it
    // has): its DP is done once for the pair
    let pairs = work.align_free_kept(&chim, ctx.tsoa, ctx.inv_d02s as f32);
    chimera_finish(ctx, segs, order, &chim, &origin, pairs)
}

/// `chimera_align` of several body sets (bodies, keys). With the GPU on, their DPs go to the GPU in
/// one request (the same launch), the rest stays on the CPU: the same alignments. `ICARUS_GPU=check`
/// compares each DP's pairs with the CPU's and keeps the CPU's.
async fn chimera_align_many(
    ctx: &Ctx<'_>,
    sets: &[(&[Segment], &[f64])],
    work: &mut DpWork,
) -> Vec<Alignment> {
    #[cfg(feature = "gpu")]
    if crate::gpu::dp_on() && !sets.is_empty() {
        use crate::gpu;
        use std::sync::atomic::Ordering;
        let built: Vec<_> = sets
            .iter()
            .map(|&(segs, keys)| chimera_build(ctx, segs, keys))
            .collect();
        let td = ctx.tg.gpu_data(ctx.tca);
        let inv = ctx.inv_d02s as f32;
        // the DPs up to `dp_max_cells` to the GPU when it has room (`dp_room`); the others on
        // the CPU meanwhile
        let limit = gpu::dp_max_cells();
        let room = gpu::dp_room(td.key());
        let on_gpu: Vec<bool> = built
            .iter()
            .map(|(_, chim, _)| room && chim.len().saturating_mul(ctx.tca.len()) <= limit)
            .collect();
        let reqs: Vec<gpu::FreeReq> = built
            .iter()
            .zip(&on_gpu)
            .filter(|&(_, &g)| g)
            .map(|((_, chim, _), _)| gpu::FreeReq {
                x: chim
                    .iter()
                    .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
                    .collect(),
                target: td.clone(),
                inv,
            })
            .collect();
        let wait = (!reqs.is_empty()).then(|| gpu::free_dp(reqs));
        let mut cpu_side: Vec<Option<Vec<(u32, u32)>>> = Vec::with_capacity(built.len());
        for ((_, chim, _), &g) in built.iter().zip(&on_gpu) {
            cpu_side.push((!g).then(|| {
                let mut p = Vec::new();
                work.align_free_f(chim, ctx.tsoa, inv, &mut p);
                p
            }));
        }
        let n_cpu = cpu_side.iter().filter(|p| p.is_some()).count();
        gpu::DP_ON_CPU.fetch_add(n_cpu as u64, Ordering::Relaxed);
        let mut from_gpu = match wait {
            Some(w) => w.await.into_iter(),
            None => Vec::new().into_iter(),
        };
        let got: Vec<Vec<(u32, u32)>> = cpu_side
            .into_iter()
            .map(|p| p.unwrap_or_else(|| from_gpu.next().unwrap()))
            .collect();
        let mut out = Vec::with_capacity(sets.len());
        for (((&(segs, _), (order, chim, origin)), pairs), g) in
            sets.iter().zip(built).zip(got).zip(on_gpu)
        {
            let pairs = if gpu::mode() == 2 && g {
                let mut cpu = Vec::new();
                work.align_free_f(&chim, ctx.tsoa, inv, &mut cpu);
                gpu::FREE_CHECKED.fetch_add(1, Ordering::Relaxed);
                if cpu != pairs {
                    gpu::FREE_DIFFER.fetch_add(1, Ordering::Relaxed);
                }
                cpu
            } else {
                pairs
            };
            out.push(chimera_finish(ctx, segs, order, &chim, &origin, pairs));
        }
        return out;
    }
    sets.iter()
        .map(|&(segs, keys)| chimera_align(ctx, segs, keys, work))
        .collect()
}

/// `chimera_align`, its DP on the GPU when the GPU is on.
async fn chimera_align_a(
    ctx: &Ctx<'_>,
    segs: &[Segment],
    keys: &[f64],
    work: &mut DpWork,
) -> Alignment {
    chimera_align_many(ctx, &[(segs, keys)], work)
        .await
        .pop()
        .unwrap()
}

/// The chimera of `chimera_align`: the bodies in key order, their query residues moved by their
/// superpositions, and each chimera residue's origin (query residue, body).
#[allow(clippy::type_complexity)]
fn chimera_build(
    ctx: &Ctx,
    segs: &[Segment],
    keys: &[f64],
) -> (Vec<usize>, Vec<V3>, Vec<(u32, u16)>) {
    let q = &ctx.q.s.ca;
    let mut order: Vec<usize> = (0..segs.len()).collect();
    order.sort_by(|&a, &b| {
        keys[a]
            .partial_cmp(&keys[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut chim: Vec<V3> = Vec::with_capacity(q.len());
    let mut origin: Vec<(u32, u16)> = Vec::with_capacity(q.len());
    for &si in &order {
        let sg = &segs[si];
        for i in sg.qs..=sg.qe {
            chim.push(sg.tr.apply(&q[i]));
            origin.push((i as u32, si as u16));
        }
    }
    (order, chim, origin)
}

/// The end of `chimera_align` from its DP's pairs (chimera index, target index): end trimming,
/// the kernel sum, the pairs in query numbering.
fn chimera_finish(
    ctx: &Ctx,
    segs: &[Segment],
    order: Vec<usize>,
    chim: &[V3],
    origin: &[(u32, u16)],
    mut pairs: Vec<(u32, u32)>,
) -> Alignment {
    let t = ctx.tca;
    if ctx.trim_ends {
        // A local alignment starts and ends on matches: the gap-free DP also
        // pairs residues far apart (each adding little), which would stretch
        // the hit over unmatched flanks. A body's pairs are contiguous in
        // chimera order.
        let mut span = vec![(usize::MAX, 0usize); segs.len()];
        for (k, &(ci, tj)) in pairs.iter().enumerate() {
            if dist2(&chim[ci as usize], &t[tj as usize]) <= ctx.trim_d2 {
                let x = &mut span[origin[ci as usize].1 as usize];
                *x = (x.0.min(k), x.1.max(k));
            }
        }
        pairs = pairs
            .iter()
            .enumerate()
            .filter(|&(k, &(ci, _))| {
                let (lo, hi) = span[origin[ci as usize].1 as usize];
                lo <= k && k <= hi
            })
            .map(|(_, &p)| p)
            .collect();
    }
    let mut raw = 0.0;
    let mut out_pairs = Vec::with_capacity(pairs.len());
    let mut out_seg = Vec::with_capacity(pairs.len());
    for &(ci, tj) in &pairs {
        raw += tm::kernel(dist2(&chim[ci as usize], &t[tj as usize]), ctx.inv_d02);
        out_pairs.push((origin[ci as usize].0, tj));
        out_seg.push(origin[ci as usize].1);
    }
    Alignment {
        segs: segs.to_vec(),
        order,
        pairs: out_pairs,
        pair_seg: out_seg,
        raw,
    }
}

/// Chimera alignment, then re-superpose each body on its own pairs; iterate
/// until the score stops improving. With shared transforms, the bodies of a
/// rigid group share one superposition in every alignment returned (they pay
/// one chance score): the superpositions given only provide the first pairs.
async fn finalize(
    ctx: &Ctx<'_>,
    mut segs: Vec<Segment>,
    mut keys: Vec<f64>,
    work: &mut DpWork,
) -> Alignment {
    if ctx.shared > 0.0 {
        let first = chimera_align_a(ctx, &segs, &keys, work).await;
        fit_bodies(ctx, &mut segs, &first, &mut work.fit);
        keys = segment_keys_from(ctx, &segs, &first);
    }
    let mut best = Alignment::default();
    for iter in 0..FINALIZE_ITERS {
        let aln = chimera_align_a(ctx, &segs, &keys, work).await;
        if aln.raw <= best.raw * (1.0 + 1e-5) + 1e-9 && iter > 0 {
            break;
        }
        best = aln;
        fit_bodies(ctx, &mut segs, &best, &mut work.fit);
        keys = segment_keys_from(ctx, &segs, &best);
    }
    best
}

/// Re-superpose each body on its own pairs of `aln`. With shared transforms,
/// the bodies of a rigid group get one superposition, fitted on their pairs
/// together (that of the group's largest body when they have fewer than
/// three); if that brings groups within the tolerance, they are fitted again
/// as one.
fn fit_bodies(ctx: &Ctx, segs: &mut [Segment], aln: &Alignment, fit: &mut FitWork) {
    let q = &ctx.q.s.ca;
    let t = ctx.tca;
    let mut groups: Vec<usize> = if ctx.shared > 0.0 {
        body_groups(q, segs, ctx.shared)
    } else {
        (0..segs.len()).collect()
    };
    for _ in 0..3 {
        for g in 0..segs.len() {
            let Some(lead) = (0..segs.len())
                .filter(|&s| groups[s] == g)
                .max_by_key(|&s| segs[s].qe - segs[s].qs)
            else {
                continue;
            };
            let sp: Vec<(u32, u32)> = aln
                .pairs
                .iter()
                .zip(&aln.pair_seg)
                .filter(|(_, &s)| groups[s as usize] == g)
                .map(|(p, _)| *p)
                .collect();
            let tr = if sp.len() >= 3 {
                irls(q, t, &sp, segs[lead].tr, ctx.inv_d02, 3, fit).0
            } else {
                segs[lead].tr
            };
            for s in 0..segs.len() {
                if groups[s] == g {
                    segs[s].tr = tr;
                }
            }
        }
        if ctx.shared <= 0.0 {
            break;
        }
        let regrouped = body_groups(q, segs, ctx.shared);
        let n = segs.len();
        if (0..n)
            .all(|a| (0..n).all(|b| (regrouped[a] == regrouped[b]) == (groups[a] == groups[b])))
        {
            break;
        }
        groups = regrouped;
    }
}

/// Shared transforms: merge the bodies of one rigid group that follow each
/// other both in sequence and in the chimera (such a split costs nothing and
/// changes nothing, so it is not reported as a body).
async fn merge_co_moving(ctx: &Ctx<'_>, aln: Alignment, work: &mut DpWork) -> Alignment {
    if ctx.shared <= 0.0 || aln.segs.len() < 2 {
        return aln;
    }
    let groups = body_groups(&ctx.q.s.ca, &aln.segs, ctx.shared);
    let mut rank = vec![0usize; aln.segs.len()];
    for (r, &s) in aln.order.iter().enumerate() {
        rank[s] = r;
    }
    let mut by_start: Vec<usize> = (0..aln.segs.len()).collect();
    by_start.sort_by_key(|&s| aln.segs[s].qs);
    let mut segs: Vec<Segment> = Vec::new();
    let mut keys: Vec<f64> = Vec::new();
    let mut prev: Option<usize> = None;
    for &s in &by_start {
        match (prev, segs.last_mut()) {
            (Some(p), Some(last))
                if groups[p] == groups[s]
                    && rank[s] == rank[p] + 1
                    && aln.segs[p].qe + 1 == aln.segs[s].qs =>
            {
                last.qe = aln.segs[s].qe;
            }
            _ => {
                segs.push(aln.segs[s].clone());
                keys.push(rank[s] as f64);
            }
        }
        prev = Some(s);
    }
    if segs.len() == aln.segs.len() {
        return aln;
    }
    let merged = chimera_align_a(ctx, &segs, &keys, work).await;
    if merged.raw >= aln.raw - 1e-9 {
        merged
    } else {
        aln
    }
}

/// Move the boundary between bodies that are consecutive in sequence when the
/// residues next to the hinge fit their aligned partners better with the
/// neighbouring body's superposition; confirmed by a full chimera alignment.
async fn refine_hinges(ctx: &Ctx<'_>, aln: Alignment, work: &mut DpWork) -> Alignment {
    const DMAX: usize = 12;
    const MIN_LEN: usize = 8;
    let q = &ctx.q.s.ca;
    let t = ctx.tca;
    if aln.segs.len() < 2 {
        return aln;
    }
    let mut partner = vec![u32::MAX; q.len()];
    for &(i, j) in &aln.pairs {
        partner[i as usize] = j;
    }
    let k = |tr: &Transform, i: usize| -> f64 {
        let j = partner[i];
        if j == u32::MAX {
            0.0
        } else {
            tm::kernel(dist2(&tr.apply(&q[i]), &t[j as usize]), ctx.inv_d02)
        }
    };
    let mut segs = aln.segs.clone();
    let mut by_start: Vec<usize> = (0..segs.len()).collect();
    by_start.sort_by_key(|&s| segs[s].qs);
    let mut changed = false;
    for w in by_start.windows(2) {
        let (a, b) = (w[0], w[1]);
        if segs[a].qe + 1 != segs[b].qs {
            continue;
        }
        let (ta, tb) = (segs[a].tr, segs[b].tr);
        let mut best = (0.3f64, 0isize);
        // shift > 0: residues move from b to a; shift < 0: from a to b
        let mut gain = 0.0;
        for d in 1..=DMAX {
            let i = segs[b].qs + d - 1;
            if segs[b].qe + 1 < segs[b].qs + d + MIN_LEN {
                break;
            }
            gain += k(&ta, i) - k(&tb, i);
            if gain > best.0 {
                best = (gain, d as isize);
            }
        }
        gain = 0.0;
        for d in 1..=DMAX {
            if segs[a].qe + 1 < segs[a].qs + d + MIN_LEN {
                break;
            }
            let i = segs[a].qe + 1 - d;
            gain += k(&tb, i) - k(&ta, i);
            if gain > best.0 {
                best = (gain, -(d as isize));
            }
        }
        if best.1 != 0 {
            let nb = (segs[b].qs as isize + best.1) as usize;
            segs[a].qe = nb - 1;
            segs[b].qs = nb;
            changed = true;
        }
    }
    if !changed {
        return aln;
    }
    let keys = segment_keys_from(ctx, &segs, &aln);
    let trial = chimera_align_a(ctx, &segs, &keys, work).await;
    if trial.raw > aln.raw {
        trial
    } else {
        aln
    }
}

/// Local coverage: move the outer edges of the bodies (next to residues
/// outside every body, or to a chain end) when that pays the marginal chance
/// score, since Protein Unit boundaries are approximate. An edge takes in up
/// to `DMAX` free residues that fit the body's superposition (kernel to the
/// nearest target residue), or gives up edge residues that fit their partner
/// less than they cost. `marginal(s)` is the cost of the residue that brings a
/// rigid group from `s` to `s + 1` residues. Confirmed by a chimera alignment:
/// the change is kept only if the objective improves.
async fn refine_edges(
    ctx: &Ctx<'_>,
    aln: Alignment,
    marginal: &dyn Fn(usize) -> f64,
    obj: &dyn Fn(&Alignment) -> f64,
    work: &mut DpWork,
) -> Alignment {
    const DMAX: usize = 12;
    const MIN_LEN: usize = 8;
    let q = &ctx.q.s.ca;
    let t = ctx.tca;
    let m = q.len();
    if aln.segs.is_empty() {
        return aln;
    }
    // kernel of every body residue with its partner
    let mut own = vec![0.0f64; m];
    for (k, &(i, j)) in aln.pairs.iter().enumerate() {
        let tr = &aln.segs[aln.pair_seg[k] as usize].tr;
        own[i as usize] = tm::kernel(
            dist2(&tr.apply(&q[i as usize]), &t[j as usize]),
            ctx.inv_d02,
        );
    }
    // a free residue under a superposition: kernel to its nearest target residue
    let free_kernel = |tr: &Transform, i: usize| -> f64 {
        let x = tr.apply(&q[i]);
        let (d, j) = ctx.grid.lookup(&x);
        if d == FAR {
            0.0
        } else {
            tm::kernel(dist2(&x, &t[j as usize]), ctx.inv_d02)
        }
    };
    let groups: Vec<usize> = if ctx.shared > 0.0 {
        body_groups(q, &aln.segs, ctx.shared)
    } else {
        (0..aln.segs.len()).collect()
    };
    let mut segs = aln.segs.clone();
    let mut gsize = vec![0usize; segs.len()];
    let mut covered = vec![false; m];
    for (s, &g) in segs.iter().zip(&groups) {
        gsize[g] += s.qe + 1 - s.qs;
        covered[s.qs..=s.qe].fill(true);
    }
    let mut by_start: Vec<usize> = (0..segs.len()).collect();
    by_start.sort_by_key(|&s| segs[s].qs);
    let mut changed = false;
    for &b in &by_start {
        for left in [true, false] {
            let (qs, qe, tr, g) = (segs[b].qs, segs[b].qe, segs[b].tr, groups[b]);
            // the residue beyond the edge; another body there makes it a hinge
            let beyond = if left {
                qs.checked_sub(1)
            } else {
                Some(qe + 1).filter(|&i| i < m)
            };
            if beyond.is_some_and(|i| covered[i]) {
                continue;
            }
            let size = gsize[g];
            // (net gain, shift): shift > 0 takes in residues, < 0 gives them up
            let mut best = (0.0f64, 0isize);
            let mut gain = 0.0;
            for d in 1..=DMAX {
                let i = if left {
                    qs.checked_sub(d)
                } else {
                    Some(qe + d)
                };
                let Some(i) = i.filter(|&i| i < m && !covered[i]) else {
                    break;
                };
                gain += free_kernel(&tr, i) - marginal(size + d - 1);
                if gain > best.0 {
                    best = (gain, d as isize);
                }
            }
            let mut saving = 0.0;
            for d in 1..=DMAX {
                if qe + 1 - qs < d + MIN_LEN {
                    break;
                }
                let i = if left { qs + d - 1 } else { qe + 1 - d };
                saving += marginal(size - d) - own[i];
                if saving > best.0 {
                    best = (saving, -(d as isize));
                }
            }
            let d = best.1.unsigned_abs();
            match (best.1.signum(), left) {
                (1, true) => {
                    segs[b].qs = qs - d;
                    covered[qs - d..qs].fill(true);
                    gsize[g] += d;
                }
                (1, false) => {
                    segs[b].qe = qe + d;
                    covered[qe + 1..=qe + d].fill(true);
                    gsize[g] += d;
                }
                (-1, true) => {
                    segs[b].qs = qs + d;
                    covered[qs..qs + d].fill(false);
                    gsize[g] -= d;
                }
                (-1, false) => {
                    segs[b].qe = qe - d;
                    covered[qe + 1 - d..=qe].fill(false);
                    gsize[g] -= d;
                }
                _ => continue,
            }
            changed = true;
        }
    }
    if !changed {
        return aln;
    }
    let keys = segment_keys_from(ctx, &segs, &aln);
    let trial = if ctx.shared > 0.0 {
        finalize(ctx, segs, keys, work).await
    } else {
        chimera_align_a(ctx, &segs, &keys, work).await
    };
    if obj(&trial) > obj(&aln) + 1e-9 {
        trial
    } else {
        aln
    }
}

/// Chance model of a body: the median kernel sum (d0 of `lnorm`) that the
/// best placement of an `s`-residue body reaches on an unrelated protein of
/// `lt` residues, `s * exp(c0 + a ln s + b ln lnorm + c ln lt)` (per-residue
/// score ~ s^a): a quantile regression on the bodies of all candidate
/// solutions of unrelated pairs.
#[derive(Debug, Clone, Copy)]
struct Chance {
    c0: f64,
    a: f64,
    b: f64,
    c: f64,
}

/// Global mode (also gloloc and locglo, which share its search): 3,000 SCOP40
/// pairs from different folds.
const CHANCE_GLOBAL: Chance = Chance {
    c0: -1.581,
    a: -0.541,
    b: 0.222,
    c: 0.322,
};

/// Local mode: the kernel scale is fixed, so the `lnorm` term is in `c0`; fitted on 7,000
/// decoy domain/chain and chain/chain pairs of the consensus SCOPe/CATH/ECOD set.
const CHANCE_LOCAL: Chance = Chance {
    c0: 0.0713,
    a: -0.5433,
    b: 0.0,
    c: 0.2055,
};

impl Chance {
    fn raw(&self, s: usize, lnorm: usize, lt: usize) -> f64 {
        let s = s.max(1) as f64;
        let per = (self.c0
            + self.a * s.ln()
            + self.b * (lnorm.max(1) as f64).ln()
            + self.c * (lt.max(1) as f64).ln())
        .exp()
        .min(0.95);
        s * per
    }
}

/// Kernel sum of each body's aligned pairs.
fn body_raws(aln: &Alignment, q: &[V3], t: &[V3], inv_d02: f64) -> Vec<f64> {
    let mut per = vec![0.0; aln.segs.len()];
    for (k, &(i, j)) in aln.pairs.iter().enumerate() {
        let b = aln.pair_seg[k] as usize;
        per[b] += tm::kernel(
            dist2(&aln.segs[b].tr.apply(&q[i as usize]), &t[j as usize]),
            inv_d02,
        );
    }
    per
}

/// Mean squared displacement (Å²) of query residues lo..=hi between two
/// superpositions.
fn msd(q: &[V3], a: &Transform, b: &Transform, lo: usize, hi: usize) -> f64 {
    let sum: f64 = q[lo..=hi]
        .iter()
        .map(|x| dist2(&a.apply(x), &b.apply(x)))
        .sum();
    sum / (hi + 1 - lo) as f64
}

/// Rigid groups of a solution (shared transforms): two bodies are one group
/// when their residues move by less than `tol` Å RMS between the two
/// superpositions. Returns a group label (a body index) for every body.
fn body_groups(q: &[V3], segs: &[Segment], tol: f64) -> Vec<usize> {
    fn root(g: &mut [usize], mut a: usize) -> usize {
        while g[a] != a {
            g[a] = g[g[a]];
            a = g[a];
        }
        a
    }
    let mut g: Vec<usize> = (0..segs.len()).collect();
    for a in 0..segs.len() {
        for b in a + 1..segs.len() {
            let (x, y) = (&segs[a], &segs[b]);
            let (na, nb) = ((x.qe + 1 - x.qs) as f64, (y.qe + 1 - y.qs) as f64);
            let d2 = (msd(q, &x.tr, &y.tr, x.qs, x.qe) * na
                + msd(q, &x.tr, &y.tr, y.qs, y.qe) * nb)
                / (na + nb);
            if d2 < tol * tol {
                let (ra, rb) = (root(&mut g, a), root(&mut g, b));
                g[ra] = rb;
            }
        }
    }
    (0..segs.len()).map(|a| root(&mut g, a)).collect()
}

/// Chance score of a solution with shared transforms: one chance score per
/// rigid group, for the group's combined size.
fn grouped_chance(
    chance: &Chance,
    q: &[V3],
    segs: &[Segment],
    tol: f64,
    lnorm: usize,
    lt: usize,
) -> f64 {
    let groups = body_groups(q, segs, tol);
    let mut size = vec![0usize; segs.len()];
    for (s, &g) in segs.iter().zip(&groups) {
        size[g] += s.qe + 1 - s.qs;
    }
    size.iter()
        .filter(|&&s| s > 0)
        .map(|&s| chance.raw(s, lnorm, lt))
        .sum()
}

/// Chance score of the bodies of `aln` (a peeled chain of coordinates `q`
/// on a chain of `lt` residues): what the solution pays for its
/// superpositions with the default shared transforms
/// (one chance score per rigid group).
pub fn chance_cost(aln: &Alignment, q: &[V3], lnorm: usize, lt: usize, mode: Mode) -> f64 {
    let chance = if mode == Mode::Local {
        CHANCE_LOCAL
    } else {
        CHANCE_GLOBAL
    };
    grouped_chance(&chance, q, &aln.segs, SHARED_BODIES, lnorm, lt)
}

/// Chance score of one rigid group of `size` residues on a structure of `lt`
/// residues (kernel scale: d0 of `lnorm`), with the model of the mode: what a
/// solution pays for each of its rigid groups (`chance_cost`). The alignment
/// of complexes (`multimer`) charges its rigid groups of chains with it.
pub fn chance_of(size: usize, lnorm: usize, lt: usize, mode: Mode) -> f64 {
    let chance = if mode == Mode::Local {
        CHANCE_LOCAL
    } else {
        CHANCE_GLOBAL
    };
    chance.raw(size, lnorm, lt)
}

/// Chance score of a solution: one per rigid group with shared transforms
/// (`tol` > 0), otherwise one per body.
fn solution_chance(
    chance: &Chance,
    q: &[V3],
    segs: &[Segment],
    tol: f64,
    lnorm: usize,
    lt: usize,
) -> f64 {
    if tol > 0.0 {
        grouped_chance(chance, q, segs, tol, lnorm, lt)
    } else {
        segs.iter()
            .map(|s| chance.raw(s.qe + 1 - s.qs, lnorm, lt))
            .sum()
    }
}

/// Chain connectivity rule of the connected score (also used by the findings).
/// Junction test between consecutive bodies: the last well-aligned residue of
/// the first body and the first of the next one (sequence separation `sep`,
/// counting residues missing from the loaded chain, see
/// `Structure::sequence_separation`) must map to target positions compatible
/// with a connected chain.
pub fn junction_ok(d: f64, sep: usize) -> bool {
    d <= junction_limit(sep)
}

/// Distance allowance of the junction compatibility heuristic (Å).
pub fn junction_limit(sep: usize) -> f64 {
    (6.0 + 1.5 * (sep.max(1) - 1) as f64).min(25.0)
}

/// Raw kernel sum (with `inv_d02`) of the best run of sequence-consecutive
/// bodies whose junctions preserve chain connectivity, and the indices of its
/// bodies in sequence order.
/// Genuine flexibility (hinges, and also circular permutations, whose new
/// termini are spatially adjacent) keeps chains connected, whereas bodies
/// scattered over unrelated structures do not.
pub fn connected_run(aln: &Alignment, q: &Structure, t: &[V3], inv_d02: f64) -> (f64, Vec<usize>) {
    let nb = aln.segs.len();
    let mut raw = vec![0.0; nb];
    let mut first: Vec<Option<(u32, u32)>> = vec![None; nb];
    let mut last: Vec<Option<(u32, u32)>> = vec![None; nb];
    for (k, &(i, j)) in aln.pairs.iter().enumerate() {
        let b = aln.pair_seg[k] as usize;
        let d2 = dist2(&aln.segs[b].tr.apply(&q.ca[i as usize]), &t[j as usize]);
        raw[b] += tm::kernel(d2, inv_d02);
        if d2 <= 25.0 {
            if first[b].is_none_or(|(fi, _)| i < fi) {
                first[b] = Some((i, j));
            }
            if last[b].is_none_or(|(li, _)| i > li) {
                last[b] = Some((i, j));
            }
        }
    }
    let mut by_start: Vec<usize> = (0..nb).collect();
    by_start.sort_by_key(|&b| aln.segs[b].qs);
    let (mut best, mut best_segs) = (0.0f64, Vec::new());
    let (mut cur, mut cur_segs) = (0.0f64, Vec::new());
    let mut prev_anchor: Option<(u32, u32)> = None;
    for &b in &by_start {
        if first[b].is_none() {
            // An unaligned insertion body (n_core == 0) does not sever connectivity
            // between the flanking core-bearing bodies; still allow it as a standalone
            // fallback if no body in the alignment has core pairs.
            if raw[b] > best {
                best = raw[b];
                best_segs = vec![b];
            }
            continue;
        }
        let connected = match (prev_anchor, first[b]) {
            (Some((ai, aj)), Some((bi, bj))) if bi > ai => {
                let d = dist2(&t[aj as usize], &t[bj as usize]).sqrt();
                junction_ok(d, q.sequence_separation(ai as usize, bi as usize))
            }
            _ => false,
        };
        if connected {
            cur += raw[b];
            cur_segs.push(b);
        } else {
            cur = raw[b];
            cur_segs.clear();
            cur_segs.push(b);
        }
        prev_anchor = last[b];
        if cur > best {
            best = cur;
            best_segs.clone_from(&cur_segs);
        }
    }
    (best, best_segs)
}

/// Median target position of the well-superposed pairs of each segment
/// (segments without pairs keep their rank in the current order).
fn segment_keys_from(ctx: &Ctx, segs: &[Segment], aln: &Alignment) -> Vec<f64> {
    let q = &ctx.q.s.ca;
    let t = ctx.tca;
    let mut keys = vec![0.0; segs.len()];
    for (rank, &si) in aln.order.iter().enumerate() {
        let tr = &segs[si].tr;
        let mut js: Vec<u32> = aln
            .pairs
            .iter()
            .zip(&aln.pair_seg)
            .filter(|(&(i, j), &sg)| {
                sg as usize == si && dist2(&tr.apply(&q[i as usize]), &t[j as usize]) < 25.0
            })
            .map(|(&(_, j), _)| j)
            .collect();
        keys[si] = if js.is_empty() {
            let own: Vec<u32> = aln
                .pairs
                .iter()
                .zip(&aln.pair_seg)
                .filter(|(_, &sg)| sg as usize == si)
                .map(|(&(_, j), _)| j)
                .collect();
            if own.is_empty() {
                rank as f64 * t.len() as f64 / segs.len().max(1) as f64
            } else {
                own[own.len() / 2] as f64
            }
        } else {
            js.sort_unstable();
            js[js.len() / 2] as f64
        };
    }
    keys
}

/// Try to move body `b` to a better place among the target residues not used
/// by the other bodies. Returns the re-aligned solution if it scores higher.
async fn refit_body(
    ctx: &Ctx<'_>,
    aln: &Alignment,
    b: usize,
    cands_all: &[(usize, Transform)],
    work: &mut DpWork,
) -> Option<Alignment> {
    let q = &ctx.q.s.ca;
    let t = ctx.tca;
    let (qs, qe) = (aln.segs[b].qs, aln.segs[b].qe);
    let mut occ = vec![false; t.len()];
    let mut own_raw = 0.0;
    for (k, &(i, j)) in aln.pairs.iter().enumerate() {
        let sg = aln.pair_seg[k] as usize;
        let d2 = dist2(&aln.segs[sg].tr.apply(&q[i as usize]), &t[j as usize]);
        if sg == b {
            own_raw += tm::kernel(d2, ctx.inv_d02);
        } else if d2 < 36.0 {
            occ[j as usize] = true;
        }
    }
    let tree = &ctx.q.tree;
    let overlaps = |node: usize| -> bool {
        let (s, e) = (tree.nodes[node].start, tree.nodes[node].end);
        let lo = s.max(qs);
        let hi = e.min(qe);
        hi >= lo && 2 * (hi - lo + 1) >= (e - s + 1).min(qe - qs + 1)
    };
    // polish all candidate transforms of overlapping PUs on the free target
    let mid = (qs + qe) / 2;
    let mut polished: Vec<(f32, Transform)> = cands_all
        .iter()
        .filter(|(node, _)| overlaps(*node))
        .map(|(_, tr)| quick_refine(ctx, qs, qe, *tr, Some(&occ)))
        .collect();
    polished.sort_by(|a, b| cmp_desc(a.0 as f64, b.0 as f64));
    let far = [1.0e4, 1.0e4, 1.0e4];
    let tmask: Vec<V3> = t
        .iter()
        .zip(&occ)
        .map(|(p, &o)| if o { far } else { *p })
        .collect();
    let tmask_soa = SoA::new(&tmask);
    let mut sigs: Vec<[V3; 3]> = vec![];
    let mut best: Option<Placement> = None;
    for (_, tr) in polished {
        if sigs.len() >= REFIT_CANDIDATES {
            break;
        }
        let sig = [tr.apply(&q[qs]), tr.apply(&q[mid]), tr.apply(&q[qe])];
        if sigs
            .iter()
            .any(|o| (0..3).all(|k| dist2(&o[k], &sig[k]) < 16.0))
        {
            continue;
        }
        sigs.push(sig);
        if let Some(pl) = refine_placement(ctx, 0, qs, qe, tr, &tmask, &tmask_soa, true, work) {
            if best.as_ref().is_none_or(|bp| pl.raw > bp.raw) {
                best = Some(pl);
            }
        }
    }
    let best = best?;
    if best.raw <= own_raw + 0.5 {
        return None;
    }
    let mut keys = segment_keys_from(ctx, &aln.segs, aln);
    keys[b] = (best.ta as f64 + best.tb as f64) / 2.0;
    let mut segs = aln.segs.clone();
    segs[b].tr = best.tr;
    let trial = chimera_align_a(ctx, &segs, &keys, work).await;
    (trial.raw > aln.raw + 1e-6).then_some(trial)
}

/// Result of one direction (one protein peeled): the flexible and rigid
/// solutions, the best connected run, and the objectives (kernel sum minus
/// chance scores) of the flexible and rigid solutions.
#[derive(Clone)]
struct Directional {
    flex: Alignment,
    rigid: Alignment,
    conn: ConnRun,
    flex_obj: f64,
    rigid_obj: f64,
    /// The rigid solution was returned early (`AlignParams::rigid_exit`).
    exited: bool,
}

/// `refine_placement` of every candidate on the GPU (feature `gpu`), in order; with
/// `ICARUS_GPU=check` the CPU's placements, after a comparison with the GPU's.
#[cfg(feature = "gpu")]
async fn refine_on_gpu(
    ctx: &Ctx<'_>,
    ni: usize,
    s: usize,
    e: usize,
    trs: &[Transform],
    work: &mut DpWork,
) -> Vec<Placement> {
    refine_on_gpu_many(ctx, &[(ni, s, e, trs.to_vec())], work)
        .await
        .pop()
        .unwrap()
}

/// `refine_on_gpu` of several units (node, s, e, candidates) in one request to the GPU thread.
#[cfg(feature = "gpu")]
async fn refine_on_gpu_many(
    ctx: &Ctx<'_>,
    units: &[(usize, usize, usize, Vec<Transform>)],
    work: &mut DpWork,
) -> Vec<Vec<Placement>> {
    use crate::gpu;
    use std::sync::atomic::Ordering;
    if gpu::busy() {
        // the GPU has enough waiting: these on the CPU (the same placements)
        let n: usize = units.iter().map(|u| u.3.len()).sum();
        gpu::ON_CPU.fetch_add(n as u64, Ordering::Relaxed);
        return units
            .iter()
            .map(|(ni, s, e, trs)| {
                trs.iter()
                    .filter_map(|tr| {
                        refine_placement(ctx, *ni, *s, *e, *tr, ctx.tca, ctx.tsoa, true, work)
                    })
                    .collect()
            })
            .collect();
    }
    let td = ctx.tg.gpu_data(ctx.tca);
    let mut reqs = Vec::new();
    let mut firsts: Vec<Vec<FirstWindow>> = Vec::new();
    for (_, s, e, trs) in units {
        let (s, e) = (*s, *e);
        let req = gpu::Request {
            s0: s,
            q: ctx.q.s.ca[s..=e].to_vec(),
            target: td.clone(),
            inv_d02: ctx.inv_d02,
            inv_d02s: ctx.inv_d02s,
            iters: ctx.refine_iters,
            cands: trs
                .iter()
                .map(|tr| gpu::CandIn {
                    s,
                    e,
                    tr0: *tr,
                    fit: true,
                    first: first_window(ctx, s, e, tr, ctx.tca.len(), &mut work.near),
                })
                .collect(),
        };
        firsts.push(if gpu::mode() == 2 {
            req.cands.iter().map(|c| c.first.clone()).collect()
        } else {
            Vec::new()
        });
        reqs.push(req);
    }
    let all = gpu::refine_many(reqs).await;
    let mut out = Vec::with_capacity(units.len());
    for (((ni, s, e, trs), got), firsts) in units.iter().zip(all).zip(firsts) {
        let (ni, s, e) = (*ni, *s, *e);
        let got = if gpu::mode() == 2 {
            let cpu: Vec<gpu::CandOut> = trs
                .iter()
                .zip(&firsts)
                .map(|(tr, f)| {
                    refine_from(
                        &ctx.q.s.ca,
                        s,
                        e,
                        *tr,
                        f,
                        ctx.tca,
                        ctx.tsoa,
                        ctx.inv_d02,
                        ctx.inv_d02s,
                        ctx.refine_iters,
                        true,
                        work,
                    )
                })
                .collect();
            let bad = cpu
                .iter()
                .zip(&got)
                .filter(|(a, b)| !gpu::same(a, b))
                .count();
            gpu::CHECKED.fetch_add(cpu.len() as u64, Ordering::Relaxed);
            gpu::DIFFER.fetch_add(bad as u64, Ordering::Relaxed);
            cpu
        } else {
            got
        };
        out.push(
            got.into_iter()
                .flatten()
                .map(|(tr, raw, ta, tb)| Placement {
                    node: ni,
                    tr,
                    raw,
                    ta,
                    tb,
                })
                .collect(),
        );
    }
    out
}

/// The candidates `refine_candidates` keeps before refining them (the first `limit` that differ).
#[cfg(feature = "gpu")]
fn select_candidates(
    ctx: &Ctx,
    s: usize,
    e: usize,
    cands: &[Transform],
    limit: usize,
) -> Vec<Transform> {
    let q = &ctx.q.s.ca;
    let mid = (s + e) / 2;
    let mut sigs: Vec<[V3; 3]> = Vec::new();
    let mut out = Vec::new();
    for &tr in cands {
        if sigs.len() >= limit {
            break;
        }
        let sig = [tr.apply(&q[s]), tr.apply(&q[mid]), tr.apply(&q[e])];
        if sigs
            .iter()
            .any(|o| (0..3).all(|k| dist2(&o[k], &sig[k]) < SAME_CANDIDATE_D2))
        {
            continue;
        }
        sigs.push(sig);
        out.push(tr);
    }
    out
}

/// The refined placements of a unit, best first, without those that converged to the same one.
#[cfg(feature = "gpu")]
fn distinct_placements(
    ctx: &Ctx,
    s: usize,
    e: usize,
    mut node_best: Vec<Placement>,
) -> Vec<Placement> {
    let q = &ctx.q.s.ca;
    let mid = (s + e) / 2;
    node_best.sort_by(|a, b| cmp_desc(a.raw, b.raw));
    let mut kept: Vec<Placement> = Vec::new();
    for pl in node_best {
        let dup = kept.iter().any(|k| {
            dist2(&k.tr.apply(&q[mid]), &pl.tr.apply(&q[mid])) < 4.0
                && k.tr.rotation_angle_to(&pl.tr) < 0.2
        });
        if !dup {
            kept.push(pl);
        }
    }
    kept
}

/// Step 3 of `align_in_frame` for every unit but the whole chain (done before), on the GPU: the
/// units of one tree level in one request (each needs only its parent's placements), then the
/// placements and candidate pool written in the order of the units, as the loop over units does.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
async fn refine_levels_gpu(
    ctx: &Ctx<'_>,
    limits: &[usize],
    seeds: &dyn Fn(usize) -> Vec<Transform>,
    placements: &mut Vec<Placement>,
    node_placements: &mut [Vec<usize>],
    refit_pool: &mut Vec<(usize, Transform)>,
    work: &mut DpWork,
) {
    let nodes = &ctx.q.tree.nodes;
    let nn = nodes.len();
    // level: the root 0, a unit one more than its parent
    let mut level = vec![0usize; nn];
    for ni in 1..nn {
        level[ni] = nodes[ni].parent.map_or(0, |p| level[p] + 1);
    }
    let top_level = level.iter().copied().max().unwrap_or(0);
    // per unit: the transforms refined (pool) and the placements kept after pruning
    let mut tried: Vec<Vec<Transform>> = vec![Vec::new(); nn];
    let mut kept: Vec<Vec<Placement>> = vec![Vec::new(); nn];
    kept[0] = node_placements[0]
        .iter()
        .map(|&k| placements[k].clone())
        .collect();
    for lv in 1..=top_level {
        let ids: Vec<usize> = (1..nn).filter(|&ni| level[ni] == lv).collect();
        let mut jobs: Vec<(usize, usize, usize, Vec<Transform>)> = Vec::new();
        for &ni in &ids {
            let nd = &nodes[ni];
            let mut cands: Vec<Transform> = Vec::new();
            if let Some(par) = nd.parent {
                cands.extend(kept[par].iter().take(2).map(|pl| pl.tr));
            }
            let n_inherited = cands.len();
            cands.extend(seeds(ni));
            let acc = select_candidates(ctx, nd.start, nd.end, &cands, limits[ni] + n_inherited);
            jobs.push((ni, nd.start, nd.end, acc));
        }
        let got = refine_on_gpu_many(ctx, &jobs, work).await;
        for ((ni, s, e, acc), best) in jobs.into_iter().zip(got) {
            let k = distinct_placements(ctx, s, e, best);
            let best_raw = k.first().map_or(0.0, |p| p.raw);
            kept[ni] = k
                .into_iter()
                .filter(|pl| pl.raw >= PRUNE_FRACTION * best_raw)
                .collect();
            tried[ni] = acc;
        }
    }
    for ni in 1..nn {
        refit_pool.extend(tried[ni].iter().map(|&tr| (ni, tr)));
        for pl in std::mem::take(&mut kept[ni]) {
            node_placements[ni].push(placements.len());
            placements.push(pl);
        }
    }
}

/// Refine the first `limit` distinct candidate superpositions of Protein Unit
/// `ni` (residues s..=e); every candidate tried joins `pool`. Returns the
/// placements, best first, without those that converged to the same place.
async fn refine_candidates(
    ctx: &Ctx<'_>,
    ni: usize,
    s: usize,
    e: usize,
    cands: &[Transform],
    limit: usize,
    pool: &mut Vec<(usize, Transform)>,
    work: &mut DpWork,
) -> Vec<Placement> {
    let q = &ctx.q.s.ca;
    let mid = (s + e) / 2;
    let mut sigs: Vec<[V3; 3]> = Vec::new();
    let mut node_best: Vec<Placement> = Vec::new();
    #[cfg(feature = "gpu")]
    let mut accepted: Vec<Transform> = Vec::new();
    for &tr in cands {
        if sigs.len() >= limit {
            break;
        }
        let sig = [tr.apply(&q[s]), tr.apply(&q[mid]), tr.apply(&q[e])];
        if sigs
            .iter()
            .any(|o| (0..3).all(|k| dist2(&o[k], &sig[k]) < SAME_CANDIDATE_D2))
        {
            continue;
        }
        sigs.push(sig);
        pool.push((ni, tr));
        #[cfg(feature = "gpu")]
        if crate::gpu::refine_on() {
            accepted.push(tr);
            continue;
        }
        if let Some(pl) = refine_placement(ctx, ni, s, e, tr, ctx.tca, ctx.tsoa, true, work) {
            node_best.push(pl);
        }
    }
    #[cfg(feature = "gpu")]
    if !accepted.is_empty() {
        node_best = refine_on_gpu(ctx, ni, s, e, &accepted, work).await;
    }
    // drop duplicates that converged to the same placement
    node_best.sort_by(|a, b| cmp_desc(a.raw, b.raw));
    let mut kept: Vec<Placement> = Vec::new();
    for pl in node_best {
        let dup = kept.iter().any(|k| {
            dist2(&k.tr.apply(&q[mid]), &pl.tr.apply(&q[mid])) < 4.0
                && k.tr.rotation_angle_to(&pl.tr) < 0.2
        });
        if !dup {
            kept.push(pl);
        }
    }
    kept
}

/// Early exit before the seeds are scored (`AlignParams::rigid_exit`): the
/// rigid solution refined from the `QUICK_SEEDS` longest blocks, when it
/// reaches `exit_sure`.
async fn quick_rigid(
    ctx: &Ctx<'_>,
    lnorm: usize,
    p: &AlignParams,
    blocks: &[Block],
    work: &mut DpWork,
) -> Option<Alignment> {
    let (q, t) = (&ctx.q.s.ca, ctx.tca);
    let m = q.len();
    let need = p.exit_sure * lnorm.max(1) as f64;
    let mut longest: Vec<usize> = (0..blocks.len()).collect();
    longest.sort_by_key(|&k| (std::cmp::Reverse(blocks[k].len), k));
    longest.truncate(QUICK_SEEDS);
    let mut dists = Vec::new();
    let mut scored: Vec<(f32, Transform)> = longest
        .iter()
        .map(|&k| {
            let tr = block_transform(q, t, &blocks[k]);
            (whole_score(ctx, &tr, &mut dists), tr)
        })
        .collect();
    scored.sort_by(|a, b| cmp_desc(a.0 as f64, b.0 as f64));
    if scored.first()?.0 < (QUICK_SEED_SCORE * lnorm.max(1) as f64) as f32 {
        return None;
    }
    let cands: Vec<Transform> = scored.iter().map(|x| x.1).collect();
    let mut pool = Vec::new();
    let kept = refine_candidates(ctx, 0, 0, m - 1, &cands, QUICK_CANDIDATES, &mut pool, work).await;
    let pl = kept.first()?;
    if pl.raw < QUICK_MARGIN * need {
        return None;
    }
    let seg = Segment {
        qs: 0,
        qe: m - 1,
        tr: pl.tr,
    };
    let rigid = finalize(ctx, vec![seg], vec![pl.ta as f64], work).await;
    (rigid.raw >= need).then_some(rigid)
}

/// `ICARUS_GPU=check` (feature `gpu`).
fn crate_gpu_check() -> bool {
    #[cfg(feature = "gpu")]
    return crate::gpu::mode() == 2;
    #[cfg(not(feature = "gpu"))]
    false
}

/// A unit score of the GPU against the CPU's, counted (feature `gpu`).
#[allow(unused_variables)]
fn gpu_score_checked(gpu: f32, cpu: f32) {
    #[cfg(feature = "gpu")]
    {
        use std::sync::atomic::Ordering;
        crate::gpu::SCORES_CHECKED.fetch_add(1, Ordering::Relaxed);
        if gpu.to_bits() != cpu.to_bits() {
            crate::gpu::SCORES_DIFFER.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Grid scores of the query moved by `tr`, as prefix sums over its residues
/// (`prefix[i]`: the residues before `i`): the kernel of the nearest target
/// residue, counted every `stride` residues (each standing for `stride`).
fn grid_prefix(ctx: &Ctx, tr: &Transform, stride: usize, prefix: &mut [f32], dists: &mut Vec<u8>) {
    let weight = stride as f32;
    ctx.grid.moved_dists(tr, &ctx.q.s.ca, stride, dists);
    let (mut acc, mut next, mut t) = (0f32, 0usize, 0usize);
    for (i, p) in prefix[1..=ctx.q.s.ca.len()].iter_mut().enumerate() {
        if i == next {
            acc += ctx.lut.v[dists[t] as usize] * weight;
            t += 1;
            next += stride;
        }
        *p = acc;
    }
}

/// Grid score of the whole query moved by `tr`: the kernel of the nearest
/// target residue of every residue, added in order.
fn whole_score(ctx: &Ctx, tr: &Transform, dists: &mut Vec<u8>) -> f32 {
    ctx.grid.moved_dists(tr, &ctx.q.s.ca, 1, dists);
    dists.iter().map(|&d| ctx.lut.v[d as usize]).sum()
}

/// Screen of the Protein Units against the rigid superposition `tr` of the
/// whole chain (`AlignParams::exit_screen`): for every unit, how much more
/// its best seed scores on its residues than `tr` does, as a share of what
/// splitting the unit off costs (the chance scores of the two groups minus
/// that of the whole chain). `top`: the best seeds of every unit by grid
/// score, counted every `stride` residues; the whole chain gets 0.
fn pu_screen(
    ctx: &Ctx,
    lnorm: usize,
    tr: &Transform,
    top: &[Vec<(f32, u32)>],
    stride: usize,
) -> Vec<f64> {
    let (m, lt) = (ctx.q.len(), ctx.t.len());
    // grid score of every residue range under the rigid superposition, as
    // the seeds were scored
    let mut prefix = vec![0f32; m + 1];
    grid_prefix(ctx, tr, stride, &mut prefix, &mut Vec::new());
    let chance = |s: usize| ctx.chance.raw(s, lnorm, lt);
    let nodes = &ctx.q.tree.nodes;
    let mut gain = vec![0.0; nodes.len()];
    for (ni, nd) in nodes.iter().enumerate().skip(1) {
        if let Some(&(best, _)) = top[ni].first() {
            let s = nd.len();
            let split = chance(s) + chance(m - s) - chance(m);
            let more = (best - (prefix[nd.end + 1] - prefix[nd.start])) as f64;
            gain[ni] = if split > 0.0 {
                more / split
            } else {
                f64::INFINITY
            };
        }
    }
    gain
}

/// Align a peeled query onto a rigid target (`tg`: its `Target`);
/// `end_to_end`: every residue of the query joins a body (otherwise only the
/// Protein Units that pay).
async fn align_directional(
    q: &Prepared,
    t: &Prepared,
    tg: &Target,
    lnorm: usize,
    end_to_end: bool,
    p: &AlignParams,
    work: &mut DpWork,
) -> Directional {
    let mut d = align_in_frame(q, t, tg, lnorm, end_to_end, p, work).await;
    if tg.ca.is_some() {
        // from the frame of the search back to the target's coordinates
        let alns = [&mut d.flex, &mut d.rigid, &mut d.conn.aln];
        for sg in alns.into_iter().flat_map(|a| a.segs.iter_mut()) {
            sg.tr = sg.tr.then(&tg.back);
        }
    }
    d
}

/// `align_directional` in the frame of the search (`Target`).
async fn align_in_frame(
    q: &Prepared,
    t: &Prepared,
    tg: &Target,
    lnorm: usize,
    end_to_end: bool,
    p: &AlignParams,
    work: &mut DpWork,
) -> Directional {
    let tca: &[V3] = tg.ca.as_deref().unwrap_or(&t.s.ca);
    // the chimera alignments of this target are kept from here on (`chimera_align`)
    work.forget_free();
    let d0 = tm::d0(lnorm);
    let d0s = tm::d0_search(lnorm);
    let ctx = Ctx {
        q,
        t,
        tca,
        tsoa: &tg.soa,
        inv_d02: 1.0 / (d0 * d0),
        inv_d02s: 1.0 / (d0s * d0s),
        grid: &tg.grid,
        lut: KernelLut::new(d0.clamp(2.0, 5.0)),
        shared: p.shared_bodies,
        end_to_end,
        trim_ends: p.mode == Mode::Local,
        trim_d2: (d0 * d0).max(25.0),
        chance: if p.mode == Mode::Local {
            CHANCE_LOCAL
        } else {
            CHANCE_GLOBAL
        },
        #[cfg(feature = "gpu")]
        tg,
        refine_iters: p.refine_iters,
    };
    let qca = &q.s.ca;
    let m = qca.len();
    let tree = &q.tree;
    let nn = tree.nodes.len();
    // connectivity-aware score, maximised over every solution examined (with
    // the same chance correction per body as the flexible solution); in global
    // mode scored with the longer chain, otherwise with the mode's scale
    let lconn = if p.mode == Mode::Global {
        q.len().max(t.len())
    } else {
        lnorm
    };
    let inv_d02_conn = 1.0 / tm::d0(lconn).powi(2);
    let see = |a: &Alignment, conn: &mut ConnRun| {
        let (raw, segs) = connected_run(a, &q.s, tca, inv_d02_conn);
        let score = raw
            - segs
                .iter()
                .map(|&b| {
                    ctx.chance
                        .raw(a.segs[b].qe + 1 - a.segs[b].qs, lconn, t.len())
                })
                .sum::<f64>();
        if segs.is_empty() || score <= conn.score {
            return;
        }
        *conn = ConnRun {
            raw,
            score,
            aln: a.clone(),
            segs,
        };
    };
    // objective of a solution (automatic number of bodies): kernel sum minus
    // the score every body would reach by chance (empty alignment is -inf so it
    // never beats a valid negative-objective alignment)
    let obj = |a: &Alignment| {
        if a.segs.is_empty() {
            return f64::NEG_INFINITY;
        }
        if ctx.shared > 0.0 {
            body_raws(a, qca, tca, ctx.inv_d02).iter().sum::<f64>()
                - grouped_chance(&ctx.chance, qca, &a.segs, ctx.shared, lnorm, t.len())
        } else {
            body_raws(a, qca, tca, ctx.inv_d02)
                .iter()
                .zip(&a.segs)
                .map(|(r, s)| r - ctx.chance.raw(s.qe + 1 - s.qs, lnorm, t.len()))
                .sum::<f64>()
        }
    };
    // end to end: a one-body solution of the assembly is also a rigid
    // superposition of the whole chain (attach_gaps extends the body), found
    // from a PU placement that the whole-chain search may have missed.
    // Local coverage: the rigid solution is the best single body (one
    // contiguous stretch, one superposition), by objective since sizes differ;
    // `finish` refits it and refines its edges.
    let one_body = |a: &Alignment, rigid: &mut Alignment| {
        if ctx.end_to_end {
            if a.segs.len() == 1 && a.segs[0].qs == 0 && a.segs[0].qe == m - 1 && a.raw > rigid.raw
            {
                *rigid = a.clone();
            }
        } else if a.segs.len() == 1 && obj(a) > obj(rigid) {
            *rigid = a.clone();
        }
    };
    // cost of the residue that brings a rigid group from s to s + 1 residues
    let marginal =
        |s: usize| ctx.chance.raw(s + 1, lnorm, t.len()) - ctx.chance.raw(s, lnorm, t.len());
    let finish = async |rigid: Alignment, flex: Alignment, mut conn: ConnRun, work: &mut DpWork| {
        let rigid = if ctx.end_to_end || rigid.segs.is_empty() {
            rigid
        } else {
            let keys = segment_keys_from(&ctx, &rigid.segs, &rigid);
            let fitted = finalize(&ctx, rigid.segs.clone(), keys, work).await;
            let rigid = if obj(&fitted) >= obj(&rigid) {
                fitted
            } else {
                rigid
            };
            let rigid = edges(&ctx, rigid, &marginal, &obj, work).await;
            see(&rigid, &mut conn);
            rigid
        };
        let (fo, ro) = (obj(&flex), obj(&rigid));
        if fo >= ro {
            Directional {
                flex,
                rigid,
                conn,
                flex_obj: fo,
                rigid_obj: ro,
                exited: false,
            }
        } else {
            Directional {
                flex: rigid.clone(),
                rigid,
                conn,
                flex_obj: ro,
                rigid_obj: ro,
                exited: false,
            }
        }
    };
    // the rigid solution alone, returned early
    let rigid_only = async |rigid: Alignment, work: &mut DpWork| {
        let mut conn = ConnRun::default();
        see(&rigid, &mut conn);
        let mut d = finish(rigid.clone(), rigid, conn, work).await;
        d.exited = true;
        d
    };

    // 1. seeds
    let st = crate::prof::stage(crate::prof::SEEDS);
    let blocks = select_blocks(
        find_blocks(&q.frags, &t.frags, p.q_stride, p.frag_tol),
        m,
        p.max_seeds,
    );
    drop(st);
    let screened = p.rigid_exit > 0.0 && ctx.end_to_end;
    if screened {
        if let Some(rigid) = quick_rigid(&ctx, lnorm, p, &blocks, work).await {
            return rigid_only(rigid, work).await;
        }
    }
    let st = crate::prof::stage(crate::prof::TRANSFORMS);
    let mut transforms: Vec<Transform> = blocks
        .iter()
        .map(|b| block_transform(qca, tca, b))
        .collect();
    drop(st);
    if transforms.is_empty() && tg.ca.is_some() {
        // no local similarity at all: principal axes on principal axes
        transforms.push(principal_frame(qca));
    } else if transforms.is_empty() {
        // no local similarity at all: fall back to centroid alignment
        let cq = centroid(qca);
        let ct = centroid(tca);
        transforms.push(Transform {
            r: Transform::identity().r,
            t: [ct[0] - cq[0], ct[1] - cq[1], ct[2] - cq[2]],
        });
    }

    // 2. score every transform on every PU (prefix sums of grid kernels).
    // Small PUs fit many places equally well locally, so they get a larger
    // candidate budget (their refinement is also cheaper).
    let limits: Vec<usize> = tree
        .nodes
        .iter()
        .enumerate()
        .map(|(ni, nd)| {
            let f = ((m as f64) / (nd.len() as f64)).sqrt().clamp(1.0, 4.0);
            let per_node = p.per_node.max(1);
            let base = if ni == 0 { per_node + 1 } else { per_node };
            ((base as f64) * f).round() as usize
        })
        .collect();
    let keeps: Vec<usize> = limits.iter().map(|&l| l * 3).collect();
    let mut top: Vec<Vec<(f32, u32)>> = keeps.iter().map(|&k| Vec::with_capacity(k + 1)).collect();
    let stride = match p.seed_stride {
        0 => {
            if m > 200 {
                2
            } else {
                1
            }
        }
        s => s,
    };
    let st = crate::prof::stage(crate::prof::GRID_SCORE);
    let mut prefix = Vec::new();
    let mut dists = Vec::new();
    // with the GPU (feature `gpu`): every transform's unit scores in one request
    #[cfg(feature = "gpu")]
    let gpu_sc: Option<Vec<f32>> = if crate::gpu::refine_on() {
        let req = crate::gpu::ScoreReq {
            q: qca.clone(),
            stride,
            target: ctx.tg.gpu_data(ctx.tca),
            lut: ctx.lut.v,
            units: tree
                .nodes
                .iter()
                .map(|nd| (nd.start as u32, nd.end as u32))
                .collect(),
            trs: transforms.clone(),
        };
        crate::gpu::score(req).await.pop()
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    let gpu_sc: Option<Vec<f32>> = None;
    // a seed's score on a unit enters the unit's list when it is among its best
    let offer = |top: &mut Vec<Vec<(f32, u32)>>, ni: usize, sc: f32, ti: usize| {
        let list = &mut top[ni];
        let keep = keeps[ni];
        if list.len() < keep || sc > list[list.len() - 1].0 {
            let pos = list.partition_point(|&(v, _)| v >= sc);
            list.insert(pos, (sc, ti as u32));
            list.truncate(keep);
        }
    };
    if gpu_sc.is_none() {
        // The score of a superposition on a unit: the kernels of the unit's residues looked at
        // (every `stride`-th of the chain), added in order from the start of the chain, as a
        // difference of two running sums (`grid_prefix`). A running sum is one addition after
        // the other: the sums of eight superpositions advance together, each in its own order
        // (`sums[8 t + k]`: superposition k of the eight, the first t residues looked at).
        const SIDE: usize = 8;
        let weight = stride as f32;
        let looked = m.div_ceil(stride);
        // the residues looked at before each unit, and up to its end
        let span: Vec<(usize, usize)> = tree
            .nodes
            .iter()
            .map(|nd| (nd.start.div_ceil(stride), (nd.end + 1).div_ceil(stride)))
            .collect();
        let mut sums = vec![0f32; SIDE * (looked + 1)];
        for (c, eight) in transforms.chunks(SIDE).enumerate() {
            for (k, tr) in eight.iter().enumerate() {
                ctx.grid.moved_dists(tr, qca, stride, &mut dists);
                for (t, &d) in dists.iter().enumerate() {
                    sums[SIDE * (t + 1) + k] = ctx.lut.v[d as usize] * weight;
                }
            }
            for t in 1..=looked {
                let (before, at) = sums.split_at_mut(SIDE * t);
                for (sum, earlier) in at[..SIDE].iter_mut().zip(&before[SIDE * (t - 1)..]) {
                    *sum += *earlier;
                }
            }
            for k in 0..eight.len() {
                for (ni, &(from, to)) in span.iter().enumerate() {
                    let sc = sums[SIDE * to + k] - sums[SIDE * from + k];
                    offer(&mut top, ni, sc, c * SIDE + k);
                }
            }
        }
    } else {
        let check = crate_gpu_check();
        if check {
            prefix.resize(m + 1, 0.0);
        }
        for (ti, tr) in transforms.iter().enumerate() {
            if check {
                grid_prefix(&ctx, tr, stride, &mut prefix, &mut dists);
            }
            for (ni, node) in tree.nodes.iter().enumerate() {
                let sc = match &gpu_sc {
                    Some(g) => {
                        let v = g[ti * nn + ni];
                        if check {
                            gpu_score_checked(v, prefix[node.end + 1] - prefix[node.start]);
                        }
                        v
                    }
                    None => prefix[node.end + 1] - prefix[node.start],
                };
                offer(&mut top, ni, sc, ti);
            }
        }
    }
    drop(st);

    // 3. refine the best diverse candidates of each PU (parents first; the
    // refined placements of a parent are also tried for its children). The
    // whole chain comes first and gives the rigid solution, which may be
    // all that is needed (early exit)
    let mut rigid = Alignment::default();
    let mut conn = ConnRun::default();
    let mut placements: Vec<Placement> = Vec::new();
    let mut node_placements: Vec<Vec<usize>> = vec![Vec::new(); nn];
    let mut refit_pool: Vec<(usize, Transform)> = Vec::new();
    #[cfg(feature = "gpu")]
    let by_level = crate::gpu::refine_on();
    #[cfg(not(feature = "gpu"))]
    let by_level = false;
    for (ni, node) in tree.nodes.iter().enumerate() {
        if by_level && ni > 0 {
            // the other units a tree level at a time (`refine_levels_gpu`)
            break;
        }
        let (s, e) = (node.start, node.end);
        let mut cands: Vec<Transform> = Vec::new();
        if let Some(par) = node.parent {
            cands.extend(
                node_placements[par]
                    .iter()
                    .take(2)
                    .map(|&k| placements[k].tr),
            );
        }
        let n_inherited = cands.len();
        cands.extend(top[ni].iter().map(|&(_, ti)| transforms[ti as usize]));
        let limit = limits[ni] + n_inherited;
        let st = crate::prof::stage(if ni == 0 {
            crate::prof::REFINE_ROOT
        } else {
            crate::prof::REFINE_NODES
        });
        let kept = refine_candidates(&ctx, ni, s, e, &cands, limit, &mut refit_pool, work).await;
        drop(st);
        let best_raw = kept.first().map_or(0.0, |p| p.raw);
        for pl in kept {
            if pl.raw < PRUNE_FRACTION * best_raw {
                continue;
            }
            node_placements[ni].push(placements.len());
            placements.push(pl);
        }
        if ni > 0 {
            continue;
        }
        // rigid solution: best whole-chain placement (in local mode, only if it
        // beats empty / later single-body solutions; finalize trims its ends)
        let st = crate::prof::stage(crate::prof::RIGID_FINALIZE);
        if let Some(&k) = node_placements[0].first() {
            let pl = &placements[k];
            let cand = finalize(
                &ctx,
                vec![Segment {
                    qs: 0,
                    qe: m - 1,
                    tr: pl.tr,
                }],
                vec![pl.ta as f64],
                work,
            )
            .await;
            if ctx.end_to_end {
                rigid = cand;
            } else {
                one_body(&cand, &mut rigid);
            }
        }
        see(&rigid, &mut conn);
        drop(st);
        // early exit: the rigid solution is good enough and no Protein
        // Unit promises a placement of its own
        let tm = rigid.raw / lnorm.max(1) as f64;
        let Some(sg) = rigid.segs.first().filter(|_| screened) else {
            continue;
        };
        let exits = tm >= p.rigid_exit;
        if exits && tm >= p.exit_sure {
            return rigid_only(rigid, work).await;
        }
        if exits
            && pu_screen(&ctx, lnorm, &sg.tr, &top, stride)
                .iter()
                .all(|&g| g < p.exit_screen)
        {
            return rigid_only(rigid, work).await;
        }
    }
    #[cfg(feature = "gpu")]
    if by_level {
        let cand_lists = |ni: usize| {
            let mut c: Vec<Transform> = Vec::new();
            c.extend(top[ni].iter().map(|&(_, ti)| transforms[ti as usize]));
            c
        };
        refine_levels_gpu(
            &ctx,
            &limits,
            &cand_lists,
            &mut placements,
            &mut node_placements,
            &mut refit_pool,
            work,
        )
        .await;
    }
    let st = crate::prof::stage(crate::prof::RIGID_SEARCH);
    if p.rigid_search > 0 && ctx.end_to_end {
        // thorough search: a Protein Unit placed well often carries a
        // superposition of the whole chain that the seeds, scored on the
        // whole chain before any refinement, did not bring out
        let mut dists = Vec::new();
        let mut whole = |tr: &Transform| -> f32 { whole_score(&ctx, tr, &mut dists) };
        let sig = |tr: &Transform| {
            [
                tr.apply(&qca[0]),
                tr.apply(&qca[m / 2]),
                tr.apply(&qca[m - 1]),
            ]
        };
        // whole-chain placements, and whether they are finalised already
        let mut roots: Vec<(Placement, bool)> = node_placements[0]
            .iter()
            .enumerate()
            .map(|(k, &pl)| (placements[pl].clone(), k == 0))
            .collect();
        let mut sigs: Vec<[V3; 3]> = roots.iter().map(|(pl, _)| sig(&pl.tr)).collect();
        let mut cands: Vec<(f32, usize)> = placements
            .iter()
            .enumerate()
            .filter(|(_, pl)| pl.node != 0)
            .map(|(k, pl)| (whole(&pl.tr), k))
            .collect();
        cands.sort_by(|a, b| cmp_desc(a.0 as f64, b.0 as f64));
        let mut tried = 0;
        for &(_, k) in &cands {
            if tried >= p.rigid_search {
                break;
            }
            let tr = placements[k].tr;
            let sg = sig(&tr);
            if sigs
                .iter()
                .any(|o| (0..3).all(|k| dist2(&o[k], &sg[k]) < SAME_CANDIDATE_D2))
            {
                continue;
            }
            sigs.push(sg);
            tried += 1;
            if let Some(pl) = refine_placement(&ctx, 0, 0, m - 1, tr, tca, ctx.tsoa, true, work) {
                sigs.push(sig(&pl.tr));
                roots.push((pl, false));
            }
        }
        roots.sort_by(|a, b| cmp_desc(a.0.raw, b.0.raw));
        let mut better = false;
        for (pl, done) in roots.iter().take(RIGID_FINALIZED) {
            if *done {
                continue;
            }
            let f = finalize(
                &ctx,
                vec![Segment {
                    qs: 0,
                    qe: m - 1,
                    tr: pl.tr,
                }],
                vec![pl.ta as f64],
                work,
            )
            .await;
            if f.raw > rigid.raw {
                rigid = f;
                better = true;
            }
        }
        if better {
            see(&rigid, &mut conn);
        }
    }
    drop(st);
    if tree.nodes.len() <= 1 || placements.is_empty() {
        return finish(rigid.clone(), rigid, conn, work).await;
    }

    // 4. assemble rigid bodies
    let st = crate::prof::stage(crate::prof::ASSEMBLE);
    let masks: Vec<u32> = tree.nodes.iter().map(|n| n.leaf_mask).collect();
    let chance: Vec<f32> = placements
        .iter()
        .map(|pl| {
            let nd = &tree.nodes[pl.node];
            (ctx.chance.raw(nd.end + 1 - nd.start, lnorm, t.len())) as f32
        })
        .collect();
    let mut solutions = assemble(
        &placements,
        &chance,
        &masks,
        tree.leaves.len(),
        p.max_segments,
        &mut work.asm,
    );
    drop(st);
    let st = crate::prof::stage(crate::prof::SHARED_ASSEMBLIES);
    if ctx.shared > 0.0 {
        let shared = shared_assemblies(
            &ctx,
            p,
            lnorm,
            &mut placements,
            &node_placements,
            &masks,
            work,
        );
        solutions.extend(shared);
    }
    drop(st);
    if solutions.is_empty() {
        return finish(rigid.clone(), rigid, conn, work).await;
    }
    // finalise the best selection of every body count, keep the best two.
    // The assemblies often select the same placements: a selection is
    // aligned once (`first[k]`: the first solution with the selection of k)
    // The selections first (each solution: the same as an earlier one, or a new body set), then
    // the chimera passes of the new ones in one go (their DPs in one GPU launch), then, in the
    // solutions' order, what the loop did with each: the same alignments and the same updates.
    let st = crate::prof::stage(crate::prof::CANDIDATES);
    let mut first: Vec<usize> = Vec::new();
    let mut keys: Vec<Vec<usize>> = Vec::new();
    let mut same_as: Vec<Option<usize>> = Vec::new();
    let mut sets: Vec<(Vec<Segment>, Vec<f64>)> = Vec::new();
    for (idx, (_, chosen)) in solutions.iter().enumerate() {
        let mut key = chosen.clone();
        key.sort_unstable();
        let same = keys.iter().position(|k| *k == key);
        keys.push(key);
        if let Some(k) = same {
            first.push(first[k]);
            same_as.push(Some(k));
            continue;
        }
        first.push(idx);
        same_as.push(None);
        let mut segs: Vec<(Segment, f64)> = chosen
            .iter()
            .map(|&c| {
                let pl = &placements[c];
                let nd = &tree.nodes[pl.node];
                (
                    Segment {
                        qs: nd.start,
                        qe: nd.end,
                        tr: pl.tr,
                    },
                    (pl.ta as f64 + pl.tb as f64) / 2.0,
                )
            })
            .collect();
        segs.sort_by_key(|(s, _)| s.qs);
        // end to end: attach unplaced residues (PUs without a placement) to a
        // neighbouring body; local coverage leaves them out of every body
        if ctx.end_to_end {
            attach_gaps(&ctx, &mut segs, m);
        }
        let keys: Vec<f64> = segs.iter().map(|(_, k)| *k).collect();
        let segs: Vec<Segment> = segs.into_iter().map(|(s, _)| s).collect();
        sets.push((segs, keys));
    }
    // one chimera pass per new selection to rank the candidate solutions
    let set_refs: Vec<(&[Segment], &[f64])> = sets
        .iter()
        .map(|(s, k)| (s.as_slice(), k.as_slice()))
        .collect();
    let mut passes = chimera_align_many(&ctx, &set_refs, work).await.into_iter();
    let mut finals: Vec<Alignment> = Vec::with_capacity(same_as.len());
    for same in &same_as {
        if let Some(k) = *same {
            finals.push(finals[k].clone());
            continue;
        }
        let aln = passes.next().unwrap();
        see(&aln, &mut conn);
        one_body(&aln, &mut rigid);
        finals.push(aln);
    }
    let mut ranked: Vec<(f64, usize, Alignment)> = finals
        .into_iter()
        .zip(first)
        .map(|(a, k)| (obj(&a), k, a))
        .collect();
    ranked.sort_by(|a, b| cmp_desc(a.0, b.0));
    ranked.truncate(p.finalized);
    drop(st);
    let st = crate::prof::stage(crate::prof::FINALIZE_BEST);
    let mut finals: Vec<Alignment> = Vec::new();
    let mut done: Vec<usize> = Vec::new();
    for (_, k, a) in ranked {
        if let Some(d) = done.iter().position(|&x| x == k) {
            finals.push(finals[d].clone());
            done.push(k);
            continue;
        }
        let keys = segment_keys_from(&ctx, &a.segs, &a);
        let f = finalize(&ctx, a.segs.clone(), keys, work).await;
        see(&f, &mut conn);
        one_body(&f, &mut rigid);
        // with shared transforms, only finalised solutions give a rigid
        // group one superposition
        finals.push(if ctx.shared > 0.0 || f.raw >= a.raw {
            f
        } else {
            a
        });
        done.push(k);
    }
    finals.sort_by(|a, b| cmp_desc(obj(a), obj(b)));
    finals.truncate(REFITTED_SOLUTIONS);
    drop(st);
    let mut best_flex: Option<Alignment> = None;
    for mut flex in finals {
        // 5. refit bodies against the free target
        let st = crate::prof::stage(crate::prof::REFIT);
        if flex.segs.len() > 1 {
            let mut changed = false;
            for _round in 0..p.refit_rounds {
                let mut improved = false;
                for b in 0..flex.segs.len() {
                    if let Some(trial) = refit_body(&ctx, &flex, b, &refit_pool, work).await {
                        // with shared transforms, a refit may move a body out
                        // of its group only if that pays its own chance score
                        if ctx.shared > 0.0 && obj(&trial) <= obj(&flex) {
                            continue;
                        }
                        flex = trial;
                        improved = true;
                        changed = true;
                    }
                }
                if !improved {
                    break;
                }
            }
            if changed {
                let keys = segment_keys_from(&ctx, &flex.segs, &flex);
                let refined = finalize(&ctx, flex.segs.clone(), keys, work).await;
                if ctx.shared > 0.0 || refined.raw > flex.raw {
                    flex = refined;
                }
            }
        }
        drop(st);
        {
            let st = crate::prof::stage(crate::prof::HINGES);
            for _ in 0..2 {
                let before = flex.raw;
                flex = refine_hinges(&ctx, flex, work).await;
                if flex.raw <= before + 1e-6 {
                    break;
                }
            }
            drop(st);
            let _st = crate::prof::stage(crate::prof::FINALIZE_LAST);
            {
                let keys = segment_keys_from(&ctx, &flex.segs, &flex);
                let f2 = finalize(&ctx, flex.segs.clone(), keys, work).await;
                if ctx.shared > 0.0 || f2.raw > flex.raw {
                    flex = f2;
                }
            }
        }
        if !ctx.end_to_end {
            // local coverage: Protein Unit boundaries are approximate at the
            // edges of the hit too
            flex = edges(&ctx, flex, &marginal, &obj, work).await;
        }
        if best_flex.as_ref().is_none_or(|b| obj(&flex) > obj(b)) {
            best_flex = Some(flex);
        }
    }
    let _st = crate::prof::stage(crate::prof::MERGE_FINISH);
    let flex = merge_co_moving(&ctx, best_flex.unwrap(), work).await;
    see(&flex, &mut conn);
    one_body(&flex, &mut rigid);
    finish(rigid, flex, conn, work).await
}

/// Edge refinement (`refine_edges`), at most two passes.
async fn edges(
    ctx: &Ctx<'_>,
    mut aln: Alignment,
    marginal: &dyn Fn(usize) -> f64,
    obj: &dyn Fn(&Alignment) -> f64,
    work: &mut DpWork,
) -> Alignment {
    for _ in 0..2 {
        let before = obj(&aln);
        aln = refine_edges(ctx, aln, marginal, obj, work).await;
        if obj(&aln) <= before + 1e-9 {
            break;
        }
    }
    aln
}

fn centroid(x: &[V3]) -> V3 {
    let mut c = [0.0; 3];
    for p in x {
        for k in 0..3 {
            c[k] += p[k];
        }
    }
    let n = x.len().max(1) as f64;
    [c[0] / n, c[1] / n, c[2] / n]
}

/// Extend bodies over query residues not covered by any chosen PU, choosing
/// for each gap the split between neighbouring bodies that superposes best:
/// the residues before the cut under the superposition of the body before,
/// those from the cut on under that of the body after, by the grid kernels
/// (`grid_scale`), each side added in sequence order from its first residue.
/// The first cut with the highest sum is kept.
///
/// Each residue of a gap is looked up twice (once under each superposition).
/// The sum of the residues before a cut is the running sum; the sum from a
/// cut on starts at the cut, so the sums of all cuts are advanced together,
/// one residue at a time: the additions of every sum, in its own order.
fn attach_gaps(ctx: &Ctx, segs: &mut [(Segment, f64)], m: usize) {
    let q = &ctx.q.s.ca;
    let k = segs.len();
    if k == 0 {
        return;
    }
    if segs[0].0.qs > 0 {
        segs[0].0.qs = 0;
    }
    let (mut dists, mut left, mut right) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..k - 1 {
        let gap_s = segs[i].0.qe + 1;
        let gap_e = segs[i + 1].0.qs;
        if gap_e <= gap_s {
            continue;
        }
        // the gap: residues gap_s..gap_e, g of them; cut c leaves its first c residues to the body before
        let g = gap_e - gap_s;
        let gap = &q[gap_s..gap_e];
        crate::prof::count(crate::prof::C_ATTACH, 2 * g);
        ctx.grid.moved_dists(&segs[i].0.tr, gap, 1, &mut dists);
        left.clear();
        left.push(0.0f32);
        let mut acc = 0.0f32;
        for &d in &dists {
            acc += ctx.lut.v[d as usize];
            left.push(acc);
        }
        ctx.grid.moved_dists(&segs[i + 1].0.tr, gap, 1, &mut dists);
        right.clear();
        right.resize(g + 1, 0.0f32);
        for (j, &d) in dists.iter().enumerate() {
            let v = ctx.lut.v[d as usize];
            for r in &mut right[..=j] {
                *r += v;
            }
        }
        let mut best = (f32::MIN, gap_s);
        for (c, (l, r)) in left.iter().zip(&right).enumerate() {
            if l + r > best.0 {
                best = (l + r, gap_s + c);
            }
        }
        segs[i].0.qe = best.1 - 1;
        segs[i + 1].0.qs = best.1;
    }
    if segs[k - 1].0.qe < m - 1 {
        segs[k - 1].0.qe = m - 1;
    }
}

/// Align two prepared structures (ICARUS flexible alignment), with the
/// coverage of `p.mode`. Each structure is peeled in turn (the first only with
/// `AlignParams::one_direction`) and the better direction is kept. The peeled structure is covered
/// end to end, except in local mode. In gloloc and locglo a peeled local
/// structure is covered end to end too: with only its matching Protein Units,
/// residues of the other, end-to-end structure could stay unmatched at no
/// cost, and the two directions would not compete on the same terms. Its
/// unmatched flanks are free when it is the rigid one, which wins when they
/// are long. With `AlignParams::rigid_exit`, a rigid solution that is good
/// enough is returned as it is found.
pub fn align_pair(a: &Prepared, b: &Prepared, p: &AlignParams, work: &mut DpWork) -> PairResult {
    crate::tasks::block_on(align_pair_async(a, b, None, None, p, work))
}

/// `align_pair_with` as a task (`tasks`): it waits only for the GPU (feature `gpu`).
pub async fn align_pair_async(
    a: &Prepared,
    b: &Prepared,
    ta: Option<&Target>,
    tb: Option<&Target>,
    p: &AlignParams,
    work: &mut DpWork,
) -> PairResult {
    if p.reference == Reference::First {
        let lnorm = p.mode.scale_len(a.len(), b.len());
        let whole = p.mode != Mode::Local;
        let own;
        let ta = match ta {
            Some(t) => t,
            None => {
                let _st = crate::prof::stage(crate::prof::TARGET_BUILD);
                own = Target::of(a, p);
                &own
            }
        };
        let st = crate::prof::stage(crate::prof::DIRECTION2);
        let d2 = align_directional(b, a, ta, lnorm, whole, p, work).await;
        drop(st);
        let mut res = PairResult {
            flex: d2.flex,
            rigid: d2.rigid,
            reversed: true,
            rigid_reversed: true,
            len1: a.len(),
            len2: b.len(),
            lnorm,
            conn: d2.conn,
            conn_reversed: true,
            mode: p.mode,
            chance_flex: 0.0,
            chosen_objective: d2.flex_obj,
            other_direction: None,
        };
        let shared = p.shared_bodies;
        let chance = if p.mode == Mode::Local {
            CHANCE_LOCAL
        } else {
            CHANCE_GLOBAL
        };
        res.chance_flex = solution_chance(&chance, &b.s.ca, &res.flex.segs, shared, lnorm, a.len());
        return res;
    }
    let d1 = first_direction_async(a, b, tb, p, work).await;
    align_pair_from_async(a, b, ta, d1, p, work).await
}

/// `align_pair` with the `Target` of `a` and of `b` where they were built
/// beforehand (structures that are the target of many alignments).
pub fn align_pair_with(
    a: &Prepared,
    b: &Prepared,
    ta: Option<&Target>,
    tb: Option<&Target>,
    p: &AlignParams,
    work: &mut DpWork,
) -> PairResult {
    crate::tasks::block_on(align_pair_async(a, b, ta, tb, p, work))
}

/// The first direction of `align_pair_with`: `a` peeled onto `b` (`tb`: the
/// `Target` of `b`, if built). It depends on `b` through its coordinates,
/// its length and its fragments only, not its Protein Units.
#[derive(Clone)]
pub struct FirstDirection(Directional);

pub fn first_direction(
    a: &Prepared,
    b: &Prepared,
    tb: Option<&Target>,
    p: &AlignParams,
    work: &mut DpWork,
) -> FirstDirection {
    crate::tasks::block_on(first_direction_async(a, b, tb, p, work))
}

async fn first_direction_async(
    a: &Prepared,
    b: &Prepared,
    tb: Option<&Target>,
    p: &AlignParams,
    work: &mut DpWork,
) -> FirstDirection {
    let lnorm = p.mode.scale_len(a.len(), b.len());
    let own;
    let tb = match tb {
        Some(t) => t,
        None => {
            let _st = crate::prof::stage(crate::prof::TARGET_BUILD);
            own = Target::of(b, p);
            &own
        }
    };
    let _st = crate::prof::stage(crate::prof::DIRECTION1);
    FirstDirection(align_directional(a, b, tb, lnorm, p.mode != Mode::Local, p, work).await)
}

/// `align_pair_with` from its first direction (`first_direction` of the same
/// `a`, `b` and `p`, or of a `b` of the same coordinates; `p` may differ in
/// `both_directions` only): the same result.
pub fn align_pair_from(
    a: &Prepared,
    b: &Prepared,
    ta: Option<&Target>,
    d1: FirstDirection,
    p: &AlignParams,
    work: &mut DpWork,
) -> PairResult {
    crate::tasks::block_on(align_pair_from_async(a, b, ta, d1, p, work))
}

async fn align_pair_from_async(
    a: &Prepared,
    b: &Prepared,
    ta: Option<&Target>,
    d1: FirstDirection,
    p: &AlignParams,
    work: &mut DpWork,
) -> PairResult {
    let d1 = d1.0;
    let lnorm = p.mode.scale_len(a.len(), b.len());
    let new = |d: Directional, reversed: bool| PairResult {
        chosen_objective: d.flex_obj,
        flex: d.flex,
        rigid: d.rigid,
        reversed,
        rigid_reversed: reversed,
        len1: a.len(),
        len2: b.len(),
        lnorm,
        conn: d.conn,
        conn_reversed: reversed,
        mode: p.mode,
        chance_flex: 0.0,
        other_direction: None,
    };
    let whole = p.mode != Mode::Local;
    let (o1, r1) = (d1.flex_obj, d1.rigid_obj);
    let d1_info = DirectionScore {
        peeled: 1,
        n_bodies: d1.flex.segs.len(),
        tm_flex: d1.flex.raw / lnorm.max(1) as f64,
        objective: d1.flex_obj,
    };
    // after an early exit on a superposition that leaves no doubt
    // (`exit_sure`) the other direction would find the same one; below, the
    // other structure's Protein Units may still hold a hinge of their own
    let tm1 = d1.rigid.raw / lnorm.max(1) as f64;
    let both =
        p.reference == Reference::Auto && p.both_directions && !(d1.exited && tm1 >= p.exit_sure);
    let mut res = new(d1, false);
    if both {
        let own;
        let ta = match ta {
            Some(t) => t,
            None => {
                let _st = crate::prof::stage(crate::prof::TARGET_BUILD);
                own = Target::of(a, p);
                &own
            }
        };
        let st = crate::prof::stage(crate::prof::DIRECTION2);
        let d2 = align_directional(b, a, ta, lnorm, whole, p, work).await;
        drop(st);
        let d2_info = DirectionScore {
            peeled: 2,
            n_bodies: d2.flex.segs.len(),
            tm_flex: d2.flex.raw / lnorm.max(1) as f64,
            objective: d2.flex_obj,
        };
        if d2.conn.score > res.conn.score {
            res.conn = d2.conn;
            res.conn_reversed = true;
        }
        // the flexible solution of the better direction by the same objective
        // (kernel sum minus the chance scores of the bodies)
        if d2.flex_obj > o1 {
            res.flex = d2.flex;
            res.reversed = true;
            res.chosen_objective = d2.flex_obj;
            res.other_direction = Some(d1_info);
        } else {
            res.other_direction = Some(d2_info);
        }
        // rigid solutions of the whole chain compete by kernel sum; local
        // ones, which differ in size, by objective
        let better = if whole {
            d2.rigid.raw > res.rigid.raw
        } else {
            d2.rigid_obj > r1
        };
        if better {
            res.rigid = d2.rigid;
            res.rigid_reversed = true;
        }
    }
    // chance score of the reported flexible solution, with the groups of the
    // body count
    let (peeled, fixed) = if res.reversed { (b, a) } else { (a, b) };
    let shared = p.shared_bodies;
    let chance = if p.mode == Mode::Local {
        CHANCE_LOCAL
    } else {
        CHANCE_GLOBAL
    };
    res.chance_flex = solution_chance(
        &chance,
        &peeled.s.ca,
        &res.flex.segs,
        shared,
        lnorm,
        fixed.len(),
    );
    res
}

#[cfg(test)]
mod tests {
    use super::{assemble, pair_kernels, solution_chance, Placement, Segment, CHANCE_GLOBAL};
    use crate::geom::{dist2, Transform, V3};
    use crate::tm;

    /// `assemble` as first written: every row of the table kept whole.
    fn assemble_reference(
        cands: &[Placement],
        chance: &[f32],
        tree_masks: &[u32],
        n_leaves: usize,
        max_segments: usize,
    ) -> Vec<(f64, Vec<usize>)> {
        let mut f: Vec<f32> = Vec::new();
        let nc = cands.len();
        if nc == 0 {
            return vec![];
        }
        let mut order: Vec<usize> = (0..nc).collect();
        order.sort_by_key(|&c| (cands[c].tb, cands[c].ta));
        let ends: Vec<u32> = order.iter().map(|&c| cands[c].tb).collect();
        let prev: Vec<usize> = order
            .iter()
            .map(|&c| ends.partition_point(|&b| b < cands[c].ta))
            .collect();
        let nm = 1usize << n_leaves;
        let ks = max_segments.max(1);
        let neg = f32::NEG_INFINITY;
        let stride_k = nm;
        let stride_i = (ks + 1) * nm;
        f.resize(stride_i, neg);
        f.resize((nc + 1) * stride_i, 0.0);
        f[0] = 0.0;
        for i in 1..=nc {
            let c = order[i - 1];
            let mc = tree_masks[cands[c].node] as usize;
            let w = cands[c].raw as f32 - chance[c];
            let p = prev[i - 1];
            let (before, cur) = f.split_at_mut(i * stride_i);
            cur[..stride_i].copy_from_slice(&before[(i - 1) * stride_i..i * stride_i]);
            for k in 1..=ks {
                let src = &before[p * stride_i + (k - 1) * stride_k..p * stride_i + k * stride_k];
                let dst = &mut cur[k * stride_k..(k + 1) * stride_k];
                let free = (nm - 1) & !mc;
                let mut sub = free;
                loop {
                    let v = src[sub];
                    if v != neg {
                        let nv = v + w;
                        let slot = &mut dst[sub | mc];
                        if nv > *slot {
                            *slot = nv;
                        }
                    }
                    if sub == 0 {
                        break;
                    }
                    sub = (sub - 1) & free;
                }
            }
        }
        let base = nc * stride_i;
        let mut out = Vec::new();
        for kk in 1..=ks {
            let (mut bm, mut bv) = (usize::MAX, 0.0f32);
            for mask in 0..nm {
                let v = f[base + kk * stride_k + mask];
                if v > bv {
                    bv = v;
                    bm = mask;
                }
            }
            if bm == usize::MAX {
                continue;
            }
            let mut chosen = Vec::new();
            let (mut i, mut k, mut mask) = (nc, kk, bm);
            while i > 0 && k > 0 {
                let v = f[i * stride_i + k * stride_k + mask];
                if v == f[(i - 1) * stride_i + k * stride_k + mask] {
                    i -= 1;
                    continue;
                }
                let c = order[i - 1];
                chosen.push(c);
                mask ^= tree_masks[cands[c].node] as usize;
                k -= 1;
                i = prev[i - 1];
            }
            out.push((bv as f64, chosen));
        }
        out
    }

    #[test]
    fn assemble_gives_the_selections_of_the_whole_table() {
        // random hierarchies of 1 to 10 finest units (a node split in two
        // at a time), random placements of every node (scores, target
        // spans, ties included), body budgets of 1 to 6
        let mut x = 0x1234_5678_9ABC_DEF1u64;
        let mut next = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n.max(1)
        };
        let mut work = crate::dp::AsmWork::default();
        for trial in 0..400 {
            let leaves = 1 + (trial % 10);
            // the nodes as leaf masks: the root, then splits of a node in two
            let mut masks: Vec<u32> = vec![(1u32 << leaves) - 1];
            let mut open: Vec<(u32, u32)> = vec![(0, leaves as u32)]; // leaf ranges to split
            while let Some((a, b)) = open.pop() {
                if b - a < 2 {
                    continue;
                }
                let cut = a + 1 + next((b - a - 1) as u64) as u32;
                for (lo, hi) in [(a, cut), (cut, b)] {
                    masks.push(((1u32 << hi) - 1) & !((1u32 << lo) - 1));
                    open.push((lo, hi));
                }
            }
            let nc = next(80) as usize;
            let cands: Vec<Placement> = (0..nc)
                .map(|_| {
                    let ta = next(300) as u32;
                    Placement {
                        node: next(masks.len() as u64) as usize,
                        tr: Transform::identity(),
                        raw: next(400) as f64 / 8.0,
                        ta,
                        tb: ta + next(60) as u32,
                    }
                })
                .collect();
            let chance: Vec<f32> = (0..nc).map(|_| next(200) as f32 / 16.0).collect();
            let ks = 1 + trial % 6;
            let got = assemble(&cands, &chance, &masks, leaves, ks, &mut work);
            let want = assemble_reference(&cands, &chance, &masks, leaves, ks);
            assert_eq!(got, want, "trial {trial}");
        }
    }

    #[test]
    fn the_kernels_of_the_pairs_are_the_same_four_at_a_time() {
        // every number of pairs around a multiple of four; points near and far
        let mut seed = 9u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        };
        for trial in 0..300 {
            let n = trial % 23;
            let n4 = (n + 3) & !3;
            let xs: Vec<V3> = (0..n)
                .map(|_| [40.0 * rnd(), 40.0 * rnd(), 40.0 * rnd()])
                .collect();
            let ys: Vec<V3> = xs
                .iter()
                .map(|x| [x[0] + 9.0 * rnd(), x[1] + 9.0 * rnd(), x[2] + 9.0 * rnd()])
                .collect();
            let mut rows = vec![0.0; 6 * n4];
            for k in 0..n {
                for d in 0..3 {
                    rows[d * n4 + k] = xs[k][d];
                    rows[(3 + d) * n4 + k] = ys[k][d];
                }
            }
            let (c, sn) = ((trial as f64).cos(), (trial as f64).sin());
            let tr = Transform {
                r: [[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]],
                t: [rnd(), 2.0 * rnd(), 3.0 * rnd()],
            };
            let inv = 1.0 / (2.0 + trial as f64 / 10.0).powi(2);
            let mut kern = vec![0.0; n4];
            let sum = pair_kernels(&rows, n4, n, &tr, inv, &mut kern);
            let mut want = 0.0f64;
            for k in 0..n {
                let one: f64 = tm::kernel(dist2(&tr.apply(&xs[k]), &ys[k]), inv);
                assert_eq!(kern[k].to_bits(), one.to_bits(), "trial {trial}, pair {k}");
                want += one;
            }
            assert_eq!(sum.to_bits(), want.to_bits(), "trial {trial}");
        }
    }

    #[test]
    fn a_rigid_group_pays_one_chance_score() {
        // two 20-residue bodies of a straight chain, moved together or 10 Å apart
        let q: Vec<V3> = (0..40).map(|i| [3.8 * i as f64, 0.0, 0.0]).collect();
        let id = Transform::identity();
        let shifted = Transform {
            r: id.r,
            t: [0.0, 10.0, 0.0],
        };
        let seg = |qs, qe, tr| Segment { qs, qe, tr };
        let together = [seg(0, 19, id), seg(20, 39, id)];
        let apart = [seg(0, 19, id), seg(20, 39, shifted)];
        let (lnorm, lt) = (40, 100);
        let one = CHANCE_GLOBAL.raw(40, lnorm, lt);
        let two = 2.0 * CHANCE_GLOBAL.raw(20, lnorm, lt);
        assert!(one < two);
        for (segs, tol, want) in [
            (&together, 3.0, one),
            (&apart, 3.0, two),
            (&together, 0.0, two),
        ] {
            let got = solution_chance(&CHANCE_GLOBAL, &q, segs, tol, lnorm, lt);
            assert!((got - want).abs() < 1e-9, "tol {tol}: {got} vs {want}");
        }
    }
}
