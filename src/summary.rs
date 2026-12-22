//! One structured description of a pairwise result, shared by the terminal
//! report, every output file and the batch columns.
//!
//! Labels are the same everywhere: `[1]`/`[2]` are the inputs in command-line
//! order; `PU1…PUk` are the finest Protein Units of the peeled structure and
//! `B1…Bn` its rigid bodies, both numbered along the peeled sequence.

use std::path::Path;

use serde::Serialize;

use crate::align::{junction_limit, junction_ok, Mode, PairResult};
use crate::evalue::{self, Significance};
use crate::geom::{dist, screw_motion, ScrewMotion, Transform, V3};
use crate::homology;
use crate::output;
use crate::prep::Prepared;
use crate::structure::{ResId, Structure};
use crate::tm;
/// Bodies with fewer core pairs (within 5 Å) do not define the topology.
pub const TOPO_MIN_CORE: usize = 10;
/// Smallest rotation (degrees) between consecutive bodies reported as a hinge.
pub const HINGE_MIN_ANGLE: f64 = 10.0;
/// Shortest insertion or terminal extension reported as a finding.
pub const INDEL_MIN: usize = 5;
/// `tm_conn - tm_rigid_max` above which flexibility is reported as a clear gain.
pub const CLEAR_GAIN: f64 = 0.1;
/// Below this `tm_rigid_max`, fold-level similarity is not established.
pub const HOMOLOGY_HINT_BELOW: f64 = 0.5;

/// A residue: 1-based position in the sequence and author residue id.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Res {
    pub pos: usize,
    pub resid: String,
}

/// One input structure.
#[derive(Debug, Clone, Serialize)]
pub struct Input {
    /// 1 or 2: position on the command line.
    pub label: usize,
    pub name: String,
    pub path: Option<String>,
    pub chain: String,
    /// 1-based model selected from the input file (1 for single-model structures).
    pub model: usize,
    /// Total number of models in the input file (1 for single-model structures).
    pub models_total: usize,
    /// Parser warnings (e.g. truncated input file), omitted when empty.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub length: usize,
    pub sequence: String,
    #[serde(serialize_with = "serialize_resids")]
    pub resid: Vec<ResId>,
}

fn serialize_resids<S: serde::Serializer>(
    resid: &[ResId],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(resid.iter().map(ToString::to_string))
}

impl Input {
    /// Residue `i` (0-based index).
    pub fn res(&self, i: usize) -> Res {
        Res {
            pos: i + 1,
            resid: self.resid[i].to_string(),
        }
    }

    /// One-letter code of residue `i`.
    pub fn aa(&self, i: usize) -> char {
        self.sequence.as_bytes()[i] as char
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Scores {
    /// Flexible TM-score with the normalisation of the mode (`lnorm`): the
    /// shorter chain (global), the chain aligned end to end (gloloc, locglo),
    /// or the hit (local).
    pub tm_flex: f64,
    /// Flexible TM-score normalised by structure 1 / structure 2.
    pub tm_flex_1: f64,
    pub tm_flex_2: f64,
    /// Flexible TM-score normalised by the longer chain (directly comparable to
    /// `tm_rigid_max` and `tm_conn`).
    pub tm_flex_max: f64,
    /// Best rigid TM-score (shorter chain) and the same superposition
    /// normalised by the longer chain (the homology score).
    pub tm_rigid: f64,
    pub tm_rigid_max: f64,
    /// Best rigid TM-score normalised by structure 1 / structure 2.
    pub tm_rigid_1: f64,
    pub tm_rigid_2: f64,
    /// Statistics of the single rigid superposition (`r.rigid`).
    pub rigid_n_aligned: usize,
    pub rigid_n_core: usize,
    pub rigid_rmsd_core: f64,
    pub rigid_seq_id: f64,
    /// Connectivity-aware flexible TM-score (longer chain), bodies of its run.
    pub tm_conn: f64,
    pub n_conn: usize,
    pub n_aligned: usize,
    /// Pairs within 5 Å, their RMSD and sequence identity.
    pub n_core: usize,
    pub rmsd_core: f64,
    pub seq_id: f64,
    /// Identical aligned pairs / all aligned pairs (matching `.m8` `fident`).
    pub fident: f64,
    /// Identical aligned pairs / shorter chain length.
    pub seq_id_global: f64,
    /// Aligned pairs farther than 5 Å apart after superposition (`n_aligned - n_core`).
    pub n_distant: usize,
    /// Largest C-alpha distance (Å) among aligned pairs after superposition.
    pub max_dist: f64,
    pub lnorm: usize,
    /// Flexible TM-score normalised by the hit (`output::hit_len`), with its d0.
    pub alntmscore: f64,
    /// Fractions of structures 1 and 2 aligned within 5 Å.
    pub qcov: f64,
    pub tcov: f64,
    /// Kernel sums of the flexible, rigid and connected solutions (raw
    /// scores before normalisation): d0 of `PairResult::lnorm`, and for the
    /// connected solution in global mode d0 of the longer chain.
    pub raw_flex: f64,
    pub raw_rigid: f64,
    pub raw_conn: f64,
    /// The rigid solution normalised by the shorter chain (`tm_rigid` in
    /// global mode).
    pub tm_rigid_min: f64,
    /// E-values for a search of `db_size` structures (`Summary::with_db_size`;
    /// 1 until set): of the rigid kernel sum (the E-value, with its bits), of
    /// the connected one, and combined (`evalue::Significance`).
    pub evalue: f64,
    pub bits: f64,
    pub evalue_conn: f64,
    pub evalue_comb: f64,
    /// Upper limit of `evalue` (the calibration fitted again on draws of the
    /// fold groups), and what the P-value rests on: "table" (inside the
    /// recalibration table), "tail" (below the end of that table) or "range"
    /// (a structure outside the range the null was fitted on).
    pub evalue_upper: f64,
    pub evalue_basis: &'static str,
    pub db_size: u64,
    /// Probability that the two structures are homologous (`homology`) and its
    /// log-odds: computed in global mode by `build`; None (null in JSON) in the
    /// other modes and when the alignment was not made with the settings the
    /// model was learned with (`build_with`, `build_no_prob`).
    pub prob: Option<f64>,
    pub prob_logodds: Option<f64>,
    /// The share of `prob_logodds` the sequence model decides (the contact
    /// gate, `homology::gate`): 0 where the alignment keeps 3D
    /// contacts (most pairs), 1 where it keeps none. None with `prob`.
    pub prob_gate: Option<f64>,
    #[serde(skip)]
    pub significance: Significance,
}

impl Scores {
    pub(crate) fn set_db_size(&mut self, n: u64) {
        self.db_size = n.max(1);
        self.evalue = self.ln_evalue().exp();
        self.bits = self.significance.bits();
        self.evalue_conn = self.ln_evalue_conn().exp();
        self.evalue_comb = self.significance.ln_evalue_comb(self.db_size).exp();
        self.evalue_upper = self.significance.ln_evalue_upper(self.db_size).exp();
        self.evalue_basis = self.significance.basis.name();
    }

    /// `ln evalue`, exact where `evalue` underflows.
    pub fn ln_evalue(&self) -> f64 {
        self.significance.ln_evalue(self.db_size)
    }
    pub fn ln_evalue_conn(&self) -> f64 {
        self.significance.ln_evalue_conn(self.db_size)
    }
}

/// A range of residues.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Span {
    pub start: Res,
    pub end: Res,
}

/// A Protein Unit of the peeled structure (finest Peeling level).
#[derive(Debug, Clone, Serialize)]
pub struct Pu {
    pub number: usize,
    pub start: Res,
    pub end: Res,
    #[serde(skip)]
    pub s: usize,
    #[serde(skip)]
    pub e: usize,
}

/// A rigid body: residues `s..=e` of the peeled structure moved by one
/// superposition onto the rigid structure.
#[derive(Debug, Clone, Serialize)]
pub struct Body {
    /// B<number>, numbered along the peeled sequence.
    pub number: usize,
    pub start: Res,
    pub end: Res,
    /// Protein Units mostly inside the body.
    pub pus: Vec<usize>,
    /// Position along the rigid structure (1 = first).
    pub rank: usize,
    /// Span of the rigid residues aligned to the body.
    pub target: Option<Span>,
    pub n_aligned: usize,
    pub n_core: usize,
    pub rmsd_core: f64,
    pub seq_id: f64,
    /// Share of `tm_flex` contributed by the body (the shares sum to `tm_flex`).
    pub tm_share: f64,
    /// Standalone TM-score of this body's aligned pairs, scaled and normalised
    /// by the longer of the body and its aligned target span.
    pub tm_body: f64,
    /// Standalone TM-score of this body's aligned pairs, scaled and normalised
    /// by the body's own length.
    pub tm_body_peeled: f64,
    /// 1-based rigid group (`G<group>`) this body moves with.
    pub group: usize,
    /// Rows of [R | t]: x' = R x + t maps the peeled structure onto the rigid one.
    pub transform: [[f64; 4]; 3],
    #[serde(skip)]
    pub s: usize,
    #[serde(skip)]
    pub e: usize,
    #[serde(skip)]
    pub tr: Transform,
    /// First / last core pair (peeled index, rigid index) along the peeled sequence.
    #[serde(skip)]
    pub first_core: Option<(usize, usize)>,
    #[serde(skip)]
    pub last_core: Option<(usize, usize)>,
}

/// One alignment column, in chimera order (columns follow the rigid structure).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Column {
    /// Residue index (0-based) in the peeled / rigid structure, or a gap.
    pub p: Option<usize>,
    pub r: Option<usize>,
    /// Body and Protein Unit of the peeled residue.
    pub body: Option<usize>,
    pub pu: Option<usize>,
    /// Distance (Å) between the aligned residues after superposition.
    pub dist: Option<f64>,
}

impl Column {
    pub fn aligned(&self) -> bool {
        self.p.is_some() && self.r.is_some()
    }
}
/// BLAST/Foldseek-style statistics of a stretch of alignment columns;
/// positions are 1-based sequence positions in structures 1 and 2 (0: none).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlnStats {
    pub fident: f64,
    pub alnlen: usize,
    pub mismatch: usize,
    pub gapopen: usize,
    pub start: [usize; 2],
    pub end: [usize; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GapKind {
    Internal,
    NTerminal,
    CTerminal,
}

/// A run of consecutive unaligned residues of one structure.
#[derive(Debug, Clone, Serialize)]
pub struct Gap {
    pub structure: usize,
    pub start: Res,
    pub end: Res,
    pub length: usize,
    pub kind: GapKind,
    /// Bodies of the aligned residues on each side.
    pub left_body: Option<usize>,
    pub right_body: Option<usize>,
    /// Outside the hit of a local alignment: an unaligned end of a local
    /// structure, or residues of a local peeled structure outside every body.
    /// Not reported as an insertion or a terminal extension.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub outside_hit: bool,
    #[serde(skip)]
    pub s: usize,
    #[serde(skip)]
    pub e: usize,
}
/// Chain connectivity between two bodies (numbers `a` < `b`) along the
/// peeled sequence, judged on the rigid structure.
#[derive(Debug, Clone, Serialize)]
pub struct Link {
    pub a: usize,
    pub b: usize,
    pub connected: bool,
    /// Distance (Å) between the rigid residues aligned to the last core
    /// residue of `a` and the first core residue of `b`.
    pub distance: Option<f64>,
    /// Core anchors in the moved/fixed structures (not the body boundary atoms).
    pub peeled_anchors: Option<[Res; 2]>,
    pub rigid_anchors: Option<[Res; 2]>,
    /// Sequence steps between the peeled anchors, including residues missing
    /// from the loaded chain (pLDDT-masked or absent from the file).
    pub sequence_separation: Option<usize>,
    pub distance_limit: Option<f64>,
}

/// The junction between consecutive bodies `a` and `b = a + 1`.
#[derive(Debug, Clone, Serialize)]
pub struct Junction {
    pub a: usize,
    pub b: usize,
    pub connected: bool,
    pub distance: Option<f64>,
    /// Core anchors in the moved/fixed structures (not the body boundary atoms).
    pub peeled_anchors: Option<[Res; 2]>,
    pub rigid_anchors: Option<[Res; 2]>,
    pub sequence_separation: Option<usize>,
    pub distance_limit: Option<f64>,
    /// Rotation between the two bodies' superpositions (degrees).
    pub angle: f64,
    /// `b` directly follows `a` along the rigid structure too.
    pub colinear: bool,
    /// Last residue of `a` on the peeled structure.
    pub at: Res,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Topology {
    Sequential,
    CircularPermutation,
    NonSequential,
}

impl Topology {
    /// Column value: sequential, circular_permutation, non_sequential.
    pub fn name(self) -> &'static str {
        match self {
            Topology::Sequential => "sequential",
            Topology::CircularPermutation => "circular_permutation",
            Topology::NonSequential => "non_sequential",
        }
    }

    /// Words for reports and file headers.
    pub fn words(self) -> &'static str {
        match self {
            Topology::Sequential => "sequential",
            Topology::CircularPermutation => "circular permutation-like order",
            Topology::NonSequential => "non-sequential alignment",
        }
    }
}

/// Something worth telling about an alignment, in report order.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Finding {
    /// Bodies appear along the rigid structure in a rotated order.
    CircularPermutation {
        /// Topology bodies in the rigid structure's order.
        order: Vec<usize>,
        supported: bool,
        broken: Vec<Link>,
        /// Rigid residues between which the peeled termini meet.
        peeled_termini_meet: Option<(Res, Res)>,
        /// Peeled residues where the rigid chain has its termini.
        rigid_termini_at: Option<(Res, Res)>,
    },
    /// Bodies appear in another non-sequential order (swap, shuffle).
    NonSequential {
        order: Vec<usize>,
        supported: bool,
        broken: Vec<Link>,
    },
    Hinge {
        junction: Junction,
    },
    Insertion {
        gap: Gap,
    },
    TerminalExtension {
        gap: Gap,
    },
    UnalignedBody {
        body: usize,
    },
    FlexibilityGain {
        bodies: usize,
        rigid: f64,
        flexible: f64,
        /// tm_conn - tm_rigid_max.
        conn_gain: f64,
        clear: bool,
    },
    HomologyHint {
        tm_rigid_max: f64,
    },
}

/// A set of rigid bodies that share one superposition (move together as one rigid unit).
#[derive(Debug, Clone, Serialize)]
pub struct RigidGroup {
    /// 1-based group number (G1 = largest group by aligned core, then residues).
    pub number: usize,
    /// Body numbers (1-based, along the peeled sequence) in this group.
    pub bodies: Vec<usize>,
    /// Residues of the peeled structure in this group.
    pub residues: usize,
    pub n_aligned: usize,
    pub n_core: usize,
    pub rmsd_core: f64,
    /// Rows of [R | t]: x' = R x + t maps this group onto the rigid structure.
    pub transform: [[f64; 4]; 3],
    /// Screw-axis motion of this group relative to G1 (None for G1).
    pub motion_against_group1: Option<ScrewMotion>,
    /// Consecutive body junctions `(a, b)` that cross between this group and another.
    pub crossing_junctions: Vec<(usize, usize)>,
    #[serde(skip)]
    pub tr: Transform,
}

/// A contiguous stretch of aligned residue pairs lying more than 5 Å apart
/// after superposition (e.g. a flipped loop inside a single rigid body).
#[derive(Debug, Clone, Serialize)]
pub struct LocalDeviation {
    pub body: Option<usize>,
    pub start1: Res,
    pub end1: Res,
    pub start2: Res,
    pub end2: Res,
    /// Number of aligned residue pairs with distance > 5 Å in this stretch.
    pub length: usize,
    /// Maximum C-alpha distance (Å) in this stretch and where it occurs.
    pub max_dist: f64,
    pub max_at1: Res,
    pub max_at2: Res,
    /// Mean C-alpha distance (Å) over the >5 Å pairs in this stretch.
    pub mean_dist: f64,
}

/// Alternative peeling direction when both directions were evaluated.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct OtherDirection {
    /// Structure peeled in the alternative direction (1 or 2).
    pub peeled: usize,
    pub n_bodies: usize,
    pub tm_flex: f64,
    pub objective: f64,
    pub chosen_objective: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub inputs: [Input; 2],
    /// Label (1 or 2) of the structure cut into bodies (moved), and of the rigid one.
    pub peeled: usize,
    pub rigid: usize,
    /// Distinct superpositions used by the flexible solution (number of rigid groups).
    pub superpositions: usize,
    /// Label (1 or 2) of the structure moved in the single rigid superposition.
    pub rigid_peeled: usize,
    /// Single-rigid-body transform oriented as `peeled -> rigid` (for `superposed.pdb` frame).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rigid_transform: Option<[[f64; 4]; 3]>,
    pub scores: Scores,
    pub pus: Vec<Pu>,
    /// The whole Protein Unit hierarchy: spans of each Peeling level.
    pub pu_levels: Vec<Vec<Span>>,
    pub bodies: Vec<Body>,
    /// Rigid groups of bodies that move under the same superposition.
    pub rigid_groups: Vec<RigidGroup>,
    /// Body numbers in the order they appear along the rigid structure.
    pub body_order: Vec<usize>,
    pub gaps: Vec<Gap>,
    /// Stretches of aligned pairs farther than 5 Å apart after superposition.
    pub local_deviations: Vec<LocalDeviation>,
    /// Junctions between bodies consecutive along the peeled sequence.
    pub junctions: Vec<Junction>,
    pub topology: Topology,
    pub findings: Vec<Finding>,
    /// Alternative peeling direction when both directions were evaluated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub other_direction: Option<OtherDirection>,
    /// Which chains are aligned end to end.
    pub mode: Mode,
    /// Single-rigid-body transform oriented as `peeled -> rigid`.
    #[serde(skip)]
    pub rigid_tr: Option<Transform>,
    /// Gain of the connected run over the rigid solution (`ConnSolution::gain`).
    #[serde(skip)]
    pub conn_gain: f64,
    #[serde(skip)]
    pub columns: Vec<Column>,
}

/// Character of a body or PU number in one-character tracks: 1-9, then a, b…
pub fn track_char(n: usize) -> char {
    match n {
        1..=9 => (b'0' + n as u8) as char,
        10..=35 => (b'a' + (n - 10) as u8) as char,
        _ => '*',
    }
}

impl Summary {
    /// Input by label (1 or 2).
    pub fn input(&self, label: usize) -> &Input {
        &self.inputs[label - 1]
    }

    /// The E-values for a search of `n` structures (at least 1).
    pub fn with_db_size(mut self, n: u64) -> Self {
        self.scores.set_db_size(n);
        self
    }

    /// Number of distinct superpositions of the bodies: with shared
    /// transforms, the bodies of one rigid group share one.
    pub fn superpositions(&self) -> usize {
        let mut seen: Vec<&Transform> = Vec::new();
        for b in &self.bodies {
            if !seen.iter().any(|t| t.r == b.tr.r && t.t == b.tr.t) {
                seen.push(&b.tr);
            }
        }
        seen.len()
    }

    /// How the bodies were moved, for the reports.
    pub fn movement(&self) -> String {
        let (n, k) = (self.bodies.len(), self.superpositions());
        if k == n {
            "moved independently".to_string()
        } else if k == 1 {
            "reordered, moved by one superposition".to_string()
        } else {
            format!("moved by {k} superpositions; bodies sharing one move together")
        }
    }

    /// Body by number (1-based).
    pub fn body(&self, number: usize) -> &Body {
        &self.bodies[number - 1]
    }

    /// Residue index of structure `label` in a column.
    pub fn idx(&self, c: &Column, label: usize) -> Option<usize> {
        if label == self.peeled {
            c.p
        } else {
            c.r
        }
    }

    /// Aligned row of structure `label` (one-letter codes, '-' for gaps).
    pub fn row(&self, label: usize) -> String {
        let inp = self.input(label);
        self.columns
            .iter()
            .map(|c| self.idx(c, label).map_or('-', |i| inp.aa(i)))
            .collect()
    }
    /// Sequence names for alignment files: no whitespace, and distinct even
    /// when both structures have the same name.
    pub fn seq_names(&self) -> [String; 2] {
        let clean = |n: &str| n.split_whitespace().collect::<Vec<_>>().join("_");
        let (a, b) = (clean(&self.inputs[0].name), clean(&self.inputs[1].name));
        if a == b {
            [format!("{a}_1"), format!("{b}_2")]
        } else {
            [a, b]
        }
    }

    /// "B2(104-234),B1(1-103)": bodies in the rigid structure's order.
    pub fn order_desc(&self) -> String {
        self.body_order
            .iter()
            .map(|&n| {
                let b = self.body(n);
                format!("B{n}({}-{})", b.start.resid, b.end.resid)
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    /// One-line description of structure `label` for file headers.
    pub fn describe(&self, label: usize) -> String {
        let inp = self.input(label);
        if label == self.peeled {
            if self.bodies.len() == 1 {
                format!("[{label}] peeled (moved) as one rigid body")
            } else {
                format!(
                    "[{label}] peeled (moved); bodies {} in this order along {}; {}",
                    self.order_desc(),
                    self.input(self.rigid).name,
                    self.topology.words()
                )
            }
        } else {
            format!(
                "[{label}] rigid (fixed); residues {}-{}",
                inp.resid[0],
                inp.resid[inp.length - 1]
            )
        }
    }

    /// The aligned pairs (residue indices of structures 1 and 2, in column
    /// order) and how many of them hold the same residue type, as `aln_stats`
    /// counts the identity.
    pub fn aligned_pairs(&self) -> (Vec<(usize, usize)>, usize) {
        let mut pairs = Vec::new();
        let mut ident = 0;
        for c in &self.columns {
            if let (Some(x), Some(y)) = (self.idx(c, 1), self.idx(c, 2)) {
                pairs.push((x, y));
                if self.inputs[0].aa(x) == self.inputs[1].aa(y) {
                    ident += 1;
                }
            }
        }
        (pairs, ident)
    }

    /// BLAST/Foldseek-style statistics of `cols`, from the first to the last
    /// aligned column.
    pub fn aln_stats(&self, cols: &[Column]) -> AlnStats {
        let (Some(f), Some(l)) = (
            cols.iter().position(|c| c.aligned()),
            cols.iter().rposition(|c| c.aligned()),
        ) else {
            return AlnStats {
                fident: 0.0,
                alnlen: 0,
                mismatch: 0,
                gapopen: 0,
                start: [0, 0],
                end: [0, 0],
            };
        };
        let span = &cols[f..=l];
        let (mut n, mut ident, mut gapopen) = (0usize, 0usize, 0usize);
        let (mut gap1, mut gap2) = (false, false);
        for c in span {
            let (i1, i2) = (self.idx(c, 1), self.idx(c, 2));
            if let (Some(x), Some(y)) = (i1, i2) {
                n += 1;
                if self.inputs[0].aa(x) == self.inputs[1].aa(y) {
                    ident += 1;
                }
            }
            if i1.is_none() && !gap1 {
                gapopen += 1;
            }
            if i2.is_none() && !gap2 {
                gapopen += 1;
            }
            gap1 = i1.is_none();
            gap2 = i2.is_none();
        }
        let pos = |c: &Column, label: usize| self.idx(c, label).map_or(0, |i| i + 1);
        AlnStats {
            fident: ident as f64 / n as f64,
            alnlen: span.len(),
            mismatch: n - ident,
            gapopen,
            start: [pos(&cols[f], 1), pos(&cols[f], 2)],
            end: [pos(&cols[l], 1), pos(&cols[l], 2)],
        }
    }

    /// Columns from the first to the last aligned pair of body `number`
    /// (contiguous in the chimera).
    pub fn body_columns(&self, number: usize) -> &[Column] {
        let is = |c: &Column| c.aligned() && c.body == Some(number);
        match (
            self.columns.iter().position(is),
            self.columns.iter().rposition(is),
        ) {
            (Some(f), Some(l)) => &self.columns[f..=l],
            _ => &[],
        }
    }
}

fn input(label: usize, p: &Prepared, path: Option<&Path>) -> Input {
    Input {
        label,
        name: p.s.name.clone(),
        path: path.map(|x| x.display().to_string()),
        chain: p.s.chain.clone(),
        model: p.s.model_num(),
        models_total: p.s.total_models(),
        warnings: p.s.warnings.clone(),
        length: p.len(),
        sequence: String::from_utf8_lossy(&p.s.seq).into_owned(),
        resid: p.s.resid.clone(),
    }
}

/// Per-body sums over its aligned pairs.
struct Acc {
    n: usize,
    core: usize,
    sq: f64,
    ident: usize,
    kern: f64,
    tmin: usize,
    tmax: usize,
    first: Option<(usize, usize)>,
    last: Option<(usize, usize)>,
}

/// Build the summary of `r`, the alignment of `a` (structure 1) with `b`.
pub fn build(r: &PairResult, a: &Prepared, b: &Prepared, paths: [Option<&Path>; 2]) -> Summary {
    build_with(r, a, b, paths, None, true)
}

/// `build` without the probability of homology (None), where it would be
/// dropped: the contacts it counts cost time.
pub fn build_no_prob(
    r: &PairResult,
    a: &Prepared,
    b: &Prepared,
    paths: [Option<&Path>; 2],
) -> Summary {
    build_with(r, a, b, paths, None, false)
}

/// `fold_inputs::StructInputs::of` the C-alpha atoms `ca`, kept by each thread for the last two
/// structures it was asked for: a search asks for its query at every pair, and the lists cost a
/// pass over every pair of residues. A kept entry is used only for the same coordinates
/// (compared one by one), so the lists are those `StructInputs::of` would make; they are not kept
/// in the structures themselves (in every structure of a database they would grow the memory of
/// a large search by a third or more).
fn struct_inputs(ca: &[V3]) -> std::sync::Arc<crate::fold_inputs::StructInputs> {
    use crate::fold_inputs::StructInputs;
    use std::cell::RefCell;
    use std::sync::Arc as Rc;
    type Kept = Option<(Vec<V3>, Rc<StructInputs>)>;
    thread_local! {
        /// The last two structures asked for, the latest first.
        static LAST: RefCell<[Kept; 2]> = const { RefCell::new([None, None]) };
    }
    LAST.with(|last| {
        let mut last = last.borrow_mut();
        let same = |k: &Kept| k.as_ref().is_some_and(|(c, _)| c.as_slice() == ca);
        if same(&last[0]) {
            return last[0].as_ref().unwrap().1.clone();
        }
        if !same(&last[1]) {
            last[1] = Some((ca.to_vec(), Rc::new(StructInputs::of(ca))));
        }
        last.swap(0, 1);
        last[0].as_ref().unwrap().1.clone()
    })
}

/// `build` with the significance of `r` when the caller has computed it
/// already (`sig`: `output::significance` of the same result and
/// structures), and the probability of homology only when `prob` (None
/// otherwise).
pub fn build_with(
    r: &PairResult,
    a: &Prepared,
    b: &Prepared,
    paths: [Option<&Path>; 2],
    sig: Option<Significance>,
    prob: bool,
) -> Summary {
    build_with_inputs(r, a, b, paths, sig, prob, [None, None])
}

/// `build_with`, where the caller has the contacts and neighbours of a structure
/// (`fold_inputs::StructInputs::of` its C-alpha atoms: `align::Target::inputs`): `given[0]` those
/// of `a`, `given[1]` those of `b`; the others are made here.
pub fn build_with_inputs(
    r: &PairResult,
    a: &Prepared,
    b: &Prepared,
    paths: [Option<&Path>; 2],
    sig: Option<Significance>,
    prob: bool,
    given: [Option<&std::sync::Arc<crate::fold_inputs::StructInputs>>; 2],
) -> Summary {
    let (mv, fx) = if r.reversed { (b, a) } else { (a, b) };
    let peeled = if r.reversed { 2 } else { 1 };
    let aln = &r.flex;
    let inputs = [input(1, a, paths[0]), input(2, b, paths[1])];
    let (pin, rin) = (&inputs[peeled - 1], &inputs[2 - peeled]);

    let hl = output::headline_len(r, aln, None);
    let st = output::stats(aln, mv, fx, hl);
    let (tm_1, tm_2) = if r.reversed {
        (st.tm_t, st.tm_q)
    } else {
        (st.tm_q, st.tm_t)
    };
    let tm_flex_max = if a.len() >= b.len() { tm_1 } else { tm_2 };
    let (rmv, rfx) = if r.rigid_reversed { (b, a) } else { (a, b) };
    let rst = output::stats(&r.rigid, rmv, rfx, r.lnorm);
    let (tm_rigid_1, tm_rigid_2) = if r.rigid_reversed {
        (rst.tm_t, rst.tm_q)
    } else {
        (rst.tm_q, rst.tm_t)
    };
    let tm_rigid_max = if a.len() >= b.len() {
        tm_rigid_1
    } else {
        tm_rigid_2
    };
    let conn = output::conn_solution(r, a, b);
    let mut scores = Scores {
        tm_flex: st.tm_min,
        tm_flex_1: tm_1,
        tm_flex_2: tm_2,
        tm_flex_max,
        tm_rigid: output::tm_rigid(r, a, b),
        tm_rigid_max,
        tm_rigid_1,
        tm_rigid_2,
        rigid_n_aligned: rst.n_aligned,
        rigid_n_core: rst.n_core,
        rigid_rmsd_core: rst.rmsd_core,
        rigid_seq_id: rst.seq_id,
        tm_conn: conn.tm,
        n_conn: conn.n,
        n_aligned: st.n_aligned,
        n_core: st.n_core,
        rmsd_core: st.rmsd_core,
        seq_id: st.seq_id,
        fident: 0.0,
        seq_id_global: 0.0,
        n_distant: st.n_aligned.saturating_sub(st.n_core),
        max_dist: 0.0,
        lnorm: hl,
        alntmscore: output::stats(aln, mv, fx, output::hit_len(aln, None)).tm_min,
        qcov: st.n_core as f64 / a.len().max(1) as f64,
        tcov: st.n_core as f64 / b.len().max(1) as f64,
        raw_flex: r.flex.raw,
        raw_rigid: r.rigid.raw,
        raw_conn: conn.raw,
        tm_rigid_min: output::tm_rigid_min(r, a, b),
        evalue: 0.0,
        bits: 0.0,
        evalue_conn: 0.0,
        evalue_comb: 0.0,
        db_size: 1,
        evalue_upper: 0.0,
        evalue_basis: "",
        prob: None,
        prob_logodds: None,
        prob_gate: None,
        significance: sig.unwrap_or_else(|| {
            evalue::significance(
                r.mode,
                &a.descriptors(),
                &b.descriptors(),
                r.rigid.raw,
                conn.raw,
            )
        }),
    };
    scores.set_db_size(1);

    // Protein Units: finest Peeling level of the peeled structure
    let tree = &mv.tree;
    let pus: Vec<Pu> = tree
        .leaves
        .iter()
        .enumerate()
        .map(|(k, &n)| {
            let nd = &tree.nodes[n];
            Pu {
                number: k + 1,
                start: pin.res(nd.start),
                end: pin.res(nd.end),
                s: nd.start,
                e: nd.end,
            }
        })
        .collect();
    let pu_levels = tree
        .levels
        .iter()
        .map(|lv| {
            lv.iter()
                .map(|&n| Span {
                    start: pin.res(tree.nodes[n].start),
                    end: pin.res(tree.nodes[n].end),
                })
                .collect()
        })
        .collect();
    let mut pu_of = vec![None; mv.len()];
    for u in &pus {
        for x in pu_of.iter_mut().take(u.e + 1).skip(u.s) {
            *x = Some(u.number);
        }
    }

    // bodies: numbered along the peeled sequence, ranked along the rigid one
    let nseg = aln.segs.len();
    let mut by_start: Vec<usize> = (0..nseg).collect();
    by_start.sort_by_key(|&s| aln.segs[s].qs);
    let mut number = vec![0usize; nseg];
    for (k, &s) in by_start.iter().enumerate() {
        number[s] = k + 1;
    }
    let mut rank = vec![0usize; nseg];
    for (k, &s) in aln.order.iter().enumerate() {
        rank[s] = k + 1;
    }
    let mut body_of = vec![None; mv.len()];
    for (s, sg) in aln.segs.iter().enumerate() {
        for x in body_of.iter_mut().take(sg.qe + 1).skip(sg.qs) {
            *x = Some(number[s]);
        }
    }

    // aligned pairs and their distance after superposition
    let inv = 1.0 / tm::d0(hl).powi(2);
    let mut partner: Vec<Option<(usize, f64)>> = vec![None; mv.len()];
    let mut pair_d2: Vec<f64> = Vec::with_capacity(aln.pairs.len());
    let mut ident_all = 0usize;
    let mut max_dist = 0.0f64;
    let mut acc: Vec<Acc> = (0..nseg)
        .map(|_| Acc {
            n: 0,
            core: 0,
            sq: 0.0,
            ident: 0,
            kern: 0.0,
            tmin: usize::MAX,
            tmax: 0,
            first: None,
            last: None,
        })
        .collect();
    for (k, &(i, j)) in aln.pairs.iter().enumerate() {
        let (i, j) = (i as usize, j as usize);
        let s = aln.pair_seg[k] as usize;
        let d = dist(&aln.segs[s].tr.apply(&mv.s.ca[i]), &fx.s.ca[j]);
        let d2 = d * d;
        pair_d2.push(d2);
        max_dist = max_dist.max(d);
        if mv.s.seq[i] == fx.s.seq[j] {
            ident_all += 1;
        }
        partner[i] = Some((j, d));
        let x = &mut acc[s];
        x.n += 1;
        x.kern += tm::kernel(d2, inv);
        x.tmin = x.tmin.min(j);
        x.tmax = x.tmax.max(j);
        if d <= 5.0 {
            x.core += 1;
            x.sq += d2;
            if mv.s.seq[i] == fx.s.seq[j] {
                x.ident += 1;
            }
            if x.first.is_none_or(|(fi, _)| i < fi) {
                x.first = Some((i, j));
            }
            if x.last.is_none_or(|(li, _)| i > li) {
                x.last = Some((i, j));
            }
        }
    }
    scores.fident = if st.n_aligned > 0 {
        ident_all as f64 / st.n_aligned as f64
    } else {
        0.0
    };
    scores.seq_id_global = ident_all as f64 / a.len().min(b.len()).max(1) as f64;
    scores.max_dist = max_dist;
    // Standalone per-body TM-scores (scaled and normalised by body length and
    // by max(body length, aligned target span)).
    let body_inv: Vec<(f64, usize, f64, usize)> = (0..nseg)
        .map(|s| {
            let blen = (aln.segs[s].qe + 1 - aln.segs[s].qs).max(1);
            let tspan = if acc[s].n > 0 {
                acc[s].tmax + 1 - acc[s].tmin
            } else {
                blen
            };
            let lmax = blen.max(tspan);
            (
                1.0 / tm::d0(lmax).powi(2),
                lmax,
                1.0 / tm::d0(blen).powi(2),
                blen,
            )
        })
        .collect();
    let mut body_kern_max = vec![0.0f64; nseg];
    let mut body_kern_peeled = vec![0.0f64; nseg];
    for (k, &d2) in pair_d2.iter().enumerate() {
        let s = aln.pair_seg[k] as usize;
        let (inv_max, _, inv_peeled, _) = body_inv[s];
        body_kern_max[s] += tm::kernel(d2, inv_max);
        body_kern_peeled[s] += tm::kernel(d2, inv_peeled);
    }
    let tr_rows = |t: &Transform| {
        [
            [t.r[0][0], t.r[0][1], t.r[0][2], t.t[0]],
            [t.r[1][0], t.r[1][1], t.r[1][2], t.t[1]],
            [t.r[2][0], t.r[2][1], t.r[2][2], t.t[2]],
        ]
    };
    let bodies: Vec<Body> = by_start
        .iter()
        .map(|&s| {
            let sg = &aln.segs[s];
            let x = &acc[s];
            let (_, lmax, _, blen) = body_inv[s];
            let pus = pus
                .iter()
                .filter(|u| {
                    let ov = u.e.min(sg.qe) as isize - u.s.max(sg.qs) as isize + 1;
                    ov > 0 && 2 * ov as usize > u.e - u.s + 1
                })
                .map(|u| u.number)
                .collect();
            let t = &sg.tr;
            Body {
                number: number[s],
                start: pin.res(sg.qs),
                end: pin.res(sg.qe),
                pus,
                rank: rank[s],
                target: (x.n > 0).then(|| Span {
                    start: rin.res(x.tmin),
                    end: rin.res(x.tmax),
                }),
                n_aligned: x.n,
                n_core: x.core,
                rmsd_core: if x.core > 0 {
                    (x.sq / x.core as f64).sqrt()
                } else {
                    0.0
                },
                seq_id: if x.core > 0 {
                    x.ident as f64 / x.core as f64
                } else {
                    0.0
                },
                tm_share: x.kern / hl as f64,
                tm_body: body_kern_max[s] / lmax as f64,
                tm_body_peeled: body_kern_peeled[s] / blen as f64,
                group: 1,
                transform: tr_rows(t),
                s: sg.qs,
                e: sg.qe,
                tr: *t,
                first_core: x.first,
                last_core: x.last,
            }
        })
        .collect();
    let body_order: Vec<usize> = aln.order.iter().map(|&s| number[s]).collect();

    // columns: bodies concatenated along the rigid structure (the chimera)
    let mut chim: Vec<usize> = Vec::with_capacity(mv.len());
    for &s in &aln.order {
        chim.extend(aln.segs[s].qs..=aln.segs[s].qe);
    }
    // residues outside every body (not expected: bodies cover the chain) go
    // right after their predecessor in sequence
    let mut covered = vec![false; mv.len()];
    for &i in &chim {
        covered[i] = true;
    }
    for i in 0..mv.len() {
        if !covered[i] {
            let at = if i == 0 {
                0
            } else {
                chim.iter()
                    .position(|&x| x == i - 1)
                    .map_or(chim.len(), |p| p + 1)
            };
            chim.insert(at, i);
        }
    }
    let col = |p: Option<usize>, r: Option<usize>, dist: Option<f64>| Column {
        p,
        r,
        body: p.and_then(|i| body_of[i]),
        pu: p.and_then(|i| pu_of[i]),
        dist,
    };
    let mut columns = Vec::with_capacity(mv.len() + fx.len());
    let mut tnext = 0usize;
    for &i in &chim {
        match partner[i] {
            Some((j, d)) => {
                while tnext < j {
                    columns.push(col(None, Some(tnext), None));
                    tnext += 1;
                }
                columns.push(col(Some(i), Some(j), Some(d)));
                tnext = j + 1;
            }
            None => columns.push(col(Some(i), None, None)),
        }
    }
    while tnext < fx.len() {
        columns.push(col(None, Some(tnext), None));
        tnext += 1;
    }

    // gaps: runs of unaligned residues of each structure, in its own order;
    // with local coverage, residues of the peeled structure outside every body
    // form runs of their own, outside the hit. Split a run across chain breaks
    // (missing or pLDDT-masked residues) so reported residue spans never jump
    // across removed positions; keep the unsplit internal-indel count for the
    // homology model trained on it.
    let mut gaps = Vec::new();
    let mut raw_n_indels = 0usize;
    for label in [1usize, 2] {
        let inp = &inputs[label - 1];
        let st_ref = if label == 1 { &a.s } else { &b.s };
        let n = inp.length;
        let local = !r.mode.end_to_end()[label - 1];
        let mut aligned = vec![false; n];
        let mut body_at = vec![None; n];
        for c in columns.iter().filter(|c| c.aligned()) {
            let i = (if label == peeled { c.p } else { c.r }).expect("aligned column");
            aligned[i] = true;
            body_at[i] = c.body;
        }
        let outside: Vec<bool> = (0..n)
            .map(|i| local && label == peeled && body_of[i].is_none())
            .collect();
        let mut i = 0;
        while i < n {
            if aligned[i] {
                i += 1;
                continue;
            }
            let s0 = i;
            while i < n && !aligned[i] && outside[i] == outside[s0] {
                i += 1;
            }
            let e0 = i - 1;
            let raw_kind = if s0 == 0 {
                GapKind::NTerminal
            } else if e0 == n - 1 {
                GapKind::CTerminal
            } else {
                GapKind::Internal
            };
            let raw_outside = outside[s0] || (local && raw_kind != GapKind::Internal);
            if raw_kind == GapKind::Internal && e0 - s0 + 1 >= INDEL_MIN && !raw_outside {
                raw_n_indels += 1;
            }
            // Split this unaligned span at chain breaks (step > 1).
            let mut s = s0;
            while s <= e0 {
                let mut e = s;
                while e < e0 && st_ref.step(e + 1) <= 1 {
                    e += 1;
                }
                let kind = if s == 0 {
                    GapKind::NTerminal
                } else if e == n - 1 {
                    GapKind::CTerminal
                } else {
                    GapKind::Internal
                };
                // unaligned ends of a local structure are outside the hit too
                let outside_hit = outside[s] || (local && kind != GapKind::Internal);
                gaps.push(Gap {
                    structure: label,
                    start: inp.res(s),
                    end: inp.res(e),
                    length: e - s + 1,
                    kind,
                    left_body: s.checked_sub(1).and_then(|k| body_at[k]),
                    right_body: if e + 1 < n { body_at[e + 1] } else { None },
                    outside_hit,
                    s,
                    e,
                });
                s = e + 1;
            }
        }
    }

    let rigid_peeled = if r.rigid_reversed { 2 } else { 1 };
    let rigid_tr = r.rigid.segs.first().map(|sg| {
        if rigid_peeled == peeled {
            sg.tr
        } else {
            sg.tr.inverse()
        }
    });
    let other_direction = r.other_direction.map(|d| OtherDirection {
        peeled: d.peeled,
        n_bodies: d.n_bodies,
        tm_flex: d.tm_flex,
        objective: d.objective,
        chosen_objective: r.chosen_objective,
    });
    let mut s = Summary {
        inputs,
        peeled,
        rigid: 3 - peeled,
        superpositions: 1,
        rigid_peeled,
        rigid_transform: rigid_tr.as_ref().map(tr_rows),
        scores,
        pus,
        pu_levels,
        bodies,
        rigid_groups: Vec::new(),
        body_order,
        gaps,
        local_deviations: Vec::new(),
        junctions: Vec::new(),
        topology: Topology::Sequential,
        findings: Vec::new(),
        other_direction,
        mode: r.mode,
        rigid_tr,
        conn_gain: conn.gain,
        columns,
    };
    s.analyse(&mv.s, &fx.s.ca);
    // the probability of homology: learned in global mode only
    if prob && r.mode == Mode::Global {
        let fident = s.aln_stats(&s.columns).fident;
        let (pairs, ident) = s.aligned_pairs();
        // the contacts and neighbours of each structure, read by the features and by the gate
        let ia = given[0].cloned().unwrap_or_else(|| struct_inputs(&a.s.ca));
        let ib = given[1].cloned().unwrap_or_else(|| struct_inputs(&b.s.ca));
        let (ia, ib) = (&*ia, &*ib);
        let x =
            output::homology_features(r, a, b, &s.scores, fident, raw_n_indels, &pairs, (ia, ib));
        let full = homology::logodds(&x);
        // where the alignment keeps almost no 3D contact, the sequence model decides (not where it is too small for any
        // pair of its aligned residues to be one)
        let (kept, possible) = homology::contact_counts_with(&pairs, &b.s.ca, ia, ib);
        let g = homology::gate(kept, pairs.len(), possible);
        let lo = if g > 0.0 {
            let seq = homology::seq_logodds(ident, pairs.len(), a.len(), b.len());
            homology::gated(full, g, seq)
        } else {
            full
        };
        s.scores.prob_logodds = Some(lo).filter(|v| v.is_finite());
        s.scores.prob = s.scores.prob_logodds.map(homology::prob);
        s.scores.prob_gate = s.scores.prob_logodds.map(|_| g);
    }
    s
}
/// Topology from the ranks along the rigid structure of bodies taken in
/// sequence order: in order, a cyclic rotation, or another permutation.
pub fn classify_order(ranks: &[usize]) -> Topology {
    let m = ranks.len();
    if m < 2 || ranks.windows(2).all(|w| w[0] < w[1]) {
        return Topology::Sequential;
    }
    let mut sorted = ranks.to_vec();
    sorted.sort_unstable();
    let pos: Vec<usize> = ranks
        .iter()
        .map(|r| sorted.binary_search(r).expect("distinct ranks"))
        .collect();
    if (0..m).all(|k| pos[k] == (pos[0] + k) % m) {
        Topology::CircularPermutation
    } else {
        Topology::NonSequential
    }
}

impl Summary {
    /// Connectivity between bodies `a` < `b`: the rigid residues aligned to the
    /// last core residue of `a` and the first of `b` must be close enough for
    /// the peeled chain between them (the rule behind `tm_conn`).
    fn link(&self, a: usize, b: usize, peeled: &Structure, rigid_ca: &[V3]) -> Link {
        match (self.body(a).last_core, self.body(b).first_core) {
            (Some((ai, aj)), Some((bi, bj))) => {
                let d = dist(&rigid_ca[aj], &rigid_ca[bj]);
                let sep = peeled.sequence_separation(ai, bi);
                Link {
                    a,
                    b,
                    connected: bi > ai && junction_ok(d, sep),
                    distance: Some(d),
                    peeled_anchors: Some([
                        self.input(self.peeled).res(ai),
                        self.input(self.peeled).res(bi),
                    ]),
                    rigid_anchors: Some([
                        self.input(self.rigid).res(aj),
                        self.input(self.rigid).res(bj),
                    ]),
                    sequence_separation: Some(sep),
                    distance_limit: Some(junction_limit(sep)),
                }
            }
            _ => Link {
                a,
                b,
                connected: false,
                distance: None,
                peeled_anchors: None,
                rigid_anchors: None,
                sequence_separation: None,
                distance_limit: None,
            },
        }
    }

    fn analyse(&mut self, peeled: &Structure, rigid_ca: &[V3]) {
        let (junctions, topology, findings) = {
            let n = self.bodies.len();
            let junctions: Vec<Junction> = (1..n)
                .map(|a| {
                    let l = self.link(a, a + 1, peeled, rigid_ca);
                    let (ba, bb) = (self.body(a), self.body(a + 1));
                    Junction {
                        a,
                        b: a + 1,
                        connected: l.connected,
                        distance: l.distance,
                        peeled_anchors: l.peeled_anchors,
                        rigid_anchors: l.rigid_anchors,
                        sequence_separation: l.sequence_separation,
                        distance_limit: l.distance_limit,
                        angle: ba.tr.rotation_angle_to(&bb.tr).to_degrees(),
                        colinear: bb.rank == ba.rank + 1,
                        at: ba.end.clone(),
                    }
                })
                .collect();
            let topo: Vec<&Body> = self
                .bodies
                .iter()
                .filter(|b| b.n_core >= TOPO_MIN_CORE)
                .collect();
            let ranks: Vec<usize> = topo.iter().map(|b| b.rank).collect();
            let topology = classify_order(&ranks);
            let mut findings = Vec::new();
            if topology != Topology::Sequential {
                let broken: Vec<Link> = topo
                    .windows(2)
                    .map(|w| self.link(w[0].number, w[1].number, peeled, rigid_ca))
                    .filter(|l| !l.connected)
                    .collect();
                let supported = broken.is_empty();
                let m = topo.len();
                let mut by_rank: Vec<usize> = (0..m).collect();
                by_rank.sort_by_key(|&k| topo[k].rank);
                let order: Vec<usize> = by_rank.iter().map(|&k| topo[k].number).collect();
                findings.push(if topology == Topology::CircularPermutation {
                    // the last body in sequence is directly followed by the
                    // first one along the rigid structure: the peeled termini
                    // meet there; the rigid termini sit at the peeled junction
                    // before the first body along the rigid structure
                    let (first, last) = (topo[0], topo[m - 1]);
                    let peeled_termini_meet = match (&last.target, &first.target) {
                        (Some(l), Some(f)) => Some((l.end.clone(), f.start.clone())),
                        _ => None,
                    };
                    let f = by_rank[0];
                    let rigid_termini_at =
                        (f > 0).then(|| (topo[f - 1].end.clone(), topo[f].start.clone()));
                    Finding::CircularPermutation {
                        order,
                        supported,
                        broken,
                        peeled_termini_meet,
                        rigid_termini_at,
                    }
                } else {
                    Finding::NonSequential {
                        order,
                        supported,
                        broken,
                    }
                });
            }
            for j in &junctions {
                if j.colinear && j.connected && j.angle >= HINGE_MIN_ANGLE {
                    findings.push(Finding::Hinge {
                        junction: j.clone(),
                    });
                }
            }
            let indels = || {
                self.gaps
                    .iter()
                    .filter(|g| g.length >= INDEL_MIN && !g.outside_hit)
            };
            for g in indels() {
                if g.kind == GapKind::Internal {
                    findings.push(Finding::Insertion { gap: g.clone() });
                }
            }
            for g in indels() {
                if g.kind != GapKind::Internal {
                    findings.push(Finding::TerminalExtension { gap: g.clone() });
                }
            }
            for b in self.bodies.iter().filter(|b| b.n_core == 0) {
                findings.push(Finding::UnalignedBody { body: b.number });
            }
            let sc = &self.scores;
            let conn_gain = self.conn_gain;
            findings.push(Finding::FlexibilityGain {
                bodies: n,
                rigid: sc.tm_rigid,
                flexible: sc.tm_flex,
                conn_gain,
                clear: n > 1 && conn_gain >= CLEAR_GAIN,
            });
            if sc.tm_rigid_max < HOMOLOGY_HINT_BELOW {
                findings.push(Finding::HomologyHint {
                    tm_rigid_max: sc.tm_rigid_max,
                });
            }
            (junctions, topology, findings)
        };
        self.junctions = junctions;
        self.topology = topology;
        self.findings = findings;
        self.build_rigid_groups(peeled);
        self.build_local_deviations();
    }

    fn build_rigid_groups(&mut self, peeled: &Structure) {
        let same_tr = |a: &Transform, b: &Transform| {
            (0..3).all(|i| {
                (a.t[i] - b.t[i]).abs() < 1e-6
                    && (0..3).all(|j| (a.r[i][j] - b.r[i][j]).abs() < 1e-6)
            })
        };
        let mut raw: Vec<(Transform, Vec<usize>)> = Vec::new();
        for b in &self.bodies {
            if let Some((_, list)) = raw.iter_mut().find(|(t, _)| same_tr(t, &b.tr)) {
                list.push(b.number);
            } else {
                raw.push((b.tr, vec![b.number]));
            }
        }
        let mut groups: Vec<RigidGroup> = raw
            .into_iter()
            .map(|(tr, bodies)| {
                let mut residues = 0usize;
                let mut n_aligned = 0usize;
                let mut n_core = 0usize;
                let mut sq = 0.0f64;
                for &bn in &bodies {
                    let b = &self.bodies[bn - 1];
                    residues += b.e + 1 - b.s;
                    n_aligned += b.n_aligned;
                    n_core += b.n_core;
                    sq += b.rmsd_core * b.rmsd_core * b.n_core as f64;
                }
                RigidGroup {
                    number: 0,
                    bodies,
                    residues,
                    n_aligned,
                    n_core,
                    rmsd_core: if n_core > 0 {
                        (sq / n_core as f64).sqrt()
                    } else {
                        0.0
                    },
                    transform: [
                        [tr.r[0][0], tr.r[0][1], tr.r[0][2], tr.t[0]],
                        [tr.r[1][0], tr.r[1][1], tr.r[1][2], tr.t[1]],
                        [tr.r[2][0], tr.r[2][1], tr.r[2][2], tr.t[2]],
                    ],
                    motion_against_group1: None,
                    crossing_junctions: Vec::new(),
                    tr,
                }
            })
            .collect();
        groups.sort_by(|a, b| {
            b.n_core
                .cmp(&a.n_core)
                .then_with(|| b.residues.cmp(&a.residues))
                .then_with(|| a.bodies.first().cmp(&b.bodies.first()))
        });
        for (idx, g) in groups.iter_mut().enumerate() {
            g.number = idx + 1;
            for &bn in &g.bodies {
                self.bodies[bn - 1].group = g.number;
            }
        }
        if groups.len() > 1 {
            let ref_tr = groups[0].tr;
            for g in &mut groups[1..] {
                let mut pts: Vec<V3> = Vec::with_capacity(g.residues);
                for &bn in &g.bodies {
                    let b = &self.bodies[bn - 1];
                    pts.extend_from_slice(&peeled.ca[b.s..=b.e]);
                }
                g.motion_against_group1 = Some(screw_motion(&g.tr, &ref_tr, &pts));
            }
        }
        for j in &self.junctions {
            let ga = self.bodies[j.a - 1].group;
            let gb = self.bodies[j.b - 1].group;
            if ga != gb {
                if let Some(g) = groups.get_mut(ga - 1) {
                    g.crossing_junctions.push((j.a, j.b));
                }
                if let Some(g) = groups.get_mut(gb - 1) {
                    g.crossing_junctions.push((j.a, j.b));
                }
            }
        }
        self.superpositions = groups.len();
        self.rigid_groups = groups;
    }

    fn build_local_deviations(&mut self) {
        struct Run {
            body: Option<usize>,
            first1: usize,
            last1: usize,
            first2: usize,
            last2: usize,
            len: usize,
            sum: f64,
            max_d: f64,
            max1: usize,
            max2: usize,
        }
        let mut out = Vec::new();
        let flush = |run: Option<Run>, out: &mut Vec<LocalDeviation>| {
            if let Some(r) = run {
                if r.len >= 3 || r.max_d >= 8.0 {
                    out.push(LocalDeviation {
                        body: r.body,
                        start1: self.inputs[0].res(r.first1),
                        end1: self.inputs[0].res(r.last1),
                        start2: self.inputs[1].res(r.first2),
                        end2: self.inputs[1].res(r.last2),
                        length: r.len,
                        max_dist: r.max_d,
                        max_at1: self.inputs[0].res(r.max1),
                        max_at2: self.inputs[1].res(r.max2),
                        mean_dist: r.sum / r.len as f64,
                    });
                }
            }
        };
        let mut cur: Option<Run> = None;
        let mut gap_streak = 0usize;
        for c in &self.columns {
            match (self.idx(c, 1), self.idx(c, 2), c.dist) {
                (Some(i1), Some(i2), Some(d)) => {
                    if d > 5.0 {
                        let extend = cur
                            .as_ref()
                            .is_some_and(|r| r.body == c.body && gap_streak <= 2);
                        if extend {
                            let r = cur.as_mut().unwrap();
                            r.last1 = i1;
                            r.last2 = i2;
                            r.len += 1;
                            r.sum += d;
                            if d > r.max_d {
                                r.max_d = d;
                                r.max1 = i1;
                                r.max2 = i2;
                            }
                        } else {
                            flush(cur.take(), &mut out);
                            cur = Some(Run {
                                body: c.body,
                                first1: i1,
                                last1: i1,
                                first2: i2,
                                last2: i2,
                                len: 1,
                                sum: d,
                                max_d: d,
                                max1: i1,
                                max2: i2,
                            });
                        }
                        gap_streak = 0;
                    } else {
                        flush(cur.take(), &mut out);
                        gap_streak = 0;
                    }
                }
                _ => {
                    if cur.is_some() {
                        gap_streak += 1;
                        if gap_streak > 2 {
                            flush(cur.take(), &mut out);
                            gap_streak = 0;
                        }
                    }
                }
            }
        }
        flush(cur, &mut out);
        self.local_deviations = out;
    }

    /// Largest screw-axis rotation between rigid groups (degrees; 0 for one group).
    pub fn max_group_turn(&self) -> f64 {
        self.rigid_groups
            .iter()
            .filter_map(|g| g.motion_against_group1.map(|m| m.turn_deg))
            .fold(0.0, f64::max)
    }

    /// Compact findings for tables, e.g. "CP+;hinge:1;ins:2;gain" ("-": none).
    pub fn codes(&self) -> String {
        let mut v: Vec<String> = Vec::new();
        for f in &self.findings {
            match f {
                Finding::CircularPermutation { supported, .. } => {
                    v.push(format!("CP{}", if *supported { '+' } else { '-' }))
                }
                Finding::NonSequential { supported, .. } => {
                    v.push(format!("NS{}", if *supported { '+' } else { '-' }))
                }
                _ => {}
            }
        }
        let count = |f: fn(&Finding) -> bool| self.findings.iter().filter(|x| f(x)).count();
        for (name, n) in [
            ("hinge", count(|f| matches!(f, Finding::Hinge { .. }))),
            ("ins", count(|f| matches!(f, Finding::Insertion { .. }))),
            (
                "ext",
                count(|f| matches!(f, Finding::TerminalExtension { .. })),
            ),
            (
                "unaligned",
                count(|f| matches!(f, Finding::UnalignedBody { .. })),
            ),
        ] {
            if n > 0 {
                v.push(format!("{name}:{n}"));
            }
        }
        if self
            .findings
            .iter()
            .any(|f| matches!(f, Finding::FlexibilityGain { clear: true, .. }))
        {
            v.push("gain".to_string());
        }
        if v.is_empty() {
            "-".to_string()
        } else {
            v.join(";")
        }
    }

    /// Internal insertions of at least `INDEL_MIN` residues, both structures.
    pub fn n_indels(&self) -> usize {
        self.gaps
            .iter()
            .filter(|g| g.kind == GapKind::Internal && g.length >= INDEL_MIN && !g.outside_hit)
            .count()
    }

    /// Largest rotation between consecutive bodies (degrees; 0 for one body).
    pub fn max_angle(&self) -> f64 {
        self.junctions.iter().map(|j| j.angle).fold(0.0, f64::max)
    }
}
