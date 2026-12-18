//! Named output columns of `pairs` and `search` (`--columns`) and the
//! output formats (`--format`): TSV with a header, JSON Lines, or one
//! BLAST-tabular line per rigid body. The default TSV columns are the 20
//! core alignment columns, then `ms`, the E-value columns and the
//! probability of homology.

use std::fmt::Write as _;

use anyhow::{anyhow, bail, Result};

use crate::align::{Mode, PairResult};
use crate::evalue::{self, Significance};
use crate::formats;
use crate::homology;
use crate::output;
use crate::prep::Prepared;
use crate::summary::{self, AlnStats, Summary};

/// The 20 core alignment columns, in order (`output::TSV_HEADER`).
pub const LEGACY: [&str; 20] = [
    "query",
    "target",
    "len_q",
    "len_t",
    "tm_flex",
    "tm_flex_q",
    "tm_flex_t",
    "tm_rigid",
    "tm_rigid_max",
    "tm_conn",
    "n_conn",
    "n_bodies",
    "n_aligned",
    "n_core",
    "rmsd_core",
    "seq_id",
    "peeled",
    "bodies",
    "conn_peeled",
    "conn_bodies",
];

/// The E-value columns, appended to the default TSV columns.
pub const EVALUE: [&str; 3] = ["evalue", "bits", "evalue_conn"];

/// The probability of homology, appended after the E-values.
pub const PROB: [&str; 1] = ["prob"];

/// Every column with its description.
pub const COLUMNS: &[(&str, &str)] = &[
    ("query", "name of structure 1"),
    ("target", "name of structure 2"),
    ("len_q", "length of structure 1 (residues)"),
    ("len_t", "length of structure 2 (residues)"),
    ("tm_flex", "flexible TM-score normalised by the shorter chain"),
    ("tm_flex_q", "flexible TM-score normalised by structure 1"),
    ("tm_flex_t", "flexible TM-score normalised by structure 2"),
    ("tm_rigid", "best rigid TM-score, normalised by the shorter chain"),
    ("tm_rigid_max", "rigid TM-score normalised by the longer chain (0.5 or more: usually the same fold)"),
    ("tm_conn", "connectivity-aware flexible TM-score, normalised by the longer chain"),
    ("n_conn", "rigid bodies of the connected run scored by tm_conn"),
    ("n_bodies", "rigid bodies of the flexible solution"),
    ("n_aligned", "aligned residue pairs"),
    ("n_core", "aligned pairs within 5 A"),
    ("rmsd_core", "RMSD of the pairs within 5 A"),
    ("seq_id", "sequence identity of the pairs within 5 A"),
    ("peeled", "structure cut into bodies (1 or 2)"),
    ("bodies", "start-end:start-end per body (peeled first, author numbering), in the rigid structure's order"),
    ("conn_peeled", "structure cut into bodies in the connected run"),
    ("conn_bodies", "bodies of the connected run, as in bodies"),
    ("ms", "alignment time (milliseconds)"),
    ("transforms", "per-body rotation and translation r11,..,r33,t1,t2,t3 (';' between bodies, rigid order)"),
    ("qlen", "length of structure 1 (Foldseek name of len_q)"),
    ("tlen", "length of structure 2 (Foldseek name of len_t)"),
    ("fident", "identical aligned pairs / aligned pairs"),
    ("alnlen", "alignment columns from the first to the last aligned pair"),
    ("mismatch", "aligned non-identical pairs"),
    ("gapopen", "gap openings between the first and the last aligned pair"),
    ("qstart", "first aligned position of structure 1 (1-based sequence position)"),
    ("qend", "last aligned position of structure 1"),
    ("tstart", "first aligned position of structure 2"),
    ("tend", "last aligned position of structure 2"),
    ("qaln", "aligned sequence of structure 1 (columns follow the rigid structure)"),
    ("taln", "aligned sequence of structure 2"),
    ("topology", "sequential, circular_permutation or non_sequential"),
    ("body_order", "body numbers in the rigid structure's order, e.g. 2,1"),
    ("findings", "compact findings, e.g. CP+;hinge:1;ins:2;gain ('-': none)"),
    ("n_indels", "internal insertions of at least 5 residues, both structures"),
    ("max_hinge_angle", "largest rotation between consecutive bodies (degrees)"),
    ("mode", "alignment mode: global, local, gloloc or locglo"),
    ("alntmscore", "flexible TM-score normalised by the hit (local mode: tm_flex)"),
    ("qcov", "fraction of structure 1 aligned within 5 A"),
    ("tcov", "fraction of structure 2 aligned within 5 A"),
    ("tm_rigid_min", "rigid solution normalised by the shorter chain (tm_rigid in global mode)"),
    ("evalue", "E-value of the rigid solution (its kernel sum, raw_rigid in the JSON outputs): unrelated structures expected to score as high in a database of --db-size structures"),
    ("bits", "-log2 of the P-value of evalue (evalue = db_size 2^-bits)"),
    ("evalue_conn", "E-value of the connected solution (its kernel sum, raw_conn in the JSON outputs)"),
    ("evalue_comb", "combined E-value: twice the smaller of evalue and evalue_conn (Bonferroni)"),
    ("evalue_upper", "upper limit of evalue: the calibration fitted again on draws of the fold groups (97.5th percentile)"),
    ("evalue_basis", "what evalue rests on: table (inside the recalibration table); tail (below the end of that table: tail model scaled by the end-of-table recalibration factor); range (a structure outside the range the null was fitted on)"),
    ("evalue_conn_upper", "upper limit of evalue_conn: the connected null fitted again on draws of the fold groups (97.5th percentile)"),
    ("evalue_conn_basis", "what evalue_conn rests on (table, tail, or range; as evalue_basis)"),
    ("pvalue", "P-value of the rigid solution, four significant digits (evalue = db_size x pvalue)"),
    ("pvalue_conn", "P-value of the connected solution, four significant digits"),
    ("prob", "homology score between 0 and 1: ranks hits by how likely the two structures are to be homologous (a superfamily-level group in common), same-fold analogs above other folds in the twilight zone; not a calibrated probability; learned on 19,574 experimental domains with no SCOPe40 domain or relative, in global mode with the default settings: NA in the other modes and with other alignment settings; where the alignment keeps almost no 3D contact (see prob_gate), read from the sequence identity instead of the superposition"),
    ("prob_logodds", "natural log-odds of prob (the order of the pairs, to three decimals; add ln(s/(1-s)) - ln(0.0152/0.9848) for a search in which a share s of the pairs are homologous)"),
    ("prob_gate", "weight of the sequence model in the log-odds of prob, in place of the superposition's: 1 - m1 / 0.05 clipped to [0, 1], m1 the 3D contacts the alignment keeps per aligned pair (C-alpha within 8 A, six or more residues apart, in contact in both structures); 0 for most pairs, 1 where no contact is kept, and 0 where the alignment is too small for any two of its aligned residues to be six or more apart: no contact is possible there, which is no evidence of none"),
    ("tm_flex_max", "flexible TM-score normalised by the longer chain (directly comparable to tm_rigid_max and tm_conn)"),
    ("tm_rigid_q", "best rigid TM-score normalised by structure 1 (query)"),
    ("tm_rigid_t", "best rigid TM-score normalised by structure 2 (target)"),
    ("rigid_n_aligned", "aligned residue pairs of the single rigid superposition"),
    ("rigid_n_core", "aligned residue pairs within 5 A under the single rigid superposition"),
    ("rigid_rmsd_core", "RMSD of the pairs within 5 A under the single rigid superposition"),
    ("seq_id_global", "identical aligned pairs / shorter chain length"),
    ("n_distant", "aligned residue pairs farther than 5 A apart after superposition"),
    ("max_dist", "largest C-alpha distance (A) among aligned residue pairs"),
    ("n_groups", "number of distinct rigid groups (superpositions) in the flexible alignment"),
    ("max_group_turn", "largest screw-axis rotation between rigid groups (degrees)"),
];

/// Columns that need the summary of the alignment.
const FROM_SUMMARY: [&str; 30] = [
    "tm_rigid_min",
    "tm_flex_max",
    "tm_rigid_q",
    "tm_rigid_t",
    "rigid_n_aligned",
    "rigid_n_core",
    "rigid_rmsd_core",
    "seq_id_global",
    "n_distant",
    "max_dist",
    "n_groups",
    "max_group_turn",
    "alntmscore",
    "qcov",
    "tcov",
    "fident",
    "alnlen",
    "mismatch",
    "gapopen",
    "qstart",
    "qend",
    "tstart",
    "tend",
    "qaln",
    "taln",
    "topology",
    "body_order",
    "findings",
    "n_indels",
    "max_hinge_angle",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum FormatMode {
    /// Tab-separated, one line per pair, with a header
    Tsv,
    /// JSON Lines: one JSON object per pair
    Jsonl,
    /// BLAST tabular: one line per rigid body, no header
    M8,
}

/// What `pairs` and `search` write for each pair.
#[derive(Clone, Debug)]
pub struct OutputSpec {
    pub mode: FormatMode,
    /// Columns (TSV mode only).
    pub cols: Vec<&'static str>,
    /// Structures searched, for the E-values (at least 1).
    pub db_size: u64,
    /// Pairs whose E-value (`evalue`) is larger are not written.
    pub max_evalue: Option<f64>,
    /// The alignments are made with the settings the probability of homology
    /// was learned with (`AlignParams::learned_for_prob`): otherwise `prob` is NA.
    pub prob_learned: bool,
}

impl OutputSpec {
    /// `format_output`: comma-separated column names (None: the 20 core columns,
    /// `ms`, the E-values and the probability of homology). E-values for one
    /// structure searched, no filter.
    pub fn new(mode: FormatMode, format_output: Option<&str>) -> Result<Self> {
        let cols: Vec<&'static str> = match format_output {
            None if mode == FormatMode::Tsv => LEGACY
                .iter()
                .copied()
                .chain(["ms"])
                .chain(EVALUE)
                .chain(PROB)
                .collect(),
            None => Vec::new(),
            Some(_) if mode != FormatMode::Tsv => {
                bail!("--columns applies to --format tsv only")
            }
            Some(list) => list
                .split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(|n| {
                    COLUMNS
                        .iter()
                        .map(|(c, _)| *c)
                        .find(|c| *c == n)
                        .ok_or_else(|| match n {
                            "tree" => anyhow!(
                                "the column tree cannot be asked for with --columns: `icarus search` adds it by \
                                 itself when the target database has its tree beside it (X.ict, made by \
                                 `icarus cluster X.icdb`); leave it out of --columns"
                            ),
                            _ => anyhow!("unknown column '{n}' (list them with --columns help)"),
                        })
                })
                .collect::<Result<_>>()?,
        };
        if mode == FormatMode::Tsv && cols.is_empty() {
            bail!("--columns: no column given");
        }
        Ok(Self {
            mode,
            cols,
            db_size: 1,
            max_evalue: None,
            prob_learned: true,
        })
    }

    /// Whether the alignments are made with the settings the probability of
    /// homology was learned with (`AlignParams::learned_for_prob`).
    pub fn with_prob_learned(mut self, learned: bool) -> Self {
        self.prob_learned = learned;
        self
    }

    /// E-values for a search of `db_size` structures; with `max_evalue`, only
    /// pairs whose E-value is at most that are written.
    pub fn with_evalue(mut self, db_size: u64, max_evalue: Option<f64>) -> Result<Self> {
        if let Some(e) = max_evalue {
            anyhow::ensure!(e >= 0.0, "--max-evalue must be >= 0 (got {e})");
        }
        self.db_size = db_size.max(1);
        self.max_evalue = max_evalue;
        Ok(self)
    }

    /// The pair passes `max_evalue` (`ln_e`: ln of its E-value).
    fn keeps(&self, ln_e: f64) -> bool {
        self.max_evalue.is_none_or(|m| ln_e <= m.ln())
    }

    pub fn mode_name(&self) -> &'static str {
        match self.mode {
            FormatMode::Tsv => "tsv",
            FormatMode::Jsonl => "jsonl",
            FormatMode::M8 => "m8",
        }
    }

    /// Header line (TSV mode only).
    pub fn header(&self) -> Option<String> {
        (self.mode == FormatMode::Tsv).then(|| self.cols.join("\t"))
    }

    /// Output of one pair without the final newline (one line per body in m8
    /// mode); None when there is nothing to write (E-value above
    /// `max_evalue`; m8: no aligned body).
    pub fn row(&self, r: &PairResult, a: &Prepared, b: &Prepared, ms: f64) -> Option<String> {
        self.row_with(r, a, b, ms, None)
    }

    /// `row`, reading the summary `pre` when the caller has built it already
    /// (`summary::build_with` of the same result and structures, with the
    /// probability of homology): the same output.
    pub fn row_with(
        &self,
        r: &PairResult,
        a: &Prepared,
        b: &Prepared,
        ms: f64,
        pre: Option<Summary>,
    ) -> Option<String> {
        match self.mode {
            FormatMode::Tsv => {
                // the probability of homology, from the summary: learned in global mode, with the default settings
                let wants_prob = self.prob_learned
                    && r.mode == Mode::Global
                    && self
                        .cols
                        .iter()
                        .any(|c| *c == "prob" || *c == "prob_logodds" || *c == "prob_gate");
                let sig = (self.max_evalue.is_some()
                    || self.cols.iter().any(|c| {
                        c.starts_with("evalue")
                            || *c == "pvalue"
                            || *c == "pvalue_conn"
                            || *c == "bits"
                    }))
                .then(|| {
                    pre.as_ref()
                        .map_or_else(|| output::significance(r, a, b), |s| s.scores.significance)
                });
                if let Some(g) = &sig {
                    if !self.keeps(g.ln_evalue(self.db_size)) {
                        return None;
                    }
                }
                let legacy = self
                    .cols
                    .iter()
                    .any(|c| LEGACY.contains(c) || *c == "qlen" || *c == "tlen")
                    .then(|| output::legacy_fields(r, a, b));
                // (with the significance computed above, and the probability
                // only when a column prints it)
                let s =
                    (wants_prob || self.cols.iter().any(|c| FROM_SUMMARY.contains(c))).then(|| {
                        pre.unwrap_or_else(|| {
                            summary::build_with(r, a, b, [None, None], sig, wants_prob)
                        })
                    });
                let st = s.as_ref().map(|s| s.aln_stats(&s.columns));
                let (prob, gate) = if wants_prob {
                    (
                        s.as_ref().and_then(|s| s.scores.prob_logodds),
                        s.as_ref().and_then(|s| s.scores.prob_gate),
                    )
                } else {
                    (None, None)
                };
                Some(
                    self.cols
                        .iter()
                        .map(|c| {
                            let f = Fields {
                                legacy: legacy.as_ref(),
                                s: s.as_ref(),
                                st: st.as_ref(),
                                sig: sig.as_ref(),
                                prob,
                                gate,
                                db_size: self.db_size,
                            };
                            value(c, r, &f, ms)
                        })
                        .collect::<Vec<_>>()
                        .join("\t"),
                )
            }
            FormatMode::Jsonl => {
                let s = match pre {
                    Some(s) if self.prob_learned => s,
                    _ => summary::build_with(r, a, b, [None, None], None, self.prob_learned),
                }
                .with_db_size(self.db_size);
                self.keeps(s.scores.ln_evalue())
                    .then(|| formats::json::pair_line(&s, ms))
            }
            FormatMode::M8 => {
                // (no probability: the lines do not print it)
                let s = pre
                    .unwrap_or_else(|| summary::build_no_prob(r, a, b, [None, None]))
                    .with_db_size(self.db_size);
                let l = formats::m8::lines(&s);
                (self.keeps(s.scores.ln_evalue()) && !l.is_empty()).then(|| l.join("\n"))
            }
        }
    }
}

/// What the columns of one pair are computed from (each only when a column
/// needs it).
struct Fields<'a> {
    legacy: Option<&'a [String; 20]>,
    s: Option<&'a Summary>,
    st: Option<&'a AlnStats>,
    sig: Option<&'a Significance>,
    /// Log-odds of homology (`prob` columns; None outside global mode).
    prob: Option<f64>,
    /// The share of it the sequence model decides (`prob_gate`).
    gate: Option<f64>,
    /// Structures searched.
    db_size: u64,
}

fn value(c: &str, r: &PairResult, f: &Fields, ms: f64) -> String {
    let leg = |k: usize| f.legacy.expect("legacy fields computed")[k].clone();
    if let Some(k) = LEGACY.iter().position(|x| *x == c) {
        return leg(k);
    }
    let sig = || f.sig.expect("significance computed");
    match c {
        "ms" => format!("{ms:.2}"),
        "mode" => r.mode.name().to_string(),
        "transforms" => output::transforms_string(&r.flex),
        "qlen" => leg(2),
        "tlen" => leg(3),
        "evalue" => evalue::format_ln(sig().ln_evalue(f.db_size)),
        "bits" => format!("{:.1}", sig().bits()),
        "evalue_conn" => evalue::format_ln(sig().ln_evalue_conn(f.db_size)),
        "evalue_comb" => evalue::format_ln(sig().ln_evalue_comb(f.db_size)),
        "evalue_upper" => evalue::format_ln(sig().ln_evalue_upper(f.db_size)),
        "evalue_basis" => sig().basis.name().to_string(),
        "evalue_conn_upper" => evalue::format_ln(sig().ln_evalue_conn_upper(f.db_size)),
        "evalue_conn_basis" => sig().basis_conn.name().to_string(),
        "pvalue" => evalue::format_ln_digits(sig().ln_p_rigid, 3),
        "pvalue_conn" => evalue::format_ln_digits(sig().ln_p_conn, 3),
        "prob" => f.prob.map_or_else(
            || "NA".to_string(),
            |lo| format!("{:.4}", homology::prob(lo)),
        ),
        "prob_logodds" => f
            .prob
            .map_or_else(|| "NA".to_string(), |lo| format!("{lo:.3}")),
        "prob_gate" => f
            .gate
            .map_or_else(|| "NA".to_string(), |g| format!("{g:.3}")),
        _ => {
            let (s, st) = (f.s.expect("summary built"), f.st.expect("summary built"));
            match c {
                "fident" => format!("{:.3}", st.fident),
                "alnlen" => st.alnlen.to_string(),
                "mismatch" => st.mismatch.to_string(),
                "gapopen" => st.gapopen.to_string(),
                "qstart" => st.start[0].to_string(),
                "qend" => st.end[0].to_string(),
                "tstart" => st.start[1].to_string(),
                "tend" => st.end[1].to_string(),
                "qaln" => s.row(1),
                "taln" => s.row(2),
                "topology" => s.topology.name().to_string(),
                "body_order" => s
                    .body_order
                    .iter()
                    .map(|n| n.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                "findings" => s.codes(),
                "n_indels" => s.n_indels().to_string(),
                "max_hinge_angle" => format!("{:.1}", s.max_angle()),
                "alntmscore" => format!("{:.4}", s.scores.alntmscore),
                "qcov" => format!("{:.3}", s.scores.qcov),
                "tcov" => format!("{:.3}", s.scores.tcov),
                "tm_rigid_min" => format!("{:.4}", s.scores.tm_rigid_min),
                "tm_flex_max" => format!("{:.4}", s.scores.tm_flex_max),
                "tm_rigid_q" => format!("{:.4}", s.scores.tm_rigid_1),
                "tm_rigid_t" => format!("{:.4}", s.scores.tm_rigid_2),
                "rigid_n_aligned" => s.scores.rigid_n_aligned.to_string(),
                "rigid_n_core" => s.scores.rigid_n_core.to_string(),
                "rigid_rmsd_core" => format!("{:.2}", s.scores.rigid_rmsd_core),
                "seq_id_global" => format!("{:.3}", s.scores.seq_id_global),
                "n_distant" => s.scores.n_distant.to_string(),
                "max_dist" => format!("{:.2}", s.scores.max_dist),
                "n_groups" => s.superpositions.to_string(),
                "max_group_turn" => format!("{:.1}", s.max_group_turn()),
                _ => unreachable!("column names are checked by OutputSpec::new"),
            }
        }
    }
}

/// Text of `--columns help`.
pub fn help() -> String {
    let mut h = String::from(
        "Columns for --columns (comma-separated, --format tsv).\nDefault: the core columns query..conn_bodies, ms, then evalue, bits, evalue_conn, prob (search: also prob_logodds).\n\nNot asked for with --columns: `icarus search` adds by itself, after the columns asked, the column tree when the target database has a tree (X.ict, `icarus cluster`), with the columns it reads (query, target, prob_logodds) when those are not asked; at --mode global only; --no-tree leaves it out.\n\n",
    );
    for (c, d) in COLUMNS {
        let _ = writeln!(h, "  {c:<16} {d}");
    }
    h
}
