//! Output files of `icarus msa`: the alignment (FASTA, A3M, Clustal,
//! Stockholm), the structures superposed on the center (one PDB model per
//! structure, PyMOL and ChimeraX scripts), JSON, the members' pairwise scores
//! and significance (TSV) and the report.

use std::fmt::Write as _;
use std::io::{self, Write};

use serde::Serialize;

use super::pdb::{atom_ranges, pdb_atom_name, validate};
use super::{chimerax_resi, pymol_resi, rgb, script_file_name};
use crate::align::Mode;
use crate::columns::OutputSpec;
use crate::evalue::{self, Basis};
use crate::mc_large::{Large, Member};
use crate::msa::{row_name, CenterChoice, Closest, MemberSig, Msa, MsaScores, SigBy};
use crate::prep::Prepared;
use crate::render::terminal::BODY_HEX;
use crate::summary::{track_char, Summary};

/// A file `icarus msa -o` can write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsaFormat {
    Report,
    Fasta,
    CoreFasta,
    A3m,
    Clustal,
    Sto,
    Pdb,
    Pml,
    Cxc,
    Json,
    Members,
}

impl MsaFormat {
    pub const ALL: [MsaFormat; 11] = [
        MsaFormat::Report,
        MsaFormat::Fasta,
        MsaFormat::CoreFasta,
        MsaFormat::A3m,
        MsaFormat::Clustal,
        MsaFormat::Sto,
        MsaFormat::Pdb,
        MsaFormat::Pml,
        MsaFormat::Cxc,
        MsaFormat::Json,
        MsaFormat::Members,
    ];
    pub const DEFAULT: [MsaFormat; 6] = [
        MsaFormat::Report,
        MsaFormat::Fasta,
        MsaFormat::A3m,
        MsaFormat::Pdb,
        MsaFormat::Pml,
        MsaFormat::Json,
    ];
    /// The default above `msa::FULL_ROWS` rows.
    pub const DEFAULT_LARGE: [MsaFormat; 3] =
        [MsaFormat::Report, MsaFormat::A3m, MsaFormat::Members];

    pub fn key(self) -> &'static str {
        match self {
            MsaFormat::Report => "report",
            MsaFormat::Fasta => "fasta",
            MsaFormat::CoreFasta => "core-fasta",
            MsaFormat::A3m => "a3m",
            MsaFormat::Clustal => "clustal",
            MsaFormat::Sto => "sto",
            MsaFormat::Pdb => "pdb",
            MsaFormat::Pml => "pml",
            MsaFormat::Cxc => "cxc",
            MsaFormat::Json => "json",
            MsaFormat::Members => "members",
        }
    }

    pub fn suffix(self) -> &'static str {
        match self {
            MsaFormat::Report => "report.txt",
            MsaFormat::Fasta => "fasta",
            MsaFormat::CoreFasta => "core.fasta",
            MsaFormat::A3m => "a3m",
            MsaFormat::Clustal => "aln",
            MsaFormat::Sto => "sto",
            MsaFormat::Pdb => "pdb",
            MsaFormat::Pml => "pml",
            MsaFormat::Cxc => "cxc",
            MsaFormat::Json => "json",
            MsaFormat::Members => "members.tsv",
        }
    }

    /// Written for any number of rows; the others hold the whole alignment
    /// and are refused above `msa::FULL_ROWS` rows.
    pub fn any_size(self) -> bool {
        matches!(
            self,
            MsaFormat::Report | MsaFormat::Fasta | MsaFormat::A3m | MsaFormat::Members
        )
    }

    pub fn describe(self) -> &'static str {
        match self {
            MsaFormat::Report => "this report",
            MsaFormat::Fasta => "alignment, FASTA (columns follow the center)",
            MsaFormat::CoreFasta => {
                "alignment of core columns only, FASTA (>= 50 % of members within 5 A)"
            }
            MsaFormat::A3m => {
                "alignment, A3M (center columns; other member residues in lower case)"
            }
            MsaFormat::Clustal => "alignment, Clustal",
            MsaFormat::Sto => "alignment, Stockholm (body track per member, core columns)",
            MsaFormat::Pdb => {
                "one model per structure: the center, then each member moved body by body onto it"
            }
            MsaFormat::Pml => {
                "PyMOL: pymol <file> (one object per structure, body colours, selection core)"
            }
            MsaFormat::Cxc => "ChimeraX: chimerax <file>",
            MsaFormat::Json => "everything, machine-readable (schema icarus-msa/1)",
            MsaFormat::Members => {
                "scores of each member against its center or model (icarus pairs columns), and its significance"
            }
        }
    }
}

/// Files to write: the default set, or the `--formats` list (`all` for every
/// format; pml and cxc bring the PDB they open).
pub fn select(list: Option<&str>) -> anyhow::Result<Vec<MsaFormat>> {
    let Some(list) = list else {
        return Ok(MsaFormat::DEFAULT.to_vec());
    };
    let mut v = Vec::new();
    for k in list.split(',').map(str::trim).filter(|k| !k.is_empty()) {
        if k == "all" {
            v.extend(MsaFormat::ALL);
            continue;
        }
        let f = MsaFormat::ALL
            .iter()
            .copied()
            .find(|f| f.key() == k)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "unknown format '{k}'; available: {}, all",
                    MsaFormat::ALL.map(|f| f.key()).join(", ")
                )
            })?;
        v.push(f);
    }
    anyhow::ensure!(!v.is_empty(), "--formats: no format given");
    if v.iter()
        .any(|f| matches!(f, MsaFormat::Pml | MsaFormat::Cxc))
    {
        v.push(MsaFormat::Pdb);
    }
    Ok(MsaFormat::ALL
        .into_iter()
        .filter(|f| v.contains(f))
        .collect())
}

/// Sequence names of the rows: whitespace replaced by '_', deduplicated so
/// Stockholm `#=GR`, FASTA, A3M, and Clustal records stay unambiguous.
pub fn row_names(m: &Msa, inputs: &[Prepared]) -> Vec<String> {
    let mut seen = std::collections::HashSet::with_capacity(m.rows.len());
    m.rows
        .iter()
        .map(|r| {
            let base = names_of(inputs, r.input);
            if seen.insert(base.clone()) {
                return base;
            }
            let mut k = 2usize;
            loop {
                let cand = format!("{base}_{k}");
                if seen.insert(cand.clone()) {
                    return cand;
                }
                k += 1;
            }
        })
        .collect()
}

fn names_of(inputs: &[Prepared], k: usize) -> String {
    row_name(&inputs[k].s.name)
}

/// Pairwise summary of member row `k` (k >= 1).
fn member(m: &Msa, k: usize) -> &Summary {
    &m.summaries[k - 1]
}

/// The columns of the members' table after those of the alignment of each
/// member with its center or model: the significance of the member
/// (`MemberSig`). `evalue`: its P-value times the structures of the set;
/// `pvalue`: the P-value, four significant digits; `bits`: -log2 of it;
/// `evalue_upper`, `evalue_basis`: as for a
/// pair; `evalue_by`: the alignment the P-value is that of (pairs: with
/// another structure, as two seeds are aligned; model: with a consensus
/// model built without the member; pair: a set of two; center: the star);
/// `evalue_tests`: the alignments it is the smallest of; `closest`: the
/// structure or the model of that alignment.
pub const MEMBER_COLUMNS: [&str; 8] = [
    "evalue",
    "pvalue",
    "bits",
    "evalue_upper",
    "evalue_basis",
    "evalue_by",
    "evalue_tests",
    "closest",
];

/// Header of the members' table: the columns of the alignment (`spec`),
/// then `MEMBER_COLUMNS`.
pub fn members_header(spec: &OutputSpec) -> String {
    format!(
        "{}\t{}",
        spec.header().unwrap_or_default(),
        MEMBER_COLUMNS.join("\t")
    )
}

/// The `MEMBER_COLUMNS` of a member of a set of `n` structures; `closest`:
/// the name of the structure or model of its smallest P-value.
pub fn member_fields(g: &MemberSig, n: usize, closest: &str) -> String {
    let ln_n = (n.max(1) as f64).ln();
    format!(
        "{}\t{}\t{:.1}\t{}\t{}\t{}\t{}\t{}",
        evalue::format_ln(g.ln_p + ln_n),
        evalue::format_ln_digits(g.ln_p, 3),
        -g.ln_p / std::f64::consts::LN_2,
        evalue::format_ln(g.ln_upper + ln_n),
        g.basis.name(),
        g.by.name(),
        g.tests,
        closest
    )
}

/// The name of the structure or model of the smallest P-value of member row
/// `k` (k >= 1): another structure, or a consensus model built without the
/// member, which is not always the one it is aligned to; "-" when no
/// alignment speaks for it.
pub fn closest_name(m: &Msa, inputs: &[Prepared], k: usize) -> String {
    match m.members[k - 1].closest {
        Closest::Structure(i) => names_of(inputs, i),
        Closest::Model(g) => row_name(m.model_name(g, inputs)),
        Closest::Nothing => "-".to_string(),
    }
}

/// As `closest_name`, from the names of the inputs and of the consensus
/// models (the first, then the others): a large alignment.
pub fn closest_of(c: Closest, names: &[String], models: &[String]) -> String {
    match c {
        Closest::Structure(i) => row_name(&names[i]),
        Closest::Model(g) => row_name(&models[g]),
        Closest::Nothing => "-".to_string(),
    }
}

/// One-line description of row `k` for sequence headers.
pub fn describe_row(m: &Msa, inputs: &[Prepared], k: usize) -> String {
    let st = &inputs[m.rows[k].input].s;
    if k == 0 && m.model {
        return format!(
            "consensus model: C-alpha centroids of {} positions (B-factor: 100 x share of the seeds)",
            st.len()
        );
    }
    if k == 0 {
        return format!(
            "center (rigid); residues {}-{}",
            st.resid[0],
            st.resid[st.len() - 1]
        );
    }
    describe_member(&slim(m, k))
}

/// What the report and the sequence headers say of member row `k`.
fn slim(m: &Msa, k: usize) -> Member {
    let s = member(m, k);
    let sig = m.members[k - 1];
    Member {
        length: s.inputs[0].length,
        tm_flex: s.scores.tm_flex,
        tm_rigid: s.scores.tm_rigid,
        tm_rigid_member: s.scores.tm_rigid_1,
        model_cov: s.scores.tcov,
        bodies: s.bodies.len(),
        n_core: s.scores.n_core,
        rmsd_core: s.scores.rmsd_core,
        ln_evalue: sig.ln_evalue(s.scores.db_size),
        sig,
        topology: s.topology,
    }
}

fn describe_member(x: &Member) -> String {
    format!(
        "tm_flex={:.4} tm_rigid={:.4} tm_rigid_member={:.4} bodies={} evalue={} topology={}",
        x.tm_flex,
        x.tm_rigid,
        x.tm_rigid_member,
        x.bodies,
        evalue::format_ln(x.ln_evalue),
        x.topology.name()
    )
}

pub fn write_fasta(m: &Msa, inputs: &[Prepared], w: &mut dyn Write) -> io::Result<()> {
    let names = row_names(m, inputs);
    for k in m.input_rows() {
        let r = &m.rows[k];
        writeln!(w, ">{} {}", names[k], describe_row(m, inputs, k))?;
        for part in m.text(k, &inputs[r.input].s.seq).as_bytes().chunks(60) {
            w.write_all(part)?;
            writeln!(w)?;
        }
    }
    Ok(())
}

/// Core-columns-only FASTA: retains only columns marked `core` (at least half of
/// members within 5 Å of the center/consensus residue), omitting distant flanks and
/// insertions.
pub fn write_core_fasta(m: &Msa, inputs: &[Prepared], w: &mut dyn Write) -> io::Result<()> {
    let names = row_names(m, inputs);
    for k in m.input_rows() {
        let r = &m.rows[k];
        let seq = &inputs[r.input].s.seq;
        writeln!(
            w,
            ">{} core_columns={} {}",
            names[k],
            m.scores.core,
            describe_row(m, inputs, k)
        )?;
        let row: Vec<u8> = m
            .columns
            .iter()
            .zip(&m.core)
            .filter(|(_, &core)| core)
            .map(|(col, _)| col.residue(k).map_or(b'-', |i| seq[i]))
            .collect();
        for part in row.chunks(60) {
            w.write_all(part)?;
            writeln!(w)?;
        }
    }
    Ok(())
}

/// The FASTA of a large alignment, row by row (`Large::text`).
pub fn write_fasta_large(m: &Large, w: &mut dyn Write) -> io::Result<()> {
    for (k, x) in m.members.iter().enumerate() {
        writeln!(w, ">{} {}", row_name(&m.names[k]), describe_member(x))?;
        let text = m.text(k).map_err(io::Error::other)?;
        for part in text.chunks(60) {
            w.write_all(part)?;
            writeln!(w)?;
        }
    }
    Ok(())
}

pub fn write_a3m(m: &Msa, inputs: &[Prepared], w: &mut dyn Write) -> io::Result<()> {
    let names = row_names(m, inputs);
    for k in m.input_rows() {
        let r = &m.rows[k];
        writeln!(w, ">{}", names[k])?;
        writeln!(w, "{}", m.a3m(k, &inputs[r.input].s.seq))?;
    }
    Ok(())
}

const STRONG: [&str; 9] = [
    "STA", "NEQK", "NHQK", "NDEQ", "QHRK", "MILV", "MILF", "HY", "FYW",
];
const WEAK: [&str; 11] = [
    "CSA", "ATV", "SAG", "STNK", "STPA", "SGND", "SNDEQK", "NDEQHK", "NEQHRK", "FVLIM", "HFY",
];

/// Clustal conservation of one column (residues of every row, b'-' a gap).
fn conservation(col: &[u8]) -> char {
    if col.contains(&b'-') {
        return ' ';
    }
    let all_in = |groups: &[&str]| {
        groups
            .iter()
            .any(|g| col.iter().all(|c| g.as_bytes().contains(c)))
    };
    if col.iter().all(|&c| c == col[0]) {
        '*'
    } else if all_in(&STRONG) {
        ':'
    } else if all_in(&WEAK) {
        '.'
    } else {
        ' '
    }
}

pub fn write_clustal(m: &Msa, inputs: &[Prepared], w: &mut dyn Write) -> io::Result<()> {
    let all = row_names(m, inputs);
    let names = &all[m.input_rows()];
    let rows: Vec<Vec<u8>> = m
        .input_rows()
        .map(|k| m.text(k, &inputs[m.rows[k].input].s.seq).into_bytes())
        .collect();
    writeln!(
        w,
        "CLUSTAL W (ICARUS {} multiple flexible alignment; columns follow {})\n",
        env!("CARGO_PKG_VERSION"),
        all[0]
    )?;
    let wn = names.iter().map(|n| n.len()).max().unwrap_or(0).max(10) + 4;
    let len = rows[0].len();
    let cons: String = (0..len)
        .map(|c| conservation(&rows.iter().map(|r| r[c]).collect::<Vec<_>>()))
        .collect();
    let mut counts = vec![0usize; rows.len()];
    for start in (0..len).step_by(60) {
        let end = (start + 60).min(len);
        for (k, r) in rows.iter().enumerate() {
            let part = &r[start..end];
            counts[k] += part.iter().filter(|&&c| c != b'-').count();
            writeln!(
                w,
                "{:<wn$}{} {}",
                names[k],
                String::from_utf8_lossy(part),
                counts[k]
            )?;
        }
        writeln!(w, "{:<wn$}{}", "", &cons[start..end])?;
        writeln!(w)?;
    }
    Ok(())
}

pub fn write_sto(m: &Msa, inputs: &[Prepared], w: &mut dyn Write) -> io::Result<()> {
    let names = row_names(m, inputs);
    let sc = &m.scores;
    let wn = names
        .iter()
        .map(|n| n.len() + 10)
        .max()
        .unwrap_or(0)
        .max(12)
        + 2;
    writeln!(w, "# STOCKHOLM 1.0")?;
    writeln!(w, "#=GF ID   icarus_msa_{}", names[0])?;
    writeln!(
        w,
        "#=GF DE   ICARUS {} multiple flexible alignment ({} mode); columns follow {} (center)",
        env!("CARGO_PKG_VERSION"),
        m.mode.name(),
        names[0]
    )?;
    // above `EXACT_ROWS` rows the two scores are means over samples of rows,
    // which the whole alignment's MSA-LDDT is lower than: other keys
    match sc.sampled {
        None => writeln!(
            w,
            "#=GF CC   msa_lddt={:.4} pair_tm={:.4} core_columns={} columns={}",
            sc.lddt, sc.pair_tm, sc.core, sc.columns
        )?,
        Some(x) => writeln!(
            w,
            "#=GF CC   msa_lddt_sampled={:.4} pair_tm_sampled={:.4} samples={} sample_rows={} core_columns={} columns={}",
            sc.lddt, sc.pair_tm, x.samples, x.rows, sc.core, sc.columns
        )?,
    }
    writeln!(
        w,
        "#=GF CC   #=GR body: body of each member residue (1-9, a-z); #=GC core: '*' where at least half of the members lie within 5 A of the center"
    )?;
    for k in m.input_rows() {
        writeln!(w, "#=GS {} DE {}", names[k], describe_row(m, inputs, k))?;
    }
    writeln!(w)?;
    for k in m.input_rows() {
        let r = &m.rows[k];
        writeln!(w, "{:<wn$}{}", names[k], m.text(k, &inputs[r.input].s.seq))?;
        if k > 0 {
            let body: String = m
                .columns
                .iter()
                .map(|c| c.residue(k).and_then(|i| r.body[i]).map_or('.', track_char))
                .collect();
            writeln!(w, "{:<wn$}{}", format!("#=GR {} body", names[k]), body)?;
        }
    }
    let core: String = m.core.iter().map(|&c| if c { '*' } else { '.' }).collect();
    writeln!(w, "{:<wn$}{}", "#=GC core", core)?;
    writeln!(w, "//")
}

/// One MODEL per row: the center with its input coordinates, then each member
/// moved body by body (segment ids B1, B2…); chain A in every model.
/// `inputs` read with all atoms when available (C-alpha only otherwise).
pub fn write_pdb(m: &Msa, inputs: &[Prepared], w: &mut dyn Write) -> io::Result<()> {
    for r in &m.rows {
        validate(&inputs[r.input].s)?;
    }
    let names = row_names(m, inputs);
    writeln!(w, "HEADER    ICARUS MULTIPLE FLEXIBLE SUPERPOSITION")?;
    writeln!(
        w,
        "REMARK ICARUS {} multiple flexible alignment, {} mode; msa_lddt {:.4}, pair_tm {:.4}{}",
        env!("CARGO_PKG_VERSION"),
        m.mode.name(),
        m.scores.lddt,
        m.scores.pair_tm,
        match m.scores.sampled {
            None => String::new(),
            Some(x) => format!(" (means over {} samples of {} rows)", x.samples, x.rows),
        }
    )?;
    for (k, name) in names.iter().enumerate() {
        let role = if k == 0 && m.model {
            "consensus model, C-alpha centroids".to_string()
        } else if k == 0 {
            "center, input coordinates".to_string()
        } else {
            let n = member(m, k).bodies.len();
            format!("member, moved body by body ({n} bodies, segment ids B1..B{n})")
        };
        writeln!(w, "REMARK model {} = {name}: {role}", k + 1)?;
    }
    for (k, r) in m.rows.iter().enumerate() {
        let x = &inputs[r.input].s;
        writeln!(w, "MODEL     {:>4}", k + 1)?;
        let (first, count) = atom_ranges(x);
        let mut serial = 1usize;
        for i in 0..x.len() {
            let (tr, seg) = if k == 0 {
                (None, String::new())
            } else {
                let s = member(m, k);
                match s.bodies.iter().find(|b| (b.s..=b.e).contains(&i)) {
                    Some(b) => (Some(b.tr), format!("B{}", b.number)),
                    None => (None, String::new()),
                }
            };
            let resn = String::from_utf8_lossy(&x.resn[i]).into_owned();
            let atoms: Vec<(String, [f64; 3], f32, String)> = if first[i] == usize::MAX {
                vec![(" CA ".to_string(), x.ca[i], x.bfac[i], " C".to_string())]
            } else {
                x.atoms[first[i]..first[i] + count[i]]
                    .iter()
                    .map(|a| {
                        (
                            pdb_atom_name(&a.name, &a.element),
                            a.xyz,
                            a.bfactor,
                            String::from_utf8_lossy(&a.element).into_owned(),
                        )
                    })
                    .collect()
            };
            for (name, xyz, bf, el) in atoms {
                let p = tr.map_or(xyz, |t| t.apply(&xyz));
                crate::formats::pdb::validate_coord(&x.name, &p)?;
                writeln!(
                    w,
                    "ATOM  {:>5} {:<4} {:>3} A{:>4}{}   {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}      {:<4}{:>2}",
                    serial % 100_000,
                    name,
                    resn,
                    x.resid[i].num,
                    x.resid[i].icode as char,
                    p[0],
                    p[1],
                    p[2],
                    1.0,
                    bf,
                    seg,
                    el.trim()
                )?;
                serial += 1;
            }
        }
        let last = x.len() - 1;
        writeln!(
            w,
            "TER   {:>5}      {:>3} A{:>4}{}",
            serial % 100_000,
            String::from_utf8_lossy(&x.resn[last]),
            x.resid[last].num,
            x.resid[last].icode as char
        )?;
        writeln!(w, "ENDMDL")?;
    }
    writeln!(w, "END   ")
}

/// Viewer object names: letters, digits and '_', distinct, escaping leading
/// digits and PyMOL reserved keywords.
pub fn object_names(m: &Msa, inputs: &[Prepared]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    m.rows
        .iter()
        .map(|r| {
            let base = super::safe_viewer_name(&inputs[r.input].s.name);
            let mut n = base.clone();
            let mut k = 2;
            while !seen.insert(n.clone()) {
                n = format!("{base}_{k}");
                k += 1;
            }
            n
        })
        .collect()
}

/// Residues of row `k` in core columns.
fn core_residues(m: &Msa, k: usize) -> Vec<usize> {
    m.columns
        .iter()
        .zip(&m.core)
        .filter(|(_, &c)| c)
        .filter_map(|(col, _)| col.residue(k))
        .collect()
}

fn set_color(w: &mut dyn Write, name: &str, (r, g, b): (u8, u8, u8)) -> io::Result<()> {
    writeln!(
        w,
        "set_color {name}, [{:.3}, {:.3}, {:.3}]",
        r as f64 / 255.0,
        g as f64 / 255.0,
        b as f64 / 255.0
    )
}

pub fn write_pml(
    m: &Msa,
    inputs: &[Prepared],
    pdb_file: &str,
    w: &mut dyn Write,
) -> io::Result<()> {
    script_file_name(pdb_file)?;
    let objs = object_names(m, inputs);
    writeln!(
        w,
        "# ICARUS {}: multiple flexible alignment of {} structures around {}, open with: pymol <this file> (from its directory)",
        env!("CARGO_PKG_VERSION"),
        m.input_rows().len(),
        objs[0]
    )?;
    writeln!(
        w,
        "# {} = center (grey), members coloured by body (B1, B2…), selection core: residues of the core columns",
        objs[0]
    )?;
    writeln!(w, "load {pdb_file}, icarus_msa")?;
    for (k, o) in objs.iter().enumerate() {
        writeln!(w, "create {o}, icarus_msa, {}, 1", k + 1)?;
    }
    writeln!(w, "delete icarus_msa")?;
    writeln!(w, "hide everything")?;
    writeln!(w, "show cartoon")?;
    writeln!(w, "color grey70, all")?;
    let max_bodies = m
        .summaries
        .iter()
        .map(|s| s.bodies.len())
        .max()
        .unwrap_or(0);
    for n in 1..=max_bodies {
        set_color(
            w,
            &format!("icarus_B{n}"),
            rgb(BODY_HEX[(n - 1) % BODY_HEX.len()]),
        )?;
    }
    for (k, o) in objs.iter().enumerate().skip(1) {
        let st = &inputs[m.rows[k].input].s;
        for b in &member(m, k).bodies {
            writeln!(
                w,
                "color icarus_B{}, {o} and resi {}",
                b.number,
                pymol_resi(&st.resid, (b.s..=b.e).collect())
            )?;
        }
    }
    let core: Vec<String> = objs
        .iter()
        .enumerate()
        .filter_map(|(k, o)| {
            let st = &inputs[m.rows[k].input].s;
            let r = pymol_resi(&st.resid, core_residues(m, k));
            (!r.is_empty()).then(|| format!("({o} and resi {r})"))
        })
        .collect();
    if !core.is_empty() {
        writeln!(w, "select core, {}", core.join(" or "))?;
    }
    writeln!(w, "deselect")?;
    writeln!(w, "orient {}", objs[0])
}

fn hex((r, g, b): (u8, u8, u8)) -> String {
    format!("#{r:02X}{g:02X}{b:02X}")
}

pub fn write_cxc(
    m: &Msa,
    inputs: &[Prepared],
    pdb_file: &str,
    w: &mut dyn Write,
) -> io::Result<()> {
    script_file_name(pdb_file)?;
    let objs = object_names(m, inputs);
    writeln!(
        w,
        "# ICARUS {}: multiple flexible alignment of {} structures around {}, open with: chimerax <this file>",
        env!("CARGO_PKG_VERSION"),
        m.input_rows().len(),
        objs[0]
    )?;
    writeln!(w, "open {pdb_file}")?;
    writeln!(w, "hide atoms")?;
    writeln!(w, "cartoon")?;
    writeln!(w, "color #1 #B3B3B3")?;
    for (k, o) in objs.iter().enumerate() {
        writeln!(w, "rename #1.{} {o}", k + 1)?;
    }
    for (k, _) in objs.iter().enumerate().skip(1) {
        let st = &inputs[m.rows[k].input].s;
        for b in &member(m, k).bodies {
            let c = rgb(BODY_HEX[(b.number - 1) % BODY_HEX.len()]);
            writeln!(
                w,
                "color #1.{}/A:{} {}",
                k + 1,
                chimerax_resi(&st.resid, (b.s..=b.e).collect()),
                hex(c)
            )?;
        }
    }
    let core: Vec<String> = (0..objs.len())
        .filter_map(|k| {
            let st = &inputs[m.rows[k].input].s;
            let r = chimerax_resi(&st.resid, core_residues(m, k));
            (!r.is_empty()).then(|| format!("#1.{}/A:{r}", k + 1))
        })
        .collect();
    if !core.is_empty() {
        writeln!(w, "name core {}", core.join(" | "))?;
    }
    writeln!(w, "view")
}

pub const MSA_SCHEMA: &str = "icarus-msa/1";

#[derive(Serialize)]
struct JsonCenter<'a> {
    name: &'a str,
    row: usize,
    /// "given", "medoid", "pair" (two structures of `--method consensus`) or
    /// "model" (a consensus model, which is not a row).
    chosen: &'static str,
    /// Medoid: what it maximises, and the sum per input (null: not sampled).
    #[serde(skip_serializing_if = "Option::is_none")]
    medoid_by: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    medoid_scores: Option<Vec<Option<f64>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    medoid_pairs: Option<usize>,
    /// Consensus model: the structures it was built from.
    #[serde(skip_serializing_if = "Option::is_none")]
    seeds: Option<Vec<String>>,
    /// Several models: the seeds of each, in the order of `seeds`.
    #[serde(skip_serializing_if = "Option::is_none")]
    models: Option<Vec<usize>>,
}

#[derive(Serialize)]
struct JsonSampled {
    samples: usize,
    rows: usize,
    msa_lddt: f64,
    msa_lddt_sd: f64,
    pair_tm: f64,
    pair_tm_sd: f64,
}

#[derive(Serialize)]
struct JsonScores {
    /// Of the whole alignment; null above `EXACT_ROWS` rows (see `sampled`).
    msa_lddt: Option<f64>,
    pair_tm: Option<f64>,
    /// In place of the two scores above: their means over samples of rows
    /// (the MSA-LDDT of the whole alignment is lower).
    #[serde(skip_serializing_if = "Option::is_none")]
    sampled: Option<JsonSampled>,
    core_columns: usize,
    columns: usize,
    match_columns: usize,
    insert_columns: usize,
}

#[derive(Serialize)]
struct JsonRow<'a> {
    row: usize,
    name: &'a str,
    path: Option<&'a str>,
    chain: &'a str,
    length: usize,
    sequence: String,
    /// The aligned row: residues and '-'.
    aligned: String,
    /// Rigid TM-score normalised by this member's own length (prefer this over
    /// model-normalised `tm_rigid_max` when comparing shorter members to a
    /// longer consensus model).
    #[serde(skip_serializing_if = "Option::is_none")]
    tm_rigid_member: Option<f64>,
    /// Fraction of the center / consensus model aligned within 5 Å.
    #[serde(skip_serializing_if = "Option::is_none")]
    model_coverage: Option<f64>,
    /// The significance of a member (`MemberSig`).
    #[serde(skip_serializing_if = "Option::is_none")]
    significance: Option<JsonSig>,
    /// The pairwise alignment of a member to the center (structure 1: the
    /// member, peeled; structure 2: the center). Around consensus models its
    /// E-values are those of `significance`: the three are one. Its
    /// probability of homology is null, except for a set of two aligned with
    /// the default settings: the pair's, as `icarus align` gives it (as its
    /// E-values).
    #[serde(skip_serializing_if = "Option::is_none")]
    pairwise: Option<&'a Summary>,
}

/// Is the member related to at least one other structure of the set: the
/// smallest P-value of `tests` alignments of the member with another
/// structure or with a model built without it, times their number
/// (`pvalue`), times the structures of the set (`evalue`).
#[derive(Serialize)]
struct JsonSig {
    evalue: f64,
    pvalue: f64,
    evalue_upper: f64,
    basis: &'static str,
    by: SigBy,
    tests: u32,
    /// The structure or the model of the smallest P-value.
    closest: String,
}

#[derive(Serialize)]
struct JsonColumn {
    /// 1-based position of the center residue (null: an insertion column).
    center: Option<usize>,
    core: bool,
    /// [row, 1-based residue position] of each residue in the column.
    cells: Vec<[usize; 2]>,
}

#[derive(Serialize)]
struct MsaDoc<'a> {
    schema: &'static str,
    icarus_version: &'static str,
    command: String,
    mode: Mode,
    center: JsonCenter<'a>,
    scores: JsonScores,
    rows: Vec<JsonRow<'a>>,
    columns: Vec<JsonColumn>,
    timing_ms: Option<f64>,
}

pub fn write_json(
    m: &Msa,
    inputs: &[Prepared],
    paths: &[Option<String>],
    choice: &CenterChoice,
    elapsed_ms: Option<f64>,
    w: &mut dyn Write,
) -> io::Result<()> {
    let names = row_names(m, inputs);
    let (chosen, medoid_by, medoid_scores, medoid_pairs) = match choice {
        CenterChoice::Given => ("given", None, None, None),
        CenterChoice::Pair => ("pair", None, None, None),
        CenterChoice::Medoid { score, pairs, .. } => {
            ("medoid", Some("cover"), Some(score.clone()), Some(*pairs))
        }
        CenterChoice::Model { .. } => ("model", None, None, None),
    };
    let seeds = match choice {
        CenterChoice::Model { seeds, .. } => {
            Some(seeds.iter().map(|&k| names_of(inputs, k)).collect())
        }
        _ => None,
    };
    let doc = MsaDoc {
        schema: MSA_SCHEMA,
        icarus_version: env!("CARGO_PKG_VERSION"),
        command: super::json::command_line(),
        mode: m.mode,
        center: JsonCenter {
            name: &names[0],
            row: 0,
            chosen,
            medoid_by,
            medoid_scores,
            medoid_pairs,
            seeds,
            models: match choice {
                CenterChoice::Model { models, .. } if models.len() > 1 => Some(models.clone()),
                _ => None,
            },
        },
        scores: JsonScores {
            msa_lddt: m.scores.sampled.is_none().then_some(m.scores.lddt),
            pair_tm: m.scores.sampled.is_none().then_some(m.scores.pair_tm),
            sampled: m.scores.sampled.map(|x| JsonSampled {
                samples: x.samples,
                rows: x.rows,
                msa_lddt: m.scores.lddt,
                msa_lddt_sd: x.lddt_sd,
                pair_tm: m.scores.pair_tm,
                pair_tm_sd: x.pair_tm_sd,
            }),
            core_columns: m.scores.core,
            columns: m.scores.columns,
            match_columns: m.scores.match_columns,
            insert_columns: m.scores.columns - m.scores.match_columns,
        },
        rows: m
            .rows
            .iter()
            .enumerate()
            .skip(m.model as usize)
            .map(|(k, r)| {
                let st = &inputs[r.input].s;
                JsonRow {
                    row: k,
                    name: &names[k],
                    path: paths[r.input].as_deref(),
                    chain: &st.chain,
                    length: st.len(),
                    sequence: String::from_utf8_lossy(&st.seq).into_owned(),
                    aligned: m.text(k, &st.seq),
                    tm_rigid_member: (k > 0).then(|| member(m, k).scores.tm_rigid_1),
                    model_coverage: (k > 0).then(|| member(m, k).scores.tcov),
                    significance: (k > 0).then(|| {
                        let g = &m.members[k - 1];
                        let n = member(m, k).scores.db_size;
                        JsonSig {
                            evalue: g.ln_evalue(n).exp(),
                            pvalue: g.ln_p.exp(),
                            evalue_upper: (g.ln_upper + (n as f64).ln()).exp(),
                            basis: g.basis.name(),
                            by: g.by,
                            tests: g.tests,
                            closest: closest_name(m, inputs, k),
                        }
                    }),
                    pairwise: (k > 0).then(|| member(m, k)),
                }
            })
            .collect(),
        columns: m
            .columns
            .iter()
            .zip(&m.core)
            .map(|(c, &core)| JsonColumn {
                center: c.center.map(|j| j + 1),
                core,
                cells: c.cells.iter().map(|&(k, i)| [k, i + 1]).collect(),
            })
            .collect(),
        timing_ms: elapsed_ms,
    };
    serde_json::to_writer_pretty(&mut *w, &doc)?;
    writeln!(w)
}

/// Members a report of a large alignment lists.
const REPORT_MEMBERS: usize = 50;

/// How the report says the model was built: `models` gives the seeds of
/// each model, the first model first.
fn model_words(models: &[usize], center_seed: &str) -> String {
    match models {
        [seeds] => {
            format!("a consensus model of {seeds} seed structures built around {center_seed}")
        }
        _ => {
            let sizes: Vec<String> = models.iter().map(|n| n.to_string()).collect();
            format!(
                "{} consensus models, of {} seed structures: the first built around {center_seed}, the others of the structures it does not describe",
                models.len(),
                sizes.join(", ")
            )
        }
    }
}

fn report_head(out: &mut String, n: usize, mode: Mode, center: &str, len: usize, chosen: &str) {
    let rule = "─".repeat(78);
    let _ = writeln!(
        out,
        "ICARUS {} · multiple flexible alignment\n{rule}",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(
        out,
        "STRUCTURES\n  {n} structures, {} mode; center {center} ({len} residues), {chosen}",
        mode.name()
    );
}

/// The ALIGNMENT section; `stacked`: the insertions are not aligned to each
/// other (a large alignment).
fn report_alignment(out: &mut String, sc: &MsaScores, stacked: bool) {
    let scores = match sc.sampled {
        None => format!(
            "MSA-LDDT {:.4} (FoldMason's definition) · mean pairwise TM-score in the common frame {:.4}",
            sc.lddt, sc.pair_tm
        ),
        Some(x) => format!(
            "MSA-LDDT of {}-row sub-alignments {:.4} ± {:.4} · their mean pairwise TM-score in the common frame {:.4} ± {:.4}\n  (means and standard deviations over {} samples of rows, the columns a sample leaves empty dropped; the MSA-LDDT of the whole alignment, which counts every sparse column, is lower)",
            x.rows, sc.lddt, x.lddt_sd, sc.pair_tm, x.pair_tm_sd, x.samples
        ),
    };
    let _ = writeln!(
        out,
        "\nALIGNMENT\n  {} columns: {} of the center, {} insertions (member residues without a center partner{})\n  core columns {} ({:.0} % of the center): at least half of the members within 5 Å of the center residue\n  {scores}",
        sc.columns,
        sc.match_columns,
        sc.columns - sc.match_columns,
        if stacked {
            "; stacked, not aligned to each other"
        } else {
            ""
        },
        sc.core,
        100.0 * sc.core as f64 / sc.match_columns.max(1) as f64,
    );
}

/// The title of the MEMBERS section, lines about all of them (`note`) and
/// the header of their table.
/// `choice`: with several consensus models each member is aligned to its
/// own (`crate::mc::Others`), and its scores are with it.
/// `unsure`: members whose E-value is above 1; `marked`: those whose E-value
/// does not rest on the recalibration table, by marker (tail, range, none:
/// `evalue::Basis`).
fn report_members_head(
    out: &mut String,
    n: usize,
    wn: usize,
    note: &str,
    choice: &CenterChoice,
    unsure: usize,
    marked: [usize; 3],
) {
    let to = match choice {
        CenterChoice::Model { models, .. } if models.len() > 1 => {
            "each aligned to its consensus model"
        }
        _ => "aligned to the center",
    };
    let what = match choice {
        CenterChoice::Model { .. } => {
            "is the member related to another structure of the set: the smallest P-value of its alignments\n  with other structures and with models built without it, times their number"
        }
        CenterChoice::Pair => "the P-value of the pair",
        _ => "the P-value of the member's alignment with the center",
    };
    let _ = writeln!(
        out,
        "\nMEMBERS ({to})\n  evalue: {what}, times the {n} structures;\n  closest: the structure or the model of that alignment"
    );
    if unsure > 0 {
        let _ = writeln!(
            out,
            "  {unsure} of the {} members have an E-value above 1: nothing here shows them related to another structure of the set",
            n - !matches!(choice, CenterChoice::Model { .. }) as usize
        );
    }
    // the marker of each E-value is in the members' table; here, how many
    // do not rest on the recalibration table
    let words = [
        "below its end (scaled by the ratio reached at its end)",
        "of a structure outside the range the nulls were fitted on",
        "without a null (P = 1)",
    ];
    let said: Vec<String> = marked
        .iter()
        .zip(words)
        .filter(|(&k, _)| k > 0)
        .map(|(k, w)| format!("{k} {w}"))
        .collect();
    if !said.is_empty() {
        let _ = writeln!(
            out,
            "  E-values that do not rest on the recalibration table (evalue_basis of each member): {}",
            said.join("; ")
        );
    }
    let _ = write!(out, "{note}");
    let _ = writeln!(
        out,
        "  {:<wn$} {:>6} {:>8} {:>8} {:>8} {:>5} {:>6} {:>7} {:>6} {:>9}  {:<22} closest",
        "member",
        "length",
        "tm_flex",
        "tm_rigid",
        "tm_rig_m",
        "cov%",
        "bodies",
        "n_core",
        "rmsd",
        "evalue",
        "topology"
    );
}

/// How many members carry each marker other than "table": tail, range,
/// none (`evalue::Basis`).
fn marked<'a>(sigs: impl Iterator<Item = &'a MemberSig>) -> [usize; 3] {
    let mut n = [0; 3];
    for g in sigs {
        match g.basis {
            Basis::Table => {}
            Basis::Tail => n[0] += 1,
            Basis::Range => n[1] += 1,
            Basis::Unfitted => n[2] += 1,
        }
    }
    n
}

fn report_member(out: &mut String, name: &str, wn: usize, x: &Member, closest: &str) {
    let _ = writeln!(
        out,
        "  {:<wn$} {:>6} {:>8.4} {:>8.4} {:>8.4} {:>4.0}% {:>6} {:>7} {:>6.2} {:>9}  {:<22} {}",
        name,
        x.length,
        x.tm_flex,
        x.tm_rigid,
        x.tm_rigid_member,
        100.0 * x.model_cov,
        x.bodies,
        x.n_core,
        x.rmsd_core,
        evalue::format_ln(x.ln_evalue),
        x.topology.name(),
        closest
    );
}

fn report_tail(out: &mut String, files: &[(String, String)], elapsed_s: Option<f64>) {
    if !files.is_empty() {
        let _ = writeln!(out, "\nFILES");
        let w = files.iter().map(|(f, _)| f.len()).max().unwrap_or(0);
        for (f, d) in files {
            let _ = writeln!(out, "  {f:<w$}  {d}");
        }
    }
    if let Some(t) = elapsed_s {
        let _ = writeln!(out, "\ndone in {t:.2} s");
    }
}

/// The report: structures, center, MSA scores, members.
pub fn report(
    m: &Msa,
    inputs: &[Prepared],
    choice: &CenterChoice,
    files: &[(String, String)],
    elapsed_s: Option<f64>,
) -> String {
    let names = row_names(m, inputs);
    let mut out = String::new();
    let chosen = match choice {
        CenterChoice::Given => "given with --center".to_string(),
        CenterChoice::Pair => {
            "the structure that was not peeled (two structures: their pairwise alignment)"
                .to_string()
        }
        CenterChoice::Medoid {
            score,
            sampled,
            pairs,
        } => format!(
            "the medoid: highest sum of TM-scores normalised by the other structure ({:.1}) against the other {}{} ({} fast alignments)",
            score[m.center].unwrap_or(0.0),
            sampled - 1,
            if *sampled < m.rows.len() {
                " sampled structures"
            } else {
                ""
            },
            pairs
        ),
        CenterChoice::Model {
            models,
            center_seed,
            ..
        } => model_words(models, &names_of(inputs, *center_seed)),
    };
    let n = m.input_rows().len();
    report_head(
        &mut out,
        n,
        m.mode,
        &names[0],
        inputs[m.center].s.len(),
        &chosen,
    );
    report_alignment(
        &mut out,
        &m.scores,
        m.model || m.rows.len() - 1 > m.full_rows,
    );
    let wn = names.iter().map(|n| n.len()).max().unwrap_or(4).max(6);
    let members: Vec<Member> = (1..m.rows.len()).map(|k| slim(m, k)).collect();
    let unsure = members.iter().filter(|x| x.ln_evalue > 0.0).count();
    report_members_head(
        &mut out,
        n,
        wn,
        "",
        choice,
        unsure,
        marked(m.members.iter()),
    );
    for (k, x) in (1..).zip(&members) {
        report_member(&mut out, &names[k], wn, x, &closest_name(m, inputs, k));
    }
    report_tail(&mut out, files, elapsed_s);
    out
}

/// The report of a large alignment: as `report`, with the distribution of
/// the members' scores and the first `REPORT_MEMBERS` of them.
pub fn report_large(m: &Large, files: &[(String, String)], elapsed_s: Option<f64>) -> String {
    let mut out = String::new();
    let n = m.members.len();
    let chosen = match &m.choice {
        CenterChoice::Model {
            models,
            center_seed,
            ..
        } => model_words(models, &row_name(&m.names[*center_seed])),
        _ => String::new(),
    };
    report_head(&mut out, n, m.mode, &m.model, m.occupancy.len(), &chosen);
    report_alignment(&mut out, &m.scores, true);
    let shown = n.min(REPORT_MEMBERS);
    let names: Vec<String> = m.names[..shown].iter().map(|x| row_name(x)).collect();
    let wn = names.iter().map(|n| n.len()).max().unwrap_or(4).max(6);
    let mut tm: Vec<f64> = m.members.iter().map(|x| x.tm_flex).collect();
    tm.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| tm[((n - 1) as f64 * f).round() as usize];
    let note = format!(
        "  tm_flex: minimum {:.4}, quartiles {:.4} {:.4} {:.4}, maximum {:.4}; {} members below 0.5\n  the first {shown} members:\n",
        q(0.0),
        q(0.25),
        q(0.5),
        q(0.75),
        q(1.0),
        tm.partition_point(|&x| x < 0.5)
    );
    let unsure = m.members.iter().filter(|x| x.ln_evalue > 0.0).count();
    let off_table = marked(m.members.iter().map(|x| &x.sig));
    report_members_head(&mut out, n, wn, &note, &m.choice, unsure, off_table);
    for (name, x) in names.iter().zip(&m.members) {
        let closest = closest_of(x.sig.closest, &m.names, &m.models);
        report_member(&mut out, name, wn, x, &closest);
    }
    if shown < n {
        let _ = writeln!(
            out,
            "  … {} more members (all of them in the file of --formats members)",
            n - shown
        );
    }
    report_tail(&mut out, files, elapsed_s);
    out
}
