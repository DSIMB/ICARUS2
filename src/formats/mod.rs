//! Output file formats written from a `Summary`.

pub mod clustal;
pub mod cxc;
pub mod fasta;
pub mod json;
pub mod m8;
pub mod msa;
pub mod pairs;
pub mod pdb;
pub mod pml;
pub mod sto;

use anyhow::{anyhow, bail, Result};

use crate::structure::ResId;
use crate::summary::Summary;

/// Chain ids of structures 1 and 2 in the superposed PDB.
pub const CHAINS: [char; 2] = ['A', 'B'];

/// Ranges of the residues `idx`, merged while numbers are consecutive and
/// carry no insertion code.
pub fn resi_ranges(resid: &[ResId], mut idx: Vec<usize>) -> Vec<(ResId, ResId)> {
    idx.sort_unstable();
    idx.dedup();
    let mut out: Vec<(ResId, ResId)> = Vec::new();
    // Numeric ranges can include insertion-coded residues not in the selection.
    // List IDs explicitly in chains containing insertion codes (including at
    // range endpoints), where viewer range semantics differ.
    let has_icodes = resid.iter().any(|r| r.icode != b' ');
    let mut previous = None;
    for i in idx {
        let r = resid[i];
        if let Some(last) = out.last_mut() {
            if !has_icodes && previous == i.checked_sub(1) && r.num == last.1.num + 1 {
                last.1 = r;
                previous = Some(i);
                continue;
            }
        }
        out.push((r, r));
        previous = Some(i);
    }
    out
}

fn resi_text(r: ResId, negative_escape: &str) -> String {
    let n = if r.num < 0 {
        format!("{negative_escape}{}", r.num)
    } else {
        r.num.to_string()
    };
    if r.icode == b' ' {
        n
    } else {
        format!("{n}{}", r.icode as char)
    }
}

/// PyMOL `resi` list, e.g. "1-103+105+100A" (negative numbers escaped: \-5).
pub fn pymol_resi(resid: &[ResId], idx: Vec<usize>) -> String {
    resi_ranges(resid, idx)
        .iter()
        .map(|&(a, b)| {
            if a == b {
                resi_text(a, "\\")
            } else {
                format!("{}-{}", resi_text(a, "\\"), resi_text(b, "\\"))
            }
        })
        .collect::<Vec<_>>()
        .join("+")
}

/// ChimeraX residue list, e.g. "1-103,105,100A".
pub fn chimerax_resi(resid: &[ResId], idx: Vec<usize>) -> String {
    resi_ranges(resid, idx)
        .iter()
        .map(|&(a, b)| {
            if a == b {
                resi_text(a, "")
            } else {
                format!("{}-{}", resi_text(a, ""), resi_text(b, ""))
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// "#0072B2" -> (0, 114, 178).
pub fn rgb(hex: &str) -> (u8, u8, u8) {
    let h = hex.trim_start_matches('#');
    let c = |k: usize| u8::from_str_radix(&h[k..k + 2], 16).unwrap_or(128);
    (c(0), c(2), c(4))
}

/// Halfway to white.
pub fn lighten((r, g, b): (u8, u8, u8)) -> (u8, u8, u8) {
    let l = |c: u8| ((c as u16 + 255) / 2) as u8;
    (l(r), l(g), l(b))
}

/// Reserved PyMOL selection keywords that cannot be used directly as object names.
pub(crate) fn is_pymol_keyword(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "all"
            | "none"
            | "and"
            | "or"
            | "not"
            | "in"
            | "like"
            | "of"
            | "byres"
            | "bychain"
            | "bysegi"
            | "byobj"
            | "bymol"
            | "hetatm"
            | "polymer"
            | "organic"
            | "solvent"
            | "inorganic"
            | "visible"
            | "enabled"
            | "present"
            | "center"
            | "origin"
            | "first"
            | "last"
            | "around"
            | "expand"
            | "extend"
            | "gap"
            | "near_to"
            | "beyond"
            | "within"
            | "bound_to"
            | "neighbor"
            | "hydro"
            | "backbone"
            | "sidechain"
    )
}

/// Sanitize a name into a valid PyMOL / ChimeraX object identifier (leading
/// digits prefixed with `s`, PyMOL keywords suffixed with `_obj`).
pub(crate) fn safe_viewer_name(n: &str) -> String {
    let mut clean: String = n
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        clean.push_str("structure");
    }
    if clean.starts_with(|c: char| c.is_ascii_digit()) {
        clean.insert(0, 's');
    }
    if is_pymol_keyword(&clean) {
        clean.push_str("_obj");
    }
    clean
}

/// Molecular-viewer object names of structures 1 and 2: letters, digits and
/// '_', distinct even when both structures have the same name.
pub fn object_names(s: &Summary) -> [String; 2] {
    let (a, b) = (
        safe_viewer_name(&s.inputs[0].name),
        safe_viewer_name(&s.inputs[1].name),
    );
    if a == b {
        [format!("{a}_1"), format!("{b}_2")]
    } else {
        [a, b]
    }
}

/// Residue indices of structure `label` in columns selected by `keep`.
pub fn residues_where(
    s: &Summary,
    label: usize,
    keep: impl Fn(&crate::summary::Column) -> bool,
) -> Vec<usize> {
    s.columns
        .iter()
        .filter(|c| keep(c))
        .filter_map(|c| s.idx(c, label))
        .collect()
}
/// A file `icarus align -o` can write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Report,
    Pdb,
    Pml,
    Cxc,
    Fasta,
    Clustal,
    Sto,
    M8,
    Pairs,
    Tsv,
    Json,
}

impl Format {
    pub const ALL: [Format; 11] = [
        Format::Report,
        Format::Pdb,
        Format::Pml,
        Format::Cxc,
        Format::Fasta,
        Format::Clustal,
        Format::Sto,
        Format::M8,
        Format::Pairs,
        Format::Tsv,
        Format::Json,
    ];
    /// Written by `-o DIR` without `--formats`.
    pub const DEFAULT: [Format; 5] = [
        Format::Report,
        Format::Pdb,
        Format::Pml,
        Format::Fasta,
        Format::Json,
    ];

    /// Name used in `--formats`.
    pub fn key(self) -> &'static str {
        match self {
            Format::Report => "report",
            Format::Pdb => "pdb",
            Format::Pml => "pml",
            Format::Cxc => "cxc",
            Format::Fasta => "fasta",
            Format::Clustal => "clustal",
            Format::Sto => "sto",
            Format::M8 => "m8",
            Format::Pairs => "pairs",
            Format::Tsv => "tsv",
            Format::Json => "json",
        }
    }

    /// File name suffix after `<prefix>.`.
    pub fn suffix(self) -> &'static str {
        match self {
            Format::Report => "report.txt",
            Format::Pdb => "superposed.pdb",
            Format::Pml => "pml",
            Format::Cxc => "cxc",
            Format::Fasta => "aln.fasta",
            Format::Clustal => "aln",
            Format::Sto => "sto",
            Format::M8 => "m8",
            Format::Pairs => "pairs.tsv",
            Format::Tsv => "tsv",
            Format::Json => "json",
        }
    }

    /// What the file holds (FILES section of the report).
    pub fn describe(self, s: &Summary) -> String {
        match self {
            Format::Report => "this report, without colours".to_string(),
            Format::Pdb => format!(
                "both structures: chain A = {} [1], chain B = {} [2]; {} moved body by body",
                s.inputs[0].name,
                s.inputs[1].name,
                s.input(s.peeled).name
            ),
            Format::Pml => "PyMOL: pymol <file> (body colours, selections B1…, PU1…)".to_string(),
            Format::Cxc => "ChimeraX: chimerax <file>".to_string(),
            Format::Fasta => {
                "pairwise alignment, FASTA (columns follow the rigid structure)".to_string()
            }
            Format::Clustal => "pairwise alignment, Clustal".to_string(),
            Format::Sto => {
                "pairwise alignment, Stockholm (body, PU and distance tracks)".to_string()
            }
            Format::M8 => "BLAST-tabular, one line per body".to_string(),
            Format::Pairs => "residue-level correspondence table".to_string(),
            Format::Tsv => "one-line summary (25 columns, as in icarus pairs)".to_string(),
            Format::Json => "everything, machine-readable (schema icarus-align/1)".to_string(),
        }
    }
}

/// Files to write: none without `-o`; the default set, or the `--formats`
/// list (`all` for every format; pml and cxc bring the PDB they open).
pub fn select(has_out: bool, list: Option<&str>) -> Result<Vec<Format>> {
    let list = match (has_out, list) {
        (false, Some(_)) => bail!("--formats needs an output directory: add -o DIR"),
        (false, None) => return Ok(Vec::new()),
        (true, None) => return Ok(Format::DEFAULT.to_vec()),
        (true, Some(l)) => l,
    };
    let mut v = Vec::new();
    for k in list.split(',').map(str::trim).filter(|k| !k.is_empty()) {
        if k == "all" {
            v.extend(Format::ALL);
            continue;
        }
        let f = Format::ALL
            .iter()
            .copied()
            .find(|f| f.key() == k)
            .ok_or_else(|| {
                anyhow!(
                    "unknown format '{k}'; available: {}, all",
                    Format::ALL.map(|f| f.key()).join(", ")
                )
            })?;
        v.push(f);
    }
    if v.is_empty() {
        bail!("--formats: no format given");
    }
    if v.iter().any(|f| matches!(f, Format::Pml | Format::Cxc)) {
        v.push(Format::Pdb);
    }
    Ok(Format::ALL.into_iter().filter(|f| v.contains(f)).collect())
}

/// Free text written into a comment of a PyMOL or ChimeraX script. PyMOL splits every line at
/// ';', comments included, so a ';' in a structure's name would run the rest of the line as a
/// command (PyMOL's `system` runs a shell command), and a line break would start a new one:
/// ';' becomes ',' and every control character a space.
pub fn script_comment(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c == ';' {
                ','
            } else if c.is_control() {
                ' '
            } else {
                c
            }
        })
        .collect()
}

/// A file name written into a command of a PyMOL or ChimeraX script (`load`, `open`): refused
/// when it holds a ';' (both programs split commands there), a '#' (a comment) or a control
/// character, so that the script runs nothing but what ICARUS wrote.
pub fn check_script_file_name(name: &str) -> Result<()> {
    if let Some(c) = name
        .chars()
        .find(|&c| c == ';' || c == '#' || c.is_control())
    {
        bail!(
            "the file name {name:?} cannot be written into a PyMOL or ChimeraX script \
             (it holds {c:?}); choose a --prefix of letters, digits, '.', '_' or '-'"
        );
    }
    Ok(())
}

/// check_script_file_name for the script writers (their error type).
pub(crate) fn script_file_name(name: &str) -> std::io::Result<()> {
    check_script_file_name(name)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))
}

/// A structure name usable in file names: letters, digits, '.', '_', '-'.
pub fn file_stem(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "._-".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect()
}
