//! Helpers shared by the subcommands: reading structures, finding structure
//! files, and pair lists.

use std::io::BufRead;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::cli::InputOpts;
use crate::structure::{read_structure_model, Structure};

/// Read one structure, masking low-confidence residues when asked.
pub fn load(path: &Path, chain: Option<&str>, keep: bool, opts: &InputOpts) -> Result<Structure> {
    masked(
        read_structure_model(path, chain, opts.model, keep)?,
        Some(path),
        opts,
    )
}

/// Read a specific 1-based model of one structure, masking low-confidence residues when asked.
pub fn load_model(
    path: &Path,
    chain: Option<&str>,
    model: Option<usize>,
    keep: bool,
    opts: &InputOpts,
) -> Result<Structure> {
    masked(
        read_structure_model(path, chain, model, keep)?,
        Some(path),
        opts,
    )
}

/// `load` on the bytes of a file held in memory (a member of a tar archive); `path`: the file's name.
pub fn load_bytes(path: &Path, data: &[u8], opts: &InputOpts) -> Result<Structure> {
    masked(
        crate::structure::read_structure_bytes(path, data, None, opts.model, false)?,
        None,
        opts,
    )
}

/// Reject structures that cannot be aligned in 3D (< 3 C-alpha residues or all
/// C-alpha atoms collapsed to one point).
pub fn ensure_alignable(s: &Structure) -> Result<()> {
    anyhow::ensure!(
        s.len() >= 3,
        "structure '{}' has only {} residue{} with a C-alpha (CA) atom; at least 3 residues are required for 3D structural alignment",
        s.name,
        s.len(),
        if s.len() == 1 { "" } else { "s" }
    );
    let p0 = s.ca[0];
    let spread2 =
        s.ca.iter()
            .map(|p| crate::geom::dist2(&p0, p))
            .fold(0.0f64, f64::max);
    anyhow::ensure!(
        spread2 > 1e-6,
        "all C-alpha coordinates in '{}' are identical (degenerate 3D coordinates); structural alignment is not possible",
        s.name
    );
    Ok(())
}

fn masked(mut s: Structure, path: Option<&Path>, opts: &InputOpts) -> Result<Structure> {
    if let Some(t) = opts.min_plddt {
        let max_b = s.bfac.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_b = s.bfac.iter().copied().fold(f32::INFINITY, f32::min);
        let all_zero = s.bfac.iter().all(|&b| b == 0.0);
        let unit_scale = !all_zero && min_b >= 0.0 && max_b <= 1.0 && t > 1.0;
        let non_af_bfactor = !all_zero
            && max_b > 100.0
            && path.is_some_and(|p| !crate::structure::is_alphafold_model(p));
        if non_af_bfactor {
            s.warnings.push(format!(
                "--min-plddt {t} applied to B-factors exceeding 100 (max {max_b:.1}); this file may contain crystallographic B-factors rather than pLDDT scores"
            ));
        }
        s.mask_low_confidence(t);
        if s.len() < 10 {
            let hint = if all_zero {
                " (note: all B-factors/pLDDT values in this file are 0.0)"
            } else if unit_scale {
                " (note: B-factors in this file are on a 0..1 scale; rescale to 0..100 or lower --min-plddt)"
            } else {
                ""
            };
            anyhow::bail!("fewer than 10 residues left after pLDDT masking{hint}");
        }
    }
    ensure_alignable(&s)?;
    Ok(s)
}

pub fn is_structure_file(p: &Path) -> bool {
    let s = p.to_string_lossy().to_ascii_lowercase();
    let s = s.strip_suffix(".gz").unwrap_or(&s);
    if [".pdb", ".cif", ".ent", ".mmcif"]
        .iter()
        .any(|e| s.ends_with(e))
    {
        return true;
    }
    // other names (e.g. SCOP/ASTRAL domain files "d1abca_", "d1apy.1") are
    // accepted unless they carry an obviously non-structural extension
    let deny = [
        ".txt", ".tsv", ".csv", ".json", ".md", ".log", ".m8", ".icdb", ".icx", ".ict", ".fasta",
        ".fa", ".py", ".sh", ".tar", ".zip", ".dbtype", ".index", ".lookup", ".source",
    ];
    !deny.iter().any(|e| s.ends_with(e))
}

pub fn collect_files(input: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    if input.is_dir() {
        let mut stack = vec![input.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d)? {
                let p = e?.path();
                if p.is_dir() {
                    stack.push(p);
                } else if is_structure_file(&p) {
                    out.push(p);
                }
            }
        }
    } else {
        for line in std::io::BufReader::new(std::fs::File::open(input)?).lines() {
            let l = line?;
            let l = l.trim();
            if !l.is_empty() && !l.starts_with('#') {
                out.push(PathBuf::from(l));
            }
        }
    }
    out.sort();
    // one file per structure name (e.g. AFDB ships both .cif.gz and .pdb.gz)
    let mut seen = std::collections::HashSet::new();
    out.retain(|p| {
        seen.insert(strip_name(
            &p.file_name().unwrap_or_default().to_string_lossy(),
        ))
    });
    Ok(out)
}

/// Structure name as stored in databases: file name without structure extensions (case-insensitive).
pub fn strip_name(s: &str) -> String {
    let mut n = s.to_string();
    if let Some(x) = crate::structure::strip_ext_ci(&n, ".gz") {
        n = x;
    }
    for ext in [".pdb", ".cif", ".ent", ".mmcif"] {
        if let Some(x) = crate::structure::strip_ext_ci(&n, ext) {
            n = x;
            break;
        }
    }
    n
}

pub fn read_pairs(path: &Path) -> Result<Vec<(String, String)>> {
    let f = std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut out = Vec::new();
    for line in std::io::BufReader::new(f).lines() {
        let line = line?;
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() >= 2 && !t[0].starts_with('#') {
            out.push((t[0].to_string(), t[1].to_string()));
        }
    }
    Ok(out)
}
