//! Protein structure input: PDB and mmCIF (optionally gzip-compressed).
//!
//! One polypeptide chain is extracted per structure (first model only), or
//! every chain of a complex (`read_complex`). Each residue with a C-alpha atom
//! becomes one position; backbone atoms are kept for DSSP and, on request,
//! all atoms are kept to write superposed models.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::dssp::Backbone;
use crate::geom::{dist, V3};

/// Largest C-alpha distance (Å) between residues bonded in the chain
/// (3.8 Å for trans peptides, 2.9 Å for cis peptides).
pub const BONDED_CA: f64 = 4.2;

/// Author residue identifier (number + insertion code).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResId {
    pub num: i32,
    pub icode: u8,
}

impl std::fmt::Display for ResId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.icode == b' ' {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}{}", self.num, self.icode as char)
        }
    }
}

/// One atom kept for model output.
#[derive(Debug, Clone)]
pub struct Atom {
    pub res: u32,
    pub name: [u8; 4],
    pub element: [u8; 2],
    pub xyz: V3,
    pub bfactor: f32,
}

/// One non-water ligand / cofactor HETATM atom kept for model output.
#[derive(Debug, Clone)]
pub struct LigandAtom {
    /// Nearest protein residue index (0-based) in this chain (determines which
    /// body or rigid-group transform moves this ligand).
    pub nearest_res: u32,
    pub resn: [u8; 3],
    pub resid: ResId,
    pub name: [u8; 4],
    pub element: [u8; 2],
    pub xyz: V3,
    pub bfactor: f32,
}

#[derive(Debug, Clone, Default)]
pub struct Structure {
    pub name: String,
    pub chain: String,
    /// One-letter residue codes.
    pub seq: Vec<u8>,
    /// Three-letter residue names.
    pub resn: Vec<[u8; 3]>,
    pub ca: Vec<V3>,
    pub resid: Vec<ResId>,
    /// C-alpha B-factor (pLDDT for predicted models).
    pub bfac: Vec<f32>,
    pub backbone: Vec<Backbone>,
    pub atoms: Vec<Atom>,
    /// Bound non-water ligands / cofactors kept when `keep_atoms` is true.
    pub hetatms: Vec<LigandAtom>,
    /// 1-based model index selected from the file (0 when unset -> treated as 1).
    pub model: usize,
    /// Total number of models found in the file (0 when unset -> treated as 1).
    pub models_total: usize,
    /// Parser warnings (e.g. truncated input file).
    pub warnings: Vec<String>,
}

impl Structure {
    pub fn len(&self) -> usize {
        self.ca.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ca.is_empty()
    }

    /// 1-based model number selected from the input file.
    pub fn model_num(&self) -> usize {
        self.model.max(1)
    }

    /// Total number of models in the input file (at least 1).
    pub fn total_models(&self) -> usize {
        self.models_total.max(1)
    }

    /// Keep only residues whose C-alpha B-factor is >= `min_b` (e.g. pLDDT
    /// masking of low-confidence regions of AlphaFold models).
    pub fn mask_low_confidence(&mut self, min_b: f32) {
        let keep: Vec<bool> = self.bfac.iter().map(|&b| b >= min_b).collect();
        if keep.iter().all(|&k| k) {
            return;
        }
        let mut new_index = vec![u32::MAX; keep.len()];
        let mut k = 0u32;
        for (i, &kp) in keep.iter().enumerate() {
            if kp {
                new_index[i] = k;
                k += 1;
            }
        }
        fn filt<T: Clone>(v: &[T], keep: &[bool]) -> Vec<T> {
            v.iter()
                .zip(keep)
                .filter(|(_, &k)| k)
                .map(|(x, _)| x.clone())
                .collect()
        }
        self.seq = filt(&self.seq, &keep);
        self.resn = filt(&self.resn, &keep);
        self.ca = filt(&self.ca, &keep);
        self.resid = filt(&self.resid, &keep);
        self.bfac = filt(&self.bfac, &keep);
        self.backbone = filt(&self.backbone, &keep);
        self.atoms.retain(|a| keep[a.res as usize]);
        for a in self.atoms.iter_mut() {
            a.res = new_index[a.res as usize];
        }
        if self.ca.is_empty() {
            self.hetatms.clear();
        } else {
            for h in self.hetatms.iter_mut() {
                let mapped = new_index
                    .get(h.nearest_res as usize)
                    .copied()
                    .unwrap_or(u32::MAX);
                if mapped != u32::MAX {
                    h.nearest_res = mapped;
                } else {
                    h.nearest_res = nearest_ca(&self.ca, &h.xyz) as u32;
                }
            }
        }
    }

    /// Sequence separation between loaded residues `i` <= `j`, counting the
    /// residues missing between them: those masked (pLDDT) or absent from
    /// the file. Consecutive loaded residues are one step apart, unless the
    /// chain is broken there (C-alpha atoms more than `BONDED_CA` apart) and
    /// the author numbering jumps: then the step is the numbering difference.
    /// Insertion codes, numbering that goes back, and numbering jumps between
    /// bonded residues (renumbered segments) count one step.
    pub fn sequence_separation(&self, i: usize, j: usize) -> usize {
        (i + 1..=j).fold(0usize, |sep, k| sep.saturating_add(self.step(k)))
    }

    /// Sequence steps from loaded residue `k - 1` to residue `k`.
    pub(crate) fn step(&self, k: usize) -> usize {
        let gap = i64::from(self.resid[k].num) - i64::from(self.resid[k - 1].num);
        if gap > 1 && dist(&self.ca[k - 1], &self.ca[k]) > BONDED_CA {
            usize::try_from(gap).unwrap_or(usize::MAX)
        } else {
            1
        }
    }
}

pub fn three_to_one(r: &[u8]) -> Option<u8> {
    Some(match r {
        b"ALA" => b'A',
        b"ARG" => b'R',
        b"ASN" => b'N',
        b"ASP" => b'D',
        b"CYS" => b'C',
        b"GLN" => b'Q',
        b"GLU" => b'E',
        b"GLY" => b'G',
        b"HIS" => b'H',
        b"ILE" => b'I',
        b"LEU" => b'L',
        b"LYS" => b'K',
        b"MET" => b'M',
        b"PHE" => b'F',
        b"PRO" => b'P',
        b"SER" => b'S',
        b"THR" => b'T',
        b"TRP" => b'W',
        b"TYR" => b'Y',
        b"VAL" => b'V',
        // common modified residues, mapped to their parent amino acid
        b"MSE" => b'M',
        b"SEP" => b'S',
        b"TPO" => b'T',
        b"PTR" => b'Y',
        b"CSO" | b"CME" | b"CSD" | b"OCS" | b"CAS" | b"CSS" | b"CYX" => b'C',
        b"HYP" => b'P',
        b"MLY" | b"KCX" | b"LLP" | b"M3L" => b'K',
        b"SAC" => b'S',
        b"HID" | b"HIE" | b"HIP" | b"HSD" | b"HSE" => b'H',
        b"SEC" => b'U',
        b"PYL" => b'O',
        b"UNK" => b'X',
        _ => return None,
    })
}

struct RawAtom {
    chain: String,
    resnum: i32,
    icode: u8,
    resn: [u8; 3],
    name: [u8; 4],
    element: [u8; 2],
    alt: u8,
    occupancy: f32,
    xyz: V3,
    bfactor: f32,
    hetatm: bool,
    /// Explicitly non-polymeric HETATM (e.g. free amino acid ligand after TER
    /// in PDB or with `label_seq_id` = "."/"?" in mmCIF).
    non_polymer: bool,
    /// Index of the model the atom belongs to (0: the first).
    model: u32,
    /// TER records read before the atom: in a PDB file the chains of a
    /// complex end there, even when the next one bears the same identifier.
    ter: u32,
}

/// Maximum plausible absolute atomic coordinate (Å); beyond this a record is
/// treated as corrupted/malformed rather than allowed to overflow grids.
const MAX_COORD_ABS: f64 = 1e5;

fn open_text(path: &Path) -> Result<Box<dyn BufRead>> {
    let f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    Ok(text_reader(path, f))
}

/// The text of a file read from `r`, gunzipped when `path` (the file's name) ends in `.gz` (case-insensitive).
fn text_reader<'a>(path: &Path, r: impl Read + 'a) -> Box<dyn BufRead + 'a> {
    let is_gz = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    if is_gz {
        Box::new(BufReader::new(flate2::read::MultiGzDecoder::new(r)))
    } else {
        Box::new(BufReader::new(r))
    }
}

fn pad3(s: &[u8]) -> [u8; 3] {
    let mut o = [b' '; 3];
    for (k, &c) in s.iter().take(3).enumerate() {
        o[k] = c;
    }
    o
}

fn pad4_atom(s: &[u8]) -> [u8; 4] {
    let mut o = [b' '; 4];
    for (k, &c) in s.iter().take(4).enumerate() {
        o[k] = c;
    }
    o
}

fn is_water(resn: &[u8; 3]) -> bool {
    matches!(resn, b"HOH" | b"WAT" | b"DOD" | b"SOL" | b"H2O")
}

fn is_nucleic(resn: &[u8; 3]) -> bool {
    let t = resn.trim_ascii();
    matches!(
        t,
        b"DA"
            | b"DT"
            | b"DG"
            | b"DC"
            | b"DU"
            | b"DI"
            | b"A"
            | b"U"
            | b"G"
            | b"C"
            | b"I"
            | b"ADE"
            | b"GUA"
            | b"CYT"
            | b"THY"
            | b"URA"
            | b"PSU"
    )
}

/// Decode a 4-column PDB residue sequence number, including hybrid-36 encoding
/// (`A000`..=`ZZZZ` for 10,000..=1,223,055 and `a000`..=`zzzz` for 1,223,056..=2,436,111).
fn decode_pdb_resseq(raw: &str) -> Option<i32> {
    let t = raw.trim();
    if let Ok(v) = t.parse::<i32>() {
        return Some(v);
    }
    let b = raw.as_bytes();
    if b.len() != 4 {
        return None;
    }
    const BASE: i32 = 36;
    const SHIFT: i32 = 10 * 36 * 36 * 36; // 466_560
    const RANGE_UPPER: i32 = 26 * 36 * 36 * 36; // 1_213_056
    if b[0].is_ascii_uppercase() {
        let mut val = (b[0] - b'A' + 10) as i32;
        for &ch in &b[1..] {
            let d = match ch {
                b'0'..=b'9' => (ch - b'0') as i32,
                b'A'..=b'Z' => (ch - b'A' + 10) as i32,
                _ => return None,
            };
            val = val * BASE + d;
        }
        Some(val - SHIFT + 10_000)
    } else if b[0].is_ascii_lowercase() {
        let mut val = (b[0] - b'a' + 10) as i32;
        for &ch in &b[1..] {
            let d = match ch {
                b'0'..=b'9' => (ch - b'0') as i32,
                b'a'..=b'z' => (ch - b'a' + 10) as i32,
                _ => return None,
            };
            val = val * BASE + d;
        }
        Some(val - SHIFT + 10_000 + RANGE_UPPER)
    } else {
        None
    }
}

fn nearest_ca(ca: &[V3], p: &V3) -> usize {
    let mut best = 0usize;
    let mut best_d2 = f64::INFINITY;
    for (i, c) in ca.iter().enumerate() {
        let d2 = crate::geom::dist2(c, p);
        if d2 < best_d2 {
            best_d2 = d2;
            best = i;
        }
    }
    best
}

struct ParsedAtoms {
    atoms: Vec<RawAtom>,
    model: usize,
    models_total: usize,
    model_explicit: bool,
    saw_any_atom: bool,
    saw_nucleic: bool,
    saw_binary: bool,
    warnings: Vec<String>,
}

/// Mark post-TER free amino-acid HETATM records in PDB as `non_polymer` so
/// bound free amino-acid ligands (e.g. free GLY/TRP/MSE after a chain's TER)
/// are kept as ligands rather than appended to the polypeptide backbone.
fn mark_pdb_non_polymer(atoms: &mut [RawAtom]) {
    use std::collections::{HashMap, HashSet};
    // Track which (model, chain) already have polymeric ATOM records and
    // per-(model, ter, chain) whether any ATOM record exists + distinct residue count.
    let mut chain_has_atom: HashSet<(u32, String)> = HashSet::new();
    let mut block_has_atom: HashSet<(u32, u32, String)> = HashSet::new();
    let mut block_aa_res: HashMap<(u32, u32, String), HashSet<(i32, u8)>> = HashMap::new();
    for a in atoms.iter() {
        if !a.hetatm {
            chain_has_atom.insert((a.model, a.chain.clone()));
            block_has_atom.insert((a.model, a.ter, a.chain.clone()));
        } else if three_to_one(&a.resn).is_some() {
            block_aa_res
                .entry((a.model, a.ter, a.chain.clone()))
                .or_default()
                .insert((a.resnum, a.icode));
        }
    }
    for a in atoms.iter_mut() {
        if !a.hetatm || a.ter == 0 || three_to_one(&a.resn).is_none() {
            continue;
        }
        let bkey = (a.model, a.ter, a.chain.clone());
        if block_has_atom.contains(&bkey) {
            continue;
        }
        let nres = block_aa_res.get(&bkey).map_or(0, HashSet::len);
        if chain_has_atom.contains(&(a.model, a.chain.clone())) || nres < 3 {
            a.non_polymer = true;
        }
    }
}

/// The atoms of a PDB file: those of one selected model (1-based; default 1),
/// or of every model (`all_models`: biological units hold one copy per model).
/// Scans remaining lines cheaply to count total models and detect mid-line
/// truncation.
fn parse_pdb_atoms(
    reader: Box<dyn BufRead + '_>,
    all_models: bool,
    model_select: Option<usize>,
) -> Result<ParsedAtoms> {
    let want = model_select.unwrap_or(1);
    anyhow::ensure!(want >= 1, "--model must be >= 1 (got {want})");
    let mut atoms = Vec::new();
    let mut models_total = 0usize;
    let mut cur_model = 0usize;
    let mut in_model = false;
    let mut ter = 0u32;
    let mut malformed = 0usize;
    let mut bad_coords = 0usize;
    let mut saw_any_atom = false;
    let mut saw_nucleic = false;
    let mut saw_binary = false;
    let mut saw_end_or_ter = false;
    let mut typical_len = 0usize;
    let mut last_nonempty: Vec<u8> = Vec::new();
    let mut warnings = Vec::new();

    for line in reader.split(b'\n') {
        let line = match line {
            Ok(l) => l,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                warnings.push("file ended unexpectedly (truncated compressed stream)".to_string());
                break;
            }
            Err(e) => return Err(e.into()),
        };
        if !saw_binary && line.contains(&0) {
            saw_binary = true;
        }
        let trimmed = line.trim_ascii_end();
        if trimmed.is_empty() {
            continue;
        }
        last_nonempty.clear();
        last_nonempty.extend_from_slice(trimmed);

        if trimmed.starts_with(b"MODEL") {
            models_total += 1;
            cur_model = models_total;
            in_model = true;
            saw_end_or_ter = false;
            continue;
        }
        if trimmed.starts_with(b"ENDMDL") {
            in_model = false;
            saw_end_or_ter = true;
            continue;
        }
        if trimmed.starts_with(b"END") && (trimmed.len() == 3 || trimmed[3].is_ascii_whitespace()) {
            saw_end_or_ter = true;
            continue;
        }
        if trimmed.starts_with(b"TER") {
            ter += 1;
            saw_end_or_ter = true;
            continue;
        }
        let hetatm = trimmed.starts_with(b"HETATM");
        let is_atom = trimmed.starts_with(b"ATOM  ") || hetatm;
        if !is_atom {
            continue;
        }
        saw_end_or_ter = false;
        let keep_this_model = all_models || (models_total == 0 && want == 1) || cur_model == want;
        if trimmed.len() < 54 {
            malformed += 1;
            continue;
        }
        if !keep_this_model {
            continue;
        }
        let field =
            |a: usize, b: usize| -> &[u8] { &trimmed[a.min(trimmed.len())..b.min(trimmed.len())] };
        let s = |a: usize, b: usize| {
            std::str::from_utf8(field(a, b))
                .unwrap_or("")
                .trim()
                .to_string()
        };
        let raw_resseq = std::str::from_utf8(field(22, 26)).unwrap_or("");
        let resnum: i32 = match decode_pdb_resseq(raw_resseq) {
            Some(v) => v,
            None => {
                malformed += 1;
                continue;
            }
        };
        let x: f64 = s(30, 38).parse().unwrap_or(f64::NAN);
        let y: f64 = s(38, 46).parse().unwrap_or(f64::NAN);
        let z: f64 = s(46, 54).parse().unwrap_or(f64::NAN);
        if !(x.is_finite()
            && y.is_finite()
            && z.is_finite()
            && x.abs() <= MAX_COORD_ABS
            && y.abs() <= MAX_COORD_ABS
            && z.abs() <= MAX_COORD_ABS)
        {
            bad_coords += 1;
            continue;
        }
        saw_any_atom = true;
        if typical_len == 0 {
            typical_len = trimmed.len();
        }
        let el = s(76, 78);
        // some writers (ESM Atlas) left-align names of one-letter elements
        // ("CA  " instead of " CA "); shift them back to the PDB columns
        let mut shifted = [b' '; 4];
        let mut name_field = field(12, 16);
        if el.len() == 1 && name_field.len() == 4 && name_field[0] != b' ' && name_field[3] == b' '
        {
            shifted[1..].copy_from_slice(&name_field[..3]);
            name_field = &shifted;
        }
        let mut element = [b' '; 2];
        if !el.is_empty() {
            let eb = el.as_bytes();
            if eb.len() == 1 {
                element[1] = eb[0];
            } else {
                element = [eb[0], eb[1]];
            }
        }
        let resn = pad3(s(17, 20).as_bytes());
        if !hetatm && is_nucleic(&resn) {
            saw_nucleic = true;
        }
        let occupancy = s(54, 60)
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .unwrap_or(1.0);
        atoms.push(RawAtom {
            chain: s(21, 22),
            resnum,
            icode: *field(26, 27).first().unwrap_or(&b' '),
            resn,
            name: pad4_atom(name_field),
            element,
            alt: *field(16, 17).first().unwrap_or(&b' '),
            occupancy,
            xyz: [x, y, z],
            bfactor: s(60, 66)
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .unwrap_or(0.0),
            hetatm,
            non_polymer: false,
            model: cur_model.saturating_sub(1) as u32,
            ter,
        });
    }
    mark_pdb_non_polymer(&mut atoms);

    let total = models_total.max(1);
    if !all_models && want > total {
        bail!("model {want} requested, but file contains only {total} model(s)");
    }
    if !all_models && model_select.is_none() && total > 1 {
        warnings.push(format!(
            "file contains {total} models; using model 1 (pass --model N to select another)"
        ));
    }
    if in_model {
        warnings.push("file appears truncated (MODEL without closing ENDMDL)".to_string());
    }
    if bad_coords > 0 {
        warnings.push(format!(
            "skipped {bad_coords} ATOM/HETATM record{} with non-finite or out-of-range coordinates (|xyz| > {MAX_COORD_ABS:.0} A)",
            if bad_coords == 1 { "" } else { "s" }
        ));
    }
    if malformed > 0 {
        warnings.push(format!(
            "file appears truncated or malformed ({malformed} incomplete ATOM/HETATM record{})",
            if malformed == 1 { "" } else { "s" }
        ));
    } else if !atoms.is_empty() && !saw_end_or_ter && !last_nonempty.is_empty() {
        let partial_kw = last_nonempty.len() < 6
            && (b"ATOM  ".starts_with(&last_nonempty) || b"HETATM".starts_with(&last_nonempty));
        let short_last = (last_nonempty.starts_with(b"ATOM  ")
            || last_nonempty.starts_with(b"HETATM"))
            && typical_len >= 66
            && last_nonempty.len() + 6 <= typical_len;
        if partial_kw || short_last {
            warnings.push(
                "file appears truncated (incomplete trailing record and no TER/END)".to_string(),
            );
        }
    }
    Ok(ParsedAtoms {
        atoms,
        model: if all_models { 1 } else { want },
        models_total: total,
        model_explicit: model_select.is_some(),
        saw_any_atom,
        saw_nucleic,
        saw_binary,
        warnings,
    })
}

/// Split one mmCIF data line into tokens, honouring single/double quotes and
/// inline `#` comments outside quotes.
fn cif_tokens(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let b = line.as_bytes();
    let mut i = 0;
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || b[i] == b'#' {
            break;
        }
        if b[i] == b'\'' || b[i] == b'"' {
            let q = b[i];
            let start = i + 1;
            let mut j = start;
            while j < b.len()
                && !(b[j] == q && (j + 1 == b.len() || b[j + 1].is_ascii_whitespace()))
            {
                j += 1;
            }
            out.push(line[start..j.min(b.len())].to_string());
            i = j + 1;
        } else {
            let start = i;
            while i < b.len() && !b[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(line[start..i].to_string());
        }
    }
    out
}

/// The atoms of an mmCIF file: those of one selected model (1-based; default 1),
/// or of every model (`all_models`). Scans remaining `_atom_site` lines cheaply
/// to count total models and detect mid-row truncation.
fn parse_cif_atoms(
    reader: Box<dyn BufRead + '_>,
    all_models: bool,
    model_select: Option<usize>,
) -> Result<ParsedAtoms> {
    let want = model_select.unwrap_or(1);
    anyhow::ensure!(want >= 1, "--model must be >= 1 (got {want})");
    let mut atoms = Vec::new();
    let mut cols: Vec<String> = Vec::new();
    let mut in_header = false;
    let mut in_loop = false;
    let mut in_semicolon = false;
    let mut semi_buf = String::new();
    let mut seen_models: Vec<String> = Vec::new();
    let mut cur_model_idx: usize = 0; // 1-based ordinal of current model
    let mut pending: Vec<String> = Vec::new();
    let idx = |cols: &Vec<String>, name: &str| cols.iter().position(|c| c == name);
    let mut map: Vec<Option<usize>> = Vec::new();
    let mut saw_any_atom = false;
    let mut saw_nucleic = false;
    let mut saw_binary = false;
    let mut bad_coords = 0usize;
    let mut warnings = Vec::new();

    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                warnings.push("file ended unexpectedly (truncated compressed stream)".to_string());
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                saw_binary = true;
                break;
            }
            Err(e) => return Err(e.into()),
        };
        if !saw_binary && line.as_bytes().contains(&0) {
            saw_binary = true;
        }
        // Multi-line STAR text value delimited by ';' in column 0.
        if in_semicolon {
            if line.starts_with(';') {
                in_semicolon = false;
                if in_loop {
                    pending.push(std::mem::take(&mut semi_buf));
                } else {
                    semi_buf.clear();
                }
            } else if in_loop {
                if !semi_buf.is_empty() {
                    semi_buf.push('\n');
                }
                semi_buf.push_str(&line);
            }
            continue;
        }
        if let Some(stripped) = line.strip_prefix(';') {
            in_semicolon = true;
            semi_buf.clear();
            if in_loop {
                semi_buf.push_str(stripped);
            }
            continue;
        }
        let tline = line.trim_start();
        if tline.is_empty() {
            continue;
        }
        if let Some(col) = tline.strip_prefix("_atom_site.") {
            if !in_header {
                cols.clear();
            }
            in_header = true;
            let col_name = col.split_whitespace().next().unwrap_or("");
            cols.push(col_name.to_string());
            continue;
        }
        if in_header && tline.starts_with('#') {
            // Comment line between _atom_site.* column declarations and rows.
            continue;
        }
        if in_header {
            in_header = false;
            in_loop = true;
            let names = [
                "group_PDB",
                "type_symbol",
                "label_atom_id",
                "auth_atom_id",
                "label_alt_id",
                "label_comp_id",
                "auth_comp_id",
                "label_asym_id",
                "auth_asym_id",
                "label_seq_id",
                "auth_seq_id",
                "pdbx_PDB_ins_code",
                "Cartn_x",
                "Cartn_y",
                "Cartn_z",
                "B_iso_or_equiv",
                "pdbx_PDB_model_num",
                "occupancy",
            ];
            map = names.iter().map(|n| idx(&cols, n)).collect();
        }
        if !in_loop {
            continue;
        }
        if tline.starts_with('#')
            || tline.starts_with("loop_")
            || tline.starts_with('_')
            || tline.starts_with("data_")
        {
            if !atoms.is_empty() || !seen_models.is_empty() {
                if !pending.is_empty() {
                    warnings.push(
                        "mmCIF _atom_site loop ended with an incomplete row (file may be truncated)"
                            .to_string(),
                    );
                    pending.clear();
                }
                break;
            }
            if !tline.starts_with('#') {
                in_loop = false;
                pending.clear();
            }
            continue;
        }
        // Fast path once we have passed the selected model (non-all_models):
        // scan only the pdbx_PDB_model_num column to count remaining models without
        // allocating tokens or parsing coordinates.
        let passed_selected = !all_models && cur_model_idx > want && pending.is_empty();
        if passed_selected && !tline.contains('\'') && !tline.contains('"') && !tline.contains('#')
        {
            if let Some(mcol) = map[16] {
                let mut it = tline.split_whitespace();
                let mut count = 0usize;
                let mut mtok: Option<&str> = None;
                for t in &mut it {
                    if count == mcol {
                        mtok = Some(t);
                    }
                    count += 1;
                }
                if count == cols.len() {
                    if let Some(name) = mtok {
                        if seen_models.last().map(String::as_str) != Some(name)
                            && !seen_models.iter().any(|s| s == name)
                        {
                            seen_models.push(name.to_string());
                        }
                    }
                    continue;
                }
            }
        }
        pending.extend(cif_tokens(tline));
        if pending.len() < cols.len() {
            continue;
        }
        let tok = std::mem::take(&mut pending);
        let get =
            |k: usize| -> Option<&str> { map[k].and_then(|c| tok.get(c)).map(|s| s.as_str()) };
        let val = |k: usize| -> Option<&str> {
            get(k).filter(|&s| !s.is_empty() && s != "?" && s != ".")
        };
        if let Some(name) = val(16) {
            if let Some(pos) = seen_models.iter().position(|s| s == name) {
                cur_model_idx = pos + 1;
            } else {
                seen_models.push(name.to_string());
                cur_model_idx = seen_models.len();
            }
        } else if cur_model_idx == 0 {
            cur_model_idx = 1;
        }
        if !all_models && cur_model_idx != want {
            continue;
        }
        let group = val(0).unwrap_or("ATOM");
        let hetatm = group == "HETATM";
        if group != "ATOM" && !hetatm {
            continue;
        }
        let name = val(3).or_else(|| val(2)).unwrap_or("");
        let resn = val(6).or_else(|| val(5)).unwrap_or("");
        let chain = val(8).or_else(|| val(7)).unwrap_or("").to_string();
        let resnum: i32 = match val(10)
            .and_then(|v| v.parse().ok())
            .or_else(|| val(9).and_then(|v| v.parse().ok()))
        {
            Some(v) => v,
            None => continue,
        };
        let icode = val(11).map_or(b' ', |c| c.as_bytes()[0]);
        let alt = val(4).map_or(b' ', |c| c.as_bytes()[0]);
        let (Some(x), Some(y), Some(z)) = (
            val(12).and_then(|v| v.parse::<f64>().ok()),
            val(13).and_then(|v| v.parse::<f64>().ok()),
            val(14).and_then(|v| v.parse::<f64>().ok()),
        ) else {
            bad_coords += 1;
            continue;
        };
        // ("nan" and "inf" parse as numbers)
        if !(x.is_finite()
            && y.is_finite()
            && z.is_finite()
            && x.abs() <= MAX_COORD_ABS
            && y.abs() <= MAX_COORD_ABS
            && z.abs() <= MAX_COORD_ABS)
        {
            bad_coords += 1;
            continue;
        }
        saw_any_atom = true;
        let el = val(1).unwrap_or("").as_bytes();
        let mut element = [b' '; 2];
        if el.len() == 1 {
            element[1] = el[0];
        } else if el.len() >= 2 {
            element = [el[0], el[1].to_ascii_uppercase()];
        }
        // PDB-style atom name alignment: names shorter than 4 start at column 14
        let nb = name.as_bytes();
        let aname = if nb.len() >= 4
            || (element[0] != b' ' && nb.len() > 1 && element[0] == nb[0] && element[1] == nb[1])
        {
            pad4_atom(nb)
        } else {
            let mut o = [b' '; 4];
            for (k, &c) in nb.iter().take(3).enumerate() {
                o[k + 1] = c;
            }
            o
        };
        let resn_pad = pad3(resn.as_bytes());
        if !hetatm && is_nucleic(&resn_pad) {
            saw_nucleic = true;
        }
        // In wwPDB mmCIF, non-polymer HETATMs (ligands, free amino acids, ions)
        // have label_seq_id = "." or "?", whereas polymeric modified residues
        // (MSE, SEP, TPO, ...) carry an integer label_seq_id.
        let non_polymer = hetatm && matches!(get(9), Some(".") | Some("?"));
        let occupancy = val(17)
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(1.0);
        atoms.push(RawAtom {
            chain,
            resnum,
            icode,
            resn: resn_pad,
            name: aname,
            element,
            alt,
            occupancy,
            xyz: [x, y, z],
            bfactor: val(15)
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(0.0),
            hetatm,
            non_polymer,
            model: cur_model_idx.saturating_sub(1) as u32,
            ter: 0,
        });
    }
    if in_semicolon {
        warnings
            .push("file appears truncated (unterminated mmCIF semicolon text block)".to_string());
    }
    if !pending.is_empty() {
        warnings.push(
            "file appears truncated (incomplete trailing mmCIF _atom_site record)".to_string(),
        );
    }
    if bad_coords > 0 {
        warnings.push(format!(
            "skipped {bad_coords} mmCIF _atom_site record{} with non-finite or out-of-range coordinates (|xyz| > {MAX_COORD_ABS:.0} A)",
            if bad_coords == 1 { "" } else { "s" }
        ));
    }
    let total = seen_models.len().max(1);
    if !all_models && want > total {
        bail!("model {want} requested, but file contains only {total} model(s)");
    }
    if !all_models && model_select.is_none() && total > 1 {
        warnings.push(format!(
            "file contains {total} models; using model 1 (pass --model N to select another)"
        ));
    }
    Ok(ParsedAtoms {
        atoms,
        model: if all_models { 1 } else { want },
        models_total: total,
        model_explicit: model_select.is_some(),
        saw_any_atom,
        saw_nucleic,
        saw_binary,
        warnings,
    })
}

/// Whether `path` holds an AlphaFold model: an AlphaFold DB file name
/// (`AF-<accession>-F<n>-model_v<k>…`), or "ALPHAFOLD" in its first 8 KB
/// (the TITLE record of AlphaFold DB PDB files).
pub fn is_alphafold_model(path: &Path) -> bool {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if name.starts_with("AF-") && name.contains("-model_v") {
        return true;
    }
    let mut head = Vec::new();
    open_text(path)
        .and_then(|r| Ok(r.take(8192).read_to_end(&mut head)?))
        .is_ok_and(|_| {
            String::from_utf8_lossy(&head)
                .to_ascii_uppercase()
                .contains("ALPHAFOLD")
        })
}

fn is_bcif(path: &Path) -> bool {
    let s = path.to_string_lossy().to_ascii_lowercase();
    let s = s.strip_suffix(".gz").unwrap_or(&s);
    s.ends_with(".bcif")
}

fn is_cif(path: &Path) -> bool {
    let s = path.to_string_lossy().to_ascii_lowercase();
    let s = s.strip_suffix(".gz").unwrap_or(&s);
    s.ends_with(".cif") || s.ends_with(".mmcif")
}

fn sniff_cif(mut r: Box<dyn BufRead + '_>) -> Result<bool> {
    let mut buf = vec![0u8; 4096];
    let n = r.read(&mut buf)?;
    let head = String::from_utf8_lossy(&buf[..n]);
    Ok(head.trim_start().starts_with("data_")
        || head.contains("\n_atom_site.")
        || head.contains("\nloop_"))
}

/// Parse a structure file (first model). `chain`: author chain id to select
/// (None = first protein chain). `keep_atoms`: retain all atoms and bound ligands.
pub fn read_structure(path: &Path, chain: Option<&str>, keep_atoms: bool) -> Result<Structure> {
    read_structure_model(path, chain, None, keep_atoms)
}

/// Parse a specific 1-based model from a structure file (`model = None`: model 1).
pub fn read_structure_model(
    path: &Path,
    chain: Option<&str>,
    model: Option<usize>,
    keep_atoms: bool,
) -> Result<Structure> {
    let parsed = read_atoms(path, false, model)?;
    build(file_stem(path), parsed, chain, keep_atoms)
        .with_context(|| format!("while reading {}", path.display()))
}

/// The atoms of a structure file (PDB or mmCIF, by its name or its first
/// lines): those of one selected model, or of every model (`all_models`).
fn read_atoms(path: &Path, all_models: bool, model: Option<usize>) -> Result<ParsedAtoms> {
    read_atoms_with(path, || open_text(path), all_models, model)
}

/// `read_atoms` on a text opened by `open` (once to look at its first lines when its name does not tell the
/// format, then to parse it); `path` is the file's name.
fn read_atoms_with<'a>(
    path: &Path,
    open: impl Fn() -> Result<Box<dyn BufRead + 'a>>,
    all_models: bool,
    model: Option<usize>,
) -> Result<ParsedAtoms> {
    if is_bcif(path) {
        bail!(
            "BinaryCIF (.bcif) files are not supported ({}); please convert to mmCIF (.cif) or PDB (.pdb)",
            path.display()
        );
    }
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let cif = is_cif(path) || (!lower.contains(".pdb") && sniff_cif(open()?)?);
    if cif {
        parse_cif_atoms(open()?, all_models, model)
    } else {
        parse_pdb_atoms(open()?, all_models, model)
    }
}

/// `read_structure_model` on the bytes of a file held in memory (a member of a tar archive): `path` is the file's
/// name, which tells, as for a file on disk, whether it is gzipped and whether it is mmCIF, and names the structure.
pub fn read_structure_bytes(
    path: &Path,
    data: &[u8],
    chain: Option<&str>,
    model: Option<usize>,
    keep_atoms: bool,
) -> Result<Structure> {
    let parsed = read_atoms_with(path, || Ok(text_reader(path, data)), false, model)?;
    build(file_stem(path), parsed, chain, keep_atoms)
        .with_context(|| format!("while reading {}", path.display()))
}

/// Strip a trailing extension case-insensitively.
pub(crate) fn strip_ext_ci(s: &str, ext: &str) -> Option<String> {
    if s.len() >= ext.len() && s[s.len() - ext.len()..].eq_ignore_ascii_case(ext) {
        Some(s[..s.len() - ext.len()].to_string())
    } else {
        None
    }
}

/// File name without its structure extensions (case-insensitive).
pub fn file_stem(path: &Path) -> String {
    let mut name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    if let Some(stripped) = strip_ext_ci(&name, ".gz") {
        name = stripped;
    }
    for ext in [".pdb", ".cif", ".ent", ".mmcif"] {
        if let Some(stripped) = strip_ext_ci(&name, ext) {
            name = stripped;
            break;
        }
    }
    name
}

/// Pick the best alternate location code for a group of atoms in one residue:
/// prefer highest occupancy (on CA if present, otherwise mean occupancy across
/// atoms of each altloc), breaking ties by `'A'` then first seen.
fn best_altloc(atoms: &[&RawAtom]) -> Option<u8> {
    let mut alts: Vec<u8> = Vec::new();
    for a in atoms {
        if a.alt != b' ' && !alts.contains(&a.alt) {
            alts.push(a.alt);
        }
    }
    if alts.len() <= 1 {
        return alts.first().copied();
    }
    let mut best = alts[0];
    let mut best_occ = f32::NEG_INFINITY;
    for &alt in &alts {
        let ca_occ = atoms
            .iter()
            .find(|a| a.alt == alt && &a.name == b" CA ")
            .map(|a| a.occupancy);
        let occ = ca_occ.unwrap_or_else(|| {
            let (mut sum, mut cnt) = (0.0f32, 0u32);
            for a in atoms.iter().filter(|a| a.alt == alt) {
                sum += a.occupancy;
                cnt += 1;
            }
            if cnt > 0 {
                sum / cnt as f32
            } else {
                0.0
            }
        });
        let better = occ > best_occ + 1e-4
            || ((occ - best_occ).abs() <= 1e-4 && alt == b'A' && best != b'A');
        if better {
            best_occ = occ;
            best = alt;
        }
    }
    Some(best)
}

/// Group non-water ligand HETATM atoms (including explicitly non-polymeric
/// free amino-acid ligands) by residue `(model, chain, resnum, icode, resn)`,
/// choosing the highest-occupancy alternate location per residue.
fn ligand_groups(raw: &[RawAtom]) -> Vec<(u32, String, Vec<&RawAtom>)> {
    let mut grouped: Vec<(u32, String, Vec<&RawAtom>)> = Vec::new();
    let mut index: std::collections::HashMap<(u32, String, i32, u8, [u8; 3]), usize> =
        std::collections::HashMap::new();
    for a in raw {
        if !a.hetatm || is_water(&a.resn) {
            continue;
        }
        if !a.non_polymer && three_to_one(&a.resn).is_some() {
            continue;
        }
        let key = (a.model, a.chain.clone(), a.resnum, a.icode, a.resn);
        let gi = match index.get(&key) {
            Some(&i) => i,
            None => {
                let i = grouped.len();
                index.insert(key, i);
                grouped.push((a.model, a.chain.clone(), Vec::new()));
                i
            }
        };
        grouped[gi].2.push(a);
    }
    for (_, _, atoms) in grouped.iter_mut() {
        let keep_alt = best_altloc(atoms);
        let mut chosen: Vec<&RawAtom> = Vec::with_capacity(atoms.len());
        for &a in atoms.iter() {
            if a.alt != b' ' && Some(a.alt) != keep_alt {
                continue;
            }
            if chosen.iter().any(|b| b.name == a.name) {
                continue;
            }
            chosen.push(a);
        }
        *atoms = chosen;
    }
    grouped.retain(|(_, _, atoms)| !atoms.is_empty());
    grouped
}

fn ligand_centroid(atoms: &[&RawAtom]) -> V3 {
    let n = atoms.len().max(1) as f64;
    let mut s = [0.0f64; 3];
    for a in atoms {
        for d in 0..3 {
            s[d] += a.xyz[d];
        }
    }
    [s[0] / n, s[1] / n, s[2] / n]
}

fn min_dist2_to_ca(atoms: &[&RawAtom], ca: &[V3]) -> f64 {
    let mut best = f64::INFINITY;
    for a in atoms {
        for c in ca {
            let d2 = crate::geom::dist2(&a.xyz, c);
            if d2 < best {
                best = d2;
            }
        }
    }
    best
}

fn push_ligand_atoms(s: &mut Structure, atoms: &[&RawAtom]) {
    let nr = nearest_ca(&s.ca, &ligand_centroid(atoms)) as u32;
    for a in atoms {
        s.hetatms.push(LigandAtom {
            nearest_res: nr,
            resn: a.resn,
            resid: ResId {
                num: a.resnum,
                icode: a.icode,
            },
            name: a.name,
            element: a.element,
            xyz: a.xyz,
            bfactor: a.bfactor,
        });
    }
}

fn no_protein_error(parsed: &ParsedAtoms, chain_req: Option<&str>, ctx: &str) -> anyhow::Error {
    if parsed.saw_binary && !parsed.saw_any_atom {
        return anyhow::anyhow!(
            "file appears to be binary (not a plain-text PDB or mmCIF structure){ctx}"
        );
    }
    if !parsed.saw_any_atom {
        return anyhow::anyhow!(
            "no atomic coordinates found (not a valid PDB or mmCIF structure file){ctx}"
        );
    }
    if parsed.saw_nucleic {
        let has_protein = parsed
            .atoms
            .iter()
            .any(|a| !a.non_polymer && &a.name == b" CA " && three_to_one(&a.resn).is_some());
        if !has_protein {
            return anyhow::anyhow!(
                "file contains nucleic acids (DNA/RNA) only and no protein chain{ctx}"
            );
        }
    }
    if let Some(chain_id) = chain_req {
        let mut chains: Vec<&str> = parsed
            .atoms
            .iter()
            .filter(|a| !a.non_polymer && &a.name == b" CA " && three_to_one(&a.resn).is_some())
            .map(|a| a.chain.as_str())
            .collect();
        chains.sort_unstable();
        chains.dedup();
        return anyhow::anyhow!(
            "no protein residue with a CA atom found in chain '{}' (protein chains in this file: {})",
            chain_id,
            if chains.is_empty() {
                "none".to_string()
            } else {
                chains.join(", ")
            }
        );
    }
    anyhow::anyhow!("no protein residue with a CA atom found{ctx}")
}

/// Every protein chain of a structure file, in the order of the file: the
/// chains of a complex. A chain is a run of atoms of one model with one chain
/// identifier, ended by a TER record (PDB files). `all_models`: the chains of
/// every model (the PDB files of biological units hold one copy of the
/// asymmetric unit a model), otherwise those of the first model. A chain
/// bearing an identifier already met is named `A-2`, `A-3`, … in the order
/// the chains are read (as mmCIF assembly files name the copies).
/// `keep_atoms`: retain all atoms and bound ligands (needed to write models).
pub fn read_complex(path: &Path, all_models: bool, keep_atoms: bool) -> Result<Vec<Structure>> {
    let parsed = read_atoms(path, all_models, None)?;
    let raw = &parsed.atoms;
    let name = file_stem(path);
    let mut chains: Vec<Structure> = Vec::new();
    let mut meta: Vec<(u32, String)> = Vec::new();
    let mut met: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut start = 0;
    while start < raw.len() {
        let a0 = &raw[start];
        let mut end = start + 1;
        while end < raw.len()
            && raw[end].model == a0.model
            && raw[end].ter == a0.ter
            && raw[end].chain == a0.chain
        {
            end += 1;
        }
        let mut s = Structure {
            name: name.clone(),
            model: parsed.model,
            models_total: parsed.models_total,
            warnings: parsed.warnings.clone(),
            ..Default::default()
        };
        residues(&mut s, raw[start..end].iter(), keep_atoms);
        if !s.is_empty() {
            let k = met.entry(a0.chain.clone()).or_insert(0);
            *k += 1;
            s.chain = if *k == 1 {
                a0.chain.clone()
            } else {
                format!("{}-{}", a0.chain, *k)
            };
            meta.push((a0.model, a0.chain.clone()));
            chains.push(s);
        }
        start = end;
    }
    if chains.is_empty() {
        return Err(no_protein_error(
            &parsed,
            None,
            &format!(" in {}", path.display()),
        ));
    }
    if keep_atoms {
        const LIG_CUT2: f64 = 64.0; // 8 Å
        for (lm, lc, latoms) in ligand_groups(raw) {
            let mut best: Option<(usize, f64)> = None;
            for (k, ch) in chains.iter().enumerate() {
                if all_models && meta[k].0 != lm {
                    continue;
                }
                let d2 = min_dist2_to_ca(&latoms, &ch.ca);
                if d2 <= LIG_CUT2 && best.is_none_or(|(_, bd)| d2 < bd) {
                    best = Some((k, d2));
                }
            }
            if best.is_none() {
                // Fall back to explicit same-chain annotation if within the same model.
                if let Some(k) = meta
                    .iter()
                    .position(|(m, c)| (!all_models || *m == lm) && c == &lc)
                {
                    best = Some((k, 0.0));
                }
            }
            if let Some((k, _)) = best {
                push_ligand_atoms(&mut chains[k], &latoms);
            }
        }
    }
    Ok(chains)
}

fn build(
    name: String,
    parsed: ParsedAtoms,
    chain: Option<&str>,
    keep_atoms: bool,
) -> Result<Structure> {
    let raw = &parsed.atoms;
    // Pick the chain: requested one, or the first chain that holds a polymeric amino acid CA.
    let chain_id = match chain {
        Some(c) => c.to_string(),
        None => raw
            .iter()
            .find(|a| !a.non_polymer && &a.name == b" CA " && three_to_one(&a.resn).is_some())
            .map(|a| a.chain.clone())
            .unwrap_or_default(),
    };
    let mut s = Structure {
        name,
        chain: chain_id.clone(),
        model: parsed.model,
        models_total: parsed.models_total,
        warnings: parsed.warnings.clone(),
        ..Default::default()
    };
    let _ = parsed.model_explicit;
    residues(
        &mut s,
        raw.iter().filter(|a| a.chain == chain_id),
        keep_atoms,
    );
    if s.ca.is_empty() {
        return Err(no_protein_error(
            &parsed,
            if chain.is_some() || parsed.saw_any_atom && !parsed.saw_nucleic {
                Some(&chain_id)
            } else {
                None
            },
            "",
        ));
    }
    if keep_atoms {
        const LIG_CUT2: f64 = 64.0; // 8 Å
        let other_protein: std::collections::HashSet<&str> = raw
            .iter()
            .filter(|a| {
                a.chain != chain_id
                    && !a.non_polymer
                    && &a.name == b" CA "
                    && three_to_one(&a.resn).is_some()
            })
            .map(|a| a.chain.as_str())
            .collect();
        for (_, lc, latoms) in ligand_groups(raw) {
            let keep = lc == chain_id
                || (!other_protein.contains(lc.as_str())
                    && min_dist2_to_ca(&latoms, &s.ca) <= LIG_CUT2);
            if keep {
                push_ligand_atoms(&mut s, &latoms);
            }
        }
    }
    Ok(s)
}

/// The protein residues of the atoms of one chain, added to `s`: each
/// residue with a C-alpha atom is one position, using highest-occupancy
/// alternate-location selection and emitting structural quality warnings.
fn residues<'a>(s: &mut Structure, atoms: impl Iterator<Item = &'a RawAtom>, keep_atoms: bool) {
    let mut cur: Option<(i32, u8)> = None;
    let mut res_atoms: Vec<&RawAtom> = Vec::new();
    let mut missing_ca = 0usize;
    let mut non_standard_x = 0usize;

    let flush = |res_atoms: &mut Vec<&RawAtom>,
                 s: &mut Structure,
                 missing_ca: &mut usize,
                 non_standard_x: &mut usize| {
        if res_atoms.is_empty() {
            return;
        }
        let keep_alt = best_altloc(res_atoms);
        let mut chosen: Vec<&RawAtom> = Vec::with_capacity(res_atoms.len());
        for &a in res_atoms.iter() {
            if a.alt != b' ' && Some(a.alt) != keep_alt {
                continue;
            }
            if chosen.iter().any(|b| b.name == a.name) {
                continue;
            }
            chosen.push(a);
        }
        res_atoms.clear();
        if chosen.is_empty() {
            return;
        }
        let a0 = chosen[0];
        let find = |n: &[u8; 4]| chosen.iter().find(|a| &a.name == n).map(|a| a.xyz);
        let ca = find(b" CA ");
        let aa = match three_to_one(&a0.resn) {
            Some(c) => {
                if c == b'X' {
                    *non_standard_x += 1;
                }
                Some(c)
            }
            None => {
                // Unknown ATOM residue with complete N/CA/C peptide backbone: keep as X.
                if !a0.hetatm && ca.is_some() && find(b" N  ").is_some() && find(b" C  ").is_some()
                {
                    *non_standard_x += 1;
                    Some(b'X')
                } else {
                    None
                }
            }
        };
        match (aa, ca) {
            (Some(aa), Some(ca)) => {
                let idx = s.ca.len() as u32;
                s.ca.push(ca);
                s.seq.push(aa);
                s.resn.push(if a0.hetatm && aa != b'X' {
                    mapped_resn(aa)
                } else {
                    a0.resn
                });
                s.resid.push(ResId {
                    num: a0.resnum,
                    icode: a0.icode,
                });
                s.bfac.push(
                    chosen
                        .iter()
                        .find(|a| &a.name == b" CA ")
                        .map_or(0.0, |a| a.bfactor),
                );
                s.backbone.push(Backbone {
                    n: find(b" N  "),
                    ca: Some(ca),
                    c: find(b" C  "),
                    o: find(b" O  "),
                });
                if keep_atoms {
                    for a in chosen.iter() {
                        let mut nm = a.name;
                        if a.hetatm && &a.resn == b"MSE" && &nm == b"SE  " {
                            nm = *b" SD ";
                        }
                        s.atoms.push(Atom {
                            res: idx,
                            name: nm,
                            element: a.element,
                            xyz: a.xyz,
                            bfactor: a.bfactor,
                        });
                    }
                }
            }
            (Some(_), None) => {
                *missing_ca += 1;
            }
            _ => {}
        }
    };
    for a in atoms {
        if a.non_polymer || is_water(&a.resn) {
            continue;
        }
        if a.hetatm && three_to_one(&a.resn).is_none() {
            continue;
        }
        let key = (a.resnum, a.icode);
        if cur != Some(key) {
            flush(&mut res_atoms, s, &mut missing_ca, &mut non_standard_x);
            cur = Some(key);
        }
        res_atoms.push(a);
    }
    flush(&mut res_atoms, s, &mut missing_ca, &mut non_standard_x);

    if s.ca.is_empty() {
        return;
    }
    if missing_ca > 0 {
        s.warnings.push(format!(
            "skipped {missing_ca} protein residue{} missing a C-alpha (CA) atom",
            if missing_ca == 1 { "" } else { "s" }
        ));
    }
    let n = s.ca.len();
    let complete_bb = s
        .backbone
        .iter()
        .filter(|b| b.n.is_some() && b.c.is_some() && b.o.is_some())
        .count();
    let missing_bb = n - complete_bb;
    if complete_bb * 2 <= n {
        s.warnings.push(format!(
            "C-alpha only or incomplete backbone ({missing_bb} of {n} residues lack N/C/O atoms); using C-alpha geometry for secondary structure"
        ));
    } else if missing_bb > 0 {
        s.warnings.push(format!(
            "incomplete backbone on {missing_bb} residue{} (missing N, C, or O)",
            if missing_bb == 1 { "" } else { "s" }
        ));
    }
    if non_standard_x > 0 {
        s.warnings.push(format!(
            "{non_standard_x} unknown or non-standard residue{} mapped to X",
            if non_standard_x == 1 { "" } else { "s" }
        ));
    }
    let mut overlaps = 0usize;
    let mut unnumbered_breaks = 0usize;
    for k in 1..n {
        let d = dist(&s.ca[k - 1], &s.ca[k]);
        if d < 0.1 {
            overlaps += 1;
        } else if d > BONDED_CA {
            let gap = i64::from(s.resid[k].num) - i64::from(s.resid[k - 1].num);
            if gap <= 1 {
                unnumbered_breaks += 1;
            }
        }
    }
    if overlaps > 0 {
        s.warnings.push(format!(
            "{overlaps} consecutive residue pair{} with overlapping C-alpha coordinates (< 0.1 A)",
            if overlaps == 1 { "" } else { "s" }
        ));
    }
    if unnumbered_breaks > 0 {
        s.warnings.push(format!(
            "{unnumbered_breaks} chain break{} (CA-CA > {BONDED_CA:.1} A) without a residue numbering jump",
            if unnumbered_breaks == 1 { "" } else { "s" }
        ));
    }
}

fn mapped_resn(aa: u8) -> [u8; 3] {
    let names: [(&[u8; 3], u8); 20] = [
        (b"ALA", b'A'),
        (b"ARG", b'R'),
        (b"ASN", b'N'),
        (b"ASP", b'D'),
        (b"CYS", b'C'),
        (b"GLN", b'Q'),
        (b"GLU", b'E'),
        (b"GLY", b'G'),
        (b"HIS", b'H'),
        (b"ILE", b'I'),
        (b"LEU", b'L'),
        (b"LYS", b'K'),
        (b"MET", b'M'),
        (b"PHE", b'F'),
        (b"PRO", b'P'),
        (b"SER", b'S'),
        (b"THR", b'T'),
        (b"TRP", b'W'),
        (b"TYR", b'Y'),
        (b"VAL", b'V'),
    ];
    names
        .iter()
        .find(|(_, c)| *c == aa)
        .map(|(n, _)| **n)
        .unwrap_or(*b"UNK")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chain of residues `ids` (number, insertion code) whose consecutive
    /// C-alpha atoms are `gaps[k]` Å apart.
    fn chain(ids: &[(i32, u8)], gaps: &[f64]) -> Structure {
        let mut x = 0.0;
        let mut ca = vec![[0.0, 0.0, 0.0]];
        for g in gaps {
            x += g;
            ca.push([x, 0.0, 0.0]);
        }
        Structure {
            resid: ids
                .iter()
                .map(|&(num, icode)| ResId { num, icode })
                .collect(),
            ca,
            ..Default::default()
        }
    }

    #[test]
    fn separation_counts_residues_missing_from_the_chain() {
        // 1 2 3 | 8 9: residues 4-7 masked (chain break, numbering gap of 5)
        let s = chain(
            &[(1, b' '), (2, b' '), (3, b' '), (8, b' '), (9, b' ')],
            &[3.8, 3.8, 12.0, 3.8],
        );
        assert_eq!(s.sequence_separation(0, 1), 1);
        assert_eq!(s.sequence_separation(2, 3), 5);
        assert_eq!(s.sequence_separation(0, 4), 8);
        assert_eq!(s.sequence_separation(3, 3), 0);
    }

    #[test]
    fn insertion_codes_and_renumbered_segments_count_one_step_when_bonded() {
        // 52 52A 52B 53, then a jump to 1001 across a bonded (3.8 Å) pair
        let s = chain(
            &[(52, b' '), (52, b'A'), (52, b'B'), (53, b' '), (1001, b' ')],
            &[3.8, 3.8, 3.8, 3.8],
        );
        assert_eq!(s.sequence_separation(0, 3), 3);
        assert_eq!(s.sequence_separation(3, 4), 1);
        // cis peptide (2.9 Å): bonded
        let s = chain(&[(1, b' '), (2, b' ')], &[2.9]);
        assert_eq!(s.sequence_separation(0, 1), 1);
    }

    #[test]
    fn breaks_without_a_numbering_jump_count_one_step() {
        // consecutive numbers (renumbered file), numbering that goes back
        // (a permuted construct), an insertion code: nothing says how many
        // residues are missing
        for ids in [
            [(10, b' '), (11, b' ')],
            [(237, b' '), (1, b' ')],
            [(52, b' '), (52, b'A')],
        ] {
            let s = chain(&ids, &[20.0]);
            assert_eq!(s.sequence_separation(0, 1), 1, "{ids:?}");
        }
    }

    #[test]
    fn masking_keeps_author_numbers() {
        let mut s = chain(
            &[(1, b' '), (2, b' '), (3, b' '), (4, b' '), (5, b' ')],
            &[3.8, 3.8, 3.7, 3.7],
        );
        s.bfac = vec![90.0, 90.0, 30.0, 40.0, 90.0];
        s.seq = vec![b'A'; 5];
        s.resn = vec![*b"ALA"; 5];
        s.backbone = vec![Backbone::default(); 5];
        s.mask_low_confidence(70.0);
        assert_eq!(s.len(), 3);
        assert_eq!(s.resid[2].num, 5);
        // residues 3 and 4 masked: 2 -> 5 is 3 steps
        assert_eq!(s.sequence_separation(1, 2), 3);
        assert_eq!(s.sequence_separation(0, 2), 4);
    }

    #[test]
    fn pdb_multi_model_selection_ligands_and_truncation() {
        let mk_model = |m: usize, xoff: f64| {
            format!(
                "MODEL     {:>4}\n\
ATOM      1  CA  ALA A   1    {:>8.3}   0.000   0.000  1.00 20.00           C\n\
ATOM      2  CA  GLY A   2    {:>8.3}   0.000   0.000  1.00 20.00           C\n\
HETATM    3  C1  ATP A 101    {:>8.3}   2.000   0.000  1.00 15.00           C\n\
HETATM    4  O   HOH A 201    {:>8.3}   5.000   0.000  1.00 30.00           O\n\
ENDMDL\n",
                m,
                xoff,
                xoff + 3.8,
                xoff + 3.8,
                xoff
            )
        };
        let pdb = format!(
            "{}END\n",
            [1, 2, 3].map(|m| mk_model(m, m as f64 * 10.0)).join("")
        );
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("multi.pdb");
        std::fs::write(&p, &pdb).unwrap();

        let s1 = read_structure_model(&p, None, None, true).unwrap();
        assert_eq!(s1.model_num(), 1);
        assert_eq!(s1.total_models(), 3);
        assert!((s1.ca[0][0] - 10.0).abs() < 1e-3);
        assert!(
            !s1.warnings.iter().any(|w| w.contains("truncated")),
            "{:?}",
            s1.warnings
        );
        assert!(
            s1.warnings.iter().any(|w| w.contains("contains 3 models")),
            "{:?}",
            s1.warnings
        );
        assert!(
            s1.warnings.iter().any(|w| w.contains("C-alpha only")),
            "{:?}",
            s1.warnings
        );
        // ATP kept and assigned to nearest residue (res 1 = GLY 2); HOH excluded
        assert_eq!(s1.hetatms.len(), 1);
        assert_eq!(&s1.hetatms[0].resn, b"ATP");
        assert_eq!(s1.hetatms[0].nearest_res, 1);

        let s3 = read_structure_model(&p, None, Some(3), false).unwrap();
        assert_eq!(s3.model_num(), 3);
        assert_eq!(s3.total_models(), 3);
        assert!((s3.ca[0][0] - 30.0).abs() < 1e-3);
        assert!(s3.hetatms.is_empty());
        assert!(
            !s3.warnings.iter().any(|w| w.contains("contains 3 models")),
            "explicit --model should not emit default-model notice: {:?}",
            s3.warnings
        );

        assert!(read_structure_model(&p, None, Some(4), false).is_err());

        // Truncated PDB ending mid-ATOM line
        let trunc = d.path().join("trunc.pdb");
        std::fs::write(
            &trunc,
            "ATOM      1  CA  ALA A   1      10.000   0.000   0.000  1.00 20.00           C\n\
             ATOM      2  CA  GLY A   2      13.800",
        )
        .unwrap();
        let st = read_structure(&trunc, None, false).unwrap();
        assert_eq!(st.len(), 1);
        assert!(
            st.warnings.iter().any(|w| w.contains("truncated")),
            "expected truncation warning: {:?}",
            st.warnings
        );
    }

    #[test]
    fn cif_multi_model_selection_and_truncation() {
        let header = "data_test\nloop_\n\
_atom_site.group_PDB\n\
_atom_site.type_symbol\n\
_atom_site.label_atom_id\n\
_atom_site.label_comp_id\n\
_atom_site.auth_asym_id\n\
_atom_site.auth_seq_id\n\
_atom_site.Cartn_x\n\
_atom_site.Cartn_y\n\
_atom_site.Cartn_z\n\
_atom_site.B_iso_or_equiv\n\
_atom_site.pdbx_PDB_model_num\n";
        let body = "\
ATOM C CA ALA A 1 10.0 0.0 0.0 20.0 1\n\
ATOM C CA GLY A 2 13.8 0.0 0.0 20.0 1\n\
ATOM C CA ALA A 1 20.0 0.0 0.0 20.0 2\n\
ATOM C CA GLY A 2 23.8 0.0 0.0 20.0 2\n\
ATOM C CA ALA A 1 30.0 0.0 0.0 20.0 3\n\
ATOM C CA GLY A 2 33.8 0.0 0.0 20.0 3\n#\n";
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("multi.cif");
        std::fs::write(&p, format!("{header}{body}")).unwrap();

        let s1 = read_structure_model(&p, None, None, false).unwrap();
        assert_eq!((s1.model_num(), s1.total_models()), (1, 3));
        assert!((s1.ca[0][0] - 10.0).abs() < 1e-3);
        assert!(
            !s1.warnings.iter().any(|w| w.contains("truncated")),
            "{:?}",
            s1.warnings
        );

        let s2 = read_structure_model(&p, None, Some(2), false).unwrap();
        assert_eq!((s2.model_num(), s2.total_models()), (2, 3));
        assert!((s2.ca[0][0] - 20.0).abs() < 1e-3);
        assert!(read_structure_model(&p, None, Some(4), false).is_err());

        // Truncated mmCIF ending mid-row
        let tp = d.path().join("trunc.cif");
        std::fs::write(
            &tp,
            format!("{header}ATOM C CA ALA A 1 10.0 0.0 0.0 20.0 1\nATOM C CA GLY A 2 13.8"),
        )
        .unwrap();
        let st = read_structure(&tp, None, false).unwrap();
        assert_eq!(st.len(), 1);
        assert!(
            st.warnings.iter().any(|w| w.contains("truncated")),
            "expected mmCIF truncation warning: {:?}",
            st.warnings
        );
    }

    #[test]
    fn problematic_structure_files_and_edge_cases() {
        let d = tempfile::tempdir().unwrap();

        // 1. BinaryCIF rejected with actionable message
        let bcif = d.path().join("x.bcif.gz");
        std::fs::write(&bcif, b"dummy").unwrap();
        let err = read_structure(&bcif, None, false).unwrap_err().to_string();
        assert!(err.contains("BinaryCIF"), "{err}");

        // 2. DNA-only PDB produces nucleic acid message
        let dna = d.path().join("dna.PDB");
        std::fs::write(
            &dna,
            "ATOM      1  P    DA A   1       0.000   0.000   0.000  1.00 20.00           P\n\
             ATOM      2  C1'  DT A   2       5.000   0.000   0.000  1.00 20.00           C\nEND\n",
        )
        .unwrap();
        let err = format!("{:#}", read_structure(&dna, None, false).unwrap_err());
        assert!(err.contains("nucleic acids"), "{err}");
        assert_eq!(file_stem(&dna), "dna");

        // 3. PDB occupancy-based altloc, hybrid-36 resseq, missing CA warning, free AA ligand after TER
        let pdb = d.path().join("edge.pdb");
        std::fs::write(
            &pdb,
            concat!(
                "ATOM      1  N   ALA A   1       0.000   1.000   0.000  1.00 20.00           N\n",
                "ATOM      2  CA AALA A   1       1.000   0.000   0.000  0.30 20.00           C\n",
                "ATOM      3  CA BALA A   1       2.000   0.000   0.000  0.70 20.00           C\n",
                "ATOM      4  C   ALA A   1       3.000   0.000   0.000  1.00 20.00           C\n",
                "ATOM      5  O   ALA A   1       3.500   1.000   0.000  1.00 20.00           O\n",
                "ATOM      6  N   GLY A   2       4.000   0.000   0.000  1.00 20.00           N\n",
                "ATOM      7  C   GLY A   2       5.000   0.000   0.000  1.00 20.00           C\n",
                "ATOM      8  N   VAL AA000       5.000   1.000   0.000  1.00 20.00           N\n",
                "ATOM      9  CA  VAL AA000       5.800   0.000   0.000  1.00 20.00           C\n",
                "ATOM     10  C   VAL AA000       6.800   0.000   0.000  1.00 20.00           C\n",
                "ATOM     11  O   VAL AA000       7.300   1.000   0.000  1.00 20.00           O\n",
                "TER      12      VAL AA000\n",
                "HETATM   13  CA  TRP A 501       8.000   2.000   0.000  1.00 15.00           C\n",
                "END\n",
            ),
        )
        .unwrap();
        let s = read_structure(&pdb, None, true).unwrap();
        assert_eq!(s.len(), 2, "free TRP after TER must not join chain");
        assert!(
            (s.ca[0][0] - 2.0).abs() < 1e-3,
            "should pick altloc B (occ 0.70)"
        );
        assert_eq!(s.resid[1].num, 10_000, "hybrid-36 A000 == 10000");
        assert_eq!(s.hetatms.len(), 1, "free TRP kept as ligand");
        assert_eq!(&s.hetatms[0].resn, b"TRP");
        assert!(
            s.warnings.iter().any(|w| w.contains("missing a C-alpha")),
            "{:?}",
            s.warnings
        );

        // 4. mmCIF '?' fallback to label_*, '#' comment before rows, ';' text block, non-polymer HETATM AA
        let cif = d.path().join("edge.CIF");
        std::fs::write(
            &cif,
            concat!(
                "data_edge\n",
                "_entry.id\n;multiline\ntext\n;\n",
                "  loop_\n",
                "  _atom_site.group_PDB\n",
                "  _atom_site.type_symbol\n",
                "  _atom_site.label_atom_id\n",
                "  _atom_site.auth_atom_id\n",
                "  _atom_site.label_alt_id\n",
                "  _atom_site.label_comp_id\n",
                "  _atom_site.auth_comp_id\n",
                "  _atom_site.label_asym_id\n",
                "  _atom_site.auth_asym_id\n",
                "  _atom_site.label_seq_id\n",
                "  _atom_site.auth_seq_id\n",
                "  _atom_site.Cartn_x\n",
                "  _atom_site.Cartn_y\n",
                "  _atom_site.Cartn_z\n",
                "  _atom_site.occupancy\n",
                "  _atom_site.B_iso_or_equiv\n",
                "# comment before rows\n",
                "ATOM N N ? . ALA ? A ? 1 ? 0.0 1.0 0.0 1.0 50.0\n",
                "ATOM C CA ? A ALA ? A ? 1 ? 1.0 0.0 0.0 0.25 50.0\n",
                "ATOM C CA ? B ALA ? A ? 1 ? 1.5 0.0 0.0 0.75 50.0\n",
                "ATOM C C ? . ALA ? A ? 1 ? 2.5 0.0 0.0 1.0 50.0\n",
                "ATOM O O ? . ALA ? A ? 1 ? 3.0 1.0 0.0 1.0 50.0\n",
                "HETATM C CA CA . GLY GLY A A . 501 4.0 2.0 0.0 1.0 20.0\n",
                "#\n",
            ),
        )
        .unwrap();
        let sc = read_structure(&cif, None, true).unwrap();
        assert_eq!(sc.len(), 1);
        assert!(
            (sc.ca[0][0] - 1.5).abs() < 1e-3,
            "should pick higher-occupancy altloc B"
        );
        assert_eq!(
            sc.hetatms.len(),
            1,
            "free mmCIF GLY with label_seq_id='.' kept as ligand"
        );
        assert_eq!(&sc.hetatms[0].resn, b"GLY");
        assert_eq!(file_stem(&cif), "edge");
    }
}
