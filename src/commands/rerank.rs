//! Tool-agnostic UPGMA family-tree construction (`icarus cluster --from-scores`) and
//! hit reranking (`icarus rerank`).
//!
//! Both commands reuse the exact mathematical engine in [`crate::tree`] (`build_one_stage`,
//! `families_with`, `build`, `Tree`, `tree::column`, and `TreeFile`) without requiring an
//! `.icdb` structure database, so pairwise similarity TSVs from Foldseek, LoL-align, DALI,
//! TM-align, KPAX, Reseek, or ICARUS2 can be clustered and reranked directly.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;

use crate::cli::{ClusterArgs, Global, RerankArgs, SymMode};
use crate::human;
use crate::tree::{self, Pair, Tree, TreeFile};

/// Scores at or below this value are treated as invalid alignment sentinels (e.g. Foldseek
/// `INT32_MIN = -2147483648` bitscore entries on failed alignments).
const SENTINEL_FLOOR: f64 = -1e8;

/// Default maximum symmetrized neighbours kept per structure in `--from-scores`.
const DEFAULT_TOP_K: usize = 200;

/// Rows buffered before committing to contiguous streaming in `icarus rerank`.
/// Files at or below this row count are grouped by query in memory even when unsorted or piped.
const STREAM_BUFFER_ROWS: usize = 256_000;

/// Unordered pair key (smaller node index in high 32 bits).
#[inline]
fn ukey(u: u32, v: u32) -> u64 {
    let (a, b) = if u < v { (u, v) } else { (v, u) };
    ((a as u64) << 32) | (b as u64)
}

/// Directed pair key (`u` in high 32 bits, `v` in low 32 bits).
#[inline]
fn dkey(u: u32, v: u32) -> u64 {
    ((u as u64) << 32) | (v as u64)
}

/// Parse a similarity or coverage float, rejecting NaN, infinities, non-numeric tokens (`NA`),
/// and Foldseek-style `INT32_MIN` sentinels (`<= -1e8`).
#[inline]
pub(crate) fn parse_score(field: &str) -> Option<f64> {
    let v = field.trim().parse::<f64>().ok()?;
    (v.is_finite() && v > SENTINEL_FLOOR).then_some(v)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        (v[m - 1] + v[m]) / 2.0
    }
}

/// Open a plain or gzip-compressed text file (or stdin when `path == "-"`), detected via
/// gzip magic bytes (`0x1f, 0x8b`).
fn open_text_reader(path: &Path) -> Result<Box<dyn BufRead>> {
    let mut base: Box<dyn BufRead> = if path.as_os_str() == "-" {
        Box::new(BufReader::with_capacity(4 << 20, io::stdin()))
    } else {
        let f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        Box::new(BufReader::with_capacity(4 << 20, f))
    };
    let head = base
        .fill_buf()
        .with_context(|| format!("cannot read {}", path.display()))?;
    if head.len() >= 2 && head[0] == 0x1f && head[1] == 0x8b {
        Ok(Box::new(BufReader::with_capacity(
            4 << 20,
            flate2::read::MultiGzDecoder::new(base),
        )))
    } else {
        Ok(base)
    }
}

/// Resolve a column selector (either a header column name or a 0-based index).
pub(crate) fn resolve_col(
    spec: Option<&str>,
    header: Option<&[&str]>,
    default_names: &[&str],
    default_idx: usize,
    flag: &str,
) -> Result<usize> {
    match (spec, header) {
        (Some(s), Some(hdr)) => {
            if let Some(pos) = hdr.iter().position(|&c| c == s) {
                return Ok(pos);
            }
            if let Ok(idx) = s.parse::<usize>() {
                ensure!(
                    idx < hdr.len(),
                    "{flag} '{s}': index out of range (header has {} columns)",
                    hdr.len()
                );
                return Ok(idx);
            }
            bail!(
                "{flag} '{s}': column not found in header (available: {})",
                hdr.join(", ")
            );
        }
        (Some(s), None) => s.parse::<usize>().map_err(|_| {
            anyhow::anyhow!(
                "{flag} '{s}': column names require a header (omit --no-header or pass a 0-based index)"
            )
        }),
        (None, Some(hdr)) => {
            for &name in default_names {
                if let Some(pos) = hdr.iter().position(|&c| c == name) {
                    return Ok(pos);
                }
            }
            ensure!(
                default_idx < hdr.len(),
                "header has only {} column{}, need index {default_idx} (specify {flag})",
                hdr.len(),
                human::plural(hdr.len())
            );
            Ok(default_idx)
        }
        (None, None) => Ok(default_idx),
    }
}

/// Resolve `--cov-col`: either a single column (`col`) or two comma-separated columns
/// (`col1,col2`, taking `min(col1, col2)`).
fn resolve_cov_cols(spec: &str, header: Option<&[&str]>) -> Result<(usize, Option<usize>)> {
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    match parts.as_slice() {
        [c1] => Ok((resolve_col(Some(c1), header, &[], 0, "--cov-col")?, None)),
        [c1, c2] => Ok((
            resolve_col(Some(c1), header, &[], 0, "--cov-col")?,
            Some(resolve_col(Some(c2), header, &[], 0, "--cov-col")?),
        )),
        _ => bail!(
            "--cov-col accepts one column or two comma-separated columns (e.g. qtmscore,ttmscore)"
        ),
    }
}

/// Check whether two paths refer to the same file on disk.
fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

/// Temporary file next to a target output path that is cleaned up automatically if dropped
/// before [`TempFile::persist`] succeeds.
struct TempFile {
    tmp: PathBuf,
    target: PathBuf,
    persisted: bool,
}

impl TempFile {
    fn create(target: &Path) -> Result<(Self, File)> {
        let mut s = target.as_os_str().to_owned();
        s.push(format!(".tmp.{}", crate::commands::search_parts::tag()));
        let tmp = PathBuf::from(s);
        let f = File::create(&tmp).with_context(|| format!("cannot write {}", target.display()))?;
        Ok((
            Self {
                tmp,
                target: target.to_path_buf(),
                persisted: false,
            },
            f,
        ))
    }

    fn path(&self) -> &Path {
        &self.tmp
    }

    fn persist(mut self) -> Result<()> {
        std::fs::rename(&self.tmp, &self.target)
            .with_context(|| format!("cannot write {}", self.target.display()))?;
        self.persisted = true;
        Ok(())
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if !self.persisted {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// Read an explicit list of structure names (one name per line, skipping blanks, deduplicating
/// while preserving file order).
fn read_names_file(path: &Path) -> Result<(Vec<String>, HashMap<String, u32>)> {
    let mut rd = open_text_reader(path)?;
    let mut names = Vec::new();
    let mut map = HashMap::new();
    let mut buf = String::new();
    loop {
        buf.clear();
        if rd.read_line(&mut buf)? == 0 {
            break;
        }
        let s = buf.trim();
        if s.is_empty() {
            continue;
        }
        if !map.contains_key(s) {
            let id = names.len() as u32;
            names.push(s.to_string());
            map.insert(s.to_string(), id);
        }
    }
    ensure!(
        names.len() >= 2,
        "{}: a tree needs two structures at least (found {})",
        path.display(),
        names.len()
    );
    Ok((names, map))
}

/// Extract up to five requested tab-separated fields from `line` without allocating.
#[inline]
fn pick_fields(
    line: &str,
    iq: usize,
    it: usize,
    is: usize,
    ic1: Option<usize>,
    ic2: Option<usize>,
    max_col: usize,
) -> Option<(&str, &str, &str, Option<&str>, Option<&str>)> {
    let (mut fq, mut ft, mut fs, mut fc1, mut fc2) = (None, None, None, None, None);
    for (i, field) in line.split('\t').enumerate() {
        if i == iq {
            fq = Some(field);
        }
        if i == it {
            ft = Some(field);
        }
        if i == is {
            fs = Some(field);
        }
        if ic1 == Some(i) {
            fc1 = Some(field);
        }
        if ic2 == Some(i) {
            fc2 = Some(field);
        }
        if i >= max_col {
            break;
        }
    }
    Some((fq?, ft?, fs?, fc1, fc2))
}

/// Extract `(query, target_byte_range, score_str)` from a TSV line without allocating.
#[inline]
fn pick_hit_fields(
    line: &str,
    iq: usize,
    it: usize,
    is: usize,
    max_col: usize,
) -> Option<(&str, (usize, usize), &str)> {
    let bytes = line.as_bytes();
    let mut start = 0usize;
    let mut col = 0usize;
    let (mut fq, mut ft, mut fs) = (None, None, None);
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\t' {
            if col == iq {
                fq = Some(&line[start..i]);
            }
            if col == it {
                ft = Some((start, i));
            }
            if col == is {
                fs = Some(&line[start..i]);
            }
            if col >= max_col {
                return Some((fq?, ft?, fs?));
            }
            col += 1;
            start = i + 1;
        }
    }
    if col == iq {
        fq = Some(&line[start..]);
    }
    if col == it {
        ft = Some((start, line.len()));
    }
    if col == is {
        fs = Some(&line[start..]);
    }
    Some((fq?, ft?, fs?))
}

/// Build a standard `.ict` tree directly from an arbitrary pairwise score TSV
/// (`icarus cluster --from-scores <FILE>`).
pub fn cluster_from_scores(a: ClusterArgs, g: &Global) -> Result<()> {
    const WHAT: &str = "cluster";
    let t0 = std::time::Instant::now();
    let scores_path = a
        .from_scores
        .as_deref()
        .expect("--from-scores path required");
    if let Some(f) = a.floor {
        ensure!(f.is_finite(), "--floor must be a finite number");
    }
    if let Some(tau) = a.fam_thresh {
        ensure!(tau.is_finite(), "--fam-thresh must be a finite number");
    }
    if let Some(cm) = a.cov_min {
        ensure!(cm.is_finite(), "--cov-min must be a finite number");
    }
    let top_k = a.top_k.unwrap_or(DEFAULT_TOP_K);
    let sym_mode = a.sym.unwrap_or(SymMode::Avg);
    let out = a
        .output
        .clone()
        .unwrap_or_else(|| tree::index_path(scores_path));
    ensure!(
        !same_path(&out, scores_path),
        "output {} is also the input file",
        out.display()
    );
    if out.exists() && !a.force {
        bail!("{} already exists (--force replaces it)", out.display());
    }
    if let Some(cl) = &a.clusters {
        ensure!(
            !same_path(cl, scores_path) && !same_path(cl, &out),
            "--clusters {} conflicts with the input or tree output path",
            cl.display()
        );
        if cl.exists() && !a.force {
            bail!("{} already exists (--force replaces it)", cl.display());
        }
    }

    // Optional fixed universe of structures (preserving file order).
    let fixed_names = a.names.is_some();
    let (mut names, mut name_to_id) = match &a.names {
        Some(p) => read_names_file(p)?,
        None => (Vec::new(), HashMap::new()),
    };

    let mut rd = open_text_reader(scores_path)?;
    let mut line_buf = String::new();
    let (iq, it, is, ic1, ic2) = if a.no_header {
        let iq = resolve_col(a.query_col.as_deref(), None, &[], 0, "--query-col")?;
        let it = resolve_col(a.target_col.as_deref(), None, &[], 1, "--target-col")?;
        let is = resolve_col(a.score_col.as_deref(), None, &[], 2, "--score-col")?;
        let (ic1, ic2) = match a.cov_col.as_deref() {
            Some(c) => {
                let (a1, a2) = resolve_cov_cols(c, None)?;
                (Some(a1), a2)
            }
            None => (None, None),
        };
        (iq, it, is, ic1, ic2)
    } else {
        let n_read = rd
            .read_line(&mut line_buf)
            .with_context(|| format!("cannot read {}", scores_path.display()))?;
        ensure!(n_read > 0, "{}: input file is empty", scores_path.display());
        let header_line = line_buf.trim_end_matches(['\n', '\r']);
        let cols: Vec<&str> = header_line.split('\t').collect();
        let iq = resolve_col(
            a.query_col.as_deref(),
            Some(&cols),
            &["query"],
            0,
            "--query-col",
        )?;
        let it = resolve_col(
            a.target_col.as_deref(),
            Some(&cols),
            &["target"],
            1,
            "--target-col",
        )?;
        let is = resolve_col(
            a.score_col.as_deref(),
            Some(&cols),
            &["score", "prob_logodds"],
            2,
            "--score-col",
        )?;
        let (ic1, ic2) = match a.cov_col.as_deref() {
            Some(c) => {
                let (a1, a2) = resolve_cov_cols(c, Some(&cols))?;
                (Some(a1), a2)
            }
            None => (None, None),
        };
        (iq, it, is, ic1, ic2)
    };
    let max_col = [Some(iq), Some(it), Some(is), ic1, ic2]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(0);
    let has_cov = ic1.is_some();

    let mut dir_edges: Vec<(u32, u32, f64, f64)> = Vec::new();
    let mut skipped_invalid = 0u64;
    let mut total_rows = 0u64;

    loop {
        line_buf.clear();
        if rd
            .read_line(&mut line_buf)
            .with_context(|| format!("cannot read {}", scores_path.display()))?
            == 0
        {
            break;
        }
        let line = line_buf.trim_end_matches(['\n', '\r']);
        if line.is_empty() {
            continue;
        }
        total_rows += 1;
        let Some((q_str, t_str, s_str, c1_str, c2_str)) =
            pick_fields(line, iq, it, is, ic1, ic2, max_col)
        else {
            skipped_invalid += 1;
            continue;
        };
        if q_str.is_empty() || t_str.is_empty() {
            skipped_invalid += 1;
            continue;
        }
        let (u, v) = if fixed_names {
            match (name_to_id.get(q_str), name_to_id.get(t_str)) {
                (Some(&u), Some(&v)) => (u, v),
                _ => continue,
            }
        } else {
            let u = if let Some(&id) = name_to_id.get(q_str) {
                id
            } else {
                let id = names.len() as u32;
                let owned = q_str.to_string();
                names.push(owned.clone());
                name_to_id.insert(owned, id);
                id
            };
            let v = if let Some(&id) = name_to_id.get(t_str) {
                id
            } else {
                let id = names.len() as u32;
                let owned = t_str.to_string();
                names.push(owned.clone());
                name_to_id.insert(owned, id);
                id
            };
            (u, v)
        };
        let Some(score) = parse_score(s_str) else {
            skipped_invalid += 1;
            continue;
        };
        if u == v {
            continue;
        }
        let cov = if has_cov {
            let v1 = c1_str.and_then(parse_score).unwrap_or(0.0);
            match ic2 {
                Some(_) => v1.min(c2_str.and_then(parse_score).unwrap_or(0.0)),
                None => v1,
            }
        } else {
            1.0
        };
        dir_edges.push((u, v, score, cov));
    }
    drop(name_to_id);

    let n = names.len();
    ensure!(
        n >= 2,
        "{}: a tree needs two structures at least (found {n})",
        scores_path.display()
    );
    ensure!(
        !dir_edges.is_empty() || a.floor.is_some(),
        "{}: no finite off-diagonal pairwise scores found ({total_rows} rows read, {skipped_invalid} skipped)",
        scores_path.display()
    );

    // Deterministic lexicographic node ordering when no explicit `--names` list was given.
    if !fixed_names {
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_unstable_by(|&i, &j| names[i as usize].cmp(&names[j as usize]));
        let mut new_names = Vec::with_capacity(n);
        let mut remap = vec![0u32; n];
        for (new_id, &old_id) in order.iter().enumerate() {
            remap[old_id as usize] = new_id as u32;
            new_names.push(std::mem::take(&mut names[old_id as usize]));
        }
        names = new_names;
        for e in &mut dir_edges {
            e.0 = remap[e.0 as usize];
            e.1 = remap[e.1 as usize];
        }
    }

    // Build tree from deduplicated, symmetrized directed edges.
    let (merges, floor, representative, n_sym, n_kept, n_families) = build_tree_from_edges(
        n,
        dir_edges,
        top_k,
        sym_mode,
        a.fam_thresh,
        a.cov_min.unwrap_or(tree::DESCRIBED),
        a.floor,
    );

    let tf = TreeFile {
        format: tree::FORMAT.to_string(),
        names,
        merges,
        floor,
        representative,
        built_from: format!(
            "icarus {} cluster --from-scores {} ({} structures, {}, top-k {}, sym {}, floor {:.6}{})",
            env!("CARGO_PKG_VERSION"),
            scores_path.display(),
            n,
            if let Some(tau) = a.fam_thresh {
                format!("2-stage fam-thresh {tau}")
            } else {
                "1-stage".to_string()
            },
            if top_k == 0 {
                "all".to_string()
            } else {
                top_k.to_string()
            },
            sym_mode.name(),
            floor,
            if a.fam_thresh.is_some() {
                format!(", {n_families} families")
            } else {
                String::new()
            }
        ),
        db_size: 0,
        db_count: 0,
        db_hash: 0,
    };

    if let Some(cl_path) = &a.clusters {
        let (guard, f) = TempFile::create(cl_path)?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        writeln!(w, "representative\tmember")?;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (tf.representative[i], i));
        for i in order {
            writeln!(
                w,
                "{}\t{}",
                tf.names[tf.representative[i] as usize], tf.names[i]
            )?;
        }
        w.flush()?;
        drop(w);
        guard.persist()?;
    }

    {
        let (guard, f) = TempFile::create(&out)?;
        drop(f);
        tf.save(guard.path())?;
        guard.persist()?;
    }

    let mode_desc = if let Some(tau) = a.fam_thresh {
        format!(
            "2-stage ({} families, fam-thresh {tau})",
            human::count(n_families as u64)
        )
    } else {
        "1-stage UPGMA".to_string()
    };
    let clusters_note = a
        .clusters
        .as_ref()
        .map_or(String::new(), |c| format!(" and {}", c.display()));
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "tree of {} structures [{mode_desc}, {} kept / {} symmetrized pairs, floor {floor:.4}] in {} -> {}{clusters_note}",
            human::count(n as u64),
            human::count(n_kept as u64),
            human::count(n_sym as u64),
            human::duration(t0.elapsed().as_secs_f64()),
            out.display()
        ),
    );
    Ok(())
}

/// Core graph symmetrization, floor estimation, top-K neighbor selection, and 1-stage / 2-stage
/// UPGMA tree construction using [`crate::tree`].
pub(crate) fn build_tree_from_edges(
    n: usize,
    dir_edges: Vec<(u32, u32, f64, f64)>,
    top_k: usize,
    sym_mode: SymMode,
    fam_thresh: Option<f64>,
    cov_min: f64,
    floor_override: Option<f64>,
) -> (Vec<tree::Merge>, f64, Vec<u32>, usize, usize, usize) {
    // 1. Deduplicate directed edges (u, v), keeping the maximum score (tie-break: max coverage).
    let mut dedup_dir: Vec<(u64, f64, f64)> = dir_edges
        .into_iter()
        .filter(|&(u, v, s, _)| u != v && (u as usize) < n && (v as usize) < n && s.is_finite())
        .map(|(u, v, s, d)| (dkey(u, v), s, d))
        .collect();
    dedup_dir.par_sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then(b.1.total_cmp(&a.1))
            .then(b.2.total_cmp(&a.2))
    });

    // Convert deduplicated directed edges directly to unordered (a < b) records.
    let mut unord: Vec<(u64, f64, f64)> = Vec::with_capacity(dedup_dir.len());
    let mut last_dk = u64::MAX;
    for (dk, s, d) in dedup_dir {
        if dk != last_dk {
            let u = (dk >> 32) as u32;
            let v = (dk & 0xffff_ffff) as u32;
            unord.push((ukey(u, v), s, d));
            last_dk = dk;
        }
    }

    // 2. Symmetrize unordered pairs {u, v}.
    unord.par_sort_unstable_by_key(|x| x.0);
    let mut sym_keys: Vec<u64> = Vec::with_capacity(unord.len());
    let mut sym_s: Vec<f64> = Vec::with_capacity(unord.len());
    let mut sym_d: Vec<f64> = Vec::with_capacity(unord.len());
    let mut min_s = f64::INFINITY;
    let mut i = 0;
    while i < unord.len() {
        let k = unord[i].0;
        let (s, d) = if i + 1 < unord.len() && unord[i + 1].0 == k {
            let (s1, d1) = (unord[i].1, unord[i].2);
            let (s2, d2) = (unord[i + 1].1, unord[i + 1].2);
            i += 2;
            match sym_mode {
                SymMode::Avg => (0.5 * (s1 + s2), 0.5 * (d1 + d2)),
                SymMode::Max => (s1.max(s2), d1.max(d2)),
                SymMode::Min => (s1.min(s2), d1.min(d2)),
            }
        } else {
            let v = (unord[i].1, unord[i].2);
            i += 1;
            v
        };
        if s < min_s {
            min_s = s;
        }
        sym_keys.push(k);
        sym_s.push(s);
        sym_d.push(d);
    }
    drop(unord);

    let n_sym = sym_keys.len();
    let lookup = |k: u64| -> Option<usize> { sym_keys.binary_search(&k).ok() };

    // 3. Background floor: explicit override or median of RANDOM_PAIRS (3,000) SplitMix64 random pairs.
    let floor = if let Some(fo) = floor_override {
        fo
    } else {
        let rkeys = crate::commands::cluster::random_pairs(n, tree::RANDOM_PAIRS);
        let fill_miss = if min_s.is_finite() { min_s } else { 0.0 };
        let mut vals: Vec<f64> = rkeys
            .iter()
            .map(|&rk| lookup(rk).map_or(fill_miss, |idx| sym_s[idx]))
            .collect();
        if vals.is_empty() {
            0.0
        } else {
            median(&mut vals)
        }
    };

    // 4. Select top-K symmetrized neighbours per node (union: kept if either endpoint proposes it).
    let keep_idx: Vec<usize> = if top_k == 0 {
        (0..n_sym).collect()
    } else {
        let mut adj_list: Vec<Vec<(f64, u32, usize)>> = vec![Vec::new(); n];
        for idx in 0..n_sym {
            let k = sym_keys[idx];
            let a = (k >> 32) as u32;
            let b = (k & 0xffff_ffff) as u32;
            let s = sym_s[idx];
            adj_list[a as usize].push((s, b, idx));
            adj_list[b as usize].push((s, a, idx));
        }
        let mut kept: Vec<usize> = Vec::new();
        for v in &mut adj_list {
            if v.len() > top_k {
                v.select_nth_unstable_by(top_k, |x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
                v.truncate(top_k);
            }
            for &(_, _, idx) in v.iter() {
                kept.push(idx);
            }
        }
        kept.sort_unstable();
        kept.dedup();
        kept
    };
    let n_kept = keep_idx.len();

    // 5. Build tree: 1-stage UPGMA (default) or 2-stage families -> representatives -> upper tree.
    let Some(tau) = fam_thresh else {
        let triples: Vec<(u32, u32, f64)> = keep_idx
            .iter()
            .map(|&idx| {
                let k = sym_keys[idx];
                ((k >> 32) as u32, (k & 0xffff_ffff) as u32, sym_s[idx])
            })
            .collect();
        let merges = tree::build_one_stage(n, &triples, floor);
        let representative: Vec<u32> = (0..n as u32).collect();
        return (merges, floor, representative, n_sym, n_kept, n);
    };

    let pairs: Vec<Pair> = keep_idx
        .iter()
        .map(|&idx| {
            let k = sym_keys[idx];
            Pair {
                a: (k >> 32) as u32,
                b: (k & 0xffff_ffff) as u32,
                s: sym_s[idx],
                described: sym_d[idx],
            }
        })
        .collect();
    let fam = tree::families_with(n, &pairs, floor, tau, cov_min);

    let mut is_rep_node: Vec<Option<u32>> = vec![None; n];
    for (&fa, &rep_leaf) in &fam.rep {
        is_rep_node[rep_leaf as usize] = Some(fa);
    }

    // Top-K neighbours among family representatives from all symmetrized scores.
    let mut rep_adj: HashMap<u32, Vec<(f64, u32)>> = HashMap::with_capacity(fam.roots.len());
    for idx in 0..n_sym {
        let k = sym_keys[idx];
        let a = (k >> 32) as u32;
        let b = (k & 0xffff_ffff) as u32;
        if let (Some(fa), Some(fb)) = (is_rep_node[a as usize], is_rep_node[b as usize]) {
            if fa != fb {
                let s = sym_s[idx];
                rep_adj.entry(fa).or_default().push((s, fb));
                rep_adj.entry(fb).or_default().push((s, fa));
            }
        }
    }
    let mut rep_pairs: Vec<(u32, u32)> = Vec::new();
    for (fa, mut v) in rep_adj {
        if top_k > 0 && v.len() > top_k {
            v.select_nth_unstable_by(top_k, |x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
            v.truncate(top_k);
        }
        let ra = fam.rep[&fa];
        for (_, fb) in v {
            rep_pairs.push((ra, fam.rep[&fb]));
        }
    }

    let (merges, st) = tree::build(n, &pairs, floor, &fam, &rep_pairs, &mut |ask| {
        ask.iter()
            .map(|&(x, y)| lookup(ukey(x, y)).map_or(floor, |idx| sym_s[idx]))
            .collect()
    });
    let mut representative = vec![0u32; n];
    for (idx, f) in fam.of.iter().enumerate() {
        representative[idx] = fam.rep[f];
    }
    (merges, floor, representative, n_sym, n_kept, st.families)
}

/// One parsed row of a query block in `icarus rerank`.
struct HitRow {
    line: String,
    t_range: (usize, usize),
    target_idx: Option<u32>,
    score: Option<f64>,
}

/// Compute the `tree` score column for one query's rows via [`crate::tree::column`] /
/// [`Tree::place`] / [`Tree::joined`].
///
/// When targets within a query block are unique (or `own.is_some()`), this calls
/// [`crate::tree::column`] directly. If a query block contains duplicate target rows (e.g.
/// multiple HSPs per target in Foldseek `.m8`) in external-placement mode, each target feeds its
/// maximum finite score into [`Tree::place`] so weaker secondary HSPs cannot overwrite the
/// primary hit.
pub(crate) fn compute_tree_column(
    tree: &Tree,
    rows: &[(Option<u32>, Option<f64>)],
    own: Option<u32>,
) -> Vec<Option<f64>> {
    if own.is_some() {
        return tree::column(tree, rows, own);
    }
    let mut best_per_target: HashMap<u32, f64> = HashMap::with_capacity(rows.len());
    let mut n_finite_in_tree = 0usize;
    for &(t, s) in rows {
        if let (Some(t), Some(s)) = (t, s) {
            n_finite_in_tree += 1;
            best_per_target
                .entry(t)
                .and_modify(|cur| {
                    if s > *cur {
                        *cur = s;
                    }
                })
                .or_insert(s);
        }
    }
    if best_per_target.len() == n_finite_in_tree {
        return tree::column(tree, rows, None);
    }
    if best_per_target.is_empty() {
        return rows.iter().map(|r| r.1).collect();
    }
    let lowest = best_per_target
        .values()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let fill = lowest.min(tree.floor);
    let mut sc = vec![fill; tree.n];
    for (&t, &s) in &best_per_target {
        sc[t as usize] = s;
    }
    let tvec = tree.place(&sc).1;
    rows.iter()
        .map(|&(x, s)| match (x, s) {
            (Some(x), Some(s)) if tvec[x as usize].is_finite() => {
                Some((s + tvec[x as usize]) / 2.0)
            }
            (_, s) => s,
        })
        .collect()
}

/// Compare optional descending `f64` scores (finite `Some` before `None`).
#[inline]
fn cmp_opt_desc(a: Option<f64>, b: Option<f64>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => y.total_cmp(&x),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

/// Rerank, optionally sort descending by `tree` score, and write one query's rows.
fn emit_query_block(
    query: &str,
    rows: &[HitRow],
    tree: &Tree,
    at: &HashMap<&str, u32>,
    in_tree: bool,
    sort: bool,
    w: &mut dyn Write,
    outside: &mut u64,
) -> io::Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let parsed: Vec<(Option<u32>, Option<f64>)> =
        rows.iter().map(|r| (r.target_idx, r.score)).collect();
    *outside += parsed.iter().filter(|r| r.0.is_none()).count() as u64;
    let own = if in_tree {
        at.get(query).copied()
    } else {
        None
    };
    let tree_scores = compute_tree_column(tree, &parsed, own);

    let mut order: Vec<usize> = (0..rows.len()).collect();
    if sort {
        order.sort_by(|&a, &b| {
            cmp_opt_desc(tree_scores[a], tree_scores[b])
                .then_with(|| cmp_opt_desc(rows[a].score, rows[b].score))
                .then_with(|| {
                    let ta = &rows[a].line[rows[a].t_range.0..rows[a].t_range.1];
                    let tb = &rows[b].line[rows[b].t_range.0..rows[b].t_range.1];
                    match (ta == query, tb == query) {
                        (true, false) => Ordering::Less,
                        (false, true) => Ordering::Greater,
                        _ => ta.cmp(tb),
                    }
                })
        });
    }

    for i in order {
        w.write_all(rows[i].line.as_bytes())?;
        match tree_scores[i] {
            Some(v) => writeln!(w, "\t{v:.6}")?,
            None => writeln!(w, "\tNA")?,
        }
    }
    Ok(())
}

/// Statistics produced by a rerank pass.
struct RerankStats {
    rows: u64,
    queries: u64,
    outside: u64,
    broken_pipe: bool,
}

enum PassOutcome {
    Done(RerankStats),
    NonContiguousAfterFlush(String),
}

/// Read `<hits.tsv>`, compute `tree` scores, and write to `w`.
/// Buffers the first `STREAM_BUFFER_ROWS` rows so small/medium non-contiguous files are grouped
/// seamlessly in a single pass; switches to O(1 query) streaming on large contiguous files.
#[allow(clippy::too_many_arguments)]
fn run_rerank_pass(
    hits_path: &Path,
    no_header: bool,
    query_col: Option<&str>,
    target_col: Option<&str>,
    score_col: Option<&str>,
    tree: &Tree,
    at: &HashMap<&str, u32>,
    in_tree: bool,
    sort: bool,
    force_grouped: bool,
    w: &mut dyn Write,
) -> Result<PassOutcome> {
    let mut rd = open_text_reader(hits_path)?;
    let mut line_buf = String::new();
    let mut line_no = 0u64;

    let (iq, it, is, header_out) = if no_header {
        let iq = resolve_col(query_col, None, &[], 0, "--query-col")?;
        let it = resolve_col(target_col, None, &[], 1, "--target-col")?;
        let is = resolve_col(score_col, None, &[], 2, "--score-col")?;
        (iq, it, is, None)
    } else {
        let n_read = rd
            .read_line(&mut line_buf)
            .with_context(|| format!("cannot read {}", hits_path.display()))?;
        ensure!(n_read > 0, "{}: input file is empty", hits_path.display());
        line_no = 1;
        let header_line = line_buf.trim_end_matches(['\n', '\r']).to_string();
        let cols: Vec<&str> = header_line.split('\t').collect();
        ensure!(
            !cols.contains(&"tree"),
            "{}: input already has a 'tree' column",
            hits_path.display()
        );
        let iq = resolve_col(query_col, Some(&cols), &["query"], 0, "--query-col")?;
        let it = resolve_col(target_col, Some(&cols), &["target"], 1, "--target-col")?;
        let is = resolve_col(
            score_col,
            Some(&cols),
            &["score", "prob_logodds"],
            2,
            "--score-col",
        )?;
        (iq, it, is, Some(header_line))
    };
    let max_col = iq.max(it).max(is);

    if let Some(h) = &header_out {
        if let Err(e) = writeln!(w, "{h}\ttree") {
            if e.kind() == io::ErrorKind::BrokenPipe {
                return Ok(PassOutcome::Done(RerankStats {
                    rows: 0,
                    queries: 0,
                    outside: 0,
                    broken_pipe: true,
                }));
            }
            return Err(e.into());
        }
    }

    let mut stats = RerankStats {
        rows: 0,
        queries: 0,
        outside: 0,
        broken_pipe: false,
    };

    // Phase 1: buffer rows while either `force_grouped` or `buffered_rows < STREAM_BUFFER_ROWS`.
    // Track whether queries remain strictly contiguous so we can switch to O(1) streaming on
    // large contiguous files.
    let mut groups: Vec<(String, Vec<HitRow>)> = Vec::new();
    let mut group_of: HashMap<String, usize> = HashMap::new();
    let mut contiguous = !force_grouped;
    let mut streaming = false;
    let mut seen_flushed: HashSet<String> = HashSet::new();
    let mut cur_q = String::new();
    let mut cur_rows: Vec<HitRow> = Vec::new();
    let mut buffered_rows = 0usize;

    loop {
        line_buf.clear();
        if rd
            .read_line(&mut line_buf)
            .with_context(|| format!("cannot read {}", hits_path.display()))?
            == 0
        {
            break;
        }
        line_no += 1;
        let line = line_buf.trim_end_matches(['\n', '\r']);
        if line.is_empty() {
            continue;
        }
        let Some((q_str, t_range, s_str)) = pick_hit_fields(line, iq, it, is, max_col) else {
            let nf = line.split('\t').count();
            bail!(
                "{} line {line_no}: {nf} fields, need at least {} columns",
                hits_path.display(),
                max_col + 1
            );
        };
        let target_idx = at.get(&line[t_range.0..t_range.1]).copied();
        let score = parse_score(s_str);
        let row = HitRow {
            line: line.to_string(),
            t_range,
            target_idx,
            score,
        };

        if streaming {
            if q_str != cur_q {
                if let Err(e) = emit_query_block(
                    &cur_q,
                    &cur_rows,
                    tree,
                    at,
                    in_tree,
                    sort,
                    w,
                    &mut stats.outside,
                ) {
                    if e.kind() == io::ErrorKind::BrokenPipe {
                        stats.broken_pipe = true;
                        return Ok(PassOutcome::Done(stats));
                    }
                    return Err(e.into());
                }
                stats.rows += cur_rows.len() as u64;
                stats.queries += 1;
                cur_rows.clear();
                seen_flushed.insert(std::mem::take(&mut cur_q));
                if seen_flushed.contains(q_str) {
                    return Ok(PassOutcome::NonContiguousAfterFlush(q_str.to_string()));
                }
                cur_q = q_str.to_string();
            }
            cur_rows.push(row);
        } else {
            if let Some(&gid) = group_of.get(q_str) {
                if gid + 1 != groups.len() {
                    contiguous = false;
                }
                groups[gid].1.push(row);
            } else {
                let gid = groups.len();
                let owned = q_str.to_string();
                group_of.insert(owned.clone(), gid);
                groups.push((owned, vec![row]));
            }
            buffered_rows += 1;
            if contiguous && buffered_rows >= STREAM_BUFFER_ROWS && groups.len() > 1 {
                // Flush every completed query group and transition to O(1 query) streaming.
                let last = groups.pop().expect("at least two groups");
                group_of.clear();
                for (q, rows) in groups.drain(..) {
                    if let Err(e) =
                        emit_query_block(&q, &rows, tree, at, in_tree, sort, w, &mut stats.outside)
                    {
                        if e.kind() == io::ErrorKind::BrokenPipe {
                            stats.broken_pipe = true;
                            return Ok(PassOutcome::Done(stats));
                        }
                        return Err(e.into());
                    }
                    stats.rows += rows.len() as u64;
                    stats.queries += 1;
                    seen_flushed.insert(q);
                }
                cur_q = last.0;
                cur_rows = last.1;
                streaming = true;
            }
        }
    }

    if streaming {
        if !cur_rows.is_empty() {
            if let Err(e) = emit_query_block(
                &cur_q,
                &cur_rows,
                tree,
                at,
                in_tree,
                sort,
                w,
                &mut stats.outside,
            ) {
                if e.kind() == io::ErrorKind::BrokenPipe {
                    stats.broken_pipe = true;
                    return Ok(PassOutcome::Done(stats));
                }
                return Err(e.into());
            }
            stats.rows += cur_rows.len() as u64;
            stats.queries += 1;
        }
    } else {
        for (q, rows) in &groups {
            if let Err(e) =
                emit_query_block(q, rows, tree, at, in_tree, sort, w, &mut stats.outside)
            {
                if e.kind() == io::ErrorKind::BrokenPipe {
                    stats.broken_pipe = true;
                    return Ok(PassOutcome::Done(stats));
                }
                return Err(e.into());
            }
            stats.rows += rows.len() as u64;
            stats.queries += 1;
        }
    }

    if let Err(e) = w.flush() {
        if e.kind() == io::ErrorKind::BrokenPipe {
            stats.broken_pipe = true;
            return Ok(PassOutcome::Done(stats));
        }
        return Err(e.into());
    }
    Ok(PassOutcome::Done(stats))
}

/// `icarus rerank <HITS> <TREE>`: rerank query-vs-target pairwise hits using any `.ict` tree.
pub fn run(a: RerankArgs, g: &Global) -> Result<()> {
    const WHAT: &str = "rerank";
    let t0 = std::time::Instant::now();
    let hits_is_stdin = a.hits.as_os_str() == "-";
    let out_file: Option<&Path> = a.output.as_deref().filter(|p| p.as_os_str() != "-");

    if let Some(out) = out_file {
        if !hits_is_stdin {
            ensure!(
                !same_path(out, &a.hits),
                "output {} is also the input hits file",
                out.display()
            );
        }
        ensure!(
            !same_path(out, &a.tree),
            "output {} is also the input tree file",
            out.display()
        );
        if out.exists() && !a.force {
            bail!("{} already exists (--force overwrites it)", out.display());
        }
    }

    let tf = TreeFile::load(&a.tree)?;
    let tree = Tree::new(tf.names.len(), &tf.merges, tf.floor);
    let at: HashMap<&str, u32> = tf
        .names
        .iter()
        .enumerate()
        .map(|(i, x)| (x.as_str(), i as u32))
        .collect();

    let stats = if let Some(out) = out_file {
        let (guard, f) = TempFile::create(out)?;
        let mut w = BufWriter::with_capacity(4 << 20, f);
        let outcome = run_rerank_pass(
            &a.hits,
            a.no_header,
            a.query_col.as_deref(),
            a.target_col.as_deref(),
            a.score_col.as_deref(),
            &tree,
            &at,
            a.in_tree,
            !a.no_sort,
            false,
            &mut w,
        )?;
        match outcome {
            PassOutcome::Done(s) => {
                drop(w);
                guard.persist()?;
                s
            }
            PassOutcome::NonContiguousAfterFlush(q) => {
                drop(w);
                drop(guard);
                ensure!(
                    !hits_is_stdin,
                    "non-contiguous query '{q}' on stdin after {STREAM_BUFFER_ROWS} rows: sort input by query first"
                );
                let (guard2, f2) = TempFile::create(out)?;
                let mut w2 = BufWriter::with_capacity(4 << 20, f2);
                match run_rerank_pass(
                    &a.hits,
                    a.no_header,
                    a.query_col.as_deref(),
                    a.target_col.as_deref(),
                    a.score_col.as_deref(),
                    &tree,
                    &at,
                    a.in_tree,
                    !a.no_sort,
                    true,
                    &mut w2,
                )? {
                    PassOutcome::Done(s) => {
                        drop(w2);
                        guard2.persist()?;
                        s
                    }
                    PassOutcome::NonContiguousAfterFlush(_) => {
                        unreachable!("force_grouped never streams")
                    }
                }
            }
        }
    } else {
        let stdout = io::stdout();
        let mut w = BufWriter::with_capacity(4 << 20, stdout.lock());
        match run_rerank_pass(
            &a.hits,
            a.no_header,
            a.query_col.as_deref(),
            a.target_col.as_deref(),
            a.score_col.as_deref(),
            &tree,
            &at,
            a.in_tree,
            !a.no_sort,
            false,
            &mut w,
        )? {
            PassOutcome::Done(s) => s,
            PassOutcome::NonContiguousAfterFlush(q) => bail!(
                "non-contiguous query '{q}' after {STREAM_BUFFER_ROWS} rows when writing to stdout: \
                 sort input by query or pass -o FILE"
            ),
        }
    };

    if stats.broken_pipe {
        return Ok(());
    }
    if stats.outside * 100 > stats.rows.max(1) {
        human::warn(
            g.quiet,
            &format!(
                "{} of {} rows have a target that is not in the tree {}",
                human::count(stats.outside),
                human::count(stats.rows),
                a.tree.display()
            ),
        );
    }
    let dest = out_file.map_or_else(|| "stdout".to_string(), |p| p.display().to_string());
    let mode = if a.in_tree { "in-tree" } else { "placed" };
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "reranked {} rows of {} queries ({mode}, {} structures in {}) in {} -> {dest}",
            human::count(stats.rows),
            human::count(stats.queries),
            human::count(tf.names.len() as u64),
            a.tree.display(),
            human::duration(t0.elapsed().as_secs_f64())
        ),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_score_filters_sentinels_and_non_finite() {
        assert_eq!(parse_score("12.5"), Some(12.5));
        assert_eq!(parse_score(" -7.35 "), Some(-7.35));
        assert_eq!(parse_score("0.0"), Some(0.0));
        assert_eq!(parse_score("1e-5"), Some(1e-5));
        assert_eq!(parse_score("NA"), None);
        assert_eq!(parse_score(""), None);
        assert_eq!(parse_score("NaN"), None);
        assert_eq!(parse_score("inf"), None);
        assert_eq!(parse_score("-inf"), None);
        assert_eq!(parse_score("-2147483648"), None);
        assert_eq!(parse_score("-100000000"), None);
        assert_eq!(parse_score("-99999999"), Some(-99_999_999.0));
    }

    #[test]
    fn resolve_col_supports_names_indices_and_defaults() {
        let hdr = ["query", "target", "K-Score", "G-Score"];
        assert_eq!(
            resolve_col(None, Some(&hdr), &["query"], 0, "--query-col").unwrap(),
            0
        );
        assert_eq!(
            resolve_col(None, Some(&hdr), &["target"], 1, "--target-col").unwrap(),
            1
        );
        assert_eq!(
            resolve_col(Some("G-Score"), Some(&hdr), &["score"], 2, "--score-col").unwrap(),
            3
        );
        assert_eq!(
            resolve_col(Some("2"), Some(&hdr), &["score"], 2, "--score-col").unwrap(),
            2
        );
        assert_eq!(
            resolve_col(
                None,
                Some(&hdr),
                &["score", "prob_logodds"],
                2,
                "--score-col"
            )
            .unwrap(),
            2
        );
        assert!(resolve_col(Some("missing"), Some(&hdr), &[], 2, "--score-col").is_err());
        assert!(resolve_col(Some("99"), Some(&hdr), &[], 2, "--score-col").is_err());
        assert!(resolve_col(Some("G-Score"), None, &[], 2, "--score-col").is_err());
        assert_eq!(
            resolve_col(Some("11"), None, &[], 2, "--score-col").unwrap(),
            11
        );

        let ic_hdr = ["target", "query", "tm_flex", "prob_logodds"];
        assert_eq!(
            resolve_col(None, Some(&ic_hdr), &["query"], 0, "--query-col").unwrap(),
            1
        );
        assert_eq!(
            resolve_col(None, Some(&ic_hdr), &["target"], 1, "--target-col").unwrap(),
            0
        );
        assert_eq!(
            resolve_col(
                None,
                Some(&ic_hdr),
                &["score", "prob_logodds"],
                2,
                "--score-col"
            )
            .unwrap(),
            3
        );
    }

    #[test]
    fn one_stage_and_two_stage_build_respect_sym_and_floor() {
        // Two tight clusters {0,1,2} and {3,4} plus singleton 5.
        let edges = vec![
            (0, 1, 16.0, 0.9),
            (1, 0, 14.0, 0.9), // avg = 15.0, max = 16.0, min = 14.0
            (0, 2, 15.0, 0.9),
            (1, 2, 15.0, 0.9),
            (3, 4, 15.0, 0.9),
            (2, 3, 2.0, 0.2),
            (0, 3, 2.0, 0.2),
            (1, 3, 2.0, 0.2),
            (0, 4, 2.0, 0.2),
            (1, 4, 2.0, 0.2),
            (2, 4, 2.0, 0.2),
        ];

        // 1-stage with avg symmetrization
        let (m_avg, fl, reps, n_sym, n_kept, n_fam) =
            build_tree_from_edges(6, edges.clone(), 200, SymMode::Avg, None, 0.5, Some(-7.0));
        assert_eq!(fl, -7.0);
        assert_eq!(n_sym, 10);
        assert_eq!(n_kept, 10);
        assert_eq!(n_fam, 6);
        assert_eq!(reps, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(m_avg.len(), 5);
        assert!((m_avg[0].height - 15.0).abs() < 1e-12);
        assert!((m_avg[3].height - 2.0).abs() < 1e-12);
        assert!((m_avg[4].height - (-7.0)).abs() < 1e-12);

        // Max symmetrization makes (0,1) merge first at 16.0
        let (m_max, _, _, _, _, _) =
            build_tree_from_edges(6, edges.clone(), 200, SymMode::Max, None, 0.5, Some(-7.0));
        assert!((m_max[0].height - 16.0).abs() < 1e-12);

        // 2-stage with fam_thresh=8.0, cov_min=0.5 collapses into 3 families
        let (m_2s, _, reps_2s, _, _, n_fam_2s) =
            build_tree_from_edges(6, edges, 200, SymMode::Avg, Some(8.0), 0.5, Some(-7.0));
        assert_eq!(n_fam_2s, 3);
        assert_eq!(reps_2s[0], reps_2s[1]);
        assert_eq!(reps_2s[1], reps_2s[2]);
        assert_eq!(reps_2s[3], reps_2s[4]);
        assert_eq!(reps_2s[5], 5);
        assert!((m_2s[3].height - 2.0).abs() < 1e-12);
        assert!((m_2s[4].height - (-7.0)).abs() < 1e-12);
    }

    #[test]
    fn duplicate_target_rows_use_max_score_for_placement() {
        let edges = vec![
            (0, 1, 15.0, 0.9),
            (0, 2, 15.0, 0.9),
            (1, 2, 15.0, 0.9),
            (3, 4, 15.0, 0.9),
            (0, 3, 2.0, 0.2),
        ];
        let (merges, floor, _, _, _, _) =
            build_tree_from_edges(5, edges, 200, SymMode::Avg, None, 0.5, Some(-7.0));
        let t = Tree::new(5, &merges, floor);
        // Clean unique rows
        let clean = compute_tree_column(
            &t,
            &[
                (Some(0), Some(14.0)),
                (Some(1), Some(12.0)),
                (Some(2), Some(13.0)),
            ],
            None,
        );
        // Same query with an extra weak secondary HSP for target 0 (score 1.0)
        let with_dup = compute_tree_column(
            &t,
            &[
                (Some(0), Some(14.0)),
                (Some(0), Some(1.0)),
                (Some(1), Some(12.0)),
                (Some(2), Some(13.0)),
            ],
            None,
        );
        // Primary hit for target 0, 1, 2 must receive identical T-placement as the clean input!
        assert!((with_dup[0].unwrap() - clean[0].unwrap()).abs() < 1e-12);
        assert!((with_dup[2].unwrap() - clean[1].unwrap()).abs() < 1e-12);
        assert!((with_dup[3].unwrap() - clean[2].unwrap()).abs() < 1e-12);
        // Secondary HSP gets 0.5 * (1.0 + T[0]), strictly lower than primary hit
        assert!(with_dup[1].unwrap() < with_dup[0].unwrap());
    }
}
