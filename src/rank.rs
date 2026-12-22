//! The rows of a finished search, each query's hits best first (`icarus search --sort best`), and the best hits of
//! the first queries for the terminal (`--top`).
//!
//! The order is fixed and reads only the output itself: the rows of a query are compared on the first of the
//! columns of [`KEYS`] the output has, ties on the next ones, then on the target's name, then on their place in
//! the file. A value that is `NA` comes last. The rows of a query must follow each other in the file, which every
//! search writes; the queries keep their order. Ranking a ranked file changes nothing.

use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::columns::FormatMode;

/// The columns the rows are ranked on, in this order: name, whether a higher value is better, and whether the
/// column is given only with the settings the probability of homology was learned with (NA otherwise: not read).
pub const KEYS: [(&str, bool, bool); 10] = [
    ("tree", true, true),
    ("prob_logodds", true, true),
    ("prob", true, true),
    ("evalue", false, false),
    ("bits", true, false),
    ("tm_flex", true, false),
    ("tm_rigid_max", true, false),
    ("tm_rigid", true, false),
    ("seq_id", true, false),
    ("rmsd_core", false, false),
];

/// The columns of the table of best hits, those of them the output has.
const SHOWN: [&str; 9] = [
    "target",
    "prob",
    "evalue",
    "tm_flex",
    "tm_rigid",
    "n_bodies",
    "n_aligned",
    "seq_id",
    "len_t",
];

/// Queries whose best hits are kept for the terminal, at most.
pub const SHOWN_QUERIES: usize = 20;

/// What [`rank`] did.
#[derive(Debug, Default)]
pub struct Ranked {
    /// The columns the rows were compared on, first to last (empty: the output has none of [`KEYS`]).
    pub by: Vec<String>,
    /// Whether the file was written again (false: it was already in this order, or no key).
    pub rewritten: bool,
    pub queries: u64,
    pub rows: u64,
    /// The columns of `tops`.
    pub shown: Vec<String>,
    /// For the first queries: name, number of rows, the best rows (the columns `shown`).
    pub tops: Vec<(String, u64, Vec<Vec<String>>)>,
}

/// One pair of the output: its lines (several in m8, one per rigid body), and what it is ranked on.
struct Rec {
    target: String,
    /// The keys, each turned so that the lower value is the better one; NA is +infinity.
    key: Vec<f64>,
    text: String,
    /// The columns shown in the table of best hits.
    shown: Vec<String>,
}

fn value(field: &str, higher_better: bool) -> f64 {
    match field.parse::<f64>() {
        Ok(v) if v.is_finite() => {
            if higher_better {
                -v
            } else {
                v
            }
        }
        _ => f64::INFINITY,
    }
}

#[inline]
fn value_bytes(field: &[u8], higher_better: bool) -> f64 {
    match std::str::from_utf8(field)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
    {
        Some(v) if v.is_finite() => {
            if higher_better {
                -v
            } else {
                v
            }
        }
        _ => f64::INFINITY,
    }
}

#[inline]
fn field_range(line: &[u8], col: usize) -> Option<(usize, usize)> {
    let mut start = 0usize;
    let mut cur = 0usize;
    for (i, &b) in line.iter().enumerate() {
        if b == b'\t' {
            if cur == col {
                return Some((start, i));
            }
            cur += 1;
            start = i + 1;
        }
    }
    if cur == col {
        Some((start, line.len()))
    } else {
        None
    }
}

struct RawQuery {
    query: Vec<u8>,
    buf: Vec<u8>,
    rows: Vec<(usize, usize, u64)>,
}

#[derive(Clone, Copy)]
struct TsvRowKey {
    idx: u32,
    k0: f64,
    k1: f64,
    k2: f64,
    t_start: usize,
    t_end: usize,
}

struct SortedQuery {
    out_bytes: Vec<u8>,
    changed: bool,
    top_rows: Option<Vec<Vec<String>>>,
}

/// Extract the remaining tie-break keys (`keys[3..]`) lazily from one TSV line.
#[inline]
fn extract_tail_keys(line: &[u8], keys: &[(usize, bool)]) -> [f64; 7] {
    let mut out = [f64::INFINITY; 7];
    let mut start = 0usize;
    let mut col = 0usize;
    let mut max_col = 0usize;
    for &(c, _) in keys {
        if c > max_col {
            max_col = c;
        }
    }
    for (i, &b) in line.iter().enumerate() {
        if b == b'\t' {
            for (ki, &(c, hi)) in keys.iter().enumerate() {
                if c == col {
                    out[ki] = value_bytes(&line[start..i], hi);
                }
            }
            if col >= max_col {
                return out;
            }
            col += 1;
            start = i + 1;
        }
    }
    for (ki, &(c, hi)) in keys.iter().enumerate() {
        if c == col {
            out[ki] = value_bytes(&line[start..], hi);
        }
    }
    out
}

#[inline]
fn cmp_tsv_row(
    query: &[u8],
    buf: &[u8],
    rows: &[(usize, usize, u64)],
    keys: &[(usize, bool)],
    a: &TsvRowKey,
    b: &TsvRowKey,
) -> Ordering {
    match a.k0.partial_cmp(&b.k0) {
        Some(Ordering::Equal) | None => {}
        Some(o) => return o,
    }
    if keys.len() > 1 {
        match a.k1.partial_cmp(&b.k1) {
            Some(Ordering::Equal) | None => {}
            Some(o) => return o,
        }
    }
    if keys.len() > 2 {
        match a.k2.partial_cmp(&b.k2) {
            Some(Ordering::Equal) | None => {}
            Some(o) => return o,
        }
    }
    if keys.len() > 3 {
        let (sa, la, _) = rows[a.idx as usize];
        let (sb, lb, _) = rows[b.idx as usize];
        let tail = &keys[3..];
        let ka = extract_tail_keys(&buf[sa..sa + la], tail);
        let kb = extract_tail_keys(&buf[sb..sb + lb], tail);
        for ki in 0..tail.len() {
            match ka[ki].partial_cmp(&kb[ki]) {
                Some(Ordering::Equal) | None => {}
                Some(o) => return o,
            }
        }
    }
    let ta = &buf[a.t_start..a.t_end];
    let tb = &buf[b.t_start..b.t_end];
    match (ta == query, tb == query) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        _ => ta.cmp(tb),
    }
}

fn parse_tsv_row(
    idx: usize,
    start: usize,
    len: usize,
    line_no: u64,
    buf: &[u8],
    t_col: usize,
    k0: (usize, bool),
    k1: Option<(usize, bool)>,
    k2: Option<(usize, bool)>,
    n_cols: usize,
    path: &Path,
) -> Result<TsvRowKey> {
    let line = &buf[start..start + len];
    let mut f_start = 0usize;
    let mut col = 0usize;
    let mut t_start = start;
    let mut t_end = start;
    let mut v0 = f64::INFINITY;
    let mut v1 = f64::INFINITY;
    let mut v2 = f64::INFINITY;
    for (i, &b) in line.iter().enumerate() {
        if b == b'\t' {
            if col == t_col {
                t_start = start + f_start;
                t_end = start + i;
            }
            if col == k0.0 {
                v0 = value_bytes(&line[f_start..i], k0.1);
            }
            if let Some((c1, hi1)) = k1 {
                if col == c1 {
                    v1 = value_bytes(&line[f_start..i], hi1);
                }
            }
            if let Some((c2, hi2)) = k2 {
                if col == c2 {
                    v2 = value_bytes(&line[f_start..i], hi2);
                }
            }
            col += 1;
            f_start = i + 1;
        }
    }
    if col == t_col {
        t_start = start + f_start;
        t_end = start + len;
    }
    if col == k0.0 {
        v0 = value_bytes(&line[f_start..], k0.1);
    }
    if let Some((c1, hi1)) = k1 {
        if col == c1 {
            v1 = value_bytes(&line[f_start..], hi1);
        }
    }
    if let Some((c2, hi2)) = k2 {
        if col == c2 {
            v2 = value_bytes(&line[f_start..], hi2);
        }
    }
    let nf = col + 1;
    anyhow::ensure!(
        nf == n_cols,
        "{} line {line_no}: {nf} fields, the header has {n_cols}",
        path.display()
    );
    Ok(TsvRowKey {
        idx: idx as u32,
        k0: v0,
        k1: v1,
        k2: v2,
        t_start,
        t_end,
    })
}

fn sort_tsv_query(
    rq: &RawQuery,
    t_col: usize,
    keys: &[(usize, bool)],
    shown_cols: &[usize],
    n_cols: usize,
    need_sort: bool,
    write_bytes: bool,
    need_top: usize,
    par_inner: bool,
    path: &Path,
) -> Result<SortedQuery> {
    if std::str::from_utf8(&rq.buf).is_err() {
        anyhow::bail!("cannot read {}: invalid UTF-8", path.display());
    }
    let k0 = keys[0];
    let k1 = keys.get(1).copied();
    let k2 = keys.get(2).copied();
    let mut row_keys: Vec<TsvRowKey> = if par_inner && rq.rows.len() >= 16_384 {
        rq.rows
            .par_iter()
            .enumerate()
            .map(|(idx, &(start, len, line_no))| {
                parse_tsv_row(
                    idx, start, len, line_no, &rq.buf, t_col, k0, k1, k2, n_cols, path,
                )
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        let mut v = Vec::with_capacity(rq.rows.len());
        for (idx, &(start, len, line_no)) in rq.rows.iter().enumerate() {
            v.push(parse_tsv_row(
                idx, start, len, line_no, &rq.buf, t_col, k0, k1, k2, n_cols, path,
            )?);
        }
        v
    };
    if !need_sort {
        return Ok(SortedQuery {
            out_bytes: Vec::new(),
            changed: false,
            top_rows: None,
        });
    }
    if par_inner && row_keys.len() >= 16_384 {
        row_keys.par_sort_by(|a, b| cmp_tsv_row(&rq.query, &rq.buf, &rq.rows, keys, a, b));
    } else {
        row_keys.sort_by(|a, b| cmp_tsv_row(&rq.query, &rq.buf, &rq.rows, keys, a, b));
    }
    let changed = row_keys
        .iter()
        .enumerate()
        .any(|(pos, r)| pos != r.idx as usize);
    let top_rows = if need_top > 0 {
        let mut rows_out = Vec::with_capacity(need_top.min(row_keys.len()));
        for r in row_keys.iter().take(need_top) {
            let (start, len, _) = rq.rows[r.idx as usize];
            let line_str =
                std::str::from_utf8(&rq.buf[start..start + len]).expect("validated UTF-8");
            let fields: Vec<&str> = line_str.split('\t').collect();
            rows_out.push(shown_cols.iter().map(|&c| fields[c].to_string()).collect());
        }
        Some(rows_out)
    } else {
        None
    };
    let out_bytes = if write_bytes {
        let mut out = Vec::with_capacity(rq.buf.len() + rq.rows.len());
        for r in &row_keys {
            let (start, len, _) = rq.rows[r.idx as usize];
            out.extend_from_slice(&rq.buf[start..start + len]);
            out.push(b'\n');
        }
        out
    } else {
        Vec::new()
    };
    Ok(SortedQuery {
        out_bytes,
        changed,
        top_rows,
    })
}

/// Fast zero-per-row-allocation, parallel chunked TSV ranking (byte-for-byte identical to the
/// general path).
#[allow(clippy::too_many_arguments)]
fn rank_tsv(
    out: &Path,
    mut rd: BufReader<File>,
    header: String,
    q_col: usize,
    t_col: usize,
    keys: Vec<(usize, bool)>,
    shown_cols: Vec<usize>,
    n_cols: usize,
    sort: bool,
    top: usize,
    mut res: Ranked,
) -> Result<Ranked> {
    let tmp = tmp_path(out);
    let mut w = if sort {
        let _ = std::fs::remove_file(&tmp);
        let mut w = BufWriter::with_capacity(
            4 << 20,
            File::create(&tmp).with_context(|| format!("cannot write {}", tmp.display()))?,
        );
        w.write_all(header.as_bytes())?;
        w.write_all(b"\n")?;
        Some(w)
    } else {
        None
    };
    let mut changed = false;
    const BATCH_BYTES: usize = 64 << 20;
    let mut batch: Vec<RawQuery> = Vec::new();
    let mut batch_bytes = 0usize;
    let mut flush_batch = |batch: &mut Vec<RawQuery>,
                           res: &mut Ranked,
                           w: &mut Option<BufWriter<File>>|
     -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        let base_q = res.queries as usize;
        let par_inner = batch.len() == 1;
        let sorted: Vec<SortedQuery> = if par_inner {
            let rq = &batch[0];
            let need_top = if base_q < SHOWN_QUERIES { top } else { 0 };
            let need_sort = sort || need_top > 0;
            vec![sort_tsv_query(
                rq,
                t_col,
                &keys,
                &shown_cols,
                n_cols,
                need_sort,
                sort,
                need_top,
                true,
                out,
            )?]
        } else {
            batch
                .par_iter()
                .enumerate()
                .map(|(bi, rq)| {
                    let q_idx = base_q + bi;
                    let need_top = if q_idx < SHOWN_QUERIES { top } else { 0 };
                    let need_sort = sort || need_top > 0;
                    sort_tsv_query(
                        rq,
                        t_col,
                        &keys,
                        &shown_cols,
                        n_cols,
                        need_sort,
                        sort,
                        need_top,
                        false,
                        out,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        };
        for (rq, sq) in batch.iter().zip(sorted) {
            changed |= sq.changed;
            res.queries += 1;
            res.rows += rq.rows.len() as u64;
            if let Some(top_rows) = sq.top_rows {
                let qname = String::from_utf8(rq.query.clone())
                    .with_context(|| format!("cannot read {}", out.display()))?;
                res.tops.push((qname, rq.rows.len() as u64, top_rows));
            }
            if let Some(w) = w.as_mut() {
                w.write_all(&sq.out_bytes)?;
            }
        }
        batch.clear();
        Ok(())
    };

    let mut line_buf: Vec<u8> = Vec::with_capacity(512);
    let mut cur: Option<RawQuery> = None;
    let mut line_no: u64 = 1; // header was line 1
    loop {
        line_buf.clear();
        let n = rd
            .read_until(b'\n', &mut line_buf)
            .with_context(|| format!("cannot read {}", out.display()))?;
        if n == 0 {
            break;
        }
        line_no += 1;
        let mut line = line_buf.as_slice();
        if line.ends_with(b"\n") {
            line = &line[..line.len() - 1];
            if line.ends_with(b"\r") {
                line = &line[..line.len() - 1];
            }
        }
        if line.is_empty() {
            continue;
        }
        let Some((qs, qe)) = field_range(line, q_col) else {
            let nf = line.iter().filter(|&&b| b == b'\t').count() + 1;
            anyhow::bail!(
                "{} line {line_no}: {nf} fields, the header has {n_cols}",
                out.display()
            );
        };
        let q_bytes = &line[qs..qe];
        if cur.as_ref().is_some_and(|c| c.query.as_slice() != q_bytes) {
            let done_q = cur.take().unwrap();
            batch_bytes += done_q.buf.len();
            batch.push(done_q);
            if batch_bytes >= BATCH_BYTES {
                flush_batch(&mut batch, &mut res, &mut w)?;
                batch_bytes = 0;
            }
        }
        let rq = cur.get_or_insert_with(|| RawQuery {
            query: q_bytes.to_vec(),
            buf: Vec::with_capacity(1 << 20),
            rows: Vec::with_capacity(4096),
        });
        let start = rq.buf.len();
        rq.buf.extend_from_slice(line);
        rq.rows.push((start, line.len(), line_no));
    }
    if let Some(done_q) = cur.take() {
        batch.push(done_q);
    }
    flush_batch(&mut batch, &mut res, &mut w)?;
    if let Some(mut w) = w {
        w.flush()?;
        let f = w.into_inner().map_err(|e| e.into_error())?;
        if changed {
            f.sync_all()?;
            drop(f);
            std::fs::rename(&tmp, out)
                .with_context(|| format!("cannot rename {} to {}", tmp.display(), out.display()))?;
            res.rewritten = true;
        } else {
            drop(f);
            let _ = std::fs::remove_file(&tmp);
        }
    }
    Ok(res)
}

fn better(query: &str, a: &Rec, b: &Rec) -> Ordering {
    for (x, y) in a.key.iter().zip(&b.key) {
        match x.partial_cmp(y) {
            Some(Ordering::Equal) | None => {}
            Some(o) => return o,
        }
    }
    // Exact self-hit wins ties before alphabetical target order.
    match (a.target == query, b.target == query) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        _ => a.target.cmp(&b.target),
    }
}

fn tmp_path(out: &Path) -> PathBuf {
    crate::commands::search_parts::remove_dead_temporaries_of(out);
    let mut s = out.as_os_str().to_owned();
    s.push(format!(
        ".tmp.{}.rank",
        crate::commands::search_parts::tag()
    ));
    PathBuf::from(s)
}

/// How the lines of non-TSV formats are read (TSV uses [`rank_tsv`]).
enum Reader {
    /// BLAST-tabular: query, target, ..., evalue (11th), bits (12th); the lines of a pair follow each other.
    M8,
    /// One JSON object a line: the names are those of `inputs`, the keys fields of `scores`.
    Jsonl { keys: Vec<(&'static str, bool)> },
}

/// The names of the two structures of a JSON row (`inputs[0].name`, `inputs[1].name`).
pub fn json_names(v: &serde_json::Value) -> (String, String) {
    let name = |k: usize| {
        v["inputs"][k]["name"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    };
    (name(0), name(1))
}

impl Reader {
    /// The query of a line and, for a first line of a pair, the pair's record.
    fn read(&self, line: &str, at: u64, path: &Path) -> Result<(String, Rec)> {
        match self {
            Reader::M8 => {
                let f: Vec<&str> = line.split('\t').collect();
                anyhow::ensure!(
                    f.len() >= 12,
                    "{} line {at}: {} fields, m8 lines have 12",
                    path.display(),
                    f.len()
                );
                Ok((
                    f[0].to_string(),
                    Rec {
                        target: f[1].to_string(),
                        key: vec![value(f[10], false), value(f[11], true)],
                        text: line.to_string(),
                        shown: Vec::new(),
                    },
                ))
            }
            Reader::Jsonl { keys } => {
                let v: serde_json::Value = serde_json::from_str(line)
                    .with_context(|| format!("{} line {at}: not JSON", path.display()))?;
                let (query, target) = json_names(&v);
                Ok((
                    query,
                    Rec {
                        target,
                        key: keys
                            .iter()
                            .map(|&(k, hi)| match v["scores"][k].as_f64() {
                                Some(x) if x.is_finite() => {
                                    if hi {
                                        -x
                                    } else {
                                        x
                                    }
                                }
                                _ => f64::INFINITY,
                            })
                            .collect(),
                        text: line.to_string(),
                        shown: Vec::new(),
                    },
                ))
            }
        }
    }
}

/// Rank the finished search output `out` (see the module). `learned`: the search ran with the settings the
/// probability of homology was learned with (else its columns are NA and are not read). `sort`: write the rows of
/// each query best first (false: the file is left as it is). `top`: best rows kept for each of the first
/// [`SHOWN_QUERIES`] queries.
pub fn rank(out: &Path, mode: FormatMode, learned: bool, sort: bool, top: usize) -> Result<Ranked> {
    let mut res = Ranked::default();
    let mut rd = BufReader::with_capacity(
        4 << 20,
        File::open(out).with_context(|| format!("cannot open {}", out.display()))?,
    );
    let header: Option<String> = None;
    let reader = match mode {
        FormatMode::Tsv => {
            let mut h = String::new();
            rd.read_line(&mut h)
                .with_context(|| format!("cannot read {}", out.display()))?;
            let h = h.trim_end_matches(['\n', '\r']).to_string();
            let cols: Vec<&str> = h.split('\t').collect();
            let find = |c: &str| cols.iter().position(|x| *x == c);
            let (Some(q), Some(t)) = (find("query"), find("target")) else {
                // nothing to group the rows by: left as written
                return Ok(res);
            };
            let keys: Vec<(usize, bool)> = KEYS
                .iter()
                .filter(|k| learned || !k.2)
                .filter_map(|k| find(k.0).map(|c| (c, k.1)))
                .collect();
            res.by = keys.iter().map(|&(c, _)| cols[c].to_string()).collect();
            let shown: Vec<usize> = SHOWN.iter().filter_map(|c| find(c)).collect();
            res.shown = shown.iter().map(|&c| cols[c].to_string()).collect();
            let n = cols.len();
            if res.by.is_empty() {
                return Ok(res);
            }
            return rank_tsv(out, rd, h, q, t, keys, shown, n, sort, top, res);
        }
        FormatMode::M8 => {
            res.by = vec!["evalue".into(), "bits".into()];
            Reader::M8
        }
        FormatMode::Jsonl => {
            let keys: Vec<(&'static str, bool)> = KEYS
                .iter()
                .filter(|k| k.0 != "tree" && (learned || !k.2))
                .map(|k| (k.0, k.1))
                .collect();
            res.by = keys.iter().map(|k| k.0.to_string()).collect();
            Reader::Jsonl { keys }
        }
    };
    if res.by.is_empty() {
        return Ok(res);
    }
    let tmp = tmp_path(out);
    let mut w = if sort {
        let _ = std::fs::remove_file(&tmp);
        let mut w = BufWriter::with_capacity(
            1 << 20,
            File::create(&tmp).with_context(|| format!("cannot write {}", tmp.display()))?,
        );
        if let Some(h) = &header {
            writeln!(w, "{h}")?;
        }
        Some(w)
    } else {
        None
    };
    let mut changed = false;
    // the rows of the query being read
    let mut query: Option<String> = None;
    let mut group: Vec<Rec> = Vec::new();
    let mut flush = |query: &str, group: &mut Vec<Rec>, res: &mut Ranked| -> Result<()> {
        if group.is_empty() {
            return Ok(());
        }
        let mut order: Vec<usize> = (0..group.len()).collect();
        // (a stable sort: rows that compare equal keep their place in the file)
        order.sort_by(|&a, &b| better(query, &group[a], &group[b]));
        changed |= order.iter().enumerate().any(|(k, &i)| k != i);
        res.queries += 1;
        res.rows += group.len() as u64;
        if res.tops.len() < SHOWN_QUERIES && top > 0 {
            res.tops.push((
                query.to_string(),
                group.len() as u64,
                order
                    .iter()
                    .take(top)
                    .map(|&i| group[i].shown.clone())
                    .collect(),
            ));
        }
        if let Some(w) = w.as_mut() {
            for &i in &order {
                writeln!(w, "{}", group[i].text)?;
            }
        }
        group.clear();
        Ok(())
    };
    let first_line = if header.is_some() { 2 } else { 1 };
    for (k, line) in rd.lines().enumerate() {
        let line = line.with_context(|| format!("cannot read {}", out.display()))?;
        if line.is_empty() {
            continue;
        }
        let (q, rec) = reader.read(&line, k as u64 + first_line, out)?;
        if query.as_deref() != Some(q.as_str()) {
            if let Some(old) = &query {
                flush(old, &mut group, &mut res)?;
            }
            query = Some(q);
        }
        // the lines of one pair in m8 (one per rigid body) stay together, under the pair's first line
        match group.last_mut() {
            Some(last) if matches!(reader, Reader::M8) && last.target == rec.target => {
                last.text.push('\n');
                last.text.push_str(&rec.text);
            }
            _ => group.push(rec),
        }
    }
    if let Some(old) = &query {
        flush(old, &mut group, &mut res)?;
    }
    if let Some(mut w) = w {
        w.flush()?;
        let f = w.into_inner().map_err(|e| e.into_error())?;
        if changed {
            f.sync_all()?;
            drop(f);
            std::fs::rename(&tmp, out)
                .with_context(|| format!("cannot rename {} to {}", tmp.display(), out.display()))?;
            res.rewritten = true;
        } else {
            drop(f);
            let _ = std::fs::remove_file(&tmp);
        }
    }
    Ok(res)
}

/// The best hits of the first queries as text for the terminal: one table a query.
pub fn table(r: &Ranked) -> String {
    let mut s = String::new();
    if r.shown.is_empty() {
        return s;
    }
    for (query, n, rows) in &r.tops {
        let mut width: Vec<usize> = r.shown.iter().map(|c| c.len()).collect();
        for row in rows {
            for (w, f) in width.iter_mut().zip(row) {
                *w = (*w).max(f.len());
            }
        }
        s += &format!(
            "\n{query}: {} of {} row{}, best first (by {})\n",
            rows.len(),
            crate::human::count(*n),
            if *n == 1 { "" } else { "s" },
            r.by.first().map_or("?", |b| b.as_str())
        );
        let line = |f: &[String]| -> String {
            f.iter()
                .zip(&width)
                .enumerate()
                .map(|(k, (x, w))| {
                    if k == 0 {
                        format!("  {x:<w$}")
                    } else {
                        format!("  {x:>w$}")
                    }
                })
                .collect::<String>()
        };
        s += &line(&r.shown);
        s.push('\n');
        for row in rows {
            s += &line(row);
            s.push('\n');
        }
    }
    if r.queries as usize > r.tops.len() && !r.tops.is_empty() {
        s += &format!(
            "\n({} more queries in the output)\n",
            crate::human::count(r.queries - r.tops.len() as u64)
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(name: &str, text: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("icarus-rank-{}-{name}", std::process::id()));
        std::fs::write(&p, text).unwrap();
        p
    }

    #[test]
    fn rows_of_each_query_best_first_and_stable() {
        let p = write(
            "a.tsv",
            "query\ttarget\tevalue\tprob\n\
             q1\tb\t1e-3\t0.9000\n\
             q1\ta\t1e-9\t0.9000\n\
             q1\tc\t1\tNA\n\
             q1\td\t1e-2\t1.0000\n\
             q2\tz\t5\t0.1000\n\
             q2\ty\t5\t0.1000\n",
        );
        let r = rank(&p, FormatMode::Tsv, true, true, 2).unwrap();
        assert!(r.rewritten);
        assert_eq!(r.by, ["prob", "evalue"]);
        assert_eq!((r.queries, r.rows), (2, 6));
        let got = std::fs::read_to_string(&p).unwrap();
        let targets: Vec<&str> = got
            .lines()
            .skip(1)
            .map(|l| l.split('\t').nth(1).unwrap())
            .collect();
        // prob first, ties on the E-value, then the name; NA last; the queries keep their order
        assert_eq!(targets, ["d", "a", "b", "c", "y", "z"]);
        assert_eq!(r.tops[0].2.len(), 2);
        // a second time: nothing to do
        let again = rank(&p, FormatMode::Tsv, true, true, 0).unwrap();
        assert!(!again.rewritten);
        assert_eq!(std::fs::read_to_string(&p).unwrap(), got);
        // without the settings of the probability, its column is not read
        let r = rank(&p, FormatMode::Tsv, false, true, 0).unwrap();
        assert_eq!(r.by, ["evalue"]);
        let got = std::fs::read_to_string(&p).unwrap();
        let first: Vec<&str> = got
            .lines()
            .skip(1)
            .take(4)
            .map(|l| l.split('\t').nth(1).unwrap())
            .collect();
        assert_eq!(first, ["a", "b", "d", "c"]);
        std::fs::remove_file(&p).unwrap();
    }

    #[test]
    fn m8_keeps_the_lines_of_a_pair_together() {
        let l = |t: &str, e: &str, b: &str| format!("q\t{t}\t0\t0\t0\t0\t1\t2\t1\t2\t{e}\t{b}\n");
        let p = write(
            "b.m8",
            &[
                l("x", "1e-2", "10"),
                l("x", "1e-2", "10"),
                l("y", "1e-8", "40"),
            ]
            .concat(),
        );
        let r = rank(&p, FormatMode::M8, true, true, 0).unwrap();
        assert!(r.rewritten);
        let got = std::fs::read_to_string(&p).unwrap();
        let targets: Vec<&str> = got.lines().map(|l| l.split('\t').nth(1).unwrap()).collect();
        assert_eq!(targets, ["y", "x", "x"]);
        std::fs::remove_file(&p).unwrap();
    }

    #[test]
    fn database_order_is_left_alone() {
        let text = "query\ttarget\tevalue\nq\tb\t1\nq\ta\t0.1\n";
        let p = write("c.tsv", text);
        let r = rank(&p, FormatMode::Tsv, true, false, 1).unwrap();
        assert!(!r.rewritten);
        assert_eq!(std::fs::read_to_string(&p).unwrap(), text);
        assert_eq!(r.tops[0].2[0][0], "a");
        std::fs::remove_file(&p).unwrap();
    }

    #[test]
    fn ties_break_by_rigid_score_rmsd_and_self_hit() {
        let p = write(
            "ties.tsv",
            "query\ttarget\tprob\ttm_flex\ttm_rigid_max\tseq_id\trmsd_core\n\
             4AKE_A\t1AKE_A\t1.0000\t1.0000\t0.6900\t1.000\t0.80\n\
             4AKE_A\t2AK3_A\t1.0000\t1.0000\t1.0000\t1.000\t0.00\n\
             4AKE_A\t4AKE_A\t1.0000\t1.0000\t1.0000\t1.000\t0.00\n\
             4AKE_A\t3AK3_A\t1.0000\t1.0000\t1.0000\t1.000\t0.25\n",
        );
        let r = rank(&p, FormatMode::Tsv, true, true, 0).unwrap();
        assert!(r.rewritten);
        let got = std::fs::read_to_string(&p).unwrap();
        let targets: Vec<&str> = got
            .lines()
            .skip(1)
            .map(|l| l.split('\t').nth(1).unwrap())
            .collect();
        assert_eq!(targets, ["4AKE_A", "2AK3_A", "3AK3_A", "1AKE_A"]);
        std::fs::remove_file(&p).unwrap();
    }
}

#[cfg(test)]
mod json_tests {
    use super::*;

    #[test]
    fn jsonl_rows_are_ranked_on_their_scores() {
        let l = |t: &str, lo: f64| {
            format!(
                "{{\"inputs\":[{{\"name\":\"q\"}},{{\"name\":\"{t}\"}}],\"scores\":{{\"prob_logodds\":{lo},\"evalue\":1.0}}}}\n"
            )
        };
        let p = std::env::temp_dir().join(format!("icarus-rank-{}-d.jsonl", std::process::id()));
        std::fs::write(&p, [l("a", -3.0), l("b", 4.5), l("c", 0.0)].concat()).unwrap();
        let r = rank(&p, FormatMode::Jsonl, true, true, 0).unwrap();
        assert!(r.rewritten);
        assert_eq!((r.queries, r.rows), (1, 3));
        let got = std::fs::read_to_string(&p).unwrap();
        let order: Vec<String> = got
            .lines()
            .map(|l| json_names(&serde_json::from_str(l).unwrap()).1)
            .collect();
        assert_eq!(order, ["b", "c", "a"]);
        std::fs::remove_file(&p).unwrap();
    }
}
