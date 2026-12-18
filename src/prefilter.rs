//! ICARUS's prefilter: the models of a database that a query's constellation hashes (`constellation`) point to,
//! found through an index kept next to the database (`DB.icx` for `DB.icdb`; `icarus index`, or built on first
//! use). No other program is involved.
//!
//! The index holds, for every key, the models that have it and the anchor of each of their hashes, sorted by key
//! and cut into slices of consecutive models. A search reads one slice at a time: the memory it needs is that of
//! one slice's votes, whatever the size of the database; the index itself is mapped from the disk, so the system
//! keeps in memory only the parts that queries read (for a single query, the lists of its own keys).
//!
//! File layout (little endian): "ICPX", u32 version, u64 offset and u64 length of the JSON header (written last),
//! then 8-byte aligned arrays: per slice its keys (u32), the starts of their lists (u32; a slice holds at most
//! 2^26 postings and 2^14 models) and the 4-byte `Posting` entries (`[model: 14 | ib: 9 | jb: 9]`); the stored
//! keys of the whole database (u32) and the number of models holding each (u32, for the IDF); the byte offsets
//! of the records in the database (u64, one more for its end); the model names (u64 starts, then the bytes); and
//! the compact Stage-2 verification arrays (`res_starts: u64`, centroid-relative `ca_q: [i16; 3]` at `1/16 Å`,
//! packed `(ss3, aa)` `res_tok: u8`, and secondary-structure shares `ss_frac: [u16; 2]`).

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::constellation::{
    self as cst, Cand, HashWork, Params, Posting, Query, ScoreWork, Slice, TopK,
};
use crate::db;
use crate::verify::{self, QueryPrep, VerifyWork};

const MAGIC: &[u8; 4] = b"ICPX";
const VERSION: u32 = 3;
/// Postings per slice at most (a slice ends at a model boundary and at most `cst::SLICE_MODELS` models):
/// 2^26 4-byte postings = 256 MiB of postings.
const SLICE_POSTINGS: u64 = 1 << 26;
/// Records read from the database at a time while building.
const BATCH: usize = 8192;
/// Fewest postings a list may hold before it counts as too common (small databases).
const MIN_LIST: u64 = 100;
/// Most postings a list may hold, whatever the size of the database (None: no such bound).
const MAX_LIST: Option<u64> = None;

/// The longest posting list stored in the index of a database of `n` structures (longer lists: keys too common,
/// dropped): 2.5 % of the structures (`Params::common_share`), at least `MIN_LIST`, at most `MAX_LIST`. It is
/// written in the index (`Header::max_postings`), so a search reads it from there.
pub fn list_cap(p: &Params, n: u64) -> u64 {
    let c = p.max_postings(n).max(MIN_LIST);
    MAX_LIST.map_or(c, |m| c.min(m))
}

/// Deterministic SplitMix64 hash rank of a global model ordinal for hub subsampling.
#[inline]
fn hub_rank(ordinal: u64) -> u64 {
    let mut x = ordinal.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Whether model `ordinal` retains postings for a key of global document frequency `df` under
/// optional deterministic hub-subsampling cap `hub_cap`: keys with `df <= cap` keep 100% of
/// postings; keys with `cap < df <= max_postings` keep only models in the top `cap / df` rank.
#[inline]
fn keep_hub(ordinal: u64, df: u64, hub_cap: Option<u64>) -> bool {
    match hub_cap {
        None => true,
        Some(cap) => {
            df <= cap || (u128::from(hub_rank(ordinal)) * u128::from(df)) < (u128::from(cap) << 64)
        }
    }
}

/// Maximum near-identical sequence clones kept per cluster inside the diverse prefix
/// (`k / 2` slots) before remaining candidates are filled strictly by Stage-2 score.
const MAX_CLONES_IN_DIVERSE_PREFIX: usize = 16;

/// 8-hash MinHash sketch on 4-mers of packed amino-acid tokens (`tok & 31`), arranged
/// as four 2-hash LSH bands so near-identical sequence clones (>= ~90% identity, length
/// within 20%) cluster in O(1) while distinct homologs (e.g. NEDD8 vs Ubiquitin) stay separate.
/// Returns `[u32::MAX; 8]` (bypassing clone deduplication) for short chains (< 16 aa),
/// predominantly unknown-residue chains (> 50% `X`/UNK), or low-complexity homopolymers
/// (< 4 distinct 4-mers).
fn aa_minhash8(tok: &[u8]) -> [u32; 8] {
    if tok.len() < 16 {
        return [u32::MAX; 8];
    }
    let unknown = tok.iter().filter(|&&t| (t & 31) >= 20).count();
    if unknown * 2 > tok.len() {
        return [u32::MAX; 8];
    }
    const SALTS: [u32; 8] = [
        0x9e37_79b9,
        0x85eb_ca6b,
        0xc2b2_ae35,
        0x27d4_eb2f,
        0x1656_67b1,
        0xd3a2_646c,
        0xfd70_46c5,
        0xb55a_4f09,
    ];
    const M1: u32 = 0x7feb_352d;
    const M2: u32 = 0x846c_a68b;
    let mut mins = [u32::MAX; 8];
    let mut uniq = [u32::MAX; 4];
    let mut n_uniq = 0usize;
    for p in 0..tok.len() - 3 {
        let kmer = u32::from(tok[p] & 31)
            | (u32::from(tok[p + 1] & 31) << 5)
            | (u32::from(tok[p + 2] & 31) << 10)
            | (u32::from(tok[p + 3] & 31) << 15);
        if n_uniq < 4 && !uniq[..n_uniq].contains(&kmer) {
            uniq[n_uniq] = kmer;
            n_uniq += 1;
        }
        for s in 0..8 {
            let mut x = (kmer ^ SALTS[s]).wrapping_mul(M1);
            x = (x ^ (x >> 15)).wrapping_mul(M2);
            x ^= x >> 16;
            if x < mins[s] {
                mins[s] = x;
            }
        }
    }
    if n_uniq < 4 {
        return [u32::MAX; 8];
    }
    mins
}

/// Prevent near-identical PDB clones from saturating all `k` prefilter slots before
/// diverse fold relatives reach alignment: reserve up to `k / 2` slots for a
/// sequence-diversified prefix (at most `MAX_CLONES_IN_DIVERSE_PREFIX` per >= ~90%-identical
/// cluster, always keeping an exact query-name match), then fill the remaining slots from
/// all leftover candidates strictly by Stage-2 score. On non-redundant databases where no
/// cluster exceeds the limit, the output order is identical to score-descending order.
#[cfg(test)]
fn diversify_stage2_with<'a>(
    cands: &mut Vec<Cand>,
    k: usize,
    query_name: &str,
    name_of: impl Fn(u32) -> &'a str,
    res_starts: &[u64],
    tok_all: &'a [u8],
) {
    diversify_core(cands, k, query_name, &name_of, &|m| {
        let m = m as usize;
        &tok_all[res_starts[m] as usize..res_starts[m + 1] as usize]
    });
}

/// The diversification of one pool, the name and the residue tokens of a model
/// given by `name_of` and `tokens_of`: from the index in one piece, or from the shard that holds the model (an index
/// in shards gives the same lists as in one piece).
fn diversify_core<'a>(
    cands: &mut Vec<Cand>,
    k: usize,
    query_name: &str,
    name_of: &dyn Fn(u32) -> &'a str,
    tokens_of: &dyn Fn(u32) -> &'a [u8],
) {
    cands.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.model.cmp(&b.model)));
    let diverse_budget = k / 2;
    if cands.len() <= MAX_CLONES_IN_DIVERSE_PREFIX || diverse_budget == 0 {
        cands.truncate(k);
        return;
    }
    let mut bands: [std::collections::HashMap<(u32, u32), Vec<usize>>; 4] = Default::default();
    let mut rep_len: Vec<usize> = Vec::new();
    let mut count: Vec<usize> = Vec::new();
    let mut primary: Vec<Cand> = Vec::with_capacity(diverse_budget.min(cands.len()));
    let mut deferred: Vec<Cand> = Vec::new();

    for &c in cands.iter() {
        let is_self = !query_name.is_empty() && name_of(c.model) == query_name;
        if primary.len() >= diverse_budget {
            if is_self {
                // Ensure the exact self-hit is never truncated away.
                primary.push(c);
            } else {
                deferred.push(c);
            }
            continue;
        }
        let tok = tokens_of(c.model);
        let len = tok.len();
        let sk = aa_minhash8(tok);
        if sk[0] == u32::MAX {
            primary.push(c);
            continue;
        }
        let keys = [
            (sk[0], sk[1]),
            (sk[2], sk[3]),
            (sk[4], sk[5]),
            (sk[6], sk[7]),
        ];
        let mut cluster: Option<usize> = None;
        'find: for (bi, &key) in keys.iter().enumerate() {
            if let Some(cids) = bands[bi].get(&key) {
                for &cid in cids {
                    let rl = rep_len[cid];
                    let (lo, hi) = (len.min(rl), len.max(rl));
                    if hi * 10 <= lo * 12 {
                        cluster = Some(cid);
                        break 'find;
                    }
                }
            }
        }
        let cid = match cluster {
            Some(cid) => cid,
            None => {
                let cid = rep_len.len();
                rep_len.push(len);
                count.push(0);
                for (bi, &key) in keys.iter().enumerate() {
                    bands[bi].entry(key).or_default().push(cid);
                }
                cid
            }
        };
        count[cid] += 1;
        if is_self || count[cid] <= MAX_CLONES_IN_DIVERSE_PREFIX {
            primary.push(c);
        } else {
            deferred.push(c);
        }
    }

    if deferred.is_empty() {
        cands.truncate(k);
        return;
    }
    let need = k.saturating_sub(primary.len());
    primary.extend(deferred.into_iter().take(need));
    primary.truncate(k);
    primary.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.model.cmp(&b.model)));
    *cands = primary;
}
fn stage2_pool(k: usize, models: usize) -> Option<usize> {
    if k == 0 || models == 0 {
        return None;
    }
    let extra = (models / 140).clamp(350, 1_650);
    Some(
        (k + (k / 2).min(700) + 250)
            .max(k + extra)
            .min(k + 1_800)
            .min(models),
    )
}

/// The index next to a database: `X.icdb` -> `X.icx` (any other name: the name + `.icx`).
pub fn index_path(db: &Path) -> PathBuf {
    match db.extension() {
        Some(e) if e == "icdb" => db.with_extension("icx"),
        _ => {
            let mut s = db.as_os_str().to_owned();
            s.push(".icx");
            PathBuf::from(s)
        }
    }
}

/// What database a file was made from (an index, a tree, a record of `made`): its size, its structure count and the
/// hash of all its records, which `createdb` (any `db::DbWriter`) wrote into its header as it wrote them; all read
/// from the file's metadata and header, in constant time. A changed database (rebuilt, appended, one structure
/// edited) is refused; a copy of the database (whatever the file dates) is accepted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DbId {
    pub size: u64,
    pub count: u64,
    pub content_hash: u64,
}

impl DbId {
    pub fn of(db: &Path) -> Result<DbId> {
        let size = std::fs::metadata(db)
            .with_context(|| format!("cannot read {}", db.display()))?
            .len();
        let h = db::header(db)?;
        let Some(content_hash) = h.content_hash else {
            bail!(
                "{} is a database of format {} (legacy unhashed format), which holds no hash of its records, the \
                 identity of a database from format {}: copy it once with `icarus createdb {} NEW.icdb` (the same \
                 records, with their hash), or build it again",
                db.display(),
                h.version,
                db::VERSION,
                db.display()
            );
        };
        Ok(DbId {
            size,
            count: u64::from(h.count),
            content_hash,
        })
    }

    /// Fails unless the file `file` (a `what` made from a database: "tree") recorded this identity for `db`
    /// as it is now; `again`: the command that makes it again. One wording for every such file.
    pub fn check_file(&self, file: &Path, what: &str, db: &Path, again: &str) -> Result<()> {
        anyhow::ensure!(
            *self == DbId::of(db)?,
            "{} is not the {what} of {} as it is now ({again})",
            file.display(),
            db.display()
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SliceMeta {
    pub model0: u64,
    pub models: u64,
    pub keys: u64,
    pub postings: u64,
    pub keys_at: u64,
    pub starts_at: u64,
    pub postings_at: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Header {
    pub version: u32,
    pub params: Params,
    pub models: u64,
    /// Longest posting list stored (longer ones: keys too common, dropped).
    pub max_postings: u64,
    /// Optional deterministic hub-subsampling cap applied to keys with `hub_cap < df <= max_postings`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hub_cap: Option<u64>,
    pub db: DbId,
    pub hashes: u64,
    pub postings: u64,
    pub keys: u64,
    pub keys_at: u64,
    pub df_at: u64,
    pub offsets_at: u64,
    pub name_starts_at: u64,
    pub names_at: u64,
    pub total_residues: u64,
    pub res_starts_at: u64,
    pub ca_q_at: u64,
    pub res_tok_at: u64,
    pub ss_frac_at: u64,
    pub slices: Vec<SliceMeta>,
    pub built: String,
    pub build_seconds: f64,
    /// In the head of an index in shards (`icarus index --shard-size`): its shards, in order. The head holds the
    /// stored keys and their counts; each shard the slices, record offsets, names and Stage-2 arrays of its models.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shards: Vec<ShardMeta>,
    /// In a shard: which one (`models` is then the number of models of the shard, numbered from `first`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard: Option<ShardMeta>,
}

/// One shard of an index in shards: models `first..first + models` of the database, whose records lie at bytes
/// `start..end` of it, in the file `file` next to the head.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShardMeta {
    pub index: u32,
    pub file: String,
    pub first: u64,
    pub models: u64,
    pub start: u64,
    pub end: u64,
}

const _: () = assert!(std::mem::size_of::<Posting>() == 4 && std::mem::align_of::<Posting>() == 4);

/// A read-only memory map of a file. The index is never rewritten in place (a new one is renamed over it), so the
/// mapped bytes do not change while a search reads them; another program truncating or editing an `.icx` file in
/// place during a search is not supported.
struct Map {
    ptr: *mut libc::c_void,
    len: usize,
}

// the map is read-only and lives as long as the `Index`
unsafe impl Send for Map {}
unsafe impl Sync for Map {}

impl Map {
    /// Advice to the system about bytes `at..at + len` of the map (`libc::MADV_*`); a hint only, errors ignored.
    fn advise(&self, at: u64, len: u64, advice: libc::c_int) {
        const PAGE: u64 = 4096;
        let start = at - at % PAGE;
        let end = (at + len).min(self.len as u64);
        if end <= start {
            return;
        }
        // SAFETY: a page-aligned range inside the mapping; madvise changes no byte of a read-only file mapping
        unsafe {
            libc::madvise(
                (self.ptr as *mut u8).add(start as usize) as *mut libc::c_void,
                (end - start) as usize,
                advice,
            );
        }
    }

    fn open(f: &File) -> Result<Map> {
        use std::os::unix::io::AsRawFd;
        let len = f.metadata()?.len() as usize;
        anyhow::ensure!(len > 0, "empty index file");
        // SAFETY: a private read-only mapping of a whole file the process keeps open
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            bail!("cannot map the index ({})", std::io::Error::last_os_error());
        }
        Ok(Map { ptr, len })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr` maps `len` readable bytes until `drop`
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: unmaps what `open` mapped
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
    }
}

/// An index opened for searching.
pub struct Index {
    map: Map,
    pub head: Header,
    pub path: PathBuf,
}

/// The element types of the index's arrays: plain integers, `[i16; 3]`, and `Posting` (`repr(transparent)` `u32`).
///
/// # Safety
/// Implementors have no padding and every bit pattern is a valid value.
unsafe trait Plain: Copy {}
// SAFETY: integers, fixed-size integer arrays, and a repr(transparent) u32 with no padding
unsafe impl Plain for u8 {}
unsafe impl Plain for u32 {}
unsafe impl Plain for u64 {}
unsafe impl Plain for [i16; 3] {}
unsafe impl Plain for [u16; 2] {}
unsafe impl Plain for Posting {}

fn cast<T: Plain>(b: &[u8], at: u64, n: u64) -> Result<&[T]> {
    let size = std::mem::size_of::<T>() as u64;
    let end = at
        .checked_add(n.checked_mul(size).context("corrupt index")?)
        .context("corrupt index")?;
    anyhow::ensure!(end <= b.len() as u64, "truncated index");
    let p = b[at as usize..].as_ptr();
    anyhow::ensure!(
        (p as usize).is_multiple_of(std::mem::align_of::<T>()),
        "misaligned index array"
    );
    // SAFETY: in bounds, aligned, and every bit pattern is a valid T (`Plain`)
    Ok(unsafe { std::slice::from_raw_parts(p as *const T, n as usize) })
}

impl Index {
    pub fn open(path: &Path) -> Result<Index> {
        #[cfg(not(target_endian = "little"))]
        compile_error!("the prefilter index is little-endian");
        let mut f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let mut pre = [0u8; 24];
        f.read_exact(&mut pre)
            .with_context(|| format!("{} is not an ICARUS prefilter index", path.display()))?;
        anyhow::ensure!(
            &pre[0..4] == MAGIC,
            "{} is not an ICARUS prefilter index",
            path.display()
        );
        let v = u32::from_le_bytes(pre[4..8].try_into()?);
        anyhow::ensure!(
            v == VERSION,
            "{}: prefilter index version {v}, this icarus reads version {VERSION}: rebuild it (icarus index --force)",
            path.display()
        );
        let (hat, hlen) = (
            u64::from_le_bytes(pre[8..16].try_into()?),
            u64::from_le_bytes(pre[16..24].try_into()?),
        );
        let map = Map::open(&f)?;
        let b = map.bytes();
        anyhow::ensure!(
            hat > 0 && hat.checked_add(hlen).is_some_and(|e| e <= b.len() as u64),
            "{}: truncated prefilter index",
            path.display()
        );
        let head: Header = serde_json::from_slice(&b[hat as usize..(hat + hlen) as usize])
            .with_context(|| format!("{}: corrupt prefilter index header", path.display()))?;
        Ok(Index {
            map,
            head,
            path: path.to_path_buf(),
        })
    }

    /// Refuse an index that does not belong to this database (any more).
    pub fn check_db(&self, db: &Path) -> Result<()> {
        let now = DbId::of(db)?;
        if now != self.head.db {
            bail!(
                "the prefilter index {} was built from another state of {} ({} structures then, {} now): rebuild it \
                 with `icarus index {} --force`",
                self.path.display(),
                db.display(),
                self.head.db.count,
                now.count,
                db.display()
            );
        }
        Ok(())
    }

    fn b(&self) -> &[u8] {
        self.map.bytes()
    }

    fn keys(&self) -> &[u32] {
        cast(self.b(), self.head.keys_at, self.head.keys).expect("checked at open")
    }

    fn df(&self) -> &[u32] {
        cast(self.b(), self.head.df_at, self.head.keys).expect("checked at open")
    }

    /// IDF of a stored key, None for a key the index does not hold.
    pub fn idf_of(&self, key: u32) -> Option<f32> {
        let z = self.keys().binary_search(&key).ok()?;
        let df = self.df()[z];
        if df == 0 {
            return None;
        }
        let w = ((self.head.models as f64) / (df as f64)).ln() as f32;
        Some(if (key & cst::DIAG_KEY_BIT) != 0 {
            w * self.head.params.diag_weight
        } else {
            w
        })
    }

    pub fn slice(&self, s: &SliceMeta) -> Slice<'_> {
        let b = self.b();
        Slice {
            model0: s.model0 as u32,
            models: s.models as u32,
            keys: cast(b, s.keys_at, s.keys).expect("checked at open"),
            starts: cast(b, s.starts_at, s.keys + 1).expect("checked at open"),
            postings: cast(b, s.postings_at, s.postings).expect("checked at open"),
        }
    }

    /// Zero-copy views of the compact Stage-2 arrays (`res_starts`, `ca_q`, `res_tok`, `ss_frac`).
    pub fn stage2_arrays(&self) -> (&[u64], &[[i16; 3]], &[u8], &[[u16; 2]]) {
        let b = self.b();
        let h = &self.head;
        (
            cast(b, h.res_starts_at, h.models + 1).expect("checked at open"),
            cast(b, h.ca_q_at, h.total_residues).expect("checked at open"),
            cast(b, h.res_tok_at, h.total_residues).expect("checked at open"),
            cast(b, h.ss_frac_at, h.models).expect("checked at open"),
        )
    }

    /// The number of the first model of this file: 0, or the first model of a shard.
    pub fn first(&self) -> u32 {
        self.head.shard.as_ref().map_or(0, |s| s.first as u32)
    }

    /// Is this the head of an index in shards?
    pub fn is_head(&self) -> bool {
        !self.head.shards.is_empty()
    }

    /// Where model `m` lies in the database: byte offset and length of its record.
    pub fn span(&self, m: u32) -> Result<(u64, u64)> {
        let o: &[u64] =
            cast(self.b(), self.head.offsets_at, self.head.models + 1).expect("checked at open");
        let first = self.first();
        anyhow::ensure!(
            m >= first && u64::from(m - first) < self.head.models,
            "corrupt prefilter index (model {m} out of range)"
        );
        let idx = (m - first) as usize;
        let (a, z) = (o[idx], o[idx + 1]);
        let len = z
            .checked_sub(a)
            .context("corrupt prefilter index (record offsets)")?;
        Ok((a, len))
    }

    /// Structures (models) of the database the index was built on.
    pub fn models(&self) -> u32 {
        self.head.models as u32
    }

    pub fn name(&self, m: u32) -> &str {
        let first = self.first();
        if m < first || u64::from(m - first) >= self.head.models {
            return "?";
        }
        let st: &[u64] = cast(self.b(), self.head.name_starts_at, self.head.models + 1)
            .expect("checked at open");
        let idx = (m - first) as usize;
        let b = self.b();
        let (Some(a), Some(z)) = (
            self.head.names_at.checked_add(st[idx]),
            self.head.names_at.checked_add(st[idx + 1]),
        ) else {
            return "?";
        };
        if a > z {
            return "?";
        }
        b.get(a as usize..z as usize)
            .and_then(|x| std::str::from_utf8(x).ok())
            .unwrap_or("?")
    }

    /// Every array of the header lies inside the file (checked once, so that the accessors cannot fail).
    fn validate(&self) -> Result<()> {
        let b = self.b();
        let h = &self.head;
        // array bounds only: a scan of the arrays would read the whole index at every opening (the accessors and
        // the vote check every index they use)
        cast::<u32>(b, h.keys_at, h.keys)?;
        cast::<u32>(b, h.df_at, h.keys)?;
        if self.is_head() {
            // the head of an index in shards holds the keys only
            anyhow::ensure!(h.slices.is_empty(), "corrupt index head");
            return Ok(());
        }
        cast::<u64>(b, h.offsets_at, h.models + 1)?;
        let st = cast::<u64>(b, h.name_starts_at, h.models + 1)?;
        anyhow::ensure!(
            st.first() == Some(&0)
                && h.names_at
                    .checked_add(st.last().copied().unwrap_or(0))
                    .is_some_and(|e| e <= b.len() as u64),
            "truncated index"
        );
        let rst = cast::<u64>(b, h.res_starts_at, h.models + 1)?;
        anyhow::ensure!(
            rst.first() == Some(&0) && rst.last().copied().unwrap_or(0) == h.total_residues,
            "corrupt index residue starts"
        );
        cast::<[i16; 3]>(b, h.ca_q_at, h.total_residues)?;
        cast::<u8>(b, h.res_tok_at, h.total_residues)?;
        cast::<[u16; 2]>(b, h.ss_frac_at, h.models)?;
        let first = u64::from(self.first());
        let mut next = first;
        for s in &h.slices {
            anyhow::ensure!(
                s.model0 == next && s.models <= u64::from(cst::SLICE_MODELS),
                "corrupt index slices"
            );
            next = next.checked_add(s.models).context("corrupt index slices")?;
            cast::<u32>(b, s.keys_at, s.keys)?;
            let starts = cast::<u32>(b, s.starts_at, s.keys + 1)?;
            anyhow::ensure!(
                starts.first() == Some(&0)
                    && starts.last().map(|&x| u64::from(x)) == Some(s.postings),
                "corrupt index slice"
            );
            cast::<Posting>(b, s.postings_at, s.postings)?;
        }
        anyhow::ensure!(
            first.checked_add(h.models) == Some(next),
            "corrupt index slices"
        );
        Ok(())
    }

    /// Open the index of `db` and check it is current.
    pub fn open_for(db: &Path) -> Result<Index> {
        let p = index_path(db);
        let ix = Index::open(&p)?;
        ix.validate()
            .with_context(|| format!("{}: damaged prefilter index", p.display()))?;
        ix.check_db(db)?;
        anyhow::ensure!(
            !ix.is_head(),
            "{} is an index in {} shards (icarus index --shard-size), which `icarus prefilter` reads; this command \
             needs the index in one piece: icarus index {} --force",
            p.display(),
            ix.head.shards.len(),
            db.display()
        );
        Ok(ix)
    }
}

/// A small, fast hasher for the u32 keys (multiplicative).
#[derive(Default)]
struct KeyHasher(u64);

impl std::hash::Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    fn write_u32(&mut self, x: u32) {
        self.0 = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type KeyMap<V> = std::collections::HashMap<u32, V, std::hash::BuildHasherDefault<KeyHasher>>;

fn hash_light(l: &db::Light, p: &Params, fanout: u32, w: &mut HashWork) -> Result<Vec<cst::Hash>> {
    anyhow::ensure!(
        l.ca.len() <= cst::MAX_RESIDUES,
        "{}: {} residues, more than the prefilter handles ({})",
        l.name,
        l.ca.len(),
        cst::MAX_RESIDUES
    );
    let s3 = cst::sse3(l.ss.iter().map(|&c| c as char));
    let mut out = Vec::new();
    cst::hashes_with_seq(&l.ca, &s3, &l.seq, p, fanout as usize, &mut out, w);
    Ok(out)
}

/// What a build reports.
pub struct Built {
    pub head: Header,
    pub bytes: u64,
    /// Distinct keys met in the first pass (stored or not) and the peak memory of the process at its end (bytes).
    pub keys_met: u64,
    pub pass1_peak: u64,
}

fn pad8(w: &mut BufWriter<File>, at: &mut u64) -> Result<()> {
    while !(*at).is_multiple_of(8) {
        w.write_all(&[0])?;
        *at += 1;
    }
    Ok(())
}

fn put<T: Plain>(w: &mut BufWriter<File>, at: &mut u64, v: &[T]) -> Result<u64> {
    pad8(w, at)?;
    let start = *at;
    // SAFETY: `Plain` types have no padding: every byte is initialised
    let bytes =
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    w.write_all(bytes)?;
    *at += bytes.len() as u64;
    Ok(start)
}

/// What the first pass over a database gives every part of its index: the keys stored (held by at most
/// `max_postings` hashes in the whole database) with the number of models holding each, and where each shard's
/// first record lies.
pub struct Counted {
    pub dbid: DbId,
    pub max_postings: u64,
    pub hub_cap: Option<u64>,
    pub skeys: Vec<u32>,
    pub sdf: Vec<u32>,
    pub hashes: u64,
    /// Distinct keys met (stored or not).
    pub keys_met: u64,
    /// Byte offset of the record of every `step`-th model (`step`: the shard size; one piece: model 0 only), then
    /// the offset just after the last record.
    pub starts: Vec<u64>,
    /// Peak resident memory of the process at the end of the pass (bytes; 0 if unknown).
    pub peak: u64,
}

/// The peak resident memory of this process so far (bytes; 0 where `/proc` does not say).
pub fn peak_memory() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map_or(0, |kb| kb * 1024)
}

/// The chains of a database of complexes that are copies of another chain of their complex (they hold no hash of
/// their own: found through that chain); empty for any other database.
fn copies_of(db: &Path) -> Result<Vec<bool>> {
    Ok(if crate::complexdb::Table::path(db).exists() {
        crate::complexdb::Table::read(db)?.is_copy()
    } else {
        Vec::new()
    })
}

/// Pass 1: the keys of every model of `db` counted (in parallel, in buckets of keys), those held more than
/// `max_postings` times dropped. `step`: the shard size (the offsets of models 0, step, 2 step … are kept).
/// `tick(models)` reports progress.
pub fn count_keys(
    db: &Path,
    p: &Params,
    step: u64,
    tick: &(dyn Fn(u64) + Sync),
) -> Result<Counted> {
    let dbid = DbId::of(db)?;
    let n = dbid.count;
    let max_postings = list_cap(p, n);
    const BUCKETS: usize = 1 << 12;
    let bucket = |k: u32| (k.wrapping_mul(0x9E37_79B1) >> 20) as usize;
    let mut maps: Vec<KeyMap<(u32, u32)>> = (0..BUCKETS).map(|_| KeyMap::default()).collect();
    let mut hashes_total = 0u64;
    let copies = copies_of(db)?;
    let mut starts: Vec<u64> = Vec::new();
    let mut seen = 0usize;
    let end = db::scan_light(db, BATCH, |batch| {
        if crate::interrupt::requested() {
            return Err(crate::interrupt::Interrupted::new("interrupted: no index written").into());
        }
        let first = seen;
        seen += batch.len();
        for (z, l) in batch.iter().enumerate() {
            if ((first + z) as u64).is_multiple_of(step.max(1)) {
                starts.push(l.offset);
            }
        }
        // per model: its keys and how many hashes of the model hold each
        let per: Vec<Result<Vec<(u32, u32)>>> = batch
            .par_iter()
            .enumerate()
            .map_init(HashWork::default, |w, (z, l)| {
                let hs = if copies.get(first + z).copied().unwrap_or(false) {
                    Vec::new()
                } else {
                    hash_light(l, p, p.fanout, w)?
                };
                let mut k: Vec<u32> = hs.iter().map(|h| h.key).collect();
                k.sort_unstable();
                let mut runs = Vec::new();
                let mut a = 0;
                while a < k.len() {
                    let mut b = a;
                    while b < k.len() && k[b] == k[a] {
                        b += 1;
                    }
                    runs.push((k[a], (b - a) as u32));
                    a = b;
                }
                Ok(runs)
            })
            .collect();
        let mut buckets: Vec<Vec<(u32, u32)>> = vec![Vec::new(); BUCKETS];
        for r in per {
            for (k, c) in r? {
                hashes_total += u64::from(c);
                buckets[bucket(k)].push((k, c));
            }
        }
        maps.par_iter_mut()
            .zip(buckets.par_iter())
            .for_each(|(m, b)| {
                for &(k, c) in b {
                    let e = m.entry(k).or_insert((0, 0));
                    e.0 = e.0.saturating_add(c);
                    e.1 += 1;
                }
            });
        tick(batch.len() as u64);
        Ok(())
    })?;
    anyhow::ensure!(
        seen as u64 == n,
        "{}: changed while it was indexed",
        db.display()
    );
    starts.push(end);
    let keys_met = maps.iter().map(|m| m.len() as u64).sum();
    let peak = peak_memory();
    let mut stored: Vec<(u32, u32)> = maps
        .par_iter()
        .flat_map_iter(|m| {
            m.iter()
                .filter(|(_, &(posts, _))| u64::from(posts) <= max_postings)
                .map(|(&k, &(_, df))| (k, df))
        })
        .collect();
    drop(maps);
    stored.par_sort_unstable();
    let skeys: Vec<u32> = stored.iter().map(|x| x.0).collect();
    let sdf: Vec<u32> = stored.iter().map(|x| x.1).collect();
    Ok(Counted {
        dbid,
        max_postings,
        hub_cap: None,
        skeys,
        sdf,
        hashes: hashes_total,
        keys_met,
        starts,
        peak,
    })
}

impl Counted {
    /// What the first pass gave, read back from the head of an index in shards (to build its missing shards).
    pub fn of_head(ix: &Index) -> Counted {
        let h = &ix.head;
        let mut starts: Vec<u64> = h.shards.iter().map(|s| s.start).collect();
        starts.push(h.shards.last().map_or(0, |s| s.end));
        Counted {
            dbid: h.db.clone(),
            max_postings: h.max_postings,
            hub_cap: h.hub_cap,
            skeys: ix.keys().to_vec(),
            sdf: ix.df().to_vec(),
            hashes: h.hashes,
            keys_met: 0,
            starts,
            peak: 0,
        }
    }
}

/// What one file of an index holds.
#[derive(Clone, Copy)]
pub enum Part {
    /// The whole index in one file.
    Whole,
    /// The global part of an index in shards: the stored keys and their counts, and the list of the shards.
    Head,
    /// Shard `k` of an index in shards of `size` models.
    Shard { k: usize, size: u64 },
}

/// The shards of an index in shards of `size` models of a database of `n` models; `starts` as in `Counted`.
pub fn shard_metas(path: &Path, n: u64, size: u64, starts: &[u64]) -> Vec<ShardMeta> {
    let size = size.max(1);
    let count = n.div_ceil(size) as usize;
    (0..count)
        .map(|k| ShardMeta {
            index: k as u32 + 1,
            file: shard_name(path, k as u32 + 1),
            first: k as u64 * size,
            models: size.min(n - k as u64 * size),
            start: starts[k],
            end: starts[k + 1],
        })
        .collect()
}

/// Remove the shard files of an earlier index `path` (`X.icx.0001`, …): before a new index replaces it.
pub fn remove_shards(path: &Path) -> Result<()> {
    let (Some(dir), Some(name)) = (path.parent(), path.file_name()) else {
        return Ok(());
    };
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let prefix = format!("{}.", name.to_string_lossy());
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Ok(());
    };
    for e in rd.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if n.strip_prefix(&prefix)
            .is_some_and(|r| r.len() >= 4 && r.bytes().all(|c| c.is_ascii_digit()))
        {
            std::fs::remove_file(e.path())
                .with_context(|| format!("cannot remove {}", e.path().display()))?;
        }
    }
    Ok(())
}

/// The paths of the shards of the index `path` whose head is `h`, checked: an index file is input that may come
/// from elsewhere, so nothing in it decides where ICARUS reads or writes. Shard k's file must be exactly
/// `shard_name(path, k)` (in the folder of the head, never a path), the shards must follow each other (numbered from
/// 1, models from 0, of one size but the last, covering the `h.models` structures) and their byte ranges in the
/// database must follow each other inside it (`db_size`: its size in bytes). Anything else is refused.
pub fn shard_paths(path: &Path, h: &Header, db_size: u64) -> Result<Vec<PathBuf>> {
    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    let bad = |why: String| {
        anyhow::anyhow!(
            "{}: not a valid index in shards ({why}): rebuild it with `icarus index --force --shard-size N`",
            path.display()
        )
    };
    let size = h.shards.first().map_or(0, |s| s.models);
    anyhow::ensure!(size > 0, bad("no shard".into()));
    anyhow::ensure!(
        h.models.div_ceil(size) == h.shards.len() as u64,
        bad(format!(
            "{} shards of {size} for {} structures",
            h.shards.len(),
            h.models
        ))
    );
    let mut out = Vec::with_capacity(h.shards.len());
    let mut at = h.shards[0].start;
    for (k, s) in h.shards.iter().enumerate() {
        let want = shard_name(path, k as u32 + 1);
        anyhow::ensure!(
            s.file == want,
            bad(format!(
                "shard {} is named {:?}, not {want:?}",
                k + 1,
                s.file
            ))
        );
        let first = k as u64 * size;
        anyhow::ensure!(
            s.index == k as u32 + 1
                && s.first == first
                && s.models == size.min(h.models - first)
                && s.start == at
                && s.end >= s.start
                && s.end <= db_size,
            bad(format!("shard {} does not follow the one before", k + 1))
        );
        at = s.end;
        out.push(dir.join(want));
    }
    Ok(out)
}

/// The file name of shard `index` (from 1) of the index `path` (`X.icx` -> `X.icx.0001`).
pub fn shard_name(path: &Path, index: u32) -> String {
    format!(
        "{}.{index:04}",
        path.file_name()
            .map_or_else(String::new, |f| f.to_string_lossy().into_owned())
    )
}

/// Build the index of `db` into `out` (a temporary file the caller renames). `tick(models)` reports progress (two
/// passes: each model counted twice).
pub fn build(db: &Path, out: &Path, p: &Params, tick: &(dyn Fn(u64) + Sync)) -> Result<Built> {
    build_with_hub_cap(db, out, p, None, tick)
}

/// As [`build`], with an optional deterministic hub-subsampling cap `hub_cap`.
pub fn build_with_hub_cap(
    db: &Path,
    out: &Path,
    p: &Params,
    hub_cap: Option<u64>,
    tick: &(dyn Fn(u64) + Sync),
) -> Result<Built> {
    let t0 = Instant::now();
    let mut c = count_keys(db, p, u64::MAX, tick)?;
    c.hub_cap = hub_cap;
    write_part(db, out, p, &c, Part::Whole, Vec::new(), t0, tick)
}

/// Pass 2: one file of the index of `db` (`part`), into `out`. `shards`: the list of the shards (`Part::Head`).
#[allow(clippy::too_many_arguments)]
pub fn write_part(
    db: &Path,
    out: &Path,
    p: &Params,
    c: &Counted,
    part: Part,
    shards: Vec<ShardMeta>,
    t0: Instant,
    tick: &(dyn Fn(u64) + Sync),
) -> Result<Built> {
    let n = c.dbid.count;
    let (skeys, sdf) = (&c.skeys, &c.sdf);
    let copies = copies_of(db)?;
    let hashed = |ordinal: usize, l: &db::Light, w: &mut HashWork| -> Result<Vec<cst::Hash>> {
        if copies.get(ordinal).copied().unwrap_or(false) {
            Ok(Vec::new())
        } else {
            hash_light(l, p, p.fanout, w)
        }
    };
    // the models of this file: first, count, and where the first record lies
    let this = match part {
        Part::Whole => None,
        Part::Head => Some(None),
        Part::Shard { k, size } => {
            let all = shard_metas(out, n, size, &c.starts);
            let mut m = all.into_iter().nth(k).context("no such shard")?;
            m.file = String::new();
            Some(Some(m))
        }
    };
    let (first, count, start) = match &this {
        None => (0, n, c.starts[0]),
        Some(None) => (0, 0, 0),
        Some(Some(m)) => (m.first, m.models, m.start),
    };

    // postings of the stored keys, slice by slice, plus compact Stage-2 coordinates & tokens
    let file = File::create(out).with_context(|| format!("cannot create {}", out.display()))?;
    let mut w = BufWriter::with_capacity(1 << 22, file);
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&[0u8; 16])?;
    let mut at = 24u64;
    let mut slices: Vec<SliceMeta> = Vec::new();
    let mut buf: Vec<(u32, Posting)> = Vec::new();
    let mut model0 = first;
    let mut next = first;
    let mut offsets: Vec<u64> = Vec::with_capacity(count as usize + 1);
    let mut name_starts: Vec<u64> = Vec::with_capacity(count as usize + 1);
    let mut names: Vec<u8> = Vec::new();
    name_starts.push(0);
    let mut res_starts: Vec<u64> = Vec::with_capacity(count as usize + 1);
    res_starts.push(0);
    let mut ca_q: Vec<[i16; 3]> = Vec::new();
    let mut res_tok: Vec<u8> = Vec::new();
    let mut ss_frac: Vec<[u16; 2]> = Vec::with_capacity(count as usize);
    let mut postings_total = 0u64;
    let flush = |buf: &mut Vec<(u32, Posting)>,
                 model0: u64,
                 models: u64,
                 w: &mut BufWriter<File>,
                 at: &mut u64,
                 slices: &mut Vec<SliceMeta>|
     -> Result<()> {
        // by key; within a key the models stay in order (stable sort)
        buf.par_sort_by_key(|x| x.0);
        let mut keys: Vec<u32> = Vec::new();
        let mut starts: Vec<u32> = Vec::new();
        for (z, x) in buf.iter().enumerate() {
            if z == 0 || x.0 != buf[z - 1].0 {
                keys.push(x.0);
                starts.push(z as u32);
            }
        }
        starts.push(buf.len() as u32);
        let posts: Vec<Posting> = buf.iter().map(|x| x.1).collect();
        let keys_at = put(w, at, &keys)?;
        let starts_at = put(w, at, &starts)?;
        let postings_at = put(w, at, &posts)?;
        slices.push(SliceMeta {
            model0,
            models,
            keys: keys.len() as u64,
            postings: posts.len() as u64,
            keys_at,
            starts_at,
            postings_at,
        });
        buf.clear();
        Ok(())
    };
    let mut seen = first as usize;
    let end = if count == 0 {
        start
    } else {
        db::scan_light_from(db, start, count, BATCH, |batch| {
            if crate::interrupt::requested() {
                return Err(
                    crate::interrupt::Interrupted::new("interrupted: no index written").into(),
                );
            }
            // the hashes (none for a chain left out of the index) and SS shares of each model whose key is stored
            let first = seen;
            seen += batch.len();
            let hcap = c.hub_cap;
            let per: Vec<Result<(Vec<cst::Hash>, [u16; 2])>> = batch
                .par_iter()
                .enumerate()
                .map_init(HashWork::default, |hw, (z, l)| {
                    let ordinal = first + z;
                    let hs = hashed(ordinal, l, hw)?;
                    let kept = hs
                        .into_iter()
                        .filter(|h| {
                            let Ok(idx) = skeys.binary_search(&h.key) else {
                                return false;
                            };
                            keep_hub(ordinal as u64, u64::from(sdf[idx]), hcap)
                        })
                        .collect();
                    Ok((kept, verify::pack_ss_shares(&l.ca)))
                })
                .collect();
            for (l, item) in batch.iter().zip(per) {
                let (kept, ss_pair) = item?;
                if !buf.is_empty()
                    && ((next - model0) >= u64::from(cst::SLICE_MODELS)
                        || (buf.len() + kept.len()) as u64 > SLICE_POSTINGS)
                {
                    flush(
                        &mut buf,
                        model0,
                        next - model0,
                        &mut w,
                        &mut at,
                        &mut slices,
                    )?;
                    model0 = next;
                }
                let local = (next - model0) as u32;
                buf.extend(
                    kept.iter()
                        .map(|h| (h.key, Posting::from_anchor(local, h.i, h.j, p.offset_bin))),
                );
                postings_total += kept.len() as u64;
                offsets.push(l.offset);
                names.extend_from_slice(l.name.as_bytes());
                name_starts.push(names.len() as u64);
                let s3 = cst::sse3(l.ss.iter().map(|&c| c as char));
                verify::quantize_ca(&l.ca, &mut ca_q);
                for idx in 0..l.ca.len() {
                    let sb = l.seq.get(idx).copied().unwrap_or(b'X');
                    res_tok.push(verify::pack_tok(s3[idx], sb));
                }
                ss_frac.push(ss_pair);
                res_starts.push(ca_q.len() as u64);
                next += 1;
            }
            tick(batch.len() as u64);
            Ok(())
        })?
    };
    if this.is_none() || count > 0 {
        if next > model0 || slices.is_empty() {
            flush(
                &mut buf,
                model0,
                next - model0,
                &mut w,
                &mut at,
                &mut slices,
            )?;
        }
        anyhow::ensure!(
            next == first + count,
            "{}: changed while it was indexed",
            db.display()
        );
        offsets.push(end);
    }
    let total_residues = ca_q.len() as u64;
    // the keys and their counts: in the whole index and in the head of an index in shards
    let (hk, hd): (&[u32], &[u32]) = match part {
        Part::Shard { .. } => (&[], &[]),
        _ => (skeys, sdf),
    };
    let keys_at = put(&mut w, &mut at, hk)?;
    let df_at = put(&mut w, &mut at, hd)?;
    let offsets_at = put(&mut w, &mut at, &offsets)?;
    let name_starts_at = put(&mut w, &mut at, &name_starts)?;
    let names_at = put(&mut w, &mut at, &names)?;
    let res_starts_at = put(&mut w, &mut at, &res_starts)?;
    let ca_q_at = put(&mut w, &mut at, &ca_q)?;
    drop(ca_q);
    let res_tok_at = put(&mut w, &mut at, &res_tok)?;
    drop(res_tok);
    let ss_frac_at = put(&mut w, &mut at, &ss_frac)?;
    drop(ss_frac);
    let head = Header {
        version: VERSION,
        params: *p,
        models: match part {
            Part::Shard { .. } => count,
            _ => n,
        },
        max_postings: c.max_postings,
        hub_cap: c.hub_cap,
        db: c.dbid.clone(),
        hashes: c.hashes,
        postings: postings_total,
        keys: hk.len() as u64,
        keys_at,
        df_at,
        offsets_at,
        name_starts_at,
        names_at,
        total_residues,
        res_starts_at,
        ca_q_at,
        res_tok_at,
        ss_frac_at,
        slices,
        built: crate::human::datetime_now(),
        build_seconds: t0.elapsed().as_secs_f64(),
        shards,
        shard: this.flatten(),
    };
    pad8(&mut w, &mut at)?;
    let hat = at;
    let js = serde_json::to_vec(&head)?;
    w.write_all(&js)?;
    at += js.len() as u64;
    let mut f = w.into_inner().map_err(|e| e.into_error())?;
    f.seek(SeekFrom::Start(8))?;
    f.write_all(&hat.to_le_bytes())?;
    f.write_all(&(js.len() as u64).to_le_bytes())?;
    f.flush()?;
    anyhow::ensure!(
        DbId::of(db)? == c.dbid,
        "{}: changed while it was indexed",
        db.display()
    );
    Ok(Built {
        head,
        bytes: at,
        keys_met: c.keys_met,
        pass1_peak: c.peak,
    })
}
/// A query: its name, 1-letter amino-acid sequence, C-alpha atoms (single precision), and secondary structure letters.
pub struct QueryIn {
    pub name: String,
    pub seq: Vec<u8>,
    pub ca: Vec<[f32; 3]>,
    pub ss: Vec<u8>,
}

impl QueryIn {
    pub fn from_prepared(p: &crate::prep::Prepared) -> QueryIn {
        QueryIn {
            name: p.s.name.clone(),
            seq: p.s.seq.clone(),
            ca: p
                .s
                .ca
                .iter()
                .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
                .collect(),
            ss: p.ss.iter().map(|&c| c as u8).collect(),
        }
    }
}

/// What a search found and did.
pub struct Found {
    /// Per query, its best models (best first).
    pub hits: Vec<Vec<Cand>>,
    /// Postings read (the work of the vote).
    pub postings_read: u64,
    pub query_hashes: u64,
    pub seconds: f64,
}

/// The `k` best models of the index for each query. `tick(n)`: n more (query, slice) units done.
pub fn search(
    ix: &Index,
    queries: &[QueryIn],
    k: usize,
    tick: &(dyn Fn(u64) + Sync),
) -> Result<Found> {
    search_allowing(ix, queries, k, &[], tick)
}

/// As `search`, the models of query `i` taken among those `allow[i]` lets in (one entry a model of the
/// index; a query without an entry, or with None, takes any model).
pub fn search_allowing(
    ix: &Index,
    queries: &[QueryIn],
    k: usize,
    allow: &[Option<std::sync::Arc<[bool]>>],
    tick: &(dyn Fn(u64) + Sync),
) -> Result<Found> {
    search_inner(
        ix,
        queries,
        k,
        ix.head.params.query_fanout as usize,
        stage2_pool(k, ix.head.models as usize),
        true,
        allow,
        tick,
    )
}

/// Lean prefilter query for expansion lenders: uses half the query fan-out (at least `3`) and a
/// compact Stage-2 verification pool on databases above `4,096` models, and retains mapped index
/// pages across rounds when the index fits comfortably in RAM (`<= 2 GiB`).
pub fn search_lenders(ix: &Index, queries: &[QueryIn], k: usize) -> Result<Found> {
    let (fanout, pool) = lender_settings(
        ix.head.models as usize,
        ix.head.params.query_fanout as usize,
        k,
    );
    let drop_slices = ix.b().len() > (2 << 30);
    search_inner(ix, queries, k, fanout, pool, drop_slices, &[], &|_| ())
}

/// The query fan-out and Stage-2 pool of the lenders' search (`search_lenders`) on an index of `models` structures.
fn lender_settings(models: usize, query_fanout: usize, k: usize) -> (usize, Option<usize>) {
    let fanout = if models <= 4_096 {
        query_fanout
    } else {
        query_fanout.div_ceil(2).max(3)
    };
    let pool = if k == 0 || models == 0 {
        None
    } else if models <= 4_096 {
        stage2_pool(k, models)
    } else {
        let extra = (models / 600).clamp(160, 320);
        Some((k + (k / 2).min(180) + extra).min(models))
    };
    (fanout, pool)
}

/// The queries hashed (`fanout` hashes a residue) and looked up in the stored keys (`idf_of`), and their Stage-2
/// preparations.
fn prep_queries(
    idf_of: &(dyn Fn(u32) -> Option<f32> + Sync),
    p: &Params,
    queries: &[QueryIn],
    fanout: usize,
) -> Result<(Vec<Query>, Vec<QueryPrep>)> {
    let qdata: Vec<Result<(Query, QueryPrep)>> = queries
        .par_iter()
        .map_init(HashWork::default, |w, q| {
            anyhow::ensure!(
                q.ca.len() <= cst::MAX_RESIDUES,
                "{}: {} residues, more than the prefilter handles ({})",
                q.name,
                q.ca.len(),
                cst::MAX_RESIDUES
            );
            let s3 = cst::sse3(q.ss.iter().map(|&c| c as char));
            let mut hs = Vec::new();
            cst::hashes_with_seq(&q.ca, &s3, &q.seq, p, fanout, &mut hs, w);
            let query = Query::new(hs, idf_of);
            let prep = QueryPrep::new(&q.ca, &s3, &q.seq);
            Ok((query, prep))
        })
        .collect();
    let mut qs = Vec::with_capacity(queries.len());
    let mut qpreps = Vec::with_capacity(queries.len());
    for r in qdata {
        let (q, qp) = r?;
        qs.push(q);
        qpreps.push(qp);
    }
    Ok((qs, qpreps))
}

/// Stage 1 over the slices of one file of the index (the whole index, or a shard): each query's candidates go
/// into its `keep`. The list a query keeps does not depend on the order the slices are read in, nor on where
/// they end (`score_slice`). `drop_slices`: the system is asked to drop each slice from this process once read.
#[allow(clippy::too_many_arguments)]
fn stage1(
    ix: &Index,
    qs: &[Query],
    keep: &mut [TopK],
    m1: usize,
    allow_of: &(dyn Fn(usize) -> Option<std::sync::Arc<[bool]>> + Sync),
    drop_slices: bool,
    read: &AtomicU64,
    tick: &(dyn Fn(u64) + Sync),
) {
    let p = ix.head.params;
    let slices: Vec<Slice> = ix.head.slices.iter().map(|s| ix.slice(s)).collect();
    let threads = rayon::current_num_threads();
    let bin = p.offset_bin;
    let alpha = p.clutter_alpha;
    if qs.len() >= threads || slices.len() == 1 {
        // many queries: one slice at a time, the queries in parallel; the system is asked to read the slice ahead
        // in one pass (the queries read most of it) and to drop it from this process once done, so that the
        // process holds about one slice of the index whatever its size
        for (s, meta) in slices.iter().zip(&ix.head.slices) {
            let (at, len) = (
                meta.keys_at,
                meta.postings_at + meta.postings * (std::mem::size_of::<Posting>() as u64)
                    - meta.keys_at,
            );
            ix.map.advise(at, len, libc::MADV_WILLNEED);
            keep.par_iter_mut().zip(qs.par_iter()).for_each_init(
                ScoreWork::default,
                |w, (kk, q)| {
                    let before = w.hits;
                    cst::score_slice(q, s, bin, alpha, kk, w);
                    read.fetch_add(w.hits - before, Ordering::Relaxed);
                    tick(1);
                },
            );
            if drop_slices {
                ix.map.advise(at, len, libc::MADV_DONTNEED);
            }
        }
    } else {
        // few queries: the slices of each query in parallel
        for (i, (kk, q)) in keep.iter_mut().zip(qs).enumerate() {
            let parts: Vec<TopK> = slices
                .par_iter()
                .map_init(ScoreWork::default, |w, s| {
                    let mut t = TopK::allowing(m1, allow_of(i));
                    let before = w.hits;
                    cst::score_slice(q, s, bin, alpha, &mut t, w);
                    read.fetch_add(w.hits - before, Ordering::Relaxed);
                    tick(1);
                    t
                })
                .collect();
            for t in parts {
                kk.merge(t);
            }
        }
    }
}

/// The Stage-1 background of each query's pool (best first): the score at three quarters of it, at least 1.
fn stage2_backgrounds(hits: &[Vec<Cand>]) -> Vec<f32> {
    hits.iter()
        .map(|cands| {
            if cands.is_empty() {
                1.0
            } else {
                cands[cands.len() * 3 / 4].score.max(1.0)
            }
        })
        .collect()
}

/// Stage 2 of the candidates of the pools (best first, in Stage-1 order: a candidate's rank is its place) that one
/// file of the index holds: their scores replaced by the verified ones. A candidate's verified score depends on the
/// query, the candidate, its Stage-1 score and rank, and the pool's background `bg` only.
fn stage2(ix: &Index, hits: &mut [Vec<Cand>], bg: &[f32], qpreps: &[QueryPrep]) {
    let (first, models) = (ix.first(), ix.head.models as u32);
    let held = |m: u32| m >= first && m - first < models;
    let total_evals: usize = hits
        .iter()
        .map(|c| c.iter().filter(|x| held(x.model)).count())
        .sum();
    if total_evals >= (ix.head.models as usize) / 4 {
        let s2_end = ix.head.ss_frac_at + ix.head.models * 4;
        if s2_end > ix.head.res_starts_at {
            ix.map.advise(
                ix.head.res_starts_at,
                s2_end - ix.head.res_starts_at,
                libc::MADV_WILLNEED,
            );
        }
    }
    let (res_starts, ca_all, tok_all, ss_all) = ix.stage2_arrays();
    let one = |vw: &mut VerifyWork, qp: &QueryPrep, s1_bg: f32, rank: usize, c: &mut Cand| {
        if !held(c.model) {
            return;
        }
        let m = (c.model - first) as usize;
        let (a, z) = (res_starts[m] as usize, res_starts[m + 1] as usize);
        if a > z || z > ca_all.len() || z > tok_all.len() {
            c.score = 0.0;
            return;
        }
        c.score = verify::score_candidate(
            qp,
            &ca_all[a..z],
            &tok_all[a..z],
            ss_all[m],
            rank,
            c.score,
            s1_bg,
            c.peaks,
            c.n_peaks,
            vw,
        );
    };
    if hits.len() >= rayon::current_num_threads() {
        hits.par_iter_mut()
            .zip(qpreps.par_iter())
            .zip(bg.par_iter())
            .for_each_init(VerifyWork::default, |vw, ((cands, qp), &b)| {
                for (rank, c) in cands.iter_mut().enumerate() {
                    one(vw, qp, b, rank, c);
                }
            });
    } else {
        for ((cands, qp), &b) in hits.iter_mut().zip(qpreps).zip(bg) {
            cands
                .par_iter_mut()
                .enumerate()
                .for_each_init(VerifyWork::default, |vw, (rank, c)| one(vw, qp, b, rank, c));
        }
    }
}

/// After Stage 2: each pool by verified score (ties: the lower model), cut to `k` with the sequence
/// diversification (`diversify_core`: near-identical clones may fill only part of the first `k / 2`).
fn stage2_order<'a>(
    hits: &mut [Vec<Cand>],
    k: usize,
    queries: &[QueryIn],
    name_of: &(dyn Fn(u32) -> &'a str + Sync),
    tokens_of: &(dyn Fn(u32) -> &'a [u8] + Sync),
) {
    hits.par_iter_mut()
        .zip(queries.par_iter())
        .for_each(|(cands, q)| {
            diversify_core(cands, k, &q.name, name_of, tokens_of);
        });
}

#[allow(clippy::too_many_arguments)]
fn search_inner(
    ix: &Index,
    queries: &[QueryIn],
    k: usize,
    fanout: usize,
    pool: Option<usize>,
    drop_slices: bool,
    allow: &[Option<std::sync::Arc<[bool]>>],
    tick: &(dyn Fn(u64) + Sync),
) -> Result<Found> {
    let allow_of = |i: usize| allow.get(i).cloned().flatten();
    let t0 = Instant::now();
    let p = ix.head.params;
    let (qs, qpreps) = prep_queries(&|key| ix.idf_of(key), &p, queries, fanout)?;
    let query_hashes = qs.iter().map(|q| q.hashes as u64).sum();
    let read = AtomicU64::new(0);
    let m1 = pool.unwrap_or(k);
    let mut keep: Vec<TopK> = (0..qs.len())
        .map(|i| TopK::allowing(m1, allow_of(i)))
        .collect();
    stage1(ix, &qs, &mut keep, m1, &allow_of, drop_slices, &read, tick);
    let mut hits: Vec<Vec<Cand>> = keep.into_iter().map(TopK::into_sorted).collect();
    if pool.is_some() && k > 0 && !hits.is_empty() {
        let bg = stage2_backgrounds(&hits);
        stage2(ix, &mut hits, &bg, &qpreps);
        let (rs, _, tok, _) = ix.stage2_arrays();
        let first = ix.first();
        stage2_order(&mut hits, k, queries, &|m| ix.name(m), &|m| {
            if m < first || (m - first) as usize + 1 >= rs.len() {
                return &[];
            }
            let l = (m - first) as usize;
            let (a, z) = (rs[l] as usize, rs[l + 1] as usize);
            tok.get(a..z).unwrap_or(&[])
        });
    }
    Ok(Found {
        hits,
        postings_read: read.into_inner(),
        query_hashes,
        seconds: t0.elapsed().as_secs_f64(),
    })
}

/// An index in shards opened for searching: its head (the stored keys and their counts) and the paths of its
/// shards, opened one at a time.
pub struct Sharded {
    pub head: Index,
    pub files: Vec<PathBuf>,
    /// The shards opened to find records (`AnyIndex::span`, `residues`), each once.
    opened: Vec<std::sync::OnceLock<Index>>,
}

impl Sharded {
    /// Open the shard `k` and check it is the one the head names.
    pub fn shard(&self, k: usize) -> Result<Index> {
        let p = &self.files[k];
        let ix = Index::open(p)?;
        ix.validate()
            .with_context(|| format!("{}: damaged prefilter index shard", p.display()))?;
        let want = &self.head.head.shards[k];
        let got = ix.head.shard.as_ref();
        anyhow::ensure!(
            ix.head.db == self.head.head.db
                && got.is_some_and(|g| g.index == want.index
                    && g.first == want.first
                    && g.models == want.models
                    && g.start == want.start
                    && g.end == want.end)
                && ix.head.max_postings == self.head.head.max_postings,
            "{} is not shard {} of the index {} (built from another state of the database?): rebuild with \
             `icarus index --force`",
            p.display(),
            want.index,
            self.head.path.display()
        );
        Ok(ix)
    }
}

/// The index of `db` as it is on disk: in one piece or in shards (every shard present, checked).
pub enum AnyIndex {
    One(Index),
    Sharded(Sharded),
}

impl AnyIndex {
    pub fn open_for(db: &Path) -> Result<AnyIndex> {
        let p = index_path(db);
        let ix = Index::open(&p)?;
        ix.validate()
            .with_context(|| format!("{}: damaged prefilter index", p.display()))?;
        ix.check_db(db)?;
        if !ix.is_head() {
            return Ok(AnyIndex::One(ix));
        }
        let files = shard_paths(&p, &ix.head, ix.head.db.size)?;
        let missing: Vec<&PathBuf> = files.iter().filter(|f| !f.exists()).collect();
        anyhow::ensure!(
            missing.is_empty(),
            "the index {} is not complete: {} of its {} shards missing (first: {}); `icarus index {} --shard-size \
             {}` builds them",
            p.display(),
            missing.len(),
            files.len(),
            missing[0].display(),
            db.display(),
            ix.head.shards[0].models
        );
        let opened = files.iter().map(|_| std::sync::OnceLock::new()).collect();
        Ok(AnyIndex::Sharded(Sharded {
            head: ix,
            files,
            opened,
        }))
    }

    /// The file of the index that holds model `m` (one piece: the index; in shards: its shard, opened once).
    fn holder(&self, m: u32) -> Result<&Index> {
        match self {
            AnyIndex::One(ix) => Ok(ix),
            AnyIndex::Sharded(s) => {
                let size = s.head.head.shards.first().map_or(1, |x| x.models.max(1));
                let k = (u64::from(m) / size) as usize;
                anyhow::ensure!(k < s.files.len(), "structure {m}: not in the index");
                if let Some(ix) = s.opened[k].get() {
                    return Ok(ix);
                }
                let ix = s.shard(k)?;
                Ok(s.opened[k].get_or_init(|| ix))
            }
        }
    }

    /// Where structure `m` lies in the database (byte offset and length of its record), from the index: no reading
    /// of the database.
    pub fn span(&self, m: u32) -> Result<(u64, u64)> {
        anyhow::ensure!(
            u64::from(m) < self.head().models,
            "structure {m}: the database has {}",
            self.head().models
        );
        self.holder(m)?.span(m)
    }

    /// The residues of structure `m`, from the index.
    pub fn residues(&self, m: u32) -> Result<usize> {
        anyhow::ensure!(
            u64::from(m) < self.head().models,
            "structure {m}: the database has {}",
            self.head().models
        );
        let ix = self.holder(m)?;
        let (rs, _, _, _) = ix.stage2_arrays();
        let l = (m - ix.first()) as usize;
        Ok((rs[l + 1] - rs[l]) as usize)
    }

    /// The head (one piece: the whole index).
    pub fn head(&self) -> &Header {
        match self {
            AnyIndex::One(ix) => &ix.head,
            AnyIndex::Sharded(s) => &s.head.head,
        }
    }

    /// The `k` best models for each query, and their names. An index in shards is read one shard at a time
    /// (Stage 1 over every shard, then Stage 2 over every shard, then the names): the same lists as the index in
    /// one piece.
    pub fn search_named(
        &self,
        queries: &[QueryIn],
        k: usize,
        tick: &(dyn Fn(u64) + Sync),
    ) -> Result<(Found, Vec<Vec<String>>)> {
        let sx = match self {
            AnyIndex::One(ix) => {
                let f = search(ix, queries, k, tick)?;
                let names = f
                    .hits
                    .iter()
                    .map(|h| h.iter().map(|c| ix.name(c.model).to_string()).collect())
                    .collect();
                return Ok((f, names));
            }
            AnyIndex::Sharded(s) => s,
        };
        let models = sx.head.head.models as usize;
        let f = sx.search(
            queries,
            k,
            sx.head.head.params.query_fanout as usize,
            stage2_pool(k, models),
            tick,
        )?;
        let mut names: Vec<Vec<String>> = f
            .hits
            .iter()
            .map(|h| vec![String::new(); h.len()])
            .collect();
        for s in 0..sx.files.len() {
            let ix = sx.shard(s)?;
            let (first, models) = (ix.first(), ix.head.models as u32);
            for (h, nm) in f.hits.iter().zip(names.iter_mut()) {
                for (c, x) in h.iter().zip(nm.iter_mut()) {
                    if c.model >= first && c.model - first < models {
                        *x = ix.name(c.model).to_string();
                    }
                }
            }
        }
        Ok((f, names))
    }

    /// `search` (`prefilter::search`) of either form: the same lists.
    pub fn search(&self, queries: &[QueryIn], k: usize) -> Result<Found> {
        match self {
            AnyIndex::One(ix) => search(ix, queries, k, &|_| ()),
            AnyIndex::Sharded(sx) => sx.search(
                queries,
                k,
                sx.head.head.params.query_fanout as usize,
                stage2_pool(k, sx.head.head.models as usize),
                &|_| (),
            ),
        }
    }

    /// `search_lenders` of either form: the same lists.
    pub fn search_lenders(&self, queries: &[QueryIn], k: usize) -> Result<Found> {
        match self {
            AnyIndex::One(ix) => search_lenders(ix, queries, k),
            AnyIndex::Sharded(sx) => {
                let (fanout, pool) = lender_settings(
                    sx.head.head.models as usize,
                    sx.head.head.params.query_fanout as usize,
                    k,
                );
                sx.search(queries, k, fanout, pool, &|_| ())
            }
        }
    }

    /// The name of structure `m`, from the index.
    pub fn name(&self, m: u32) -> Result<&str> {
        Ok(self.holder(m)?.name(m))
    }

    /// The residue tokens of structure `m` (`res_tok` of the Stage-2 arrays), from the index.
    pub fn tokens(&self, m: u32) -> Result<&[u8]> {
        let ix = self.holder(m)?;
        let (rs, _, tok, _) = ix.stage2_arrays();
        let l = (m - ix.first()) as usize;
        Ok(&tok[rs[l] as usize..rs[l + 1] as usize])
    }
}

impl Sharded {
    /// The search of an index in shards (Stage 1 over every shard, then Stage 2 over every shard, one shard mapped
    /// at a time), with the fan-out and Stage-2 pool `search_inner` is given for the index in one piece: produces
    /// identical candidate lists.
    fn search(
        &self,
        queries: &[QueryIn],
        k: usize,
        fanout: usize,
        pool: Option<usize>,
        tick: &(dyn Fn(u64) + Sync),
    ) -> Result<Found> {
        let t0 = Instant::now();
        let head = &self.head;
        let p = head.head.params;
        let (qs, qpreps) = prep_queries(&|key| head.idf_of(key), &p, queries, fanout)?;
        let query_hashes = qs.iter().map(|q| q.hashes as u64).sum();
        let read = AtomicU64::new(0);
        let m1 = pool.unwrap_or(k);
        let mut keep: Vec<TopK> = (0..qs.len()).map(|_| TopK::new(m1)).collect();
        for s in 0..self.files.len() {
            let ix = self.shard(s)?;
            stage1(&ix, &qs, &mut keep, m1, &|_| None, true, &read, tick);
        }
        let mut hits: Vec<Vec<Cand>> = keep.into_iter().map(TopK::into_sorted).collect();
        if pool.is_some() && k > 0 && !hits.is_empty() {
            let bg = stage2_backgrounds(&hits);
            for s in 0..self.files.len() {
                let ix = self.shard(s)?;
                stage2(&ix, &mut hits, &bg, &qpreps);
            }
            // (the names and tokens of the candidates, for the diversification, from the shard that holds each:
            // the shards opened once, kept mapped while the pools are ordered; only their candidates' pages read)
            for s in 0..self.files.len() {
                if self.opened[s].get().is_none() {
                    let ix = self.shard(s)?;
                    let _ = self.opened[s].get_or_init(|| ix);
                }
            }
            let size = self.head.head.shards.first().map_or(1, |x| x.models.max(1));
            let held = |m: u32| {
                self.opened[(u64::from(m) / size) as usize]
                    .get()
                    .expect("every shard opened")
            };
            stage2_order(&mut hits, k, queries, &|m| held(m).name(m), &|m| {
                let ix = held(m);
                let (rs, _, tok, _) = ix.stage2_arrays();
                let l = (m - ix.first()) as usize;
                &tok[rs[l] as usize..rs[l + 1] as usize]
            });
        }
        Ok(Found {
            hits,
            postings_read: read.into_inner(),
            query_hashes,
            seconds: t0.elapsed().as_secs_f64(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cap of databases of several sizes: what a change of `MAX_LIST` is measured against.
    #[test]
    fn list_cap_of_the_web_databases() {
        let p = Params::default();
        assert_eq!(list_cap(&p, 1_512), 100);
        assert_eq!(list_cap(&p, 22_735), 568);
        assert_eq!(list_cap(&p, 546_223), 13_656);
        assert_eq!(list_cap(&p, 549_381), 13_735);
        assert_eq!(list_cap(&p, 549_400), 13_735);
    }

    #[test]
    fn index_path_replaces_the_extension() {
        assert_eq!(index_path(Path::new("a/b.icdb")), PathBuf::from("a/b.icx"));
        assert_eq!(index_path(Path::new("a/b")), PathBuf::from("a/b.icx"));
    }

    #[test]
    fn hub_subsampling_keeps_below_cap_and_bounds_above_cap() {
        // Without a cap, every model is kept.
        for ord in 0..500u64 {
            assert!(keep_hub(ord, 10_000, None));
        }
        // At or below cap, 100% of models are kept.
        for ord in 0..500u64 {
            assert!(keep_hub(ord, 100, Some(100)));
            assert!(keep_hub(ord, 50, Some(100)));
        }
        // Above cap, deterministic fraction ~ cap / df is kept (here 200 / 2,000 = 10%).
        let kept = (0..2_000u64)
            .filter(|&ord| keep_hub(ord, 2_000, Some(200)))
            .count();
        assert!(
            (160..=240).contains(&kept),
            "expected ~200 hubs kept of 2,000, got {kept}"
        );
        // Same global ordinal always gives the same decision (one-piece vs sharded parity).
        for ord in 0..100u64 {
            assert_eq!(
                keep_hub(ord, 2_000, Some(200)),
                keep_hub(ord, 2_000, Some(200))
            );
        }
    }

    #[test]
    fn stage2_diversification_rescues_distinct_hits_past_clones() {
        // 120 identical clones (models 0..120, including self at model 55) scored 0.95,
        // plus 25 distinct-sequence remote relatives (models 120..145) scored 0.45.
        let n_clones = 120usize;
        let n_remote = 25usize;
        let total = n_clones + n_remote;
        let mut res_starts = Vec::with_capacity(total + 1);
        let mut tok_all = Vec::new();
        let mut names = Vec::with_capacity(total);
        let mut cands = Vec::with_capacity(total);
        res_starts.push(0u64);
        let base_seq: Vec<u8> = (0..76).map(|i| ((i * 7 + 3) % 20) as u8).collect();
        for m in 0..total {
            if m < n_clones {
                tok_all.extend_from_slice(&base_seq);
                names.push(if m == 55 {
                    "1UBQ_A".to_string()
                } else {
                    format!("clone_{m}")
                });
                cands.push(Cand {
                    model: m as u32,
                    score: 0.95,
                    peaks: [(0, 0); 2],
                    n_peaks: 0,
                });
            } else {
                let r = m - n_clones;
                let seq: Vec<u8> = (0..76)
                    .map(|i| ((i * (r + 11) + r * 5 + 1) % 20) as u8)
                    .collect();
                tok_all.extend_from_slice(&seq);
                names.push(format!("remote_{r}"));
                cands.push(Cand {
                    model: m as u32,
                    score: 0.45,
                    peaks: [(0, 0); 2],
                    n_peaks: 0,
                });
            }
            res_starts.push(tok_all.len() as u64);
        }
        // Cap k = 80: without diversification, all 80 slots go to clones and 0 remotes survive.
        diversify_stage2_with(
            &mut cands,
            80,
            "1UBQ_A",
            |m| names[m as usize].as_str(),
            &res_starts,
            &tok_all,
        );
        assert_eq!(cands.len(), 80);
        // Exact self-hit is always retained even when its model index > MAX_CLONES_IN_DIVERSE_PREFIX.
        assert!(cands.iter().any(|c| c.model == 55), "self-hit must survive");
        // Kept candidates are sorted strictly by descending Stage-2 score.
        assert!(
            cands.windows(2).all(|w| w[0].score >= w[1].score),
            "diversified candidates must be ordered by descending score"
        );
        // Remote hits are rescued into the kept top-k set.
        let rescued = cands
            .iter()
            .filter(|c| (c.model as usize) >= n_clones)
            .count();
        assert!(
            rescued >= 20,
            "expected >= 20 remote hits rescued into top 80, got {rescued}"
        );
        // Remaining slots still retain high-scoring clones.
        let clones_kept = cands
            .iter()
            .filter(|c| (c.model as usize) < n_clones)
            .count();
        assert!(
            clones_kept >= 50,
            "expected >= 50 clones kept, got {clones_kept}"
        );
    }
}
