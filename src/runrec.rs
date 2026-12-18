//! Run record of a resumable `icarus search -o OUT` (`OUT.meta.json`): what
//! produced the output, how far the run went, and whether a new command is
//! the same run (same icarus version, settings, databases and pair list).

use std::fs::{File, TryLockError};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::{human, outfiles};

pub const SCHEMA: &str = "icarus-run/1";

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Running,
    Complete,
}

/// Database identity: canonical path, size, high-resolution modification time and count.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct DbPrint {
    pub path: String,
    pub size: u64,
    pub structures: u32,
    #[serde(default)]
    pub modified_ns: Option<u128>,
    /// The hash of a database's records, from its header (`prefilter::DbId`); None for one structure file.
    #[serde(default)]
    pub content_hash: Option<u64>,
}

/// A pair list, recognised by its size and the hash of its whole content (`file_print_whole`); a list read part
/// by part (`search --pairs-by-number --sort list --parts`) by its size alone here (`file_print_by_parts`); its
/// identity for the search is recorded once by the search (`OUT.parts/list.identity`).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct FilePrint {
    pub path: String,
    pub size: u64,
    pub fnv64: String,
}

/// `FilePrint::fnv64` of a list read part by part: its parts carry the hashes.
pub const HASHED_BY_PART: &str = "hashed by part";

/// Settings that change the output.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Settings {
    /// Shared-transform tolerance (prototype; 0 = off).
    #[serde(default)]
    pub shared_bodies: f64,
    pub min_rigid: f64,
    pub columns: String,
    /// Output mode (tsv, jsonl, m8).
    pub mode: String,
    /// Alignment mode (global, local, gloloc, locglo); records written before
    /// the modes existed are global.
    #[serde(default = "global_mode")]
    pub alignment_mode: String,
    /// Single-structure query: chain, and the pLDDT threshold applied to it
    /// (given, or that of the target database for an AlphaFold model).
    #[serde(default)]
    pub chain: Option<String>,
    #[serde(default)]
    pub min_plddt: Option<f32>,
    /// The prefilter (candidates kept a query), if any.
    #[serde(default)]
    pub prefilter: Option<String>,
    /// Structures the E-values count (`--db-size`, default the target
    /// database's).
    #[serde(default)]
    pub db_size: u64,
    /// `--max-evalue`, if any.
    #[serde(default)]
    pub max_evalue: Option<f64>,
    /// Two passes: the quick first pass and the log-odds from which pairs are
    /// aligned again as `icarus align` does (None: one pass, as for `--fast`,
    /// a list of pairs and `--single-pass`).
    #[serde(default)]
    pub light_pass: Option<String>,
    /// The part of a search split with `--parts` ("K/N"); None for a whole
    /// search (whether one process or the join of its parts wrote it).
    #[serde(default)]
    pub part: Option<String>,
    /// The tree whose column the rows get, if any.
    #[serde(default)]
    pub tree: Option<String>,
    /// Order of the rows (`--sort`: best, database).
    #[serde(default)]
    pub sort: String,
    /// `--reference`: which structure is held fixed (auto, 1 or 2).
    #[serde(default = "auto_reference")]
    pub reference: String,
    /// `--model` of a single-structure query (the model read from a multi-model file; None: the first).
    #[serde(default)]
    pub model: Option<usize>,
}

fn auto_reference() -> String {
    "auto".into()
}

fn global_mode() -> String {
    "global".into()
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RunRecord {
    pub schema: String,
    pub icarus_version: String,
    pub command: String,
    pub settings: Settings,
    pub query_db: DbPrint,
    pub target_db: DbPrint,
    /// None: all-vs-all.
    pub pairs: Option<FilePrint>,
    pub pairs_total: u64,
    pub pairs_done: u64,
    pub rows_written: u64,
    /// Bytes of `OUT.partial` covered by this record.
    pub bytes_written: u64,
    pub started: String,
    pub updated: String,
    pub finished: Option<String>,
    pub status: Status,
    /// Per-query candidate cap of this search level (None for --exhaustive and --pairs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_cap: Option<u64>,
    /// Number of queries that reached the candidate cap (counts are lower bounds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queries_capped: Option<u64>,
    /// Whether at least one query reached its candidate cap.
    #[serde(default)]
    pub cap_reached: bool,
}

/// A setting in a message: its value, or "none".
fn shown<T: std::fmt::Display>(v: &Option<T>) -> String {
    v.as_ref().map_or_else(|| "none".into(), T::to_string)
}

impl RunRecord {
    pub fn new(
        command: String,
        settings: Settings,
        query_db: DbPrint,
        target_db: DbPrint,
        pairs: Option<FilePrint>,
    ) -> Self {
        let now = human::datetime_now();
        Self {
            schema: SCHEMA.to_string(),
            icarus_version: env!("CARGO_PKG_VERSION").to_string(),
            command,
            settings,
            query_db,
            target_db,
            pairs,
            pairs_total: 0,
            pairs_done: 0,
            rows_written: 0,
            bytes_written: 0,
            started: now.clone(),
            updated: now,
            finished: None,
            status: Status::Running,
            candidate_cap: None,
            queries_capped: None,
            cap_reached: false,
        }
    }

    /// What differs between the run that wrote `self` and a new command
    /// described by `cur` (empty: the same run).
    pub fn differences(&self, cur: &RunRecord) -> Vec<String> {
        let mut d = Vec::new();
        if self.schema != SCHEMA {
            d.push(format!("unsupported run schema: {}", self.schema));
        }
        if self.icarus_version != cur.icarus_version {
            d.push(format!(
                "icarus version: {} → {}",
                self.icarus_version, cur.icarus_version
            ));
        }
        let (a, b) = (&self.settings, &cur.settings);
        if a.shared_bodies != b.shared_bodies {
            d.push(format!(
                "shared_bodies: {} → {}",
                a.shared_bodies, b.shared_bodies
            ));
        }
        if a.min_rigid != b.min_rigid {
            d.push(format!("min_rigid: {} → {}", a.min_rigid, b.min_rigid));
        }
        if a.sort != b.sort {
            d.push(format!("--sort: {} → {}", a.sort, b.sort));
        }
        if a.light_pass != b.light_pass {
            let say = |v: &Option<String>| {
                v.as_ref()
                    .map_or_else(|| "one".into(), |s| format!("two ({s})"))
            };
            d.push(format!(
                "passes per pair: {} → {}",
                say(&a.light_pass),
                say(&b.light_pass)
            ));
        }
        if a.columns != b.columns {
            d.push(format!("output columns: {} → {}", a.columns, b.columns));
        }
        if a.mode != b.mode {
            d.push(format!("output mode: {} → {}", a.mode, b.mode));
        }
        if a.alignment_mode != b.alignment_mode {
            d.push(format!(
                "--mode: {} → {}",
                a.alignment_mode, b.alignment_mode
            ));
        }
        if a.chain != b.chain {
            d.push(format!(
                "query chain: {} → {}",
                shown(&a.chain),
                shown(&b.chain)
            ));
        }
        if a.reference != b.reference {
            d.push(format!("--reference: {} → {}", a.reference, b.reference));
        }
        if a.model != b.model {
            d.push(format!(
                "query model: {} → {}",
                shown(&a.model),
                shown(&b.model)
            ));
        }
        if a.min_plddt != b.min_plddt {
            d.push(format!(
                "--min-plddt: {} → {}",
                shown(&a.min_plddt),
                shown(&b.min_plddt)
            ));
        }
        if a.prefilter != b.prefilter {
            d.push(format!(
                "prefilter: {} → {}",
                shown(&a.prefilter),
                shown(&b.prefilter)
            ));
        }
        // a record without E-values (0) wrote none: only the columns and the
        // filter, compared above and below, can differ
        if a.db_size != 0 && a.db_size != b.db_size {
            d.push(format!(
                "E-value database size (--db-size): {} → {}",
                a.db_size, b.db_size
            ));
        }
        if a.max_evalue != b.max_evalue {
            d.push(format!(
                "--max-evalue: {} → {}",
                shown(&a.max_evalue),
                shown(&b.max_evalue)
            ));
        }
        if a.part != b.part {
            d.push(format!("part: {} → {}", shown(&a.part), shown(&b.part)));
        }
        if a.tree != b.tree {
            d.push(format!(
                "column tree: {} → {}",
                shown(&a.tree),
                shown(&b.tree)
            ));
        }
        for (name, x, y) in [
            ("query database", &self.query_db, &cur.query_db),
            ("target database", &self.target_db, &cur.target_db),
        ] {
            if x != y || x.modified_ns.is_none() {
                d.push(format!(
                    "{name} changed (path, modification time, size, count or the hash of its records): {} structures, {} → {} structures, {}",
                    human::count(x.structures as u64),
                    human::bytes(x.size),
                    human::count(y.structures as u64),
                    human::bytes(y.size)
                ));
            }
        }
        match (&self.pairs, &cur.pairs) {
            (None, None) => {}
            (Some(x), Some(y)) if x.size == y.size && x.fnv64 == y.fnv64 => {}
            (Some(x), Some(y)) => d.push(format!(
                "pair list changed: {} → {}",
                human::bytes(x.size),
                human::bytes(y.size)
            )),
            (x, y) => d.push(format!(
                "pair list: {} → {}",
                x.as_ref().map_or("all-vs-all", |p| p.path.as_str()),
                y.as_ref().map_or("all-vs-all", |p| p.path.as_str())
            )),
        }
        d
    }

    /// `differences`, the databases and the pair list recognised by size,
    /// count and content only, not by path and modification time: the
    /// processes of a split search (`--parts`) may read copies of them.
    pub fn differences_by_content(&self, cur: &RunRecord) -> Vec<String> {
        let norm = |r: &RunRecord| {
            let mut r = r.clone();
            for d in [&mut r.query_db, &mut r.target_db] {
                d.path.clear();
                d.modified_ns = Some(0);
            }
            if let Some(p) = &mut r.pairs {
                p.path.clear();
            }
            r
        };
        norm(self).differences(&norm(cur))
    }

    pub fn load(path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        let r = serde_json::from_str(&text).with_context(|| {
            format!(
                "{} is not a valid run record (remove it, or use --force to start over)",
                path.display()
            )
        })?;
        Ok(Some(r))
    }

    /// Write atomically (temporary file, fsync, rename).
    /// Written whole under a name of this process, then renamed; tried again after a failure that may pass
    /// (`retry`).
    pub fn save(&self, path: &Path) -> Result<()> {
        crate::retry::write(&format!("the run record {}", path.display()), || {
            self.save_once(path)
        })
    }

    /// The same, once: for a caller that tries again itself (the checkpoints of the rows).
    pub fn save_once(&self, path: &Path) -> Result<()> {
        outfiles::write_file_force(path, true, |w| {
            serde_json::to_writer_pretty(&mut *w, self)?;
            writeln!(w)
        })
    }
}

fn with_suffix(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// `OUT.meta.json`: the run record of output `OUT`.
pub fn meta_path(out: &Path) -> PathBuf {
    with_suffix(out, ".meta.json")
}

/// `OUT.partial`: rows written so far by an unfinished run.
pub fn partial_path(out: &Path) -> PathBuf {
    with_suffix(out, ".partial")
}

/// FNV-1a 64-bit hash of a stream (stable across platforms and versions).
pub fn fnv64(mut r: impl Read) -> io::Result<u64> {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            return Ok(h);
        }
        for &b in &buf[..n] {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn absolute(p: &Path) -> String {
    std::fs::canonicalize(p)
        .unwrap_or_else(|_| p.to_path_buf())
        .display()
        .to_string()
}

pub fn db_print(path: &Path) -> Result<DbPrint> {
    let id = crate::prefilter::DbId::of(path)?;
    let mut p = print_of(path, id.count as u32)?;
    p.content_hash = Some(id.content_hash);
    Ok(p)
}

/// Identity of a single query structure file (counted as one structure).
pub fn structure_print(path: &Path) -> Result<DbPrint> {
    print_of(path, 1)
}

fn print_of(path: &Path, structures: u32) -> Result<DbPrint> {
    let m = std::fs::metadata(path).with_context(|| format!("cannot open {}", path.display()))?;
    Ok(DbPrint {
        path: absolute(path),
        size: m.len(),
        structures,
        modified_ns: Some(
            m.modified()?
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos(),
        ),
        content_hash: None,
    })
}

/// The print of a pair list hashed whole: for a process that reads the whole list anyway.
pub fn file_print_whole(path: &Path) -> Result<FilePrint> {
    let f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let size = f.metadata()?.len();
    let h =
        fnv64(io::BufReader::new(f)).with_context(|| format!("cannot read {}", path.display()))?;
    Ok(FilePrint {
        path: absolute(path),
        size,
        fnv64: format!("{h:016x}"),
    })
}

/// The print of a pair list read part by part: its size (each part records the hash of its own bytes).
pub fn file_print_by_parts(path: &Path) -> Result<FilePrint> {
    let size = std::fs::metadata(path)
        .with_context(|| format!("cannot read {}", path.display()))?
        .len();
    Ok(FilePrint {
        path: absolute(path),
        size,
        fnv64: HASHED_BY_PART.into(),
    })
}

/// Exclusive lock on a persistent `OUT.lock` inode. Never unlink a lock:
/// another process may already have opened it and be waiting for this writer.
#[derive(Debug)]
pub struct Lock {
    _file: File,
}

pub fn lock(out: &Path) -> Result<Lock> {
    let path = lock_path(out);
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let file = opts
        .open(&path)
        .with_context(|| format!("cannot open {}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(Lock { _file: file }),
        Err(TryLockError::WouldBlock) => bail!(
            "another icarus process is writing {} (lock file {})",
            out.display(),
            path.display()
        ),
        Err(TryLockError::Error(e)) => {
            // Some cluster filesystems (e.g. Lustre without `-o flock`, stateless NFS) reject flock
            // with ENOSYS / EOPNOTSUPP / ENOLCK. Warn once and proceed rather than aborting.
            let unsupported = matches!(
                e.raw_os_error(),
                Some(libc::ENOSYS | libc::EOPNOTSUPP | libc::ENOLCK)
            );
            if unsupported {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    eprintln!(
                        "warning: file locking is not supported on the filesystem holding {} ({e}); \
                         proceeding without an exclusive lock (do not run two processes on the same output)",
                        path.display()
                    );
                });
                Ok(Lock { _file: file })
            } else {
                Err(e).with_context(|| format!("cannot lock {}", path.display()))
            }
        }
    }
}

pub fn lock_path(out: &Path) -> PathBuf {
    with_suffix(out, ".lock")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn rec() -> RunRecord {
        RunRecord::new(
            "icarus search a b".into(),
            Settings {
                shared_bodies: 0.0,
                min_rigid: 0.0,
                columns: "query,target".into(),
                mode: "tsv".into(),
                alignment_mode: "global".into(),
                chain: None,
                min_plddt: None,
                prefilter: None,
                db_size: 4,
                max_evalue: None,
                light_pass: None,
                part: None,
                tree: None,
                sort: String::new(),
                reference: "auto".into(),
                model: None,
            },
            DbPrint {
                path: "/x/a.icdb".into(),
                size: 10,
                structures: 4,
                modified_ns: Some(123),
                content_hash: Some(7),
            },
            DbPrint {
                path: "/x/a.icdb".into(),
                size: 10,
                structures: 4,
                modified_ns: Some(123),
                content_hash: Some(7),
            },
            Some(FilePrint {
                path: "p.tsv".into(),
                size: 5,
                fnv64: "00".into(),
            }),
        )
    }

    #[test]
    fn a_list_is_printed_whole_or_by_its_parts() {
        let d = tempfile::tempdir().unwrap();
        let big = d.path().join("big");
        let mut v: Vec<u8> = (0..3_000_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&big, &v).unwrap();
        let p0 = file_print_whole(&big).unwrap();
        // any byte changes the whole print
        for at in [v.len() - 1, 11_755, 1_500] {
            v[at] ^= 0xff;
            std::fs::write(&big, &v).unwrap();
            assert_ne!(file_print_whole(&big).unwrap().fnv64, p0.fnv64, "byte {at}");
            v[at] ^= 0xff;
        }
        assert_eq!(file_print_by_parts(&big).unwrap().fnv64, HASHED_BY_PART);
    }

    #[test]
    fn fnv64_known_values() {
        assert_eq!(fnv64(&b""[..]).unwrap(), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv64(&b"a"[..]).unwrap(), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn the_same_run_has_no_difference() {
        assert!(rec().differences(&rec()).is_empty());
    }

    #[test]
    fn differences_name_what_changed() {
        let a = rec();
        let mut b = rec();
        b.settings.min_rigid = 0.3;
        b.pairs.as_mut().unwrap().fnv64 = "11".into();
        let d = a.differences(&b);
        assert_eq!(d.len(), 2, "{d:?}");
        assert!(d[0].contains("min_rigid: 0 → 0.3"), "{}", d[0]);
        assert!(d[1].contains("pair list"), "{}", d[1]);
    }

    /// `--reference` and `--model` change the rows: a run with another of either is another run.
    #[test]
    fn the_reference_and_the_model_are_settings() {
        let a = rec();
        let mut b = rec();
        b.settings.reference = "1".into();
        b.settings.model = Some(2);
        let d = a.differences(&b);
        assert!(
            d.iter().any(|x| x.contains("--reference: auto → 1")),
            "{d:?}"
        );
        assert!(
            d.iter().any(|x| x.contains("query model: none → 2")),
            "{d:?}"
        );
        // (a record written before them reads as the default)
        let mut v = serde_json::to_value(&a).unwrap();
        v["settings"].as_object_mut().unwrap().remove("reference");
        v["settings"].as_object_mut().unwrap().remove("model");
        let old: RunRecord = serde_json::from_value(v).unwrap();
        assert!(old.differences(&a).is_empty());
    }

    #[test]
    fn records_round_trip_and_bad_ones_are_reported() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("r.tsv.meta.json");
        assert!(RunRecord::load(&p).unwrap().is_none());
        let mut r = rec();
        r.pairs_done = 40_000;
        r.save(&p).unwrap();
        assert_eq!(RunRecord::load(&p).unwrap().unwrap().pairs_done, 40_000);
        std::fs::write(&p, "{").unwrap();
        let e = format!("{:#}", RunRecord::load(&p).unwrap_err());
        assert!(e.contains("--force"), "{e}");
    }

    #[test]
    fn a_second_lock_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let out = d.path().join("r.tsv");
        let l = lock(&out).unwrap();
        let e = lock(&out).unwrap_err().to_string();
        assert!(e.contains("another icarus process"), "{e}");
        drop(l);
        assert!(d.path().join("r.tsv.lock").exists());
        assert!(lock(&out).is_ok());
    }
}
