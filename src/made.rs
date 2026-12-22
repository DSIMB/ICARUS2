//! What made a file that a later run may reuse (`FILE.made`): the command, the program's version, the identity of each
//! input database (`prefilter::DbId`: size, count and the hash of its records, which the database holds in its
//! header; the identity the searches check), the settings that change the result, and the size of FILE in bytes. A
//! file is reused only when its record exists and matches the run asking for it, its size included; no record, or
//! another record, is an error that says what to do: such a file is never taken as done work, and never replaced in
//! silence. Out of scope: a file swapped by hand for another of the same size (no hash of large intermediate files).
//!
//! Who writes a record: only the process that makes FILE (the holder of its claim), and always before FILE is
//! published (`publish`), so that no process ever sees FILE without its record. A reader never removes or rewrites a
//! record: a record without its file means "not made yet", and the next maker writes its own over it.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::prefilter::DbId;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Made {
    /// The command and step, e.g. "icarus prefilter" or "icarus cluster: the first pair list".
    pub what: String,
    pub version: String,
    /// The input databases, named by their role ("query", "target", "database").
    pub inputs: Vec<(String, DbId)>,
    /// What changes the result, e.g. "-n 101".
    pub settings: String,
    /// The size of the file it describes, in bytes (set by `publish`).
    #[serde(default)]
    pub bytes: Option<u64>,
    /// The FNV-1a 64 hash of the file's content (`publish_hashed`; the tree only: a small file whose reuse ends a
    /// whole build), checked by `reusable` when the record has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<u64>,
}

impl Made {
    pub fn new(what: &str, inputs: &[(&str, &Path)], settings: &str) -> Result<Made> {
        Ok(Made {
            what: what.into(),
            version: env!("CARGO_PKG_VERSION").into(),
            inputs: inputs
                .iter()
                .map(|(r, p)| Ok(((*r).into(), DbId::of(p)?)))
                .collect::<Result<_>>()?,
            settings: settings.into(),
            bytes: None,
            content_hash: None,
        })
    }

    /// What differs between the run that made a file (`self`) and the run asking for it.
    pub fn differences(&self, want: &Made) -> Vec<String> {
        let mut d = Vec::new();
        if self.what != want.what {
            d.push(format!("made by {}, asked by {}", self.what, want.what));
        }
        if self.version != want.version {
            d.push(format!(
                "icarus {} then, {} now",
                self.version, want.version
            ));
        }
        if self.inputs != want.inputs {
            let say = |v: &[(String, DbId)]| {
                v.iter()
                    .map(|(r, i)| {
                        format!(
                            "{r} of {} structures, {} bytes, records {:016x}",
                            i.count, i.size, i.content_hash
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            d.push(format!(
                "other input databases (then: {}; now: {})",
                say(&self.inputs),
                say(&want.inputs)
            ));
        }
        if self.settings != want.settings {
            d.push(format!(
                "settings {} then, {} now",
                self.settings, want.settings
            ));
        }
        d
    }
}

/// `FILE.made`.
pub fn path(file: &Path) -> PathBuf {
    let mut s = file.as_os_str().to_owned();
    s.push(".made");
    PathBuf::from(s)
}

/// Whether `file` is there as the work `want` describes: false when it is not there (its record, if any, is left
/// alone: it may be that of a maker about to publish the file); true when its record matches, its size included; an
/// error when it is there with no record, another one, or another size (`hint`: what to do).
pub fn reusable(file: &Path, want: &Made, hint: &str) -> Result<bool> {
    let rec = path(file);
    let size = match std::fs::metadata(file) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e).with_context(|| format!("cannot read {}", file.display())),
    };
    let text = {
        let mut tries = 0u32;
        loop {
            match std::fs::read_to_string(&rec) {
                Ok(t) => break t,
                // If `publish(..., once=true)` won the atomic file rename a moment ago,
                // its `.made` record rename follows immediately; wait briefly before refusing.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && tries < 10 => {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => anyhow::bail!(
                    "{} is there, but nothing records what made it (no {}): it is not taken as done work, and not replaced; \
                     {hint}",
                    file.display(),
                    rec.display()
                ),
                Err(e) => return Err(e).with_context(|| format!("cannot read {}", rec.display())),
            }
        }
    };
    let old: Made = serde_json::from_str(&text).with_context(|| {
        format!(
            "{} is not a record of what made {}; {hint}",
            rec.display(),
            file.display()
        )
    })?;
    let d = old.differences(want);
    anyhow::ensure!(
        d.is_empty(),
        "{} was made by another run ({}): it is not taken as done work, and not replaced; {hint}",
        file.display(),
        d.join("; ")
    );
    if let Some(b) = old.bytes {
        anyhow::ensure!(
            b == size,
            "{} is not the file its record describes ({size} bytes, the record says {b}; {}): it is not taken as \
             done work, and not replaced; {hint}",
            file.display(),
            rec.display()
        );
    }
    if let Some(h) = old.content_hash {
        let now = crate::runrec::fnv64(
            std::fs::File::open(file).with_context(|| format!("cannot read {}", file.display()))?,
        )
        .with_context(|| format!("cannot read {}", file.display()))?;
        anyhow::ensure!(
            h == now,
            "{} is not the file its record describes (its content hashes to {now:016x}, the record says {h:016x}; \
             {}): it is not taken as done work, and not replaced; {hint}",
            file.display(),
            rec.display()
        );
    }
    Ok(true)
}

/// `publish`, with the hash of `tmp`'s content in the record (checked by `reusable`).
pub fn publish_hashed(tmp: &Path, file: &Path, made: &Made, once: bool) -> Result<bool> {
    let mut m = made.clone();
    m.content_hash = Some(
        crate::runrec::fnv64(
            std::fs::File::open(tmp).with_context(|| format!("cannot read {}", tmp.display()))?,
        )
        .with_context(|| format!("cannot read {}", tmp.display()))?,
    );
    publish(tmp, file, &m, once)
}

/// Publish `tmp` (complete) as `file`, made as `made` says: its record first (with `tmp`'s size; written whole under
/// a name of this process, then renamed), then `tmp` renamed to `file` (`once`: never over a `file` already there;
/// returns false when another process published it first). Called only by the process that makes `file`.
pub fn publish(tmp: &Path, file: &Path, made: &Made, once: bool) -> Result<bool> {
    let mut m = made.clone();
    m.bytes = Some(
        std::fs::metadata(tmp)
            .with_context(|| format!("cannot read {}", tmp.display()))?
            .len(),
    );
    let rec = path(file);
    if once {
        // Publish `file` atomically first so a losing racer never overwrites the winner's `.made` record.
        let rec_tmp = crate::outfiles::TempPath::new(&rec)?;
        crate::retry::write(&format!("the record {}", rec_tmp.path().display()), || {
            let mut f = std::fs::File::create(rec_tmp.path())?;
            serde_json::to_writer_pretty(&mut f, &m)?;
            writeln!(f)?;
            f.sync_all()?;
            Ok(())
        })
        .with_context(|| format!("cannot write {}", rec_tmp.path().display()))?;
        let won = crate::retry::write(&format!("publishing {}", file.display()), || {
            crate::outfiles::publish_once(tmp, file)
                .with_context(|| format!("cannot rename {} to {}", tmp.display(), file.display()))
        })?;
        if !won {
            return Ok(false);
        }
        crate::retry::write(&format!("the record {}", rec.display()), || {
            std::fs::rename(rec_tmp.path(), &rec).with_context(|| {
                format!(
                    "cannot rename {} to {}",
                    rec_tmp.path().display(),
                    rec.display()
                )
            })
        })?;
        std::mem::forget(rec_tmp);
        Ok(true)
    } else {
        crate::retry::write(&format!("the record {}", rec.display()), || {
            crate::outfiles::write_file_force(&rec, true, |w| {
                serde_json::to_writer_pretty(&mut *w, &m)?;
                writeln!(w)
            })
            .with_context(|| format!("cannot write {}", rec.display()))
        })?;
        // (a later try that finds `tmp` gone: a success only if FILE has the size recorded and its record is ours)
        let ours = std::fs::read(&rec).ok();
        let mine = |f: &Path| {
            std::fs::metadata(f).is_ok_and(|x| Some(x.len()) == m.bytes)
                && ours.is_some()
                && std::fs::read(&rec).ok() == ours
        };
        crate::retry::rename(&format!("publishing {}", file.display()), tmp, file, &mine)
            .with_context(|| format!("cannot rename {} to {}", tmp.display(), file.display()))?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db(d: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let p = d.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn a_file_is_reused_only_with_the_record_of_the_same_work() {
        let d = tempfile::tempdir().unwrap();
        // (DbId reads a database's count from its header: a real database)
        let a = d.path().join("a.icdb");
        let b = d.path().join("b.icdb");
        crate::db::write_db(&a, &[], None).unwrap();
        crate::db::write_db(&b, &[], None).unwrap();
        std::fs::write(&b, [std::fs::read(&b).unwrap(), vec![0u8; 7]].concat()).unwrap();
        let f = db(d.path(), "c.tsv", b"rows\n");
        let want = Made::new("icarus prefilter", &[("target", &a)], "-n 101").unwrap();
        // there, no record: refused
        assert!(reusable(&f, &want, "remove it")
            .unwrap_err()
            .to_string()
            .contains("nothing records"));
        std::fs::remove_file(&f).unwrap();
        let t = db(d.path(), "c.tsv.tmp", b"rows\n");
        assert!(publish(&t, &f, &want, true).unwrap());
        assert!(reusable(&f, &want, "x").unwrap());
        // other settings, another database: refused, and the file kept
        let n50 = Made::new("icarus prefilter", &[("target", &a)], "-n 50").unwrap();
        assert!(reusable(&f, &n50, "x")
            .unwrap_err()
            .to_string()
            .contains("settings -n 101 then, -n 50 now"));
        let other = Made::new("icarus prefilter", &[("target", &b)], "-n 101").unwrap();
        assert!(reusable(&f, &other, "x")
            .unwrap_err()
            .to_string()
            .contains("other input databases"));
        assert!(f.exists());
        // another size than the record's: refused
        std::fs::write(&f, b"rows\nmore\n").unwrap();
        assert!(reusable(&f, &want, "x")
            .unwrap_err()
            .to_string()
            .contains("not the file its record describes"));
        // published by a rename whose first try succeeded, its reply lost: the retry finds FILE with its record
        std::fs::remove_file(&f).unwrap();
        let t = db(d.path(), "c.tsv.tmp", b"rows\n");
        crate::retry::LOSE_REPLIES.with(|c| c.set(1));
        assert!(publish(&t, &f, &want, false).unwrap());
        assert!(reusable(&f, &want, "x").unwrap());
        // a record without its file: work to do again, and the record left alone (a maker may be about to publish)
        std::fs::remove_file(&f).unwrap();
        assert!(!reusable(&f, &want, "x").unwrap());
        assert!(path(&f).exists());
    }
}
