//! The records of a database verified against the hash its header holds, once for a state of the database, before
//! any command writes a file derived from it and kept for reuse (an index, the files and the tree of `cluster`, the
//! candidates of `prefilter -o`). One process verifies, the one that gets the claim `verify` in
//! `X.icdb.verify/`; it publishes the result as `X.icdb.verified` with its record (`made::publish`: the database's
//! identity, and its size and modification time, which an edit in place changes), which the others wait for and
//! read: N processes at 63 M structures do not each read the whole database. A database whose folder cannot be
//! written (a shared, read-only copy) is verified by the process itself, without a record.
//!
//! The record names the file's size, modification time, inode and change time: an edit in place, one that puts the
//! modification time back, or a copy put in its place (`cp -p`) all change one of them, and the database is
//! verified again. Out of scope: a change that keeps all four (it would need the clock set back or a file system
//! written behind the kernel's back). `search` itself does not verify (it reuses nothing across databases; it
//! trusts the header).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use crate::commands::search_parts::{self as parts, Taken};

fn side(db: &Path, ext: &str) -> PathBuf {
    let mut s = db.as_os_str().to_owned();
    s.push(ext);
    PathBuf::from(s)
}

/// What the verification of `db` as it is now is recorded under: its identity, and the file's size, modification
/// time, inode and change time (not the device number, which an NFS client numbers its own way: one verification
/// for every host that sees the file) (`ctime`, which no program can set back: an edit that puts the modification time
/// back, or a copy put in its place by `cp -p`, changes it).
fn made_of(db: &Path) -> Result<crate::made::Made> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(db).with_context(|| format!("cannot read {}", db.display()))?;
    let t = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    crate::made::Made::new(
        "icarus: the records of the database verified against its header",
        &[("database", db)],
        &format!(
            "{} bytes, modified {t}, inode {}, changed {}.{:09}",
            m.len(),
            m.ino(),
            m.ctime(),
            m.ctime_nsec()
        ),
    )
}

/// Whether `file`'s record says it is the verification `want` (no error: another record means "not verified").
fn recorded(file: &Path, want: &crate::made::Made) -> bool {
    let Ok(t) = std::fs::read_to_string(crate::made::path(file)) else {
        return false;
    };
    let Ok(old) = serde_json::from_str::<crate::made::Made>(&t) else {
        return false;
    };
    old.differences(want).is_empty()
        && std::fs::metadata(file).is_ok_and(|m| Some(m.len()) == old.bytes)
}

/// The records of `db` verified for its present state (see the module): at once when recorded, by this process when
/// it gets the claim, otherwise once the process that holds it has recorded it. An error when they disagree.
pub fn verified(db: &Path, what: &str, quiet: bool) -> Result<()> {
    let file = side(db, ".verified");
    let want = made_of(db)?;
    if recorded(&file, &want) {
        return Ok(());
    }
    let folder = db
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let writable = {
        let c = std::ffi::CString::new(folder.as_os_str().as_encoded_bytes()).unwrap_or_default();
        unsafe { libc::access(c.as_ptr(), libc::W_OK) == 0 }
    };
    if !writable {
        return verify_now(db, what, quiet);
    }
    let dir = side(db, ".verify");
    let mut said = false;
    loop {
        anyhow::ensure!(
            !crate::interrupt::requested(),
            "interrupted while waiting for the verification of {}",
            db.display()
        );
        if recorded(&file, &want) {
            return Ok(());
        }
        parts::make_parts_dir(&dir)?;
        let names = parts::listing(&dir)?.unwrap_or_default();
        match parts::try_claim(&dir, "verify", &names) {
            Ok(Taken::Mine(c)) => {
                #[cfg(test)]
                AFTER_CLAIM.with(|h| {
                    if let Some(f) = h.take() {
                        f(&dir)
                    }
                });
                if !recorded(&file, &want) {
                    verify_now(db, what, quiet)?;
                    // (this process could not show it was alive meanwhile, and another took the verification over:
                    // it stands aside, as a part's holder does, and waits for the other's record)
                    if c.lost() {
                        crate::human::status(
                            quiet,
                            what,
                            &format!(
                                "the verification of {}: {}; this process waits for that one's record",
                                db.display(),
                                c.lost_reason()
                            ),
                        );
                        drop(c);
                        continue;
                    }
                    let tmp = side(&file, &format!(".tmp.{}", parts::tag()));
                    std::fs::write(&tmp, "the hash of the records agrees with the header\n")
                        .with_context(|| format!("cannot write {}", tmp.display()))?;
                    crate::made::publish(&tmp, &file, &want, false)?;
                }
                let lost = c.lost();
                drop(c);
                if !lost {
                    let _ = std::fs::remove_dir_all(&dir);
                }
                return Ok(());
            }
            Ok(Taken::Held(h, pid)) => {
                if !said {
                    crate::human::status(
                        quiet,
                        what,
                        &format!(
                            "process {pid} on {h} verifies the records of {}: waiting for it",
                            db.display()
                        ),
                    );
                    said = true;
                }
                std::thread::sleep(Duration::from_secs(1));
            }
            // (the claim folder removed by the verifier, its record published meanwhile)
            Err(e) if parts::gone_error(&e) && recorded(&file, &want) => return Ok(()),
            Err(e) => return Err(e),
        }
    }
}

/// `db::verify`, said.
fn verify_now(db: &Path, what: &str, quiet: bool) -> Result<()> {
    let t = Instant::now();
    crate::db::verify(db)?;
    crate::human::status(
        quiet,
        what,
        &format!(
            "{}: the hash of its records agrees with its header (verified in {:.1} s)",
            db.display(),
            t.elapsed().as_secs_f64()
        ),
    );
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Tests: what happens once this process holds the claim `verify` (once): e.g. another takes it over.
    pub static AFTER_CLAIM: std::cell::Cell<Option<Box<dyn FnOnce(&Path)>>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// F32: a verifier whose claim was taken over while it verified stands aside and waits for the other's record,
    /// with no error.
    #[test]
    fn a_verifier_taken_over_waits_for_the_others_record() {
        let d = tempfile::tempdir().unwrap();
        let db = d.path().join("x.icdb");
        crate::db::write_db(&db, &[], None).unwrap();
        AFTER_CLAIM.with(|h| {
            let db = db.clone();
            h.set(Some(Box::new(move |dir: &Path| {
                // another process takes the claim over (the next generation, its heartbeat beating), then records
                // (a holder of this test alone: the processes found ended are remembered for the whole run of the
                // tests, and another test ends its own made-up holder)
                let c = dir.join("verify.claim1");
                std::fs::create_dir(&c).unwrap();
                std::fs::write(
                    c.join("owner"),
                    "elsewhere 4343 - - - dbcheck1 generation 1\n",
                )
                .unwrap();
                let hb = dir.join(".icarus-alive.elsewhere.4343.dbcheck1");
                let (dir, db) = (dir.to_path_buf(), db.clone());
                std::thread::spawn(move || {
                    for k in 0..6 {
                        let _ = std::fs::write(&hb, format!("{k}\n"));
                        std::thread::sleep(Duration::from_millis(500));
                    }
                    let file = side(&db, ".verified");
                    let tmp = side(&file, ".tmp.elsewhere");
                    std::fs::write(&tmp, "verified\n").unwrap();
                    crate::made::publish(&tmp, &file, &made_of(&db).unwrap(), false).unwrap();
                    let _ = std::fs::remove_dir_all(&dir);
                });
            })))
        });
        verified(&db, "test", true).unwrap();
        assert!(recorded(&side(&db, ".verified"), &made_of(&db).unwrap()));
    }

    /// The record names the file's inode and change time: a copy put in its place with the same dates is not taken
    /// as verified.
    #[test]
    fn a_copy_in_place_is_verified_again() {
        let d = tempfile::tempdir().unwrap();
        let db = d.path().join("x.icdb");
        crate::db::write_db(&db, &[], None).unwrap();
        verified(&db, "test", true).unwrap();
        let want = made_of(&db).unwrap();
        assert!(recorded(&side(&db, ".verified"), &want));
        let copy = d.path().join("copy.icdb");
        std::fs::copy(&db, &copy).unwrap();
        let t = std::fs::metadata(&db).unwrap().modified().unwrap();
        std::fs::File::options()
            .write(true)
            .open(&copy)
            .unwrap()
            .set_modified(t)
            .unwrap();
        std::fs::rename(&copy, &db).unwrap();
        assert!(!recorded(&side(&db, ".verified"), &made_of(&db).unwrap()));
        // B2: no device number in the record (it differs between the hosts that mount one NFS export)
        assert!(!made_of(&db).unwrap().settings.contains("device"));
    }
}
