//! Output safety: refuse to overwrite existing files unless forced, and write
//! every file under a temporary name renamed into place once complete.

use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Context, Result};

use crate::human;

/// Checks, before any heavy work, that no output exists (unless `force`), and
/// creates missing parent directories; returns the directories created so
/// that the caller can announce them.
pub fn check_outputs(paths: &[PathBuf], force: bool) -> Result<Vec<PathBuf>> {
    let mut seen = HashSet::new();
    for p in paths {
        anyhow::ensure!(
            seen.insert(identity(p)?),
            "multiple outputs resolve to {}",
            p.display()
        );
        anyhow::ensure!(!p.is_dir(), "output {} is a directory", p.display());
    }
    let existing: Vec<&PathBuf> = paths
        .iter()
        .filter(|p| p.symlink_metadata().is_ok())
        .collect();
    if !existing.is_empty() && !force {
        let n = existing.len();
        let (noun, verb) = if n == 1 {
            ("file", "exists")
        } else {
            ("files", "exist")
        };
        let mut msg = format!("{n} output {noun} already {verb}:");
        for p in &existing {
            msg.push_str(&format!(
                "\n  {}  (modified {})",
                p.display(),
                human::datetime(human::mtime(p))
            ));
        }
        msg.push_str("\nuse --force to overwrite, or choose another output");
        bail!(msg);
    }
    let mut created = Vec::new();
    for p in paths {
        if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            if !d.exists() {
                std::fs::create_dir_all(d)
                    .with_context(|| format!("cannot create directory {}", d.display()))?;
                created.push(d.to_path_buf());
            }
        }
    }
    Ok(created)
}

// Resolve existing symlinks as we walk, and collapse `..` even after a missing
// component. That component may be created by output-directory preflight.
fn identity(p: &Path) -> io::Result<PathBuf> {
    use std::path::Component;
    let mut resolved = PathBuf::new();
    for part in std::path::absolute(p)?.components() {
        match part {
            Component::ParentDir => {
                resolved.pop();
            }
            Component::CurDir => {}
            part => {
                resolved.push(part.as_os_str());
                if let Ok(real) = std::fs::canonicalize(&resolved) {
                    resolved = real;
                }
            }
        }
    }
    Ok(resolved)
}

/// Refuses an output that is also an input (including aliases and hard links).
pub fn check_distinct(outputs: &[PathBuf], inputs: &[&Path]) -> Result<()> {
    let names: HashSet<_> = inputs
        .iter()
        .map(|p| identity(p))
        .collect::<io::Result<_>>()?;
    #[cfg(unix)]
    let inodes: HashSet<_> = {
        use std::os::unix::fs::MetadataExt;
        inputs
            .iter()
            .filter_map(|p| std::fs::metadata(p).ok())
            .map(|m| (m.dev(), m.ino()))
            .collect()
    };
    for o in outputs {
        let mut same = names.contains(&identity(o)?);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            same |= std::fs::metadata(o).is_ok_and(|m| inodes.contains(&(m.dev(), m.ino())));
        }
        anyhow::ensure!(!same, "output {} is also an input", o.display());
    }
    Ok(())
}

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

fn temporary(dest: &Path) -> Result<(PathBuf, File)> {
    // (the temporaries of `dest` left by a writer that has ended, removed first: F41)
    crate::commands::search_parts::remove_dead_temporaries_of(dest);
    loop {
        let mut name = dest.as_os_str().to_owned();
        // (named for this process, `search_parts::tag`: machine, number and token, so that the next writer can tell
        // a dead process's file, `search_parts::remove_dead_temporaries`)
        name.push(format!(
            ".tmp.{}.{}",
            crate::commands::search_parts::tag(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        let path = PathBuf::from(name);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(f) => return Ok((path, f)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("cannot create {}", path.display())),
        }
    }
}

/// Atomically publish a file on the same filesystem. A hard link provides
/// no-clobber semantics, including when the destination appears after preflight.
/// Sync the directory before removing the source, preserving recoverability.
pub fn publish(src: &Path, dest: &Path, force: bool) -> io::Result<()> {
    if force {
        std::fs::rename(src, dest)?;
    } else {
        std::fs::hard_link(src, dest)?;
        sync_parent(dest)?;
        std::fs::remove_file(src)?;
    }
    sync_parent(dest)
}

/// Publish `src` as `dest` unless another process has published `dest` already (the same content, by a process
/// that computed the same file): then `src` is removed and `dest` left as it is. Never a rename over a file that
/// another process may have open (on NFS, its handle would then fail: `Stale file handle`). True when `src` became
/// `dest`.
pub fn publish_once(src: &Path, dest: &Path) -> io::Result<bool> {
    let what = format!("publishing {}", dest.display());
    // (a later try that finds `dest` there: ours if it is `src` itself, the first try's link made, its reply lost)
    let same_file = || {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(src)
            .ok()
            .zip(std::fs::metadata(dest).ok())
            .is_some_and(|(a, b)| a.dev() == b.dev() && a.ino() == b.ino())
    };
    match crate::retry::io_n(&what, |k| {
        match std::fs::hard_link(src, dest).and_then(|()| crate::retry::lost_reply()) {
            Err(e) if k > 0 && e.kind() == io::ErrorKind::AlreadyExists && same_file() => Ok(()),
            r => r,
        }
    }) {
        Ok(()) => {
            crate::retry::io(&what, || sync_parent(dest))?;
            crate::retry::io(&what, || std::fs::remove_file(src))?;
            Ok(true)
        }
        // (decided by the link's own answer, never by a look-up an NFS client may answer from its cache)
        Err(e) if crate::commands::search_parts::published_by_another(&e) => {
            let _ = std::fs::remove_file(src);
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

fn sync_parent(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    File::open(
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?
    .sync_all()?;
    Ok(())
}

/// A file written under a temporary name and renamed to its final name by
/// `commit`; dropped without commit, the temporary file is removed.
pub struct AtomicFile {
    dest: PathBuf,
    force: bool,
    tmp: PathBuf,
    w: Option<BufWriter<File>>,
}

impl AtomicFile {
    pub fn create(dest: &Path) -> Result<Self> {
        Self::create_with_force(dest, false)
    }

    pub fn create_with_force(dest: &Path, force: bool) -> Result<Self> {
        let (tmp, f) = temporary(dest)?;
        Ok(Self {
            dest: dest.to_path_buf(),
            force,
            tmp,
            w: Some(BufWriter::new(f)),
        })
    }

    /// Flush, sync and rename into place.
    pub fn commit(mut self) -> Result<()> {
        let w = self.w.take().expect("AtomicFile committed twice");
        let res = (|| -> io::Result<()> {
            let f = w.into_inner().map_err(|e| e.into_error())?;
            f.sync_all()?;
            publish(&self.tmp, &self.dest, self.force)
        })();
        if res.is_err() {
            let _ = std::fs::remove_file(&self.tmp);
        }
        res.with_context(|| format!("cannot write {}", self.dest.display()))
    }
}

impl Write for AtomicFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.w
            .as_mut()
            .expect("AtomicFile already committed")
            .write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.w
            .as_mut()
            .expect("AtomicFile already committed")
            .flush()
    }
}

impl Drop for AtomicFile {
    fn drop(&mut self) {
        if self.w.take().is_some() {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// Write `dest` atomically with `f`.
pub fn write_file_force(
    dest: &Path,
    force: bool,
    f: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> Result<()> {
    let mut a = AtomicFile::create_with_force(dest, force)?;
    f(&mut a).with_context(|| format!("cannot write {}", dest.display()))?;
    a.commit()
}

/// A temporary path (for writers that need a path, e.g. the database writer),
/// removed on drop unless moved into place with `persist`.
pub struct TempPath {
    path: PathBuf,
    keep: bool,
}

impl TempPath {
    pub fn new(dest: &Path) -> Result<Self> {
        let (path, _file) = temporary(dest)?;
        Ok(Self { path, keep: false })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn persist(mut self, dest: &Path, force: bool) -> Result<()> {
        File::open(&self.path)?.sync_all()?;
        publish(&self.path, dest, force)
            .with_context(|| format!("cannot write {}", dest.display()))?;
        self.keep = true;
        Ok(())
    }
}

impl Drop for TempPath {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn existing_outputs_are_refused_without_force() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("a.txt");
        std::fs::write(&p, "x").unwrap();
        let e = check_outputs(std::slice::from_ref(&p), false)
            .unwrap_err()
            .to_string();
        assert!(e.contains("1 output file already exists"), "{e}");
        assert!(e.contains("a.txt"), "{e}");
        assert!(e.contains("--force"), "{e}");
        assert!(check_outputs(&[p], true).is_ok());
    }

    #[test]
    fn missing_directories_are_created() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("x/y/a.txt");
        let created = check_outputs(&[p], false).unwrap();
        assert_eq!(created, vec![d.path().join("x/y")]);
        assert!(d.path().join("x/y").is_dir());
    }

    #[test]
    fn an_output_cannot_be_an_input() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("in.pdb");
        std::fs::write(&p, "x").unwrap();
        let e = check_distinct(std::slice::from_ref(&p), &[p.as_path()]).unwrap_err();
        assert!(e.to_string().contains("is also an input"));
        assert!(check_distinct(&[d.path().join("out")], &[p.as_path()]).is_ok());
    }

    #[test]
    fn atomic_file_appears_only_when_committed() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("f.txt");
        {
            let mut f = AtomicFile::create(&p).unwrap();
            writeln!(f, "draft").unwrap();
            // dropped without commit
        }
        assert!(!p.exists());
        assert_eq!(
            std::fs::read_dir(d.path()).unwrap().count(),
            0,
            "no temporary left"
        );
        write_file_force(&p, false, |w| writeln!(w, "final")).unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "final\n");
        assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 1);
    }

    #[test]
    fn temp_path_is_removed_unless_persisted() {
        let d = tempfile::tempdir().unwrap();
        let dest = d.path().join("db.icdb");
        let t = TempPath::new(&dest).unwrap();
        std::fs::write(t.path(), "x").unwrap();
        drop(t);
        assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 0);
        let t = TempPath::new(&dest).unwrap();
        std::fs::write(t.path(), "y").unwrap();
        t.persist(&dest, false).unwrap();
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), "y");
    }
}
