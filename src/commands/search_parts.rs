//! `icarus search --parts N`: one search shared by several processes, on one machine or many
//! (e.g. one per GPU of every node of a cluster job), through files only, so that any shared
//! file system will do (NFS, Lustre) and no process needs to know of the others.
//!
//! The pairs (in the order of one process) are cut into N contiguous parts of about equal work
//! (`part_ranges`). Each part is a resumable run of its own, `OUT.parts/K-of-N.EXT` with its run
//! record. A process takes a part by creating its claim, a directory (atomic on every file
//! system), keeps the claim alive with a heartbeat file while it works (a counter written into it
//! every `BEAT`), and takes no part that another live process holds. A claim whose heartbeat
//! stopped (the process died: the counter, as this process reads it, has not changed for `STALE`
//! by this process's own clock; no file time and no other machine's clock is read) is taken over
//! by creating the claim of the next generation, which only one process can do; the part then
//! resumes from its last checkpoint, and the process that lost the claim (one that hung for
//! longer than `STALE`) stops before writing again. When every part is complete, one process
//! writes OUT from them, in order: the same file one process writes, rows in the same order.
//!
//! A process goes over the parts in passes, each with one listing of the folder (not a look-up
//! per part, and on NFS the read that shows what other machines wrote): it takes the first part
//! it can, aligns it, and starts a new pass; with no part left to take, it looks again every
//! second. The process that completes the last part sees every part complete at its next pass
//! and joins at once; the join writes OUT, then removes OUT.parts, and a process that then finds
//! parts missing finds OUT written and stops (it never takes a part again).

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

use anyhow::{bail, Context, Result};

use crate::runrec::{self, RunRecord, Status};

/// A process (an incarnation of it, `incarnation`) whose heartbeat a reader has seen unchanged for this long, by
/// the reader's own clock, is dead for that reader: all its claims are free.
pub const STALE: Duration = Duration::from_secs(600);
/// The heartbeat of this process is rewritten this often.
const BEAT: Duration = Duration::from_secs(30);
/// A process whose last successful beat is older than this, by its own boot clock (which runs on while the process
/// is stopped, and while the machine sleeps), gives its incarnation up before any reader can judge it dead: half of
/// `STALE`, so that a reader whose clock runs up to twice as slow as this process's still judges it later.
const RENOUNCE: Duration = Duration::from_secs(STALE.as_secs() / 2);

/// `OUT.parts`: the parts of a search split with `--parts`.
pub fn parts_dir(out: &Path) -> PathBuf {
    let mut s = out.as_os_str().to_owned();
    s.push(".parts");
    PathBuf::from(s)
}

/// Create `OUT.parts`, or check the one there: a directory (not a symbolic link) of this user,
/// since the processes write and remove files in it.
pub fn make_parts_dir(dir: &Path) -> Result<()> {
    match std::fs::symlink_metadata(dir) {
        Ok(m) => {
            anyhow::ensure!(
                m.file_type().is_dir(),
                "{} is not a directory (a symbolic link or a file): remove it",
                dir.display()
            );
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                let me = unsafe { libc::geteuid() };
                anyhow::ensure!(
                    m.uid() == me,
                    "{} belongs to another user: remove it or choose another -o",
                    dir.display()
                );
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => match std::fs::create_dir(dir) {
            Ok(()) => Ok(()),
            // another process of the search created it at the same moment: check that one
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => make_parts_dir(dir),
            Err(e) => Err(e).with_context(|| format!("cannot create {}", dir.display())),
        },
        Err(e) => Err(e).with_context(|| format!("cannot read {}", dir.display())),
    }
}

/// A new file at `path` (never an existing file or link: O_EXCL), with `data`.
pub fn create_new(path: &Path, data: &[u8]) -> std::io::Result<std::fs::File> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    f.write_all(data)?;
    Ok(f)
}

/// `K-of-N`, K with as many digits as N.
pub fn part_stem(k: usize, n: usize) -> String {
    let w = n.to_string().len();
    format!("{k:0w$}-of-{n}")
}

/// The folder of part K once complete: `OUT.parts/K-of-N.done` (published whole, `publish_part`).
pub fn done_dir(out: &Path, k: usize, n: usize) -> PathBuf {
    parts_dir(out).join(format!("{}.done", part_stem(k, n)))
}

/// The name of a part's file in its folder: `part.EXT` (EXT that of OUT).
fn part_file_name(out: &Path) -> String {
    let ext = out
        .extension()
        .map_or(String::new(), |e| format!(".{}", e.to_string_lossy()));
    format!("part{ext}")
}

/// The output of part K once complete: `OUT.parts/K-of-N.done/part.EXT` (its run record beside it).
pub fn part_path(out: &Path, k: usize, n: usize) -> PathBuf {
    done_dir(out, k, n).join(part_file_name(out))
}

/// The folder where the holder of generation `g` of part K's claim writes it: `OUT.parts/K-of-N.g<G>.<process>`, its
/// own (no other process writes there), and the part's file in it.
pub fn attempt_path(out: &Path, k: usize, n: usize, g: u32) -> (PathBuf, PathBuf) {
    let d = parts_dir(out).join(format!("{}.g{g}.{}", part_stem(k, n), tag()));
    let f = d.join(part_file_name(out));
    (d, f)
}

/// The folders other processes wrote part K in (`attempt_path`), from the listing `names`.
pub fn other_attempts(
    out: &Path,
    k: usize,
    n: usize,
    names: &HashSet<String>,
) -> Vec<(PathBuf, PathBuf)> {
    let stem = format!("{}.g", part_stem(k, n));
    let mine = format!(".{}", tag());
    let mut v: Vec<(PathBuf, PathBuf)> = names
        .iter()
        .filter(|x| x.starts_with(&stem) && !x.ends_with(&mine) && !x.contains(".claim"))
        .map(|x| {
            let d = parts_dir(out).join(x);
            let f = d.join(part_file_name(out));
            (d, f)
        })
        .collect();
    v.sort();
    v
}

/// Publish the folder `attempt` (a part complete in it) as the part's `done` folder: a rename, which fails when that
/// folder is there already (another process completed the part: its folder is kept, this one removed). Never a
/// file replaced under a reader. True when this folder became the part.
pub fn publish_part(attempt: &Path, done: &Path) -> Result<bool> {
    // (decided by the rename's own answer: an NFS client may answer a look-up of `done` from its cache)
    // (what this process wrote: its files by name and size, and the bytes of its records; for a later try that finds
    // the attempt gone and `done` there, the first try's rename made, its reply lost)
    let wrote = folder_print(attempt);
    let mine = |d: &Path| wrote.is_some() && folder_print(d) == wrote;
    match crate::retry::rename(
        &format!("publishing {}", done.display()),
        attempt,
        done,
        &mine,
    ) {
        Ok(()) => Ok(true),
        Err(e) if published_by_another(&e) => {
            let _ = std::fs::remove_dir_all(attempt);
            Ok(false)
        }
        Err(e) => Err(e)
            .with_context(|| format!("cannot rename {} to {}", attempt.display(), done.display())),
    }
}

/// A folder's files by name and size, with the bytes of its records (`.meta.json`, `.made`): what a part's attempt
/// holds, to know it again under the name it was published at.
fn folder_print(d: &Path) -> Option<Vec<(String, u64, Vec<u8>)>> {
    let mut v = Vec::new();
    for e in std::fs::read_dir(d).ok()? {
        let e = e.ok()?;
        let n = e.file_name().to_string_lossy().into_owned();
        let len = e.metadata().ok()?.len();
        let rec = if n.ends_with(".meta.json") || n.ends_with(".made") {
            std::fs::read(e.path()).ok()?
        } else {
            Vec::new()
        };
        v.push((n, len, rec));
    }
    v.sort();
    Some(v)
}

/// A rename (or link) refused because its destination is there: another process published it.
pub fn published_by_another(e: &std::io::Error) -> bool {
    e.kind() == std::io::ErrorKind::AlreadyExists
        || matches!(e.raw_os_error(), Some(libc::EEXIST) | Some(libc::ENOTEMPTY))
}

/// The number of parts the files of `dir` were split in, if any part file is there.
pub fn split_of(dir: &Path) -> Result<Option<usize>> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Ok(None);
    };
    let mut found: Option<usize> = None;
    for e in rd {
        let name = e?.file_name().to_string_lossy().into_owned();
        let Some((k, rest)) = name.split_once("-of-") else {
            continue;
        };
        let m: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if k.chars().all(|c| c.is_ascii_digit()) && !m.is_empty() {
            let m: usize = m.parse()?;
            match found {
                Some(f) if f != m => bail!(
                    "{} holds parts of two splits ({f} and {m} parts); remove it to start over",
                    dir.display()
                ),
                _ => found = Some(m),
            }
        }
    }
    Ok(found)
}

/// Estimated time of a pair, in arbitrary units, from the lengths: fitted on the time of every
/// pair of 12,000 SCOPe40 pairs (q20 x t600, two passes and one; r2 0.57 and 0.82; the slowest of
/// 16 parts then 1.2 times the average, against 2.1 when the parts have as many pairs).
fn pair_cost(m: usize, n: usize) -> f64 {
    let (m, n) = (m as f64, n as f64);
    10.0 + 0.05 * (m + n) + 0.0005 * m * n
}

/// `list` cut into `n` contiguous ranges of about equal estimated work (`pair_cost`); a range is
/// empty only when there are fewer pairs than parts.
/// `qlen(i)`, `tlen(j)`: the residues of query i and target j.
pub fn part_ranges(
    list: &[(u32, u32)],
    qlen: &dyn Fn(u32) -> usize,
    tlen: &dyn Fn(u32) -> usize,
    n: usize,
) -> Vec<Range<usize>> {
    let cost: Vec<f64> = list
        .iter()
        .map(|&(i, j)| pair_cost(qlen(i), tlen(j)))
        .collect();
    let total: f64 = cost.iter().sum();
    let mut out = Vec::with_capacity(n);
    let (mut start, mut acc, mut at) = (0usize, 0.0f64, 0usize);
    for k in 1..=n {
        let goal = total * k as f64 / n as f64;
        while at < list.len() && (k == n || acc + cost[at] / 2.0 <= goal) {
            acc += cost[at];
            at += 1;
        }
        out.push(start..at);
        start = at;
    }
    out
}

/// The record of a complete part (its output written whole), else None.
pub fn complete_record(po: &Path) -> Result<Option<RunRecord>> {
    let Some(r) = RunRecord::load(&runrec::meta_path(po))? else {
        return Ok(None);
    };
    let whole = std::fs::metadata(po).is_ok_and(|m| m.len() == r.bytes_written);
    Ok((r.status == Status::Complete && r.pairs_done == r.pairs_total && whole).then_some(r))
}

/// The names in `dir`, read once a pass; None when `dir` is gone (removed by the join). Opening
/// the folder also makes an NFS client look again at what other machines wrote there.
pub fn listing(dir: &Path) -> Result<Option<HashSet<String>>> {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("cannot read {}", dir.display())),
    };
    let mut names = HashSet::new();
    for e in rd {
        let e = e.with_context(|| format!("cannot read {}", dir.display()))?;
        names.insert(e.file_name().to_string_lossy().into_owned());
    }
    Ok(Some(names))
}

/// The number of the incarnation this process is in (the incarnations it gave up so far), changed only under the
/// lock of `life()` together with the incarnation itself: a claim records the number it was made under
/// (`Claim::given_up`, read once a pair by the work in hand). Never read on its own as a snapshot to compare with
/// later: the claim is the one record of the incarnation it belongs to.
static INC_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The work of a split command is over: `done()` (its OUT published) says so; and when the parts' folder `dir` is
/// gone while `done()` does not say so yet (this machine's NFS client may show the removal before the new file), up
/// to 30 s of looks again. Asked wherever a parts folder may vanish under a process: a missing listing, a claim or a
/// folder that cannot be made, a publication that fails.
pub fn work_ended(dir: &Path, done: &dyn Fn() -> bool) -> bool {
    work_ended_within(dir, done, Duration::from_secs(30))
}

fn work_ended_within(dir: &Path, done: &dyn Fn() -> bool, wait: Duration) -> bool {
    if done() || outer_ended() {
        return true;
    }
    if dir.exists() {
        return false;
    }
    let parent = dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let t0 = Instant::now();
    while t0.elapsed() < wait {
        std::thread::sleep(Duration::from_millis(50).min(wait));
        let _ = std::fs::File::open(parent);
        if done() || outer_ended() {
            return true;
        }
    }
    false
}

/// The end of the work this process takes part in, when a split search or prefilter is a step of it (the tree of
/// `icarus cluster`): set once by that command; `outer_ended` asks it. A step whose files are gone (removed by
/// `--remove-build-files` once the tree is written) has then ended with the work, whatever its own output.
type OuterEnd = Box<dyn Fn() -> bool + Send + Sync>;
static OUTER_END: Mutex<Option<OuterEnd>> = Mutex::new(None);

pub fn set_outer_end(f: OuterEnd) {
    *OUTER_END.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
}

/// The work this process's step belongs to has ended (`set_outer_end`); false when none is set.
pub fn outer_ended() -> bool {
    OUTER_END
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|f| f())
}

/// Whether the error `e` is one the end of the work explains: of the kind a removed parts folder gives (a part, a
/// claim, a file or the folder itself no longer there: "no such file", a stale NFS handle) AND the work has ended,
/// its output published and complete by its record (`done`, through `work_ended`). Any other error stands: it is
/// never dropped because the work happens to have ended.
pub fn end_explains(e: &anyhow::Error, dir: &Path, done: &dyn Fn() -> bool) -> bool {
    gone_error(e) && work_ended(dir, done)
}

/// An error of the kind a removed file or folder gives: "no such file", a stale NFS handle.
pub fn gone_error(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        c.downcast_ref::<std::io::Error>().is_some_and(|io| {
            io.kind() == std::io::ErrorKind::NotFound
                || matches!(io.raw_os_error(), Some(libc::ENOENT) | Some(libc::ESTALE))
        })
    })
}

/// OUT is written: the join is over (it writes OUT, then removes the parts). OUT's folder is
/// opened first, so that an NFS client looks again at what other machines wrote there.
pub fn joined(out: &Path) -> bool {
    let folder = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let _ = std::fs::File::open(folder);
    // (and the file itself opened: an NFS client checks its attributes again at an open, not at a look-up)
    let _ = std::fs::File::open(out);
    complete_record(out).is_ok_and(|r| r.is_some())
}

/// This machine's name.
pub fn host() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|s| s.trim().to_string())
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            #[cfg(unix)]
            {
                let mut buf = [0 as libc::c_char; 256];
                let rc = unsafe { libc::gethostname(buf.as_mut_ptr(), buf.len() - 1) };
                if rc == 0 {
                    let s = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }
                        .to_string_lossy()
                        .trim()
                        .to_string();
                    if !s.is_empty() {
                        return Some(s);
                    }
                }
            }
            None
        })
        .or_else(|| std::env::var("HOSTNAME").ok())
        .unwrap_or_else(|| "unknown".into())
}

/// The newest claim of part `stem` in `names`, the listing of the folder (tolerates missing intermediate generations).
fn newest(names: &HashSet<String>, stem: &str) -> Option<u32> {
    let prefix = format!("{stem}.claim");
    names
        .iter()
        .filter_map(|n| n.strip_prefix(&prefix)?.parse::<u32>().ok())
        .max()
}

/// The claim of generation `g` of part `stem`.
fn claim_dir(dir: &Path, stem: &str, g: u32) -> PathBuf {
    dir.join(format!("{stem}.claim{g}"))
}

/// This process, as its claims and its own files name it: the machine (its name, and the boot of its kernel, which
/// two machines never share), the process number, its PID namespace and start time (so that a number of another
/// container, or a number used again by a later process, is never taken for this process), and a random token.
#[derive(Clone, Debug, PartialEq)]
struct Me {
    host: String,
    pid: i32,
    boot: String,
    pidns: String,
    start: String,
    token: String,
}

fn me() -> &'static Me {
    static ME: std::sync::OnceLock<Me> = std::sync::OnceLock::new();
    ME.get_or_init(|| {
        let pid = std::process::id() as i32;
        let mut b = [0u8; 8];
        let token = std::fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut b))
            .map(|_| u64::from_le_bytes(b))
            .unwrap_or_else(|_| {
                // (no /dev/urandom: the time and the address of a local, mixed)
                let t = SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64);
                t ^ (&b as *const _ as u64).rotate_left(17) ^ u64::from(pid as u32) << 40
            });
        let one_word = |s: String| -> String {
            Some(s.trim().replace(char::is_whitespace, "_"))
                .filter(|s| !s.is_empty())
                .unwrap_or("-".into())
        };
        Me {
            host: one_word(host()),
            pid,
            boot: one_word(boot_id()),
            pidns: one_word(pid_namespace()),
            start: process_start(pid).unwrap_or("-".into()),
            token: format!("{:016x}", token),
        }
    })
}

/// A name of this process for its own files (`X.tmp.<tag>…`): machine, process number and its
/// random token, so that no two processes write the same file, also in two containers of one
/// machine that give the same process numbers.
pub fn tag() -> String {
    let m = me();
    format!("{}.{}.{}", m.host, m.pid, &m.token[..8])
}

/// Whether `rest` (what follows `<file>.tmp.` or `<file>.join-` in a name) starts with a process's name as `tag`
/// writes it, `<host>.<pid>.<token>` (the token 8 hex digits), with or without more after it (`.piece3`, `.7`).
pub fn names_a_process(rest: &str) -> bool {
    let f: Vec<&str> = rest.split('.').collect();
    (1..f.len().saturating_sub(1)).any(|i| {
        !f[i].is_empty()
            && f[i].bytes().all(|b| b.is_ascii_digit())
            && f[i + 1].len() == 8
            && f[i + 1].bytes().all(|b| b.is_ascii_hexdigit())
    })
}

/// The PID namespace of this process (`/proc/self/ns/pid`, e.g. `pid:[4026531836]`), empty if
/// unknown.
fn pid_namespace() -> String {
    std::fs::read_link("/proc/self/ns/pid")
        .map(|p| p.display().to_string())
        .unwrap_or_default()
}

/// An identifier unique to the current boot of this machine (`/proc/sys/kernel/random/boot_id` on Linux,
/// `kern.bootsessionuuid` on macOS), empty if unknown.
fn boot_id() -> String {
    if let Ok(s) = std::fs::read_to_string("/proc/sys/kernel/random/boot_id") {
        let s = s.trim();
        if !s.is_empty() {
            return s.to_string();
        }
    }
    #[cfg(target_os = "macos")]
    {
        let mut buf = [0u8; 128];
        let mut len = buf.len();
        // SAFETY: `sysctlbyname` writes at most `len` bytes into `buf`.
        let rc = unsafe {
            libc::sysctlbyname(
                c"kern.bootsessionuuid".as_ptr(),
                buf.as_mut_ptr().cast::<libc::c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len > 0 {
            let end = buf[..len].iter().position(|&b| b == 0).unwrap_or(len);
            if let Ok(s) = std::str::from_utf8(&buf[..end]) {
                let s = s.trim();
                if !s.is_empty() {
                    return s.to_string();
                }
            }
        }
    }
    String::new()
}

/// The start time of process `pid` of this namespace (field 22 of `/proc/PID/stat` on Linux, in clock
/// ticks since boot; `pbi_start_tvsec.pbi_start_tvusec` from `proc_pidinfo` on macOS; `"-"`, using
/// `kill(pid, 0)`, on other Unix systems), None if it has none: no such process, or (on Linux/macOS) one
/// that has ended and waits only to be reaped (state Z / `SZOMB`, a zombie, or X): it runs no code and holds
/// no file. The one answer to "does this process still run on this machine", for every caller: the judgment
/// of a claim (`judge`), the leftovers of a process gone (`writer_gone`) and the removals' check of live
/// holders (`running_here`).
fn process_start(pid: i32) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // (the command name, field 2, is in parentheses and may hold spaces)
        let rest = &s[s.rfind(')')? + 1..];
        let mut f = rest.split_whitespace();
        if matches!(f.next(), Some("Z" | "X" | "x")) {
            return None;
        }
        f.nth(18).map(str::to_string)
    }
    #[cfg(target_os = "macos")]
    {
        if pid <= 0 {
            return None;
        }
        let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
        // SAFETY: `info` is a valid buffer of `size` bytes for `PROC_PIDTBSDINFO`.
        let n = unsafe {
            libc::proc_pidinfo(
                pid,
                libc::PROC_PIDTBSDINFO,
                0,
                std::ptr::from_mut(&mut info).cast::<libc::c_void>(),
                size,
            )
        };
        if n != size {
            if n <= 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM) {
                return Some("-".into());
            }
            return None;
        }
        if info.pbi_status == libc::SZOMB {
            return None;
        }
        Some(format!(
            "{}.{}",
            info.pbi_start_tvsec, info.pbi_start_tvusec
        ))
    }
    #[cfg(all(unix, not(target_os = "linux"), not(target_os = "macos")))]
    {
        if pid <= 0 {
            return None;
        }
        // SAFETY: signal 0 checks process existence without delivering a signal.
        let rc = unsafe { libc::kill(pid, 0) };
        if rc == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH) {
            Some("-".into())
        } else {
            None
        }
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        None
    }
}

/// Atomically replace `path` with `text` (a heartbeat; never following a link and never exposing a truncated file).
fn rewrite(path: &Path, text: &str) -> std::io::Result<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            #[cfg(unix)]
            return Err(std::io::Error::from_raw_os_error(libc::ELOOP));
            #[cfg(not(unix))]
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing to follow symbolic link",
            ));
        }
    }
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(format!(".tmp.{}.{seq}", tag()));
    let tmp = PathBuf::from(tmp_name);
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.custom_flags(libc::O_NOFOLLOW);
    }
    let write_res = o.open(&tmp).and_then(|mut f| {
        f.write_all(text.as_bytes())?;
        f.flush()
    });
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// This machine's boot clock in seconds (`CLOCK_BOOTTIME` on Linux, `CLOCK_MONOTONIC` elsewhere: runs on while a
/// process is stopped and while the machine sleeps), for a process's measure of its own gaps.
fn boot_clock() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    #[cfg(target_os = "linux")]
    const CLOCK: libc::clockid_t = libc::CLOCK_BOOTTIME;
    #[cfg(not(target_os = "linux"))]
    const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC;
    // SAFETY: a valid timespec to fill
    unsafe {
        libc::clock_gettime(CLOCK, &mut t);
    }
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

/// The heartbeat file of incarnation `inc` of process `pid` of `host`, in `folder` (the folder of the output the
/// claims are about: every claims folder of a build lies in it).
fn heartbeat_path(folder: &Path, host: &str, pid: i32, inc: &str) -> PathBuf {
    folder.join(format!(".icarus-alive.{host}.{pid}.{inc}"))
}

/// This process's life as the others see it: its incarnation (a random token, renewed when it gives the last one
/// up), the claims folders it keeps a heartbeat in (one file each, `heartbeat_path`: the heartbeat lives with the
/// claims it serves, and goes with their folder), and when (its boot clock) it last wrote them all.
struct Life {
    inc: String,
    /// The number of the incarnation (`INC_GEN` for the process's one `Life`; its own for a test's).
    number: &'static std::sync::atomic::AtomicU64,
    folders: Vec<PathBuf>,
    last_ok: f64,
    count: u64,
    /// The incarnations this process gave up (their claims are no longer its own).
    given_up: usize,
    /// Their tokens (their heartbeat files say "dead"; removed at a successful end).
    old: Vec<String>,
    /// A heartbeat that cannot be written even in a new incarnation: the process cannot show it is alive, and stops.
    fatal: Option<String>,
}

fn new_token() -> String {
    let mut b = [0u8; 8];
    let x = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .map(|_| u64::from_le_bytes(b))
        .unwrap_or_else(|_| boot_clock().to_bits() ^ u64::from(std::process::id()).rotate_left(29));
    format!("{x:016x}")
}

fn life() -> &'static Mutex<Life> {
    static LIFE: std::sync::OnceLock<Mutex<Life>> = std::sync::OnceLock::new();
    LIFE.get_or_init(|| {
        let mut l = Life::new(new_token());
        l.number = &INC_GEN;
        Mutex::new(l)
    })
}

impl Life {
    fn new(inc: String) -> Life {
        Life {
            inc,
            number: Box::leak(Box::new(std::sync::atomic::AtomicU64::new(0))),
            folders: Vec::new(),
            last_ok: boot_clock(),
            count: 0,
            given_up: 0,
            old: Vec::new(),
            fatal: None,
        }
    }

    /// Write `text` in this incarnation's heartbeat of every folder still there (a claims folder removed by the end
    /// of its work is dropped from the list: nothing to show alive there); the first failure, naming its file.
    fn write_all(&mut self, text: &str) -> std::result::Result<(), String> {
        let m = me();
        let inc = self.inc.clone();
        let mut failed = None;
        self.folders.retain(|f| {
            let p = heartbeat_path(f, &m.host, m.pid, &inc);
            match rewrite(&p, text) {
                Ok(()) => true,
                // (the folder gone with its work: dropped)
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
                Err(e) => {
                    failed.get_or_insert_with(|| format!("cannot write {}: {e}", p.display()));
                    true
                }
            }
        });
        failed.map_or(Ok(()), Err)
    }

    /// The incarnation, given up first if this process could not show it was alive for `RENOUNCE` (stopped, or
    /// its beats failing): its heartbeat files then say "dead", and a new incarnation begins, whose first beat is
    /// written at once. Its claims are then no longer its own (`Claim::lost`): it publishes nothing under them. A new
    /// incarnation whose first beat fails too ends the process (an error naming the file): never a loop.
    fn current(&mut self) -> Result<String> {
        if let Some(e) = &self.fatal {
            bail!("{e}");
        }
        let now = boot_clock();
        let gap = now - self.last_ok;
        if !self.folders.is_empty() && gap > RENOUNCE.as_secs_f64() {
            let _ = self.write_all("dead\n");
            self.old.push(std::mem::replace(&mut self.inc, new_token()));
            self.given_up += 1;
            self.number
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.count = 0;
            if let Err(e) = self.write_all("0\n") {
                let e = format!(
                    "{e}: this process cannot show the others that it is alive (its heartbeat was not written for \
                     {}, and cannot be written now); it stops",
                    crate::human::duration(gap)
                );
                self.fatal = Some(e.clone());
                bail!("{e}");
            }
            self.last_ok = boot_clock();
            eprintln!(
                "[{}] icarus: this process could not show it was alive for {} (stopped, or its heartbeat not \
                 written): it gives up every claim it held and goes on as a new process",
                crate::human::datetime_now(),
                crate::human::duration(gap)
            );
        }
        Ok(self.inc.clone())
    }

    /// Rewrite every heartbeat file of this incarnation; the time of the last success kept.
    fn beat(&mut self) {
        if self.current().is_err() {
            return;
        }
        self.count += 1;
        let text = format!("{}\n", self.count);
        if self.write_all(&text).is_ok() {
            self.last_ok = boot_clock();
        }
    }
}

/// The incarnation this process claims under now (renewed if it was not seen alive for `RENOUNCE`; an error if it
/// cannot show it is alive at all).
fn incarnation() -> Result<String> {
    life().lock().unwrap_or_else(|e| e.into_inner()).current()
}

/// This process's heartbeat in the claims folder `folder` (written now, then every `BEAT` by one thread for the
/// whole process). An error naming the file if it cannot be written: the claims there could not be kept.
fn register(folder: &Path) -> Result<(String, u64)> {
    let mut l = life().lock().unwrap_or_else(|e| e.into_inner());
    let inc = l.current()?;
    // (the incarnation's number, read under the same lock as the incarnation: the two belong together)
    let inc_no = INC_GEN.load(std::sync::atomic::Ordering::SeqCst);
    if !l.folders.iter().any(|f| f == folder) {
        let m = me();
        let p = heartbeat_path(folder, &m.host, m.pid, &inc);
        rewrite(&p, &format!("{}\n", l.count)).with_context(|| {
            format!(
                "cannot write {}: the heartbeat of this process's claims in {} (a folder it cannot write in)",
                p.display(),
                folder.display()
            )
        })?;
        if l.folders.is_empty() {
            l.last_ok = boot_clock();
        }
        static STARTED: Mutex<bool> = Mutex::new(false);
        let mut started = STARTED.lock().unwrap_or_else(|e| e.into_inner());
        if !*started {
            std::thread::Builder::new()
                .name("icarus-heartbeat".into())
                .spawn(|| loop {
                    std::thread::sleep(BEAT);
                    life().lock().unwrap_or_else(|e| e.into_inner()).beat();
                })
                .context("cannot start the claim heartbeat thread")?;
            *started = true;
        }
        l.folders.push(folder.to_path_buf());
    }
    Ok((inc, inc_no))
}

/// At the end of the process. After a success it holds no claim whose work is not done: its heartbeat files go.
/// After an error they say "ended", so that whatever claim it still held is free at once for every reader.
pub fn end_of_process(success: bool) {
    let l = life().lock().unwrap_or_else(|e| e.into_inner());
    let m = me();
    for f in &l.folders {
        let p = heartbeat_path(f, &m.host, m.pid, &l.inc);
        if success {
            let _ = std::fs::remove_file(&p);
            for o in &l.old {
                let _ = std::fs::remove_file(heartbeat_path(f, &m.host, m.pid, o));
            }
        } else {
            let _ = rewrite(&p, "ended\n");
        }
    }
}

/// Who holds a claim (`owner`: `host pid boot pidns start inc generation G`, one line: `inc` the incarnation it
/// claimed under). None while the file cannot be read whole (a claim made a moment ago).
struct Holder {
    owner: Option<Owner>,
}

#[derive(Clone)]
struct Owner {
    host: String,
    pid: i32,
    boot: String,
    pidns: String,
    start: String,
    inc: String,
}

impl Owner {
    fn parse(text: &str) -> Option<Owner> {
        if !text.ends_with('\n') {
            return None;
        }
        let f: Vec<&str> = text.split_whitespace().collect();
        (f.len() >= 8 && f[6] == "generation").then(|| Owner {
            host: f[0].into(),
            pid: f[1].parse().unwrap_or(0),
            boot: f[2].into(),
            pidns: f[3].into(),
            start: f[4].into(),
            inc: f[5].into(),
        })
    }

    /// The incarnation, as every claim it makes names it.
    fn id(&self) -> String {
        format!("{} {} {}", self.host, self.pid, self.inc)
    }
}

impl Holder {
    fn who(&self) -> String {
        match &self.owner {
            Some(o) => format!("process {} on {}", o.pid, o.host),
            None => "a process not known yet".into(),
        }
    }
}

fn holder(c: &Path) -> Holder {
    let owner = std::fs::read_to_string(c.join("owner")).unwrap_or_default();
    Holder {
        owner: Owner::parse(&owner),
    }
}

/// What this process has read of other processes' heartbeats: for each incarnation (`Owner::id`; or a claim whose
/// owner is not readable, by its path), the bytes last read and when (this process's monotonic clock) they were
/// first read; and the incarnations it judged dead (final: an incarnation never claims again once it could have
/// been judged so, `Life::current`).
#[derive(Default)]
struct Seen {
    beats: HashMap<String, (Vec<u8>, Instant)>,
    dead: HashSet<String>,
}

fn seen() -> &'static Mutex<Seen> {
    static SEEN: std::sync::OnceLock<Mutex<Seen>> = std::sync::OnceLock::new();
    SEEN.get_or_init(|| Mutex::new(Seen::default()))
}

/// `bytes` of key `k` read now: how long they have been the same, as this process read them.
fn unchanged_for(s: &mut Seen, k: &str, bytes: Vec<u8>) -> Duration {
    let now = Instant::now();
    let e = s.beats.entry(k.to_string()).or_insert((bytes.clone(), now));
    if e.0 != bytes {
        *e = (bytes, now);
    }
    now.duration_since(e.1)
}

/// Whether the holder of claim `c` is dead, and why: its incarnation was judged dead before (through any of its
/// claims); its process (of this machine and namespace: the same boot, the same namespace, and no process of that
/// number with that start time) has ended; its heartbeat says it ended or gave the incarnation up; or its
/// heartbeat (one file per incarnation, `heartbeat_path`), as this process reads it, has not changed for `after`
/// by this process's clock. No file time is read and no two machines' clocks are compared. A claim whose owner
/// cannot be read whole is judged by its own folder's `owner` file staying so for `after`.
/// Whether the owner `o` is a process of this machine (same boot, same pid namespace) that still runs (same start).
fn running_here(o: &Owner) -> bool {
    let m = me();
    o.pid > 0
        && o.boot != "-"
        && o.boot == m.boot
        && o.pidns == m.pidns
        && process_start(o.pid).is_some_and(|st| o.start == "-" || st == o.start)
}

fn judge(c: &Path, after: Duration) -> Option<String> {
    let h = holder(c);
    let m = me();
    let mut s = seen().lock().unwrap_or_else(|e| e.into_inner());
    let Some(o) = &h.owner else {
        let k = format!("claim {}", c.display());
        let raw = std::fs::read(c.join("owner")).unwrap_or_default();
        let still = unchanged_for(&mut s, &k, raw);
        return (still > after).then(|| {
            format!(
                "its owner was not written whole for {}",
                crate::human::duration(still.as_secs_f64())
            )
        });
    };
    let id = o.id();
    if s.dead.contains(&id) {
        return Some(format!("{} was found dead before", h.who()));
    }
    if o.pid > 0 && o.boot != "-" && o.boot == m.boot && o.pidns == m.pidns {
        let ended = match process_start(o.pid) {
            None => true,
            Some(st) => o.start != "-" && st != o.start,
        };
        if ended {
            s.dead.insert(id);
            return Some(format!("{} has ended", h.who()));
        }
    }
    let hb = heartbeat_path(c.parent().unwrap_or(Path::new(".")), &o.host, o.pid, &o.inc);
    let bytes = std::fs::read(&hb).unwrap_or_default();
    if bytes == b"ended\n" || bytes == b"dead\n" {
        s.dead.insert(id);
        return Some(format!(
            "{} {}",
            h.who(),
            if bytes == b"dead\n" {
                "gave its claims up"
            } else {
                "has ended"
            }
        ));
    }
    let still = unchanged_for(&mut s, &id, bytes);
    if still <= after {
        return None;
    }
    s.dead.insert(id);
    Some(format!(
        "the heartbeat of {} had not changed for {} as this process read it",
        h.who(),
        crate::human::duration(still.as_secs_f64())
    ))
}

#[cfg(test)]
fn stale_after(c: &Path, after: Duration) -> bool {
    judge(c, after).is_some()
}

#[cfg(test)]
fn stale(c: &Path) -> bool {
    judge(c, STALE).is_some()
}

/// A part (or the join, the lead, an index build) held by this process: its claim, made under the incarnation
/// `inc`; the process's one heartbeat keeps it alive.
pub struct Claim {
    dir: PathBuf,
    stem: String,
    generation: u32,
    inc: String,
    /// The number of the incarnation `inc` (`INC_GEN` when the claim was made).
    inc_no: u64,
    /// Taken over: from whom, and why its claim was free.
    took: Option<String>,
}

impl Claim {
    /// The claim is no longer this process's: it gave its incarnation up (it was stopped, or could not beat, long
    /// enough that others may have judged it dead), another process took it (the next generation exists), or it is
    /// gone with its folder (the work it guarded was finished by others: the parts joined, the lead ended). Asked
    /// before publishing anything under it.
    /// This process gave up the incarnation the claim was made under (it was stopped, or could not beat, long
    /// enough that others may have judged it dead): one atomic read, asked once a pair by the work in hand, which
    /// stops then. Compares the current incarnation with the claim's own, never with a value read later.
    pub fn given_up(&self) -> bool {
        INC_GEN.load(std::sync::atomic::Ordering::SeqCst) != self.inc_no
    }

    pub fn lost(&self) -> bool {
        incarnation().map_or(true, |i| i != self.inc)
            || claim_dir(&self.dir, &self.stem, self.generation + 1).exists()
            || !claim_dir(&self.dir, &self.stem, self.generation).exists()
    }

    /// Why the claim is no longer this process's, in one sentence: it gave its incarnation up (it could not show it
    /// was alive long enough: stopped, or its heartbeat not written), and the part is left to whoever takes it (named
    /// when it is known already); or another process took it over; or its folder is gone with the work.
    pub fn lost_reason(&self) -> String {
        let next = claim_dir(&self.dir, &self.stem, self.generation + 1);
        let by = if next.exists() {
            format!("{} took it over", holder(&next).who())
        } else {
            "the next process to look takes it".into()
        };
        if incarnation().map_or(true, |i| i != self.inc) {
            format!(
                "this process gave up its claim on {} (it could not show it was alive for a while, stopped or its \
                 heartbeat not written); {by}",
                self.stem
            )
        } else if next.exists() {
            format!("{by} (this process could not show it was alive)")
        } else {
            format!(
                "the claim on {} is gone with its folder (the work ended)",
                self.stem
            )
        }
    }

    /// Who has this claim now: the holder of the next generation, or this process's own new incarnation.
    pub fn taker(&self) -> String {
        if incarnation().map_or(true, |i| i != self.inc) {
            return "nobody yet (this process gave up the incarnation that held it)".into();
        }
        holder(&claim_dir(&self.dir, &self.stem, self.generation + 1)).who()
    }

    /// When this claim took another's place: whose, and why it was free (one line for the log).
    pub fn took_over(&self) -> Option<&str> {
        self.took.as_deref()
    }

    pub fn generation(&self) -> u32 {
        self.generation
    }
}

/// What `try_claim` found.
pub enum Taken {
    /// The part is this process's now.
    Mine(Claim),
    /// Another live process holds it (host, pid).
    Held(String, i32),
}

/// Take part `stem` unless a live process holds it: a first claim, or the next generation of a
/// dead one's. `names`: the listing of `dir` (`listing`); a claim made since is found when it is
/// created again.
pub fn try_claim(dir: &Path, stem: &str, names: &HashSet<String>) -> Result<Taken> {
    let held = |c: &Path| {
        let h = holder(c);
        match h.owner {
            Some(o) => Taken::Held(o.host, o.pid),
            None => Taken::Held("?".into(), 0),
        }
    };
    let (inc, inc_no) = register(dir)?;
    let (next, took) = match newest(names, stem) {
        None => (0, None),
        Some(g) => {
            let c = claim_dir(dir, stem, g);
            match judge(&c, STALE) {
                None => return Ok(held(&c)),
                Some(why) => (g + 1, Some(why)),
            }
        }
    };
    let c = claim_dir(dir, stem, next);
    let m = me();
    let line = format!(
        "{} {} {} {} {} {inc} generation {next}\n",
        m.host, m.pid, m.boot, m.pidns, m.start
    );
    // the folder; "already there" on the first try: another holds it; on a later try it may be this process's own
    // first try, whose reply was lost (a soft NFS mount), or another's: its owner tells
    let made = crate::retry::io_n(&format!("claiming {}", c.display()), |k| {
        match crate::retry::failed_before()
            .and_then(|()| std::fs::create_dir(&c))
            .and_then(|()| crate::retry::lost_reply())
        {
            Ok(()) => Ok(true),
            Err(e) if k > 0 && e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
            Err(e) => Err(e),
        }
    });
    match made {
        Ok(_) => {
            #[cfg(test)]
            BEFORE_OWNER.with(|h| {
                if let Some(f) = h.take() {
                    f(&c)
                }
            });
            // (in both cases one rule: the owner is written only by exclusive creation, whole; the claim is this
            // process's only if the owner holds its line; an owner file is never removed or rewritten)
            if !own_claim(&c, &line)? {
                return Ok(held(&c));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return Ok(held(&c)),
        Err(e) => return Err(e).with_context(|| format!("cannot create {}", c.display())),
    }
    Ok(Taken::Mine(Claim {
        dir: dir.to_path_buf(),
        stem: stem.to_string(),
        generation: next,
        inc,
        inc_no,
        took,
    }))
}

#[cfg(test)]
thread_local! {
    /// Tests: what another process does between this process's `mkdir` of a claim and its owner (once).
    pub static BEFORE_OWNER: std::cell::Cell<Option<Box<dyn FnOnce(&Path)>>> = const { std::cell::Cell::new(None) };
}

/// The owner `line` of claim folder `c`, published by this process: written whole under a name of this process, then
/// linked to `c/owner`, which fails if an owner is there (exclusive creation). Whether the claim is this process's:
/// the owner, whoever wrote it, holds `line`. This process removes only its own temporary file.
fn own_claim(c: &Path, line: &str) -> Result<bool> {
    let owner = c.join("owner");
    let tmp = c.join(format!("owner.tmp.{}", tag()));
    crate::retry::io(&format!("claiming {}", c.display()), || {
        std::fs::write(&tmp, line)
    })
    .with_context(|| format!("cannot write {}", tmp.display()))?;
    let linked = crate::retry::io(
        &format!("claiming {}", c.display()),
        || match std::fs::hard_link(&tmp, &owner).and_then(|()| crate::retry::lost_reply()) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
            Err(e) => Err(e),
        },
    );
    let _ = std::fs::remove_file(&tmp);
    linked.with_context(|| format!("cannot write {}", owner.display()))?;
    match std::fs::read_to_string(&owner) {
        Ok(t) => Ok(t == line),
        Err(e) => Err(e).with_context(|| format!("cannot read {}", owner.display())),
    }
}

/// The line to log when `c` took another process's place (`what`: e.g. "part 3/8 of OUT"), if it did.
pub fn takeover_line(c: &Claim, what: &str) -> Option<String> {
    c.took_over().map(|why| {
        format!(
            "took over {what} ({}): {why}",
            claim_dir(&c.dir, &c.stem, c.generation()).display()
        )
    })
}

/// `File::create`, tried again after a failure that may pass (`retry`).
pub fn create_file(path: &Path) -> Result<std::fs::File> {
    crate::retry::io(&format!("creating {}", path.display()), || {
        std::fs::File::create(path)
    })
    .with_context(|| format!("cannot create {}", path.display()))
}

/// `create_dir`, the same; "already there" and "no parent" are answered at once.
pub fn create_dir(path: &Path) -> Result<()> {
    crate::retry::io(&format!("creating {}", path.display()), || {
        std::fs::create_dir(path)
    })
    .with_context(|| format!("cannot create {}", path.display()))
}

/// The live holders of the claims in the claims folders `dirs` (every claim but those of stem `exclude`), as
/// "process P on H (claim)": each newest claim judged as usual; a holder whose heartbeat moves is alive (returned at
/// once); one not judged yet is watched until it is (at most `STALE` and a beat: a process of another machine that
/// ended is known only by its silent heartbeat). Empty: every holder has ended.
pub fn live_holders(
    dirs: &[PathBuf],
    exclude: &[&str],
    quiet: bool,
    who: &str,
) -> Result<Vec<String>> {
    let mut first: HashMap<PathBuf, Vec<u8>> = HashMap::new();
    let mut said = false;
    loop {
        anyhow::ensure!(
            !crate::interrupt::requested(),
            "{who}: interrupted while judging the claims; nothing was removed"
        );
        let (mut live, mut pending) = (Vec::new(), Vec::new());
        for dir in dirs {
            let names = listing(dir)?.unwrap_or_default();
            let stems: std::collections::BTreeSet<&str> = names
                .iter()
                .filter_map(|n| n.rsplit_once(".claim"))
                .filter(|(stem, g)| {
                    !exclude.contains(stem)
                        && !g.is_empty()
                        && g.bytes().all(|b| b.is_ascii_digit())
                })
                .map(|(stem, _)| stem)
                .collect();
            // (a holder on this machine whose process still runs is alive, whatever its heartbeat says, in any claim
            // folder, an older generation included: a process stopped for a while (SIGSTOP, swapped out) is taken
            // over by the usual rule, but it may hold files open there, which NFS keeps as `.nfs…` until it closes
            // them: the folder could not be removed whole)
            let mut here = std::collections::BTreeSet::new();
            for n in &names {
                let Some((stem, g)) = n.rsplit_once(".claim") else {
                    continue;
                };
                if exclude.contains(&stem) || g.is_empty() || !g.bytes().all(|b| b.is_ascii_digit())
                {
                    continue;
                }
                let c = dir.join(n);
                let h = holder(&c);
                if let Some(o) = h.owner.as_ref().filter(|o| running_here(o)) {
                    let said = std::fs::read(heartbeat_path(dir, &o.host, o.pid, &o.inc))
                        .unwrap_or_default();
                    if said != b"ended\n" && said != b"dead\n" {
                        live.push(format!(
                            "{} ({}, its process still runs on this machine)",
                            h.who(),
                            c.display()
                        ));
                        here.insert(stem.to_string());
                    }
                }
            }
            for stem in stems {
                if here.contains(stem) {
                    continue;
                }
                let Some(g) = newest(&names, stem) else {
                    continue;
                };
                let c = claim_dir(dir, stem, g);
                if judge(&c, STALE).is_some() {
                    continue;
                }
                let h = holder(&c);
                // (a claim with no owner: one being made, or never finished; judged like the others)
                let beat = h
                    .owner
                    .as_ref()
                    .map(|o| {
                        std::fs::read(heartbeat_path(dir, &o.host, o.pid, &o.inc))
                            .unwrap_or_default()
                    })
                    .unwrap_or_default();
                match first.get(&c) {
                    Some(b) if *b != beat => live.push(format!("{} ({})", h.who(), c.display())),
                    Some(_) => pending.push(c),
                    None => {
                        first.insert(c.clone(), beat);
                        pending.push(c);
                    }
                }
            }
        }
        if !live.is_empty() || pending.is_empty() {
            return Ok(live);
        }
        if !said {
            crate::human::status(
                quiet,
                "icarus",
                &format!(
                    "{who}: judging {} claim(s) before removing anything (at most {})",
                    pending.len(),
                    crate::human::duration((STALE + BEAT).as_secs_f64())
                ),
            );
            said = true;
        }
        std::thread::sleep(Duration::from_secs(5));
    }
}

/// Remove the parts' folder `dir` of a search on request (`--discard-parts`), never under a live process: the claim
/// `discard` is taken first (one remover at a time), then every other claim in the folder is judged; a holder whose
/// heartbeat changes is alive, and the command refuses, naming it; a holder not yet judged is watched until it is
/// (at most `STALE` and a beat: a process of another machine that ended is known only by its silent heartbeat).
/// The folder is then renamed away in one step and removed, so that parts are never left without the identity of
/// their list. Returns whether there was a folder.
pub fn discard_parts_dir(dir: &Path, quiet: bool, what: &str) -> Result<bool> {
    let Some(names) = listing(dir)? else {
        return Ok(false);
    };
    let mine = match try_claim(dir, "discard", &names)? {
        Taken::Mine(c) => c,
        Taken::Held(h, pid) => bail!(
            "process {pid} on {h} is discarding the parts of {} already; nothing was changed",
            dir.display()
        ),
    };
    let live = live_holders(&[dir.to_path_buf()], &["discard"], quiet, "--discard-parts")?;
    if !live.is_empty() {
        // (the claim given back: nothing was done under it)
        if !mine.lost() {
            let _ = std::fs::remove_dir_all(claim_dir(dir, "discard", mine.generation()));
        }
        bail!(
            "--discard-parts: live processes hold claims on {what}: {}. Nothing was removed: stop them first",
            live.join(", ")
        );
    }
    anyhow::ensure!(
        !mine.lost(),
        "--discard-parts: the claim {} was taken over; nothing was removed",
        claim_dir(dir, "discard", mine.generation()).display()
    );
    let mut away = dir.as_os_str().to_owned();
    away.push(format!(".discarded.{}", tag()));
    let away = PathBuf::from(away);
    std::fs::rename(dir, &away)
        .with_context(|| format!("cannot rename {} to {}", dir.display(), away.display()))?;
    drop(mine);
    std::fs::remove_dir_all(&away).with_context(|| format!("cannot remove {}", away.display()))?;
    Ok(true)
}

/// The join of the parts: claimed like a part (a first claim, or that of a joiner gone for longer
/// than `STALE`); None when another process is joining, or has joined (the folder is gone).
pub fn try_claim_join(dir: &Path) -> Result<Option<Claim>> {
    let Some(names) = listing(dir)? else {
        return Ok(None);
    };
    match try_claim(dir, "join", &names)? {
        Taken::Mine(c) => Ok(Some(c)),
        Taken::Held(..) => Ok(None),
    }
}

/// The temporary files of `dest` (`outfiles::temporary`: `<dest>.tmp.<host>.<pid>.<token>.<n>`, and those of its
/// shards, `<dest>.NNNN.tmp.…`) left by a writer that is gone, removed: with `all`, every one but this process's
/// (the caller holds the only claim to write `dest`); otherwise those of a process of this machine that has ended
/// (a file of another machine's process cannot be judged from its name, and stays).
pub fn remove_dead_temporaries(dest: &Path, all: bool) -> Vec<PathBuf> {
    let _ = all;
    let folder = dest
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let Ok(rd) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let names: Vec<String> = rd
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    remove_dead_among(dest, folder, &names)
}

/// The same, before a writer makes a temporary of `dest` (`outfiles::temporary` and the writers that name
/// `<file>.tmp.<process>` themselves): the folder listed once per process (a folder of many outputs is not listed
/// again for each), so a temporary left by a writer gone since that listing stays for the next command.
pub fn remove_dead_temporaries_of(dest: &Path) {
    static LISTED: std::sync::OnceLock<Mutex<HashMap<PathBuf, std::sync::Arc<Vec<String>>>>> =
        std::sync::OnceLock::new();
    let folder = dest
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf();
    let names = {
        let mut m = LISTED
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        m.entry(folder.clone())
            .or_insert_with(|| {
                std::sync::Arc::new(std::fs::read_dir(&folder).map_or_else(
                    |_| Vec::new(),
                    |rd| {
                        rd.flatten()
                            .map(|e| e.file_name().to_string_lossy().into_owned())
                            .collect()
                    },
                ))
            })
            .clone()
    };
    // (silently, as the other cleanups: a file of a process gone)
    remove_dead_among(dest, &folder, &names);
}

fn remove_dead_among(dest: &Path, folder: &Path, names: &[String]) -> Vec<PathBuf> {
    let base = dest
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let mine = format!(".tmp.{}.", tag());
    let mine_end = format!(".tmp.{}", tag());
    let mut removed = Vec::new();
    for n in names {
        let Some(rest) = n.strip_prefix(&base) else {
            continue;
        };
        // `.tmp.…` of `dest`, or `.NNNN.tmp.…` of one of its shards
        let tail = match rest.strip_prefix('.') {
            Some(r) if r.starts_with("tmp.") => rest,
            Some(r) => match r.split_once('.') {
                Some((d, t))
                    if !d.is_empty()
                        && d.bytes().all(|b| b.is_ascii_digit())
                        && t.starts_with("tmp.") =>
                {
                    &rest[d.len() + 1..]
                }
                _ => continue,
            },
            None => continue,
        };
        if tail.starts_with(&mine) || tail == mine_end {
            continue;
        }
        // (another process's file: removed only once its writer is known to be gone, whoever holds a claim)
        let gone = writer_gone(tail.trim_start_matches(".tmp."));
        let p = folder.join(n);
        if gone && std::fs::remove_file(&p).is_ok() {
            removed.push(p);
        }
    }
    removed
}

/// The mark the joiner leaves in the parts' folder once OUT is published, before it removes any part: a process
/// whose listing shows it knows the work has ended from that same listing, whatever its NFS client still answers
/// for OUT's own name (a look-up of a name it saw missing may be answered from its cache). Removed last, with the
/// folder.
pub const JOINED: &str = "joined";

/// The joiner's mark seen: OUT is published, but this machine's NFS client may still answer its name from its cache
/// of missing names for a while (seen at up to some seconds between two hosts). Look again (the folder opened, then
/// `done`) every 0.2 s for up to 120 s; false when it is still not seen (an error for the caller to say).
/// How long a process that sees the joiner's mark looks for OUT before it judges the mark (`settle_mark`).
pub const MARK_WAIT: Duration = Duration::from_secs(120);

pub fn await_published(out: &Path, done: &dyn Fn() -> bool) -> bool {
    await_published_within(out, done, MARK_WAIT)
}

fn await_published_within(out: &Path, done: &dyn Fn() -> bool, wait: Duration) -> bool {
    let folder = out
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let t0 = Instant::now();
    loop {
        let _ = std::fs::File::open(folder);
        if done() || outer_ended() {
            if t0.elapsed() > Duration::from_secs(1) {
                crate::human::status(
                    false,
                    "icarus",
                    &format!(
                        "{} shown by this machine {} after the joiner's mark",
                        out.display(),
                        crate::human::duration(t0.elapsed().as_secs_f64())
                    ),
                );
            }
            return true;
        }
        if t0.elapsed() > wait {
            return false;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// The joiner's mark seen in the parts' folder `dir` of OUT: it is evidence only together with OUT. Look for OUT as
/// `await_published` does (up to 120 s: the joiner may be publishing still, or this machine's NFS client lagging);
/// shown, true: the work has ended. Not shown, the mark is stale (OUT removed since, by hand) unless a live process
/// holds a claim in `dir` (the usual judgment, which waits for a holder not judged yet up to STALE and a beat): then
/// an error naming it. Stale, the mark is removed by one process under the claim `mark` (the others wait for it to go)
/// and false: the caller goes on with the work in the same run, and builds OUT again.
pub fn settle_mark(dir: &Path, out: &Path, done: &dyn Fn() -> bool, quiet: bool) -> Result<bool> {
    settle_mark_within(dir, out, done, quiet, MARK_WAIT)
}

fn settle_mark_within(
    dir: &Path,
    out: &Path,
    done: &dyn Fn() -> bool,
    quiet: bool,
    wait: Duration,
) -> Result<bool> {
    if await_published_within(out, done, wait) {
        return Ok(true);
    }
    // (the mark gone meanwhile: another process found it stale and removed it, and the work goes on; its claims, made
    // after that, are not holders next to the mark)
    let mark_there = || {
        listing(dir)
            .ok()
            .flatten()
            .is_some_and(|n| n.contains(JOINED))
    };
    if !mark_there() {
        return Ok(done() || outer_ended());
    }
    // (only a holder of a part or of the join can mean OUT is about to be published; the list's claim and the mark's
    // are taken by any process that starts, the ones waiting on this same mark included)
    let live = live_holders(
        &[dir.to_path_buf()],
        &["mark", "list", "discard"],
        quiet,
        "the joiner's mark",
    )?;
    if !mark_there() {
        return Ok(done() || outer_ended());
    }
    anyhow::ensure!(
        live.is_empty(),
        "{} is published (the parts' folder says so) but this machine does not show it after {}, and live \
         processes hold claims in {}: {}",
        out.display(),
        crate::human::duration(wait.as_secs_f64()),
        dir.display(),
        live.join(", ")
    );
    loop {
        if done() || outer_ended() {
            return Ok(true);
        }
        let Some(names) = listing(dir)? else {
            return Ok(false);
        };
        if !names.contains(JOINED) {
            return Ok(false);
        }
        match try_claim(dir, "mark", &names)? {
            Taken::Mine(c) => {
                if !c.lost() && !done() {
                    let _ = std::fs::remove_file(dir.join(JOINED));
                    crate::human::status(
                        quiet,
                        "icarus",
                        &format!(
                            "{}: the joiner's mark is there but {} is not, and no live process holds a part: the \
                             mark is stale (the output removed since); it is removed and the output made again",
                            dir.display(),
                            out.display()
                        ),
                    );
                }
                // (the claim given back: nothing else is done under it)
                let _ = std::fs::remove_dir_all(claim_dir(dir, "mark", c.generation()));
                return Ok(false);
            }
            Taken::Held(..) => std::thread::sleep(Duration::from_millis(500)),
        }
    }
}

/// Leave the mark `JOINED` in `dir` (OUT published).
pub fn mark_joined(dir: &Path) {
    let _ = crate::retry::io("marking the parts joined", || {
        std::fs::write(dir.join(JOINED), b"OUT published\n")
    });
}

/// Remove the parts' folder `dir` once OUT is written, entry by entry: the work's own files (the parts done, the
/// list's identity, the run's record) and every file of this process or of a process known to be gone
/// (`writer_gone`): its claims (by their owner), its heartbeats, its attempts and temporaries. A file of another
/// process not known to be gone (a late helper that came in after the join) is left to it: it removes its own
/// (`leave`), and the folder goes with the last. The folder itself when empty.
pub fn remove_parts_dir(dir: &Path) {
    // (one budget of 5 s for the whole folder, not one an entry: what is still held then is left, and the next
    // process that finds the work complete removes it)
    let deadline = Instant::now() + Duration::from_secs(5);
    let m = me();
    let ours_or_gone = |host: &str, pid: i32| {
        (host == m.host && pid == m.pid) || writer_gone(&format!("{host}.{pid}.00000000"))
    };
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            let p = e.path();
            if n == JOINED {
                continue;
            }
            let removable = if let Some(rest) = n.strip_prefix(".icarus-alive.") {
                // `<host>.<pid>.<inc>`: the host possibly with dots
                let f: Vec<&str> = rest.rsplitn(3, '.').collect();
                let said = std::fs::read(&p).unwrap_or_default();
                said == b"ended\n"
                    || said == b"dead\n"
                    || (f.len() == 3
                        && f[1].parse::<i32>().is_ok_and(|pid| ours_or_gone(f[2], pid)))
            } else if n
                .rsplit_once(".claim")
                .is_some_and(|(_, g)| !g.is_empty() && g.bytes().all(|b| b.is_ascii_digit()))
            {
                match holder(&p).owner {
                    Some(o) => {
                        if o.host == m.host
                            && o.pid == m.pid
                            && (o.boot == "-" || (o.boot == m.boot && o.pidns == m.pidns))
                        {
                            true
                        } else if o.boot != "-" && o.boot == m.boot && o.pidns == m.pidns {
                            !running_here(&o)
                        } else if o.boot == "-" && o.host == m.host {
                            process_start(o.pid).is_none()
                        } else if o.boot != "-" && o.host == m.host && o.boot != m.boot {
                            // Same host, earlier boot: the process is definitely gone.
                            true
                        } else {
                            seen()
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .dead
                                .contains(&o.id())
                        }
                    }
                    // (no owner: a claim whose owner was never written, or one being made now; the work has ended,
                    // so it guards nothing: removed; a process making it now finds its folder gone, which the end
                    // of the work explains)
                    None => true,
                }
            } else if let Some((_, rest)) = n.split_once(".g").filter(|(k, _)| k.contains("-of-")) {
                // an attempt `K-of-N.gG.<process>`: its process's
                rest.split_once('.')
                    .is_some_and(|(_, who)| who.starts_with(&tag()) || writer_gone(who))
            } else if let Some((_, who)) = n.split_once(".tmp.") {
                who.starts_with(&tag()) || writer_gone(who)
            } else {
                // the work's own: the parts done, the list's identity, the run's record
                true
            };
            if removable {
                remove_entry(&p, deadline);
            }
        }
    }
    // (the mark of the end last, when nothing else is left: a late process still reads it)
    let only_mark = std::fs::read_dir(dir).is_ok_and(|rd| {
        rd.flatten()
            .all(|e| e.file_name() == JOINED || e.file_name().to_string_lossy().starts_with(".nfs"))
    });
    if only_mark {
        let _ = std::fs::remove_file(dir.join(JOINED));
    }
    // (the folder itself only when empty: never with what another live process keeps there)
    loop {
        if std::fs::remove_dir(dir).is_ok() || std::fs::symlink_metadata(dir).is_err() {
            return;
        }
        let only_nfs = std::fs::read_dir(dir).is_ok_and(|rd| {
            rd.flatten()
                .all(|e| e.file_name().to_string_lossy().starts_with(".nfs"))
        });
        if !only_nfs || Instant::now() >= deadline {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Remove `p` (a file, or a folder with what it holds), looking again for up to 5 s when it is still there: on NFS a
/// file another process of this machine has open is renamed `.nfs…` when it is removed, and goes only once that
/// process closes it, so the folder that held it cannot be removed at the first try.
fn remove_entry(p: &Path, deadline: Instant) {
    loop {
        let _ = if p.is_dir() {
            std::fs::remove_dir_all(p)
        } else {
            std::fs::remove_file(p)
        };
        if std::fs::symlink_metadata(p).is_err() {
            return;
        }
        // (a folder still holding another live process's files: left as it is)
        if p.is_dir()
            && std::fs::read_dir(p).is_ok_and(|rd| {
                rd.flatten()
                    .any(|e| !e.file_name().to_string_lossy().starts_with(".nfs"))
            })
        {
            return;
        }
        if Instant::now() >= deadline {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// This process leaves the parts' folder `dir` of a work that has ended (OUT published): the work's files (the
/// parts done, a late one included) and its own (its claims, attempts, heartbeats, temporaries), as
/// `remove_parts_dir` does; the files of a live process are left to it; then the folder if nothing is left in it.
pub fn leave(dir: &Path) {
    // (this process's heartbeat there goes: no more beats in that folder)
    life()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .folders
        .retain(|f| f != dir);
    remove_parts_dir(dir);
}

/// The files a joiner of OUT that died left (`OUT.join-<process>`): removed by the process that holds the join
/// claim now (only the holder of that claim writes such a file).
pub fn remove_dead_joins(out: &Path) {
    let folder = out
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let stem = format!(
        "{}.join-",
        out.file_name().unwrap_or_default().to_string_lossy()
    );
    let mine = format!("{stem}{}", tag());
    if let Ok(rd) = std::fs::read_dir(folder) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            // (another joiner's file: only once that joiner is known to be gone)
            if n != mine && n.strip_prefix(&stem).is_some_and(writer_gone) {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
}

/// Whether the process a file name names (`<host>.<pid>.<token>…`, as `tag` writes it) is known to be gone: a process
/// of this machine that has ended, or one this process judged dead (its incarnation, through its heartbeat). A
/// process of another machine not judged dead is taken as alive: its files are kept. A file of this process: never.
pub fn writer_gone(rest: &str) -> bool {
    let f: Vec<&str> = rest.split('.').collect();
    let Some(i) = (1..f.len().saturating_sub(1)).find(|&i| {
        !f[i].is_empty()
            && f[i].bytes().all(|b| b.is_ascii_digit())
            && f[i + 1].len() == 8
            && f[i + 1].bytes().all(|b| b.is_ascii_hexdigit())
    }) else {
        return false;
    };
    let (host, Ok(pid)) = (f[..i].join("."), f[i].parse::<i32>()) else {
        return false;
    };
    let m = me();
    if host == m.host {
        return pid != m.pid && process_start(pid).is_none();
    }
    let s = seen().lock().unwrap_or_else(|e| e.into_inner());
    let who = format!("{host} {pid} ");
    s.dead.iter().any(|d| d.starts_with(&who))
}

/// Append the file `p` to `w` (without its first line when `skip_header`). Returns the bytes written.
pub fn concatenate_from(p: &Path, skip_header: bool, w: &mut impl Write) -> Result<u64> {
    concatenate_one(p, skip_header, w)
}

fn concatenate_one(p: &Path, skip_header: bool, w: &mut impl Write) -> Result<u64> {
    let f = std::fs::File::open(p).with_context(|| format!("cannot open {}", p.display()))?;
    let mut r = BufReader::with_capacity(1 << 20, f);
    if skip_header {
        let mut first = Vec::new();
        r.read_until(b'\n', &mut first)?;
    }
    let mut buf = vec![0u8; 1 << 20];
    let mut bytes = 0u64;
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        w.write_all(&buf[..n])?;
        bytes += n as u64;
    }
    Ok(bytes)
}

/// Write the rows of the complete parts `pos` (in order) to `w`: all of the first, the others
/// without their first line when the files have a header. Returns the bytes written.
pub fn concatenate(pos: &[PathBuf], header: bool, w: &mut impl Write) -> Result<u64> {
    let mut bytes = 0u64;
    for (k, p) in pos.iter().enumerate() {
        let f = std::fs::File::open(p).with_context(|| format!("cannot open {}", p.display()))?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        if header && k > 0 {
            let mut first = Vec::new();
            r.read_until(b'\n', &mut first)?;
        }
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = r.read(&mut buf)?;
            if n == 0 {
                break;
            }
            w.write_all(&buf[..n])?;
            bytes += n as u64;
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_names_sort_in_order() {
        assert_eq!(part_stem(3, 16), "03-of-16");
        assert_eq!(part_stem(16, 16), "16-of-16");
        assert_eq!(part_stem(1, 9), "1-of-9");
        assert_eq!(
            part_path(Path::new("x/out.tsv"), 2, 10),
            PathBuf::from("x/out.tsv.parts/02-of-10.done/part.tsv")
        );
    }

    fn names(d: &Path) -> HashSet<String> {
        listing(d).unwrap().unwrap()
    }

    #[test]
    fn claims_are_taken_once_and_released() {
        let d = tempfile::tempdir().unwrap();
        let Taken::Mine(c) = try_claim(d.path(), "1-of-2", &names(d.path())).unwrap() else {
            panic!("first claim")
        };
        assert_eq!(c.generation(), 0);
        // held by this live process: not taken again, from a new listing or an old one
        assert!(matches!(
            try_claim(d.path(), "1-of-2", &names(d.path())).unwrap(),
            Taken::Held(..)
        ));
        assert!(matches!(
            try_claim(d.path(), "1-of-2", &HashSet::new()).unwrap(),
            Taken::Held(..)
        ));
        assert!(!c.lost());
        drop(c);
        // the holder is this (still live) process: a claim it dropped stays held until stale
        assert!(matches!(
            try_claim(d.path(), "1-of-2", &names(d.path())).unwrap(),
            Taken::Held(..)
        ));
    }

    #[test]
    fn generations_and_a_removed_folder() {
        let mut n = HashSet::new();
        assert_eq!(newest(&n, "1-of-2"), None);
        n.insert("1-of-2.claim0".to_string());
        n.insert("1-of-2.claim1".to_string());
        n.insert("2-of-2.claim0".to_string());
        assert_eq!(newest(&n, "1-of-2"), Some(1));
        assert_eq!(newest(&n, "2-of-2"), Some(0));
        let d = tempfile::tempdir().unwrap();
        let gone = d.path().join("out.tsv.parts");
        assert!(listing(&gone).unwrap().is_none());
        assert!(try_claim_join(&gone).unwrap().is_none());
        assert!(!joined(&d.path().join("out.tsv")));
    }

    #[test]
    fn a_claim_of_a_dead_process_is_taken_over() {
        let top = tempfile::tempdir().unwrap();
        let d = top.path().join("p");
        std::fs::create_dir(&d).unwrap();
        let d = tempfile::TempDir::new_in(&d).unwrap();
        let c = claim_dir(d.path(), "1-of-1", 0);
        std::fs::create_dir(&c).unwrap();
        // a pid that no process has (above the kernel's maximum), of this machine and namespace
        let m = me();
        std::fs::write(
            c.join("owner"),
            format!(
                "{} 2147483646 {} {} 1 x generation 0\n",
                m.host, m.boot, m.pidns
            ),
        )
        .unwrap();
        let Taken::Mine(n) = try_claim(d.path(), "1-of-1", &names(d.path())).unwrap() else {
            panic!("takeover")
        };
        assert_eq!(n.generation(), 1);
        // this process's own claim, with another start time: a later process of the same number
        let c2 = claim_dir(d.path(), "2-of-2", 0);
        std::fs::create_dir(&c2).unwrap();
        std::fs::write(
            c2.join("owner"),
            format!(
                "{} {} {} {} 0 y generation 0\n",
                m.host, m.pid, m.boot, m.pidns
            ),
        )
        .unwrap();
        assert!(stale(&c2));
        // a process of the same number in another namespace (another container), or on another machine of the
        // same name (another boot): not judged by its number
        for (boot, ns) in [
            (m.boot.as_str(), "pid:[1]"),
            ("another-boot", m.pidns.as_str()),
        ] {
            let c3 = claim_dir(d.path(), &format!("3-of-3{ns}{boot}"), 0);
            std::fs::create_dir(&c3).unwrap();
            std::fs::write(
                c3.join("owner"),
                format!(
                    "{} 2147483646 {boot} {ns} 1 z{} generation 0\n",
                    m.host,
                    boot.len()
                ),
            )
            .unwrap();
            assert!(!stale(&c3));
        }
        // an owner not written whole yet: not judged by its number
        let c4 = claim_dir(d.path(), "4-of-4", 0);
        std::fs::create_dir(&c4).unwrap();
        std::fs::write(
            c4.join("owner"),
            format!("{} 2147483646 {}", m.host, m.boot),
        )
        .unwrap();
        assert!(!stale(&c4));
    }

    #[test]
    fn a_part_is_published_once_and_the_loser_is_told_so_by_the_rename() {
        let d = tempfile::tempdir().unwrap();
        let done = d.path().join("1-of-1.done");
        let mk = |n: &str| {
            let a = d.path().join(n);
            std::fs::create_dir(&a).unwrap();
            std::fs::write(a.join("part.tsv"), n).unwrap();
            a
        };
        let (a, b) = (mk("a"), mk("b"));
        assert!(publish_part(&a, &done).unwrap());
        // the second: refused by the rename itself (the folder is there, not empty): not an error, its copy dropped
        assert!(!publish_part(&b, &done).unwrap());
        assert!(!b.exists());
        assert_eq!(std::fs::read_to_string(done.join("part.tsv")).unwrap(), "a");
    }

    #[test]
    fn the_end_of_the_work_is_told_by_its_output_with_a_bounded_wait() {
        let d = tempfile::tempdir().unwrap();
        let (dir, out) = (d.path().join("out.parts"), d.path().join("out"));
        let done = || out.exists();
        // the parts' folder there and no output: not over, at once
        std::fs::create_dir(&dir).unwrap();
        let t = Instant::now();
        assert!(!work_ended_within(&dir, &done, Duration::from_secs(5)));
        assert!(t.elapsed() < Duration::from_secs(1));
        // the folder gone, the output shown a moment later (as an NFS client may): over
        std::fs::remove_dir(&dir).unwrap();
        let o2 = out.clone();
        let w = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            std::fs::write(o2, b"x").unwrap();
        });
        assert!(work_ended_within(&dir, &done, Duration::from_secs(5)));
        w.join().unwrap();
        // the folder gone and no output ever: not over, after the bounded wait
        std::fs::remove_file(&out).unwrap();
        let t = Instant::now();
        assert!(!work_ended_within(&dir, &done, Duration::from_millis(400)));
        assert!(t.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn a_process_name_is_recognised_exactly() {
        for ok in [
            "node1.123.0a1b2c3d",
            "node1.123.0a1b2c3d.piece3",
            "a.b.c.77.deadbeef.4",
            &tag(),
        ] {
            assert!(names_a_process(ok), "{ok}");
        }
        for no in [
            "mine",
            "backup",
            "node1.123",
            "node1.123.xyz",
            "123.0a1b2c3d",
            "old.v2",
        ] {
            assert!(!names_a_process(no), "{no}");
        }
    }

    #[test]
    fn the_temporaries_of_a_dead_writer_are_removed() {
        let d = tempfile::tempdir().unwrap();
        let dest = d.path().join("t.icx");
        let h = me().host.clone();
        let dead = [
            format!("t.icx.tmp.{h}.2147483600.deadbeef.0"),
            format!("t.icx.0003.tmp.{h}.2147483600.deadbeef.7"),
        ];
        let kept = [
            "t.icx.0002.tmp.otherhost.12.cafe0000.3".to_string(),
            format!("t.icx.tmp.{}.1", tag()),
            "t.icx.0001".to_string(),
            "t.icxtra.tmp.x".to_string(),
        ];
        for f in dead.iter().chain(&kept) {
            std::fs::write(d.path().join(f), b"x").unwrap();
        }
        let removed = remove_dead_temporaries(&dest, false);
        assert_eq!(removed.len(), 2, "{removed:?}");
        for f in &dead {
            assert!(!d.path().join(f).exists(), "{f}");
        }
        for f in &kept {
            assert!(d.path().join(f).exists(), "{f}");
        }
        // even the holder of the only claim to write it: never the file of a process not known to be gone (another
        // machine's, not judged dead), never its own
        assert_eq!(remove_dead_temporaries(&dest, true).len(), 0);
        assert!(d.path().join(format!("t.icx.tmp.{}.1", tag())).exists());
        // that process judged dead (its heartbeat read "ended"): its file goes
        seen()
            .lock()
            .unwrap()
            .dead
            .insert("otherhost 12 abcd".into());
        assert_eq!(remove_dead_temporaries(&dest, true).len(), 1);
    }

    /// Claims of one incarnation of another machine in `d/p/`, its heartbeat in `d/`.
    fn far_claims(d: &Path, inc: &str, stems: &[&str]) -> Vec<PathBuf> {
        let p = d.join("p");
        let _ = std::fs::create_dir(&p);
        stems
            .iter()
            .map(|stem| {
                let c = claim_dir(&p, stem, 0);
                std::fs::create_dir(&c).unwrap();
                std::fs::write(
                    c.join("owner"),
                    format!("faraway 77 boot-x pid:[1] 5 {inc} generation 0\n"),
                )
                .unwrap();
                c
            })
            .collect()
    }

    #[test]
    fn an_incarnation_is_judged_once_by_its_one_heartbeat() {
        let d = tempfile::tempdir().unwrap();
        let cs = far_claims(d.path(), "inc1", &["1-of-2", "2-of-2"]);
        let hb = heartbeat_path(&d.path().join("p"), "faraway", 77, "inc1");
        let after = Duration::from_millis(300);
        // a heartbeat that moves: alive, through either claim
        for k in 0..4 {
            std::fs::write(&hb, format!("{k}\n")).unwrap();
            assert!(!stale_after(&cs[0], after) && !stale_after(&cs[1], after));
            std::thread::sleep(Duration::from_millis(120));
        }
        // a file time years off changes nothing (what an NFS client may show of a new file)
        let old = SystemTime::UNIX_EPOCH + Duration::from_secs(1_336_158_935);
        std::fs::File::options()
            .write(true)
            .open(&hb)
            .unwrap()
            .set_modified(old)
            .unwrap();
        assert!(!stale_after(&cs[0], after));
        // it stops: dead after `after`, by this process's clock; then every claim of it at once
        std::thread::sleep(Duration::from_millis(350));
        assert!(stale_after(&cs[0], after));
        assert!(judge(&cs[1], Duration::from_secs(600))
            .unwrap()
            .contains("found dead before"));
        // another incarnation of the same process (a new token): judged on its own heartbeat, alive
        let cs2 = far_claims(d.path(), "inc2", &["3-of-3"]);
        std::fs::write(
            heartbeat_path(&d.path().join("p"), "faraway", 77, "inc2"),
            b"0\n",
        )
        .unwrap();
        assert!(!stale_after(&cs2[0], after));
    }

    #[test]
    fn an_incarnation_that_ended_or_gave_up_is_dead_at_once() {
        let d = tempfile::tempdir().unwrap();
        for (inc, text) in [("e1", "ended\n"), ("g1", "dead\n")] {
            let cs = far_claims(d.path(), inc, &[&format!("1-of-1{inc}")]);
            std::fs::write(
                heartbeat_path(&d.path().join("p"), "faraway", 77, inc),
                text,
            )
            .unwrap();
            assert!(stale_after(&cs[0], Duration::from_secs(600)), "{text}");
        }
    }

    #[test]
    fn a_process_not_seen_alive_for_half_the_stale_time_gives_its_incarnation_up() {
        let d = tempfile::tempdir().unwrap();
        let m = me();
        let mut l = Life::new("before".into());
        l.folders = vec![d.path().to_path_buf()];
        l.count = 3;
        std::fs::write(heartbeat_path(d.path(), &m.host, m.pid, "before"), b"3\n").unwrap();
        // seen alive a moment ago: the same incarnation
        assert_eq!(l.current().unwrap(), "before");
        // its last beat older than RENOUNCE (as after a stop): a new incarnation; the old heartbeat says "dead",
        // so its claims are free for every reader at once, and the new one has a heartbeat of its own
        l.last_ok = boot_clock() - RENOUNCE.as_secs_f64() - 1.0;
        // (B4: the work in hand reads that an incarnation was given up, once a pair, and stops)
        let gen0 = l.number.load(std::sync::atomic::Ordering::SeqCst);
        let now = l.current().unwrap();
        assert_ne!(now, "before");
        assert_eq!(l.given_up, 1);
        assert!(l.number.load(std::sync::atomic::Ordering::SeqCst) > gen0);
        assert_eq!(
            std::fs::read_to_string(heartbeat_path(d.path(), &m.host, m.pid, "before")).unwrap(),
            "dead\n"
        );
        assert!(heartbeat_path(d.path(), &m.host, m.pid, &now).exists());
        l.beat();
        assert_eq!(
            std::fs::read_to_string(heartbeat_path(d.path(), &m.host, m.pid, &now)).unwrap(),
            "1\n"
        );
        assert_eq!(l.current().unwrap(), now);
    }

    #[test]
    fn a_heartbeat_that_cannot_be_written_ends_the_process_and_never_loops() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        let (ok, ro) = (d.path().join("ok"), d.path().join("ro"));
        std::fs::create_dir(&ok).unwrap();
        std::fs::create_dir(&ro).unwrap();
        let mut l = Life::new("first".into());
        l.folders = vec![ok.clone(), ro.clone()];
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).unwrap();
        // (as root a read-only folder is writable: nothing to test then)
        if rewrite(&ro.join("probe"), "x").is_ok() {
            return;
        }
        // beats failing for RENOUNCE: the incarnation given up once; its successor's first beat fails too: an error
        // that names the file, and every later look says the same (no new incarnation, no new file)
        l.last_ok = boot_clock() - RENOUNCE.as_secs_f64() - 1.0;
        let e = l.current().unwrap_err().to_string();
        assert!(
            e.contains(&ro.display().to_string()) && e.contains("it stops"),
            "{e}"
        );
        let files = std::fs::read_dir(&ok).unwrap().count();
        for _ in 0..5 {
            assert!(l.current().is_err());
            l.beat();
        }
        assert_eq!(l.given_up, 1);
        assert_eq!(std::fs::read_dir(&ok).unwrap().count(), files);
        // a folder removed with its work is dropped, not a failure
        let mut l2 = Life::new("x".into());
        let gone = d.path().join("gone");
        std::fs::create_dir(&gone).unwrap();
        l2.folders = vec![ok.clone(), gone.clone()];
        std::fs::remove_dir(&gone).unwrap();
        l2.beat();
        assert_eq!(l2.folders, vec![ok.clone()]);
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[test]
    fn a_claim_whose_owner_is_never_written_is_free_after_the_stale_time() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("p");
        std::fs::create_dir(&p).unwrap();
        let c = claim_dir(&p, "1-of-1", 0);
        std::fs::create_dir(&c).unwrap();
        let after = Duration::from_millis(200);
        assert!(!stale_after(&c, after));
        std::thread::sleep(Duration::from_millis(250));
        assert!(stale_after(&c, after));
    }

    #[test]
    fn splits_are_recognised() {
        let d = tempfile::tempdir().unwrap();
        assert_eq!(split_of(d.path()).unwrap(), None);
        std::fs::write(d.path().join("03-of-16.tsv"), b"").unwrap();
        std::fs::write(d.path().join("03-of-16.tsv.meta.json"), b"").unwrap();
        assert_eq!(split_of(d.path()).unwrap(), Some(16));
        std::fs::write(d.path().join("1-of-8.tsv"), b"").unwrap();
        assert!(split_of(d.path()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn links_are_never_followed() {
        let d = tempfile::tempdir().unwrap();
        let victim = d.path().join("victim");
        std::fs::write(&victim, b"keep").unwrap();
        // a link where a part folder or a new file would go
        let parts = d.path().join("out.tsv.parts");
        std::os::unix::fs::symlink(d.path(), &parts).unwrap();
        assert!(make_parts_dir(&parts).is_err());
        let tmp = d.path().join("out.tsv.join-x-1");
        std::os::unix::fs::symlink(&victim, &tmp).unwrap();
        assert!(create_new(&tmp, b"rows").is_err());
        assert_eq!(std::fs::read(&victim).unwrap(), b"keep");
        // a real folder of this user is fine
        let ok = d.path().join("ok.parts");
        make_parts_dir(&ok).unwrap();
        make_parts_dir(&ok).unwrap();
    }

    #[test]
    fn concatenation_keeps_one_header() {
        let d = tempfile::tempdir().unwrap();
        let a = d.path().join("a");
        let b = d.path().join("b");
        std::fs::write(&a, b"h\n1\n2\n").unwrap();
        std::fs::write(&b, b"h\n3\n").unwrap();
        let mut out = Vec::new();
        let n = concatenate(&[a.clone(), b.clone()], true, &mut out).unwrap();
        assert_eq!(out, b"h\n1\n2\n3\n");
        assert_eq!(n, out.len() as u64);
        let mut out = Vec::new();
        concatenate(&[a, b], false, &mut out).unwrap();
        assert_eq!(out, b"h\n1\n2\nh\n3\n");
    }

    /// `--discard-parts` refuses while another process's heartbeat moves (naming it), and removes the folder at once
    /// when the holders have ended; it never leaves part of the folder.
    #[test]
    fn parts_are_discarded_only_without_a_live_holder() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("out.tsv.parts");
        std::fs::create_dir_all(dir.join("2-of-4.done")).unwrap();
        std::fs::write(dir.join("list.identity"), "size 1\nparts 0\n").unwrap();
        // a holder of part 3 on another machine (no process number to look up), its heartbeat beating
        let c = dir.join("3-of-4.claim0");
        std::fs::create_dir(&c).unwrap();
        std::fs::write(
            c.join("owner"),
            "elsewhere 4242 - - - abcd1234 generation 0\n",
        )
        .unwrap();
        let hb = heartbeat_path(&dir, "elsewhere", 4242, "abcd1234");
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let beat = {
            let (hb, stop) = (hb.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    n += 1;
                    let _ = std::fs::write(&hb, format!("{n}\n"));
                    std::thread::sleep(Duration::from_millis(500));
                }
            })
        };
        let e = discard_parts_dir(&dir, true, "out.tsv")
            .unwrap_err()
            .to_string();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        beat.join().unwrap();
        assert!(
            e.contains("process 4242 on elsewhere") && e.contains("Nothing was removed"),
            "{e}"
        );
        assert!(dir.join("2-of-4.done").exists() && dir.join("list.identity").exists());
        // the holder has ended: the folder goes, whole
        std::fs::write(&hb, "ended\n").unwrap();
        assert!(discard_parts_dir(&dir, true, "out.tsv").unwrap());
        assert!(!dir.exists());
        let left: Vec<_> = std::fs::read_dir(d.path()).unwrap().collect();
        assert!(left.is_empty(), "{left:?}");
        assert!(!discard_parts_dir(&dir, true, "out.tsv").unwrap());
    }

    /// A claims folder that cannot be written for a moment (made read-only for 3 s): the claim is made once it can
    /// be, not given up; a part published the same way.
    #[test]
    fn a_folder_read_only_for_a_moment_is_waited_for() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("out.tsv.parts");
        make_parts_dir(&dir).unwrap();
        let att = dir.join("1-of-2.g0.mine");
        std::fs::create_dir(&att).unwrap();
        std::fs::write(att.join("part.tsv"), b"rows\n").unwrap();
        let _ = register(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let back = {
            let dir = dir.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(3));
                std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            })
        };
        let t = Instant::now();
        let got = try_claim(&dir, "1-of-2", &names(&dir)).unwrap();
        assert!(matches!(got, Taken::Mine(_)));
        assert!(t.elapsed() >= Duration::from_secs(3));
        back.join().unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let back = {
            let dir = dir.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(2));
                std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            })
        };
        assert!(publish_part(&att, &dir.join("1-of-2.done")).unwrap());
        back.join().unwrap();
        assert!(dir.join("1-of-2.done/part.tsv").exists());
    }

    /// A claim whose first `mkdir` succeeded but was reported as failed (its reply lost): the retry finds the folder,
    /// with no owner yet, and the claim is this process's; a part published by a rename whose first try succeeded
    /// but was reported as failed: the retry finds the attempt gone and the part holding what this process wrote.
    /// A part found there that is not what this process wrote: the error stands.
    #[test]
    fn a_first_try_that_succeeded_with_its_reply_lost_is_known_again() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("out.tsv.parts");
        make_parts_dir(&dir).unwrap();
        crate::retry::LOSE_REPLIES.with(|c| c.set(1));
        match try_claim(&dir, "1-of-2", &names(&dir)).unwrap() {
            Taken::Mine(c) => assert!(!c.lost()),
            Taken::Held(..) => panic!("the claim made by the first try is this process's"),
        }
        let owner = std::fs::read_to_string(dir.join("1-of-2.claim0/owner")).unwrap();
        assert!(owner.contains(&format!(" {} ", me().pid)), "{owner}");
        // a claim made by another process, found on the first try: held, never taken
        std::fs::create_dir(dir.join("2-of-2.claim0")).unwrap();
        assert!(matches!(
            try_claim(&dir, "2-of-2", &names(&dir)).unwrap(),
            Taken::Held(..)
        ));
        // publication: the first rename made, its reply lost
        let att = dir.join("1-of-2.g0.mine");
        std::fs::create_dir(&att).unwrap();
        std::fs::write(att.join("part.tsv"), b"rows\n").unwrap();
        std::fs::write(att.join("part.tsv.meta.json"), b"{\"mine\":1}\n").unwrap();
        crate::retry::LOSE_REPLIES.with(|c| c.set(1));
        assert!(publish_part(&att, &dir.join("1-of-2.done")).unwrap());
        assert!(dir.join("1-of-2.done/part.tsv").exists() && !att.exists());
        // the first rename made, its reply lost, and the part then replaced by another's: not this process's work
        let att2 = dir.join("2-of-2.g0.mine");
        std::fs::create_dir(&att2).unwrap();
        std::fs::write(att2.join("part.tsv"), b"mine\n").unwrap();
        let done2 = dir.join("2-of-2.done");
        std::thread::scope(|s| {
            s.spawn(|| {
                // (between the first try and the retry, 5 s later: another's part in its place)
                std::thread::sleep(Duration::from_secs(2));
                std::fs::remove_dir_all(&done2).unwrap();
                std::fs::create_dir(&done2).unwrap();
                std::fs::write(done2.join("part.tsv"), b"theirs, longer\n").unwrap();
            });
            crate::retry::LOSE_REPLIES.with(|c| c.set(1));
            assert!(publish_part(&att2, &done2).is_err());
        });
    }

    /// F26, the two sequences of the eighth check: (1) this process makes the claim's folder, another (in by the
    /// retry path) writes its owner before this one does: the claim is the other's, and its owner is kept; (2) this
    /// process's first `mkdir` fails without making anything, another makes the folder and has not written its owner
    /// yet: this process, by its retry, writes its owner (exclusively), and the other, going on, finds the claim held.
    #[test]
    fn a_claim_is_never_held_by_two_processes() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("out.tsv.parts");
        make_parts_dir(&dir).unwrap();
        let other = "elsewhere 4242 - - - abcd1234 generation 0\n".to_string();
        let o2 = other.clone();
        BEFORE_OWNER.with(|h| {
            h.set(Some(Box::new(move |c: &Path| {
                let t = c.join("owner.tmp.elsewhere");
                std::fs::write(&t, &o2).unwrap();
                std::fs::hard_link(&t, c.join("owner")).unwrap();
            })))
        });
        assert!(matches!(
            try_claim(&dir, "1-of-2", &names(&dir)).unwrap(),
            Taken::Held(..)
        ));
        assert_eq!(
            std::fs::read_to_string(dir.join("1-of-2.claim0/owner")).unwrap(),
            other
        );
        // (2): the folder made by the other 1 s after this process's failed first try; this process's retry (5 s)
        crate::retry::FAIL_BEFORE.with(|c| c.set(1));
        let c2 = dir.join("2-of-2.claim0");
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_secs(1));
                std::fs::create_dir(&c2).unwrap();
            });
            assert!(matches!(
                try_claim(&dir, "2-of-2", &names(&dir)).unwrap(),
                Taken::Mine(_)
            ));
        });
        let mine = std::fs::read_to_string(c2.join("owner")).unwrap();
        assert!(mine.contains(&format!(" {} ", me().pid)), "{mine}");
        // the other goes on: its owner is refused, this process's kept
        assert!(!own_claim(&c2, &other).unwrap());
        assert_eq!(std::fs::read_to_string(c2.join("owner")).unwrap(), mine);
        // no file of the claim folders left but the owners
        for c in [dir.join("1-of-2.claim0"), c2] {
            let left: Vec<String> = std::fs::read_dir(&c)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .filter(|n| !n.starts_with("owner.tmp.elsewhere"))
                .collect();
            assert_eq!(left, ["owner"], "{c:?}");
        }
    }

    /// F31: once OUT is written, the parts' folder loses the work's files and those of this process and of processes
    /// known to be gone; a live late process's claim and heartbeat stay, for it to remove (`leave`), and the folder
    /// goes with them.
    #[test]
    fn the_parts_folder_keeps_a_live_process_files_until_it_leaves() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("out.tsv.parts");
        make_parts_dir(&dir).unwrap();
        std::fs::create_dir(dir.join("1-of-2.done")).unwrap();
        std::fs::write(dir.join("list.identity"), "x").unwrap();
        // this process: a claim and its heartbeat
        let Taken::Mine(_c) = try_claim(&dir, "1-of-2", &names(&dir)).unwrap() else {
            panic!()
        };
        // a live process of another machine (not judged dead): its claim, attempt and heartbeat
        let far = dir.join("2-of-2.claim0");
        std::fs::create_dir(&far).unwrap();
        std::fs::write(
            far.join("owner"),
            "elsewhere 4242 - - - abcd1234 generation 0\n",
        )
        .unwrap();
        std::fs::write(dir.join(".icarus-alive.elsewhere.4242.abcd1234"), "7\n").unwrap();
        std::fs::create_dir(dir.join("2-of-2.g0.elsewhere.4242.cafe0000")).unwrap();
        // a process of this machine that has ended: its attempt
        let h = me().host.clone();
        std::fs::create_dir(dir.join(format!("1-of-2.g0.{h}.2147483600.deadbeef"))).unwrap();
        remove_parts_dir(&dir);
        let mut left: Vec<String> = names(&dir).into_iter().collect();
        left.sort();
        assert_eq!(
            left,
            [
                ".icarus-alive.elsewhere.4242.abcd1234",
                "2-of-2.claim0",
                "2-of-2.g0.elsewhere.4242.cafe0000"
            ],
            "{left:?}"
        );
        // the late process leaves (simulated: its files, as its own `leave` removes them), then the folder goes
        for f in &left {
            let p = dir.join(f);
            let _ = if p.is_dir() {
                std::fs::remove_dir_all(&p)
            } else {
                std::fs::remove_file(&p)
            };
        }
        leave(&dir);
        assert!(!dir.exists());
        // `leave` of this process: its own files only
        make_parts_dir(&dir).unwrap();
        let Taken::Mine(_c2) = try_claim(&dir, "1-of-2", &names(&dir)).unwrap() else {
            panic!()
        };
        std::fs::create_dir(&far).unwrap();
        std::fs::write(
            far.join("owner"),
            "elsewhere 4242 - - - abcd1234 generation 0\n",
        )
        .unwrap();
        leave(&dir);
        let left: Vec<String> = names(&dir).into_iter().collect();
        assert_eq!(left, ["2-of-2.claim0"], "{left:?}");
    }

    /// F35: a step of a larger work (a split prefilter or search of `cluster`) whose parts folder is gone while its
    /// own output is not there (removed with the build's files) has ended when the larger work has (the tree
    /// written): at once, without the wait for its output; otherwise the wait, then not ended. F34: a claim folder
    /// with no owner left in a parts folder once the work has ended is removed with it.
    #[test]
    fn a_step_ends_with_the_work_it_belongs_to() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("x.ict.reps_aligned.tsv.parts");
        let tree = d.path().join("x.ict");
        let t = tree.clone();
        set_outer_end(Box::new(move || t.exists()));
        let t0 = Instant::now();
        assert!(!work_ended_within(
            &dir,
            &|| false,
            Duration::from_millis(300)
        ));
        std::fs::write(&tree, b"t").unwrap();
        let t1 = Instant::now();
        assert!(work_ended(&dir, &|| false));
        assert!(t1.elapsed() < Duration::from_secs(1) && t0.elapsed() < Duration::from_secs(5));
        let e: anyhow::Error = std::io::Error::from_raw_os_error(libc::ENOENT).into();
        assert!(end_explains(&e, &dir, &|| false));
        *OUTER_END.lock().unwrap() = None;
        assert!(!outer_ended());
        // F34
        make_parts_dir(&dir).unwrap();
        std::fs::create_dir(dir.join("1-of-2.claim0")).unwrap();
        remove_parts_dir(&dir);
        assert!(!dir.exists());
    }

    /// B4: why a claim is no longer this process's, in one sentence that does not contradict itself; B1: the
    /// joiner's mark stays while a live process keeps files in the parts folder, and goes last, with the folder.
    #[test]
    fn a_lost_claim_says_why_once_and_the_mark_of_the_end_goes_last() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("out.tsv.parts");
        make_parts_dir(&dir).unwrap();
        let Taken::Mine(c) = try_claim(&dir, "1-of-2", &names(&dir)).unwrap() else {
            panic!()
        };
        let next = dir.join("1-of-2.claim1");
        std::fs::create_dir(&next).unwrap();
        std::fs::write(
            next.join("owner"),
            "elsewhere 4242 - - - abcd1234 generation 1\n",
        )
        .unwrap();
        assert!(c.lost());
        let r = c.lost_reason();
        assert!(
            r.contains("process 4242 on elsewhere took it over") && !r.contains("nobody"),
            "{r}"
        );
        // the work ended: the parts folder removed by the joiner, the mark left while another live process's files stay
        mark_joined(&dir);
        std::fs::write(dir.join(".icarus-alive.elsewhere.4242.abcd1234"), "7\n").unwrap();
        remove_parts_dir(&dir);
        let mut left: Vec<String> = names(&dir).into_iter().collect();
        left.sort();
        assert_eq!(
            left,
            [
                ".icarus-alive.elsewhere.4242.abcd1234",
                "1-of-2.claim1",
                JOINED
            ],
            "{left:?}"
        );
        // (that process leaves with its files: the mark goes last, with the folder)
        std::fs::remove_dir_all(&next).unwrap();
        std::fs::remove_file(dir.join(".icarus-alive.elsewhere.4242.abcd1234")).unwrap();
        remove_parts_dir(&dir);
        assert!(!dir.exists());
        let r = c.lost_reason();
        assert!(r.contains("gone with its folder"), "{r}");
    }

    /// F36b: the joiner's mark without OUT: with a live holder in the folder, an error naming it; with none, the mark
    /// is stale, removed under a claim, and the work goes on (false); with OUT shown, the work has ended (true).
    #[test]
    fn a_stale_mark_is_removed_and_the_work_goes_on() {
        let d = tempfile::tempdir().unwrap();
        let out = d.path().join("out.tsv");
        let dir = d.path().join("out.tsv.parts");
        make_parts_dir(&dir).unwrap();
        mark_joined(&dir);
        let short = Duration::from_millis(300);
        // a live holder (beating, another machine): an error naming it, the mark kept
        let c = dir.join("1-of-2.claim0");
        std::fs::create_dir(&c).unwrap();
        std::fs::write(
            c.join("owner"),
            "marktest 5151 - - - 5151abcd generation 0\n",
        )
        .unwrap();
        let hb = dir.join(".icarus-alive.marktest.5151.5151abcd");
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let beat = {
            let (hb, stop) = (hb.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    n += 1;
                    let _ = std::fs::write(&hb, format!("{n}\n"));
                    std::thread::sleep(Duration::from_millis(300));
                }
            })
        };
        let e = settle_mark_within(&dir, &out, &|| out.exists(), true, short)
            .unwrap_err()
            .to_string();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        beat.join().unwrap();
        assert!(e.contains("process 5151 on marktest"), "{e}");
        assert!(dir.join(JOINED).exists());
        // that process ended: the mark is stale, removed, and the caller goes on
        std::fs::write(&hb, "ended\n").unwrap();
        assert!(!settle_mark_within(&dir, &out, &|| out.exists(), true, short).unwrap());
        assert!(!dir.join(JOINED).exists());
        assert!(!dir.join("mark.claim0").exists());
        // OUT there: the work has ended
        mark_joined(&dir);
        std::fs::write(&out, "x").unwrap();
        assert!(settle_mark_within(&dir, &out, &|| out.exists(), true, short).unwrap());
    }

    /// F40: the work under a claim compares the incarnation now with the one the claim was made under, never with a
    /// value read later: a give-up between the claim and the first pair is seen at the first pair.
    #[test]
    fn a_claim_knows_the_incarnation_it_was_made_under() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("out.tsv.parts");
        make_parts_dir(&dir).unwrap();
        let Taken::Mine(c) = try_claim(&dir, "1-of-2", &names(&dir)).unwrap() else {
            panic!()
        };
        let now = INC_GEN.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(c.inc_no, now);
        assert!(!c.given_up());
        // (the give-up landing after the claim, before any pair: a claim made under the incarnation before)
        let before = Claim {
            inc_no: now.wrapping_sub(1),
            inc: c.inc.clone(),
            dir: c.dir.clone(),
            stem: c.stem.clone(),
            generation: c.generation,
            took: None,
        };
        assert!(before.given_up());
        // F42: a process that has ended but is not reaped yet (a zombie) does not run (Linux /proc)
        #[cfg(target_os = "linux")]
        {
            let mut child = std::process::Command::new("true").spawn().unwrap();
            let pid = child.id() as i32;
            let t0 = std::time::Instant::now();
            while process_start(pid).is_some() && t0.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(20));
            }
            let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
            assert!(
                stat[stat.rfind(')').unwrap() + 1..]
                    .trim_start()
                    .starts_with('Z'),
                "{stat}"
            );
            assert!(process_start(pid).is_none());
            child.wait().unwrap();
        }
    }
}
