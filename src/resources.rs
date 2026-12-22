//! Rough resource estimates and checks, so that a job that cannot fit on the
//! machine is refused up front instead of freezing it.

use std::path::Path;

use anyhow::{bail, Result};

use crate::human;

/// Memory held per structure by `search` (parsed database records, fragment
/// signatures and Protein Unit trees), ≈ 60–70 KB per AlphaFold model.
pub const BYTES_PER_STRUCTURE: u64 = 70_000;
/// Rough alignment cost per pair per core, in seconds: a pair aligned once (candidates, lists; AlphaFold
/// models), and a pair of a search of every structure in two passes (most pairs get the quick pass only). Rough:
/// the cost grows with the lengths of the structures.
pub const SECONDS_PER_PAIR: (f64, f64) = (0.030, 0.008);
/// Bytes of one default output row (rough; more with `transforms`).
pub const BYTES_PER_ROW: u64 = 1_000;

fn kib(line: &str) -> Option<u64> {
    line.split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()
        .map(|k| k * 1024)
}

/// Memory this process could still use: what the system reports as available,
/// capped by a cgroup limit (container, Slurm job) if there is one.
pub fn available_memory() -> Option<u64> {
    let system = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("MemAvailable:"))
                .and_then(kib)
        })
        .or_else(macos_memory);
    let cgroup = linux_cgroup_available();
    match (system, cgroup) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// Available memory under Linux cgroup v2 or v1 limits for this process (`/proc/self/cgroup`),
/// walking up ancestor cgroups so nested container / Slurm limits are respected.
fn linux_cgroup_available() -> Option<u64> {
    let read_u64 = |p: &Path| {
        std::fs::read_to_string(p)
            .ok()
            .and_then(|t| t.trim().parse::<u64>().ok())
    };
    let mut best: Option<u64> = None;
    let consider = |best: &mut Option<u64>, avail: u64| {
        *best = Some(best.map_or(avail, |b| b.min(avail)));
    };
    if let Ok(text) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in text.lines() {
            let mut parts = line.splitn(3, ':');
            let (Some(hier), Some(ctrls), Some(rel)) = (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let rel = rel.trim_start_matches('/');
            if hier == "0" && ctrls.is_empty() {
                // cgroup v2: check process cgroup and each ancestor up to `/sys/fs/cgroup`
                let root = Path::new("/sys/fs/cgroup");
                let mut cur = if rel.is_empty() {
                    root.to_path_buf()
                } else {
                    root.join(rel)
                };
                loop {
                    if let Some(max) = read_u64(&cur.join("memory.max")) {
                        let used = read_u64(&cur.join("memory.current")).unwrap_or(0);
                        consider(&mut best, max.saturating_sub(used));
                    }
                    if cur == root {
                        break;
                    }
                    let Some(parent) = cur.parent() else {
                        break;
                    };
                    cur = parent.to_path_buf();
                }
            } else if ctrls.split(',').any(|c| c == "memory") {
                // cgroup v1 memory controller (ignore "unlimited" sentinels >= 1 EiB)
                let root = Path::new("/sys/fs/cgroup/memory");
                let mut cur = if rel.is_empty() {
                    root.to_path_buf()
                } else {
                    root.join(rel)
                };
                loop {
                    if let Some(lim) = read_u64(&cur.join("memory.limit_in_bytes")) {
                        if lim < (1u64 << 60) {
                            let used = read_u64(&cur.join("memory.usage_in_bytes")).unwrap_or(0);
                            consider(&mut best, lim.saturating_sub(used));
                        }
                    }
                    if cur == root {
                        break;
                    }
                    let Some(parent) = cur.parent() else {
                        break;
                    };
                    cur = parent.to_path_buf();
                }
            }
        }
    }
    if best.is_none() {
        if let Some(max) = read_u64(Path::new("/sys/fs/cgroup/memory.max")) {
            let used = read_u64(Path::new("/sys/fs/cgroup/memory.current")).unwrap_or(0);
            consider(&mut best, max.saturating_sub(used));
        }
    }
    best
}

#[cfg(target_os = "macos")]
fn macos_memory() -> Option<u64> {
    let sysctl_u64 = |name: &std::ffi::CStr| -> Option<u64> {
        let mut val: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `sysctlbyname` writes up to `len` bytes into `val`.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                std::ptr::from_mut(&mut val).cast::<libc::c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            return None;
        }
        // Some macOS sysctls return 32-bit integers.
        if len == std::mem::size_of::<u32>() {
            Some(u64::from(u32::from_ne_bytes(
                val.to_ne_bytes()[..4].try_into().ok()?,
            )))
        } else {
            Some(val)
        }
    };
    if let (Some(page), Some(free)) = (
        sysctl_u64(c"hw.pagesize"),
        sysctl_u64(c"vm.page_free_count"),
    ) {
        let inactive = sysctl_u64(c"vm.page_inactive_count").unwrap_or(0);
        let purgeable = sysctl_u64(c"vm.page_purgeable_count").unwrap_or(0);
        let speculative = sysctl_u64(c"vm.page_speculative_count").unwrap_or(0);
        let avail = free
            .saturating_add(inactive)
            .saturating_add(purgeable)
            .saturating_add(speculative)
            .saturating_mul(page);
        if avail > 0 {
            return Some(avail);
        }
    }
    sysctl_u64(c"hw.memsize").filter(|&m| m > 0)
}

#[cfg(not(target_os = "macos"))]
fn macos_memory() -> Option<u64> {
    None
}

/// Free space on the file system that holds `path` (or its nearest existing parent).
pub fn free_disk(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let mut p = std::fs::canonicalize(path).ok().or_else(|| {
        let abs = std::env::current_dir().ok()?.join(path);
        Some(abs)
    })?;
    while !p.exists() {
        p = p.parent()?.to_path_buf();
    }
    let c = std::ffi::CString::new(p.as_os_str().as_bytes()).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    (unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0)
        // (the two fields are narrower than u64 on some systems)
        .then(|| {
            #[allow(clippy::unnecessary_cast)]
            (s.f_bavail as u64).saturating_mul(s.f_frsize as u64)
        })
}

/// Refuse a job needing about `need` bytes of memory when less is available.
/// `what` names the step, `hint` says what to do instead.
pub fn require_memory(what: &str, need: u64, hint: &str) -> Result<()> {
    let Some(avail) = available_memory() else {
        return Ok(());
    };
    if need > avail {
        bail!(
            "{what} needs about {} of memory but only {} is available on this machine{}\n\
             (use --no-resource-check to run it anyway)",
            human::bytes(need),
            human::bytes(avail),
            if hint.is_empty() {
                String::new()
            } else {
                format!("; {hint}")
            }
        );
    }
    Ok(())
}

/// Warning text when the job would take most of the memory, else None.
pub fn tight_memory(need: u64) -> Option<String> {
    let avail = available_memory()?;
    (u128::from(need) * 10 > u128::from(avail) * 7).then(|| {
        format!(
            "this job needs about {} of the {} of memory available; other programs may be slowed down",
            human::bytes(need),
            human::bytes(avail)
        )
    })
}

/// Estimated wall time of `pairs` alignments on `threads` cores.
pub fn align_seconds(pairs: u64, threads: usize, two_passes: bool) -> f64 {
    let per = if two_passes {
        SECONDS_PER_PAIR.1
    } else {
        SECONDS_PER_PAIR.0
    };
    pairs as f64 * per / threads.max(1) as f64
}

/// Resident memory of this process, now and at its peak (bytes).
pub fn resident_memory() -> Option<(u64, u64)> {
    if let Ok(t) = std::fs::read_to_string("/proc/self/status") {
        let get = |key: &str| t.lines().find(|l| l.starts_with(key)).and_then(kib);
        if let (Some(rss), Some(hwm)) = (get("VmRSS:"), get("VmHWM:")) {
            return Some((rss, hwm));
        }
    }
    #[cfg(target_os = "macos")]
    {
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) } == 0 && u.ru_maxrss > 0 {
            let peak = u.ru_maxrss as u64;
            return Some((peak, peak));
        }
    }
    None
}

/// CPU time (user + system) this process has used, seconds.
fn cpu_seconds() -> f64 {
    // SAFETY: getrusage only writes into `u`, which lives on this stack.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) } != 0 {
        return 0.0;
    }
    let s = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    s(u.ru_utime) + s(u.ru_stime)
}

/// With the environment variable ICARUS_TIMINGS set, one line on stderr per
/// stage of a command: the wall and CPU time since the previous call, the
/// resident memory now and at its peak. Call it when a stage ends.
pub fn stage(label: &str) {
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;
    static LAST: OnceLock<Option<Mutex<(Instant, f64)>>> = OnceLock::new();
    let last = LAST.get_or_init(|| {
        std::env::var_os("ICARUS_TIMINGS").map(|_| Mutex::new((Instant::now(), 0.0)))
    });
    let Some(last) = last else { return };
    let Ok(mut last) = last.lock() else { return };
    let (now, cpu) = (Instant::now(), cpu_seconds());
    let (rss, peak) = resident_memory().unwrap_or((0, 0));
    eprintln!(
        "timing\t{label}\twall {:.2} s\tcpu {:.2} s\trss {} MB\tpeak {} MB",
        (now - last.0).as_secs_f64(),
        cpu - last.1,
        rss >> 20,
        peak >> 20
    );
    *last = (now, cpu);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates_and_probes_are_sane() {
        assert!(available_memory().is_none_or(|m| m > 0));
        assert!(free_disk(Path::new("some/new/dir/file.tsv")).is_some());
        assert!((align_seconds(1000, 10, false) - 3.0).abs() < 1e-9);
        assert!(require_memory("x", u64::MAX, "").is_err());
        assert!(require_memory("x", 1, "").is_ok());
    }
}
