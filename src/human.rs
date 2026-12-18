//! Human-readable numbers, sizes, durations and local times for messages.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// 1240000 -> "1,240,000".
pub fn count(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (k, c) in s.chars().enumerate() {
        if k > 0 && (s.len() - k).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Units per second: thousands separators above 100, one decimal below 10.
pub fn rate(r: f64) -> String {
    if !r.is_finite() || r <= 0.0 {
        "0".to_string()
    } else if r >= 100.0 {
        count(r.round() as u64)
    } else if r >= 10.0 {
        format!("{r:.0}")
    } else {
        format!("{r:.1}")
    }
}

/// Seconds -> "42s", "8m42s", "4h35m", "2d03h".
pub fn duration(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    match s {
        0..=59 => format!("{s}s"),
        60..=3599 => format!("{}m{:02}s", s / 60, s % 60),
        3600..=86_399 => format!("{}h{:02}m", s / 3600, s % 3600 / 60),
        _ => format!("{}d{:02}h", s / 86_400, s % 86_400 / 3600),
    }
}

/// Bytes -> "512 B", "51.2 MB" (decimal units).
pub fn bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let (mut v, mut k) = (n as f64, 0);
    while v >= 1000.0 && k < UNITS.len() - 1 {
        v /= 1000.0;
        k += 1;
    }
    if k == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[k])
    }
}

/// "" for one, "s" otherwise.
pub fn plural(n: usize) -> &'static str {
    if n == 1 {
        ""
    } else {
        "s"
    }
}

pub fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

/// Local time now, "17:02:11".
pub fn hms_now() -> String {
    let (_, _, _, h, mi, s) = local(now_secs());
    format!("{h:02}:{mi:02}:{s:02}")
}

/// `ICARUS_GPU` is set and this build holds no GPU code: say so, once.
#[cfg(not(feature = "gpu"))]
pub fn no_gpu_build(quiet: bool) {
    static SAID: std::sync::Once = std::sync::Once::new();
    if matches!(
        std::env::var("ICARUS_GPU").as_deref(),
        Ok("1") | Ok("check")
    ) {
        SAID.call_once(|| {
            warn(
                quiet,
                "ICARUS_GPU is set, but this build has no GPU support: the search runs on the CPU (install.sh --gpu \
                 installs the other build)",
            )
        });
    }
}

/// Local date and time of `secs` since the epoch, "2026-09-28 17:02:11".
pub fn datetime(secs: i64) -> String {
    let (y, mo, d, h, mi, s) = local(secs);
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02}")
}

pub fn datetime_now() -> String {
    datetime(now_secs())
}

/// Modification time of a file in seconds since the epoch (0 if unknown).
pub fn mtime(path: &Path) -> i64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs() as i64)
}

/// Broken-down local time (year, month, day, hour, minute, second).
fn local(secs: i64) -> (i32, u32, u32, u32, u32, u32) {
    #[cfg(unix)]
    {
        let t = secs as _;
        // SAFETY: localtime_r only writes into `tm`, which lives on this stack.
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        if !unsafe { libc::localtime_r(&t, &mut tm) }.is_null() {
            return (
                tm.tm_year + 1900,
                (tm.tm_mon + 1) as u32,
                tm.tm_mday as u32,
                tm.tm_hour as u32,
                tm.tm_min as u32,
                tm.tm_sec as u32,
            );
        }
    }
    // UTC (civil-from-days, H. Hinnant)
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let y = (yoe + era * 400 + i64::from(m <= 2)) as i32;
    (
        y,
        m,
        d,
        (rem / 3600) as u32,
        (rem % 3600 / 60) as u32,
        (rem % 60) as u32,
    )
}

/// "[17:02:11] icarus align: created directory out" on stderr, unless quiet.
pub fn status(quiet: bool, what: &str, msg: &str) {
    if !quiet {
        let line = format!("[{}] {what}: {msg}", hms_now());
        eprintln!("{line}");
        log_line(&line);
    }
}

/// "warning: …" on stderr, unless quiet.
pub fn warn(quiet: bool, msg: &str) {
    if !quiet {
        eprintln!("warning: {msg}");
        log_line(&format!("warning: {msg}"));
    }
}
/// Pipeline logging without redirecting stderr away from its terminal. The
/// caller opens an append-only log descriptor, inherited through exec. We dup
/// it once and own only the duplicate. No path is opened or truncated here.
pub fn log_line(line: &str) {
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::fd::FromRawFd;
        use std::sync::{Mutex, OnceLock};
        static LOG: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
        let log = LOG.get_or_init(|| {
            let fd: i32 = std::env::var("ICARUS_LOG_FD").ok()?.parse().ok()?;
            if fd < 3 {
                return None;
            }
            // SAFETY: dup validates the descriptor; the new descriptor belongs
            // exclusively to this File and is closed when the process exits.
            let owned = unsafe { libc::dup(fd) };
            if owned < 0 {
                return None;
            }
            Some(Mutex::new(unsafe { std::fs::File::from_raw_fd(owned) }))
        });
        if let Some(log) = log {
            if let Ok(mut f) = log.lock() {
                if let Err(e) = writeln!(f, "{line}") {
                    eprintln!("warning: cannot append pipeline log: {e}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_have_thousands_separators() {
        assert_eq!(count(0), "0");
        assert_eq!(count(999), "999");
        assert_eq!(count(1000), "1,000");
        assert_eq!(count(1_240_000), "1,240,000");
    }

    #[test]
    fn durations_use_two_units() {
        assert_eq!(duration(42.0), "42s");
        assert_eq!(duration(522.0), "8m42s");
        assert_eq!(duration(16_500.0), "4h35m");
        assert_eq!(duration(183_600.0), "2d03h");
    }

    #[test]
    fn sizes_and_rates() {
        assert_eq!(bytes(512), "512 B");
        assert_eq!(bytes(51_200_000), "51.2 MB");
        assert_eq!(rate(1532.4), "1,532");
        assert_eq!(rate(42.4), "42");
        assert_eq!(rate(3.25), "3.2");
        assert_eq!(rate(0.0), "0");
    }

    #[test]
    fn datetime_has_a_fixed_layout() {
        let d = datetime(1_790_000_000);
        assert_eq!(d.len(), 19, "{d}");
        assert_eq!(&d[4..5], "-");
        assert_eq!(&d[10..11], " ");
        assert_eq!(&d[13..14], ":");
        assert_eq!(hms_now().len(), 8);
    }
}
