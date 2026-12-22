//! Progress of long jobs on stderr: a live bar on a terminal, one timestamped
//! line per minute otherwise (log files, Slurm). Workers only bump an atomic
//! counter; a background thread draws.

use std::collections::VecDeque;
use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};

use crate::human;

/// Job-wide context given by a pipeline that runs one job as several
/// processes (e.g. one `icarus search` per chunk).
#[derive(Clone, Debug, Default)]
pub struct JobContext {
    /// Units done by earlier processes of the job.
    pub offset: u64,
    /// Units of the whole job.
    pub total: Option<u64>,
    /// Shown after the command name, e.g. "chunk 3/10".
    pub label: Option<String>,
}

/// Rates are measured over this window.
const WINDOW: Duration = Duration::from_secs(300);

/// "1,200,000/2,000,000 pairs (60.0%) · 1,532 pairs/s · elapsed 13m04s · ETA 8m42s"
pub fn describe(pos: u64, total: u64, unit: &str, rate: f64, elapsed: f64) -> String {
    // (a total that was an estimate can be passed: `mc::alignments`)
    let pos = pos.min(total);
    let eta = if rate > 0.0 {
        human::duration(total.saturating_sub(pos) as f64 / rate)
    } else {
        "?".to_string()
    };
    format!(
        "{}/{} {unit} ({:.1}%) · {} {unit}/s · elapsed {} · ETA {eta}",
        human::count(pos),
        human::count(total),
        100.0 * pos as f64 / total.max(1) as f64,
        human::rate(rate),
        human::duration(elapsed)
    )
}

/// Seconds between progress lines when stderr is not a terminal.
fn interval() -> f64 {
    std::env::var("ICARUS_PROGRESS_INTERVAL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60.0)
}

pub struct Progress {
    done: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Progress {
    /// `what`: e.g. "icarus search"; `unit`: e.g. "pairs"; `total`: units of
    /// this process; `already`: units done before it (a resumed run).
    pub fn start(
        what: &str,
        unit: &'static str,
        total: u64,
        already: u64,
        job: &JobContext,
        quiet: bool,
    ) -> Self {
        let done = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = (!quiet && total > 0).then(|| {
            let (d, st) = (Arc::clone(&done), Arc::clone(&stop));
            let label = match &job.label {
                Some(l) => format!("{what} {l}"),
                None => what.to_string(),
            };
            let base = job.offset + already;
            let job_total = job.total.unwrap_or(job.offset + total).max(base);
            let tty = std::io::stderr().is_terminal();
            std::thread::spawn(move || draw(&label, unit, base, job_total, tty, &d, &st))
        });
        Self { done, stop, thread }
    }

    pub fn inc(&self, n: u64) {
        self.done.fetch_add(n, Ordering::Relaxed);
    }

    pub fn done(&self) -> u64 {
        self.done.load(Ordering::Relaxed)
    }

    pub fn finish(mut self) {
        self.stop_thread();
    }

    fn stop_thread(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        self.stop_thread();
    }
}

/// A gap between two looks of the progress thread longer than this: the process was stopped meanwhile.
const GAP: Duration = Duration::from_secs(10);

fn draw(
    label: &str,
    unit: &str,
    base: u64,
    total: u64,
    tty: bool,
    done: &AtomicU64,
    stop: &AtomicBool,
) {
    let mut start = Instant::now();
    let every = interval();
    let bar = tty.then(|| {
        let b = ProgressBar::with_draw_target(Some(total), ProgressDrawTarget::stderr());
        b.set_style(
            ProgressStyle::with_template("{prefix} [{bar:30}] {msg}")
                .expect("valid template")
                .progress_chars("##-"),
        );
        b.set_prefix(label.to_string());
        b.set_position(base);
        b
    });
    let mut samples: VecDeque<(Instant, u64)> = VecDeque::new();
    let mut last_line: Option<Instant> = None;
    let mut last_look = Instant::now();
    loop {
        let finished = stop.load(Ordering::Acquire);
        let now = Instant::now();
        // (this thread looks every half second: a much longer gap is a process that was stopped (SIGSTOP, a
        // suspended job); the rate and the elapsed time are those of the process running, the gap left out)
        let gap = now.duration_since(last_look);
        if gap > GAP {
            start += gap;
            samples.clear();
        }
        last_look = now;
        let d = done.load(Ordering::Relaxed);
        samples.push_back((now, d));
        while samples.len() > 2 && now.duration_since(samples[0].0) > WINDOW {
            samples.pop_front();
        }
        let (t0, d0) = samples[0];
        let span = now.duration_since(t0).as_secs_f64();
        let elapsed = now.duration_since(start).as_secs_f64();
        let rate = if span >= 5.0 {
            (d - d0) as f64 / span
        } else {
            d as f64 / elapsed.max(1e-3)
        };
        let msg = describe(base + d, total, unit, rate, elapsed);
        let due = match last_line {
            None => elapsed >= every,
            Some(t) => now.duration_since(t).as_secs_f64() >= every,
        };
        if let Some(b) = &bar {
            b.set_position(base + d);
            b.set_message(msg.clone());
        }
        if due || finished {
            let line = format!("[{}] {label}: {msg}", human::hms_now());
            human::log_line(&line);
            if bar.is_none() && (due || last_line.is_some()) {
                eprintln!("{line}");
            }
            last_line = Some(now);
        }
        if finished {
            break;
        }
        std::thread::park_timeout(Duration::from_millis(500));
    }
    if let Some(b) = bar {
        b.finish_and_clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_line_has_counts_rate_and_eta() {
        assert_eq!(
            describe(1_200_000, 2_000_000, "pairs", 1532.0, 784.0),
            "1,200,000/2,000,000 pairs (60.0%) · 1,532 pairs/s · elapsed 13m04s · ETA 8m42s"
        );
        assert!(describe(0, 10, "files", 0.0, 1.0).ends_with("ETA ?"));
    }
}
