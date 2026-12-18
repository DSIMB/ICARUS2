//! Ctrl-C and SIGTERM: the first signal asks the running job to stop at its
//! next safe point (a resumable job saves a checkpoint there); the second one
//! exits at once.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Once;

static REQUESTED: AtomicBool = AtomicBool::new(false);
static SIGNALS: AtomicUsize = AtomicUsize::new(0);
static INSTALL: Once = Once::new();
/// Temporary folders of this process, removed when a second signal exits at once (no destructor runs then).
static TEMPORARY: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());

/// A temporary folder to remove if the process is stopped at once.
pub fn remove_on_exit(dir: &std::path::Path) {
    if let Ok(mut t) = TEMPORARY.lock() {
        t.push(dir.to_path_buf());
    }
}

/// A job that stopped early on request (exit status 130).
#[derive(Debug)]
pub struct Interrupted(pub String);

impl Interrupted {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Interrupted {}

/// Install the handler (once per process); `hint` is printed on the first signal.
pub fn install(hint: &'static str) {
    INSTALL.call_once(|| {
        let _ = ctrlc::set_handler(move || {
            if SIGNALS.fetch_add(1, Ordering::SeqCst) == 0 {
                REQUESTED.store(true, Ordering::SeqCst);
                eprintln!("\n{hint} (press Ctrl-C again to stop immediately)");
                crate::human::log_line(hint);
            } else {
                eprintln!("\nstopping now");
                if let Ok(t) = TEMPORARY.lock() {
                    for d in t.iter() {
                        let _ = std::fs::remove_dir_all(d);
                    }
                }
                std::process::exit(130);
            }
        });
    });
}

/// A stop was requested.
pub fn requested() -> bool {
    REQUESTED.load(Ordering::SeqCst)
}
