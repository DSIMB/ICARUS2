//! Optional profiling instrumentation (feature `prof`, off by default).
//!
//! Two measures, both written to the file named by `ICARUS_PROF` when the command ends:
//!
//! 1. **Stage timers and counters** (all platforms). `prof::stage(ID)` returns a guard whose
//!    lifetime is accumulated into the stage total across threads and whose call count is recorded.
//! 2. **Stack samples** (Linux `x86_64` gnu). Every millisecond of CPU time, a `SIGPROF` handler
//!    records the instruction pointer and frame-pointer chain (build with
//!    `RUSTFLAGS="-C force-frame-pointers=yes"` and decode relative offsets with `addr2line`).
//!
//! Without `--features prof`, every call compiles to a zero-cost no-op.

pub const NAMES: [&str; 24] = [
    "target_build",
    "seeds",
    "transforms",
    "grid_score",
    "refine_root",
    "rigid_finalize",
    "refine_nodes",
    "rigid_search",
    "assemble",
    "shared_assemblies",
    "candidates",
    "finalize_best",
    "refit",
    "hinges",
    "finalize_last",
    "merge_finish",
    "direction1",
    "direction2",
    "summary",
    "row_output",
    "pair_light",
    "pair_full",
    "load",
    "other",
];
pub const TARGET_BUILD: usize = 0;
pub const SEEDS: usize = 1;
pub const TRANSFORMS: usize = 2;
pub const GRID_SCORE: usize = 3;
pub const REFINE_ROOT: usize = 4;
pub const RIGID_FINALIZE: usize = 5;
pub const REFINE_NODES: usize = 6;
pub const RIGID_SEARCH: usize = 7;
pub const ASSEMBLE: usize = 8;
pub const SHARED_ASSEMBLIES: usize = 9;
pub const CANDIDATES: usize = 10;
pub const FINALIZE_BEST: usize = 11;
pub const REFIT: usize = 12;
pub const HINGES: usize = 13;
pub const FINALIZE_LAST: usize = 14;
pub const MERGE_FINISH: usize = 15;
pub const DIRECTION1: usize = 16;
pub const DIRECTION2: usize = 17;
pub const SUMMARY: usize = 18;
pub const ROW_OUTPUT: usize = 19;
pub const PAIR_LIGHT: usize = 20;
pub const PAIR_FULL: usize = 21;
pub const LOAD: usize = 22;
pub const OTHER: usize = 23;

/// Counters: calls and units of work (DP cells, superposed pairs, grid lookups).
pub const COUNTERS: [&str; 11] = [
    "dp_free",
    "dp_gap_open",
    "dp_band",
    "irls",
    "superpose",
    "quick_refine",
    "moved_dists",
    "attach_gaps",
    "first_window",
    "grid_build",
    "free_same",
];
pub const C_FREE: usize = 0;
pub const C_GAP: usize = 1;
pub const C_BAND: usize = 2;
pub const C_IRLS: usize = 3;
pub const C_SUPERPOSE: usize = 4;
pub const C_QUICK: usize = 5;
pub const C_MOVED: usize = 6;
pub const C_ATTACH: usize = 7;
pub const C_WINDOW: usize = 8;
pub const C_GRID: usize = 9;
/// Gap-free DPs skipped because the identical point set was already aligned in the pair.
pub const C_FREE_SAME: usize = 10;

#[cfg(feature = "prof")]
mod imp {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[allow(clippy::declare_interior_mutable_const)]
    const Z: AtomicU64 = AtomicU64::new(0);
    static NS: [AtomicU64; 24] = [Z; 24];
    static CALLS: [AtomicU64; 24] = [Z; 24];
    static CN: [AtomicU64; 11] = [Z; 11];
    static CU: [AtomicU64; 11] = [Z; 11];

    #[inline]
    pub fn count(k: usize, units: usize) {
        CN[k].fetch_add(1, Ordering::Relaxed);
        CU[k].fetch_add(units as u64, Ordering::Relaxed);
    }

    pub struct Timer(usize, std::time::Instant);

    #[inline]
    pub fn stage(stage: usize) -> Timer {
        thread_init();
        Timer(stage, std::time::Instant::now())
    }

    impl Drop for Timer {
        fn drop(&mut self) {
            NS[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
            CALLS[self.0].fetch_add(1, Ordering::Relaxed);
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
    mod sample {
        use std::cell::Cell;
        use std::io::Write;
        use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};

        pub const DEPTH: usize = 24;
        pub const MAX_SAMPLES: usize = 1_200_000;
        pub static BUF: AtomicPtr<u64> = AtomicPtr::new(std::ptr::null_mut());
        pub static NEXT: AtomicUsize = AtomicUsize::new(0);
        pub static DROPPED: AtomicU64 = AtomicU64::new(0);

        thread_local! {
            static STACK: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
        }

        #[inline]
        pub fn thread_init() {
            STACK.with(|s| {
                if s.get().1 == 0 {
                    s.set(stack_bounds());
                }
            });
        }

        fn stack_bounds() -> (usize, usize) {
            unsafe {
                let mut attr: libc::pthread_attr_t = std::mem::zeroed();
                if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
                    return (0, usize::MAX);
                }
                let (mut addr, mut size) = (std::ptr::null_mut(), 0usize);
                let ok = libc::pthread_attr_getstack(&attr, &mut addr, &mut size) == 0;
                libc::pthread_attr_destroy(&mut attr);
                if ok {
                    (addr as usize, addr as usize + size)
                } else {
                    (0, usize::MAX)
                }
            }
        }

        extern "C" fn on_sigprof(
            _sig: libc::c_int,
            _info: *mut libc::siginfo_t,
            ctx: *mut libc::c_void,
        ) {
            let buf = BUF.load(Ordering::Relaxed);
            if buf.is_null() {
                return;
            }
            let k = NEXT.fetch_add(1, Ordering::Relaxed);
            if k >= MAX_SAMPLES {
                DROPPED.fetch_add(1, Ordering::Relaxed);
                return;
            }
            unsafe {
                let uc = &*(ctx as *const libc::ucontext_t);
                let g = &uc.uc_mcontext.gregs;
                let pc = g[libc::REG_RIP as usize] as usize;
                let mut fp = g[libc::REG_RBP as usize] as usize;
                let sp = g[libc::REG_RSP as usize] as usize;
                let slot = buf.add(k * DEPTH);
                *slot = pc as u64;
                let mut d = 1;
                let (lo, hi) = STACK.try_with(|s| s.get()).unwrap_or((0, 0));
                if hi != 0 && hi != usize::MAX && sp >= lo && sp < hi {
                    let mut floor = sp;
                    while d < DEPTH && fp >= floor && fp + 16 <= hi && fp.is_multiple_of(8) {
                        let next = *(fp as *const usize);
                        let ret = *((fp + 8) as *const usize);
                        if ret < 4096 {
                            break;
                        }
                        *slot.add(d) = ret as u64;
                        d += 1;
                        if next <= fp {
                            break;
                        }
                        floor = fp + 16;
                        fp = next;
                    }
                }
                if d < DEPTH {
                    *slot.add(d) = 0;
                }
            }
        }

        pub fn start() {
            if std::env::var_os("ICARUS_PROF").is_none() {
                return;
            }
            let v: Vec<u64> = vec![0; MAX_SAMPLES * DEPTH];
            BUF.store(
                Box::leak(v.into_boxed_slice()).as_mut_ptr(),
                Ordering::Relaxed,
            );
            thread_init();
            unsafe {
                let mut sa: libc::sigaction = std::mem::zeroed();
                sa.sa_sigaction = on_sigprof as *const () as usize;
                sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
                libc::sigemptyset(&mut sa.sa_mask);
                libc::sigaction(libc::SIGPROF, &sa, std::ptr::null_mut());
                let us = std::env::var("ICARUS_PROF_US")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1000);
                let it = libc::itimerval {
                    it_interval: libc::timeval {
                        tv_sec: 0,
                        tv_usec: us,
                    },
                    it_value: libc::timeval {
                        tv_sec: 0,
                        tv_usec: us,
                    },
                };
                libc::setitimer(libc::ITIMER_PROF, &it, std::ptr::null_mut());
            }
        }

        fn load_base() -> u64 {
            let exe = std::fs::read_link("/proc/self/exe")
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
            for l in maps.lines() {
                let f: Vec<&str> = l.split_whitespace().collect();
                if f.len() >= 6 && f[5] == exe {
                    let start = u64::from_str_radix(f[0].split('-').next().unwrap_or("0"), 16);
                    let off = u64::from_str_radix(f[2], 16);
                    if let (Ok(s), Ok(o)) = (start, off) {
                        return s - o;
                    }
                }
            }
            0
        }

        pub fn stop_and_write_header(w: &mut impl Write) -> (*mut u64, usize, u64) {
            unsafe {
                let it: libc::itimerval = std::mem::zeroed();
                libc::setitimer(libc::ITIMER_PROF, &it, std::ptr::null_mut());
            }
            let buf = BUF.swap(std::ptr::null_mut(), Ordering::Relaxed);
            let n = NEXT.load(Ordering::Relaxed).min(MAX_SAMPLES);
            let base = load_base();
            let exe = std::fs::read_link("/proc/self/exe")
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let _ = writeln!(w, "# exe {exe}");
            let _ = writeln!(w, "# base {base:x}");
            let _ = writeln!(
                w,
                "# samples {n} dropped {}",
                DROPPED.load(Ordering::Relaxed)
            );
            (buf, n, base)
        }

        pub fn write_samples(w: &mut impl Write, buf: *mut u64, n: usize, base: u64) {
            if buf.is_null() {
                return;
            }
            for k in 0..n {
                let mut line = String::with_capacity(DEPTH * 10);
                for d in 0..DEPTH {
                    let a = unsafe { *buf.add(k * DEPTH + d) };
                    if a == 0 {
                        break;
                    }
                    if d > 0 {
                        line.push(' ');
                    }
                    if a >= base {
                        line.push_str(&format!("{:x}", a - base));
                    } else {
                        line.push_str(&format!("?{a:x}"));
                    }
                }
                let _ = writeln!(w, "{line}");
            }
        }
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")))]
    mod sample {
        use std::io::Write;
        #[inline]
        pub fn thread_init() {}
        pub fn start() {}
        pub fn stop_and_write_header(w: &mut impl Write) -> (*mut u64, usize, u64) {
            let _ = writeln!(w, "# samples 0 dropped 0");
            (std::ptr::null_mut(), 0, 0)
        }
        pub fn write_samples(_w: &mut impl Write, _buf: *mut u64, _n: usize, _base: u64) {}
    }

    pub use sample::{start, thread_init};

    pub fn report() {
        let Some(path) = std::env::var_os("ICARUS_PROF") else {
            return;
        };
        let Ok(f) = std::fs::File::create(&path) else {
            eprintln!("prof: cannot write {}", path.to_string_lossy());
            return;
        };
        let mut w = std::io::BufWriter::new(f);
        let (buf, n, base) = sample::stop_and_write_header(&mut w);
        let _ = writeln!(w, "# stage\tseconds\tcalls");
        for (k, name) in super::NAMES.iter().enumerate() {
            let _ = writeln!(
                w,
                "# stage\t{name}\t{:.6}\t{}",
                NS[k].load(Ordering::Relaxed) as f64 * 1e-9,
                CALLS[k].load(Ordering::Relaxed)
            );
        }
        for (k, name) in super::COUNTERS.iter().enumerate() {
            let _ = writeln!(
                w,
                "# count\t{name}\t{}\t{}",
                CN[k].load(Ordering::Relaxed),
                CU[k].load(Ordering::Relaxed)
            );
        }
        sample::write_samples(&mut w, buf, n, base);
        let _ = w.flush();
    }
}

#[cfg(not(feature = "prof"))]
mod imp {
    pub struct Timer;
    impl Drop for Timer {
        #[inline(always)]
        fn drop(&mut self) {}
    }
    #[inline(always)]
    pub fn stage(_stage: usize) -> Timer {
        Timer
    }
    #[inline(always)]
    pub fn thread_init() {}
    #[inline(always)]
    pub fn count(_k: usize, _units: usize) {}
    pub fn start() {}
    pub fn report() {}
}

pub use imp::{count, report, stage, start, thread_init, Timer};
