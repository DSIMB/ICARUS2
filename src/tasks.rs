//! Running alignments as tasks (research, branch gpu-oxide): the pairwise alignment is written as
//! `async` functions that wait only for the GPU (feature `gpu`). Without the GPU they never wait,
//! and `block_on` runs them as ordinary calls. With it, `run_tasks` keeps many pairs in progress on
//! each thread, so that the requests of thousands of pairs go to the GPU in the same launch.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

struct Unpark {
    ready: AtomicBool,
    thread: Thread,
}

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.ready.store(true, Ordering::Release);
        self.thread.unpark();
    }
}

/// `f` run to the end on this thread.
pub fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let w = Arc::new(Unpark {
        ready: AtomicBool::new(true),
        thread: std::thread::current(),
    });
    let waker = Waker::from(w.clone());
    let mut cx = Context::from_waker(&waker);
    loop {
        w.ready.store(false, Ordering::Release);
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        while !w.ready.load(Ordering::Acquire) {
            std::thread::park();
        }
    }
}

type Task<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// On this thread, the tasks `make(k)` for the indices `next()` gives (until `None`), at most
/// `inflight` at a time; `done(k, result)` for each as it ends.
pub fn run_tasks<'a, T>(
    inflight: usize,
    mut next: impl FnMut() -> Option<usize>,
    make: impl Fn(usize) -> Task<'a, T>,
    mut done: impl FnMut(usize, T),
) {
    let cap = inflight.max(1);
    let me = std::thread::current();
    let mut live: Vec<(usize, Task<'a, T>, Arc<Unpark>, Waker)> = Vec::with_capacity(cap);
    let mut free_unparks: Vec<(Arc<Unpark>, Waker)> = Vec::with_capacity(cap);
    let mut more = true;
    loop {
        while more && live.len() < cap {
            match next() {
                Some(k) => {
                    let (u, waker) = match free_unparks.pop() {
                        Some((u, w)) => {
                            u.ready.store(true, Ordering::Release);
                            (u, w)
                        }
                        None => {
                            let u = Arc::new(Unpark {
                                ready: AtomicBool::new(true),
                                thread: me.clone(),
                            });
                            let w = Waker::from(u.clone());
                            (u, w)
                        }
                    };
                    live.push((k, make(k), u, waker));
                }
                None => more = false,
            }
        }
        if live.is_empty() {
            return;
        }
        let mut progressed = false;
        let mut i = 0;
        while i < live.len() {
            if live[i].2.ready.swap(false, Ordering::AcqRel) {
                progressed = true;
                let (_, fut, _, waker) = &mut live[i];
                let mut cx = Context::from_waker(waker);
                if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
                    let (k, _, u, w) = live.swap_remove(i);
                    free_unparks.push((u, w));
                    done(k, v);
                    continue;
                }
            }
            i += 1;
        }
        if !progressed {
            // every task waits for the GPU: sleep until one is woken
            while !live.iter().any(|t| t.2.ready.load(Ordering::Acquire)) {
                std::thread::park();
            }
        }
    }
}
