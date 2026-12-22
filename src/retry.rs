//! A write on a shared folder that fails for a moment (a folder made read-only, a full disk or a quota for a while, an
//! NFS server that does not answer) is tried again, 5 s, then twice as long each time up to a minute (about 3 min in
//! all), before the error stands and the process stops as it would have (its claims then free at once). Only such
//! failures are tried again: an answer that means something (the name is there, the folder is gone, not a
//! directory) is returned at once, since the callers decide on it (another process published, the work ended).

use std::time::Duration;

/// Tries after the first, and the wait before each (seconds).
pub const WAITS: [u64; 6] = [5, 10, 20, 40, 60, 60];

/// Whether `e` is a failure that may pass: permission (a folder made read-only for a while), a read-only file system,
/// no space or over quota, an input/output error, a stale NFS handle, a time-out, "try again".
pub fn transient(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        c.downcast_ref::<std::io::Error>().is_some_and(|io| {
            matches!(
                io.raw_os_error(),
                Some(
                    libc::EACCES
                        | libc::EPERM
                        | libc::EROFS
                        | libc::ENOSPC
                        | libc::EDQUOT
                        | libc::EIO
                        | libc::ESTALE
                        | libc::ETIMEDOUT
                        | libc::EAGAIN
                        | libc::EINTR
                )
            )
        })
    })
}

/// `f`, tried again after a transient failure (`transient`), with a warning each time naming `what`; the last error
/// once the waits are spent, or at once for any other error.
pub fn write<T>(what: &str, mut f: impl FnMut() -> anyhow::Result<T>) -> anyhow::Result<T> {
    write_n(what, |_| f())
}

/// `write`, `f` told which try it is (0: the first): an answer of a later try may mean that an earlier one had in
/// fact succeeded, its reply lost (a soft NFS mount), which only the caller can tell.
pub fn write_n<T>(what: &str, mut f: impl FnMut(usize) -> anyhow::Result<T>) -> anyhow::Result<T> {
    let mut k = 0;
    loop {
        match f(k) {
            Ok(v) => return Ok(v),
            Err(e) if k < WAITS.len() && transient(&e) && !crate::interrupt::requested() => {
                crate::human::warn(
                    false,
                    &format!(
                        "{what}: {e:#}; trying again in {} s ({}/{})",
                        WAITS[k],
                        k + 1,
                        WAITS.len()
                    ),
                );
                std::thread::sleep(Duration::from_secs(WAITS[k]));
                k += 1;
            }
            Err(e) => return Err(e),
        }
    }
}

/// The same for a plain `std::io` operation (its error kept as it is, for the caller to decide on).
pub fn io<T>(what: &str, mut f: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    io_n(what, |_| f())
}

/// `io`, `f` told which try it is (`write_n`).
pub fn io_n<T>(what: &str, mut f: impl FnMut(usize) -> std::io::Result<T>) -> std::io::Result<T> {
    write_n(what, |k| f(k).map_err(anyhow::Error::new)).map_err(|e| {
        match e.downcast::<std::io::Error>() {
            Ok(io) => io,
            Err(e) => std::io::Error::other(format!("{e:#}")),
        }
    })
}

/// `rename(src, dst)`, tried again like any write. A try after the first that finds `src` gone ("no such file")
/// is a success if and only if `dst` is there and `mine(dst)` says it holds what this process wrote (its size and
/// its record, not its existence alone): the first try had renamed it, its reply lost. Otherwise the error stands.
pub fn rename(
    what: &str,
    src: &std::path::Path,
    dst: &std::path::Path,
    mine: &dyn Fn(&std::path::Path) -> bool,
) -> std::io::Result<()> {
    io_n(what, |k| {
        match std::fs::rename(src, dst).and_then(|()| lost_reply()) {
            Err(e)
                if k > 0
                    && e.kind() == std::io::ErrorKind::NotFound
                    && std::fs::symlink_metadata(src).is_err()
                    && std::fs::symlink_metadata(dst).is_ok()
                    && mine(dst) =>
            {
                Ok(())
            }
            r => r,
        }
    })
}

/// A file that holds `bytes`, by its size and a hash of its content (for `rename`'s `mine` of a small file).
pub fn same_content(bytes_len: u64, hash: u64) -> impl Fn(&std::path::Path) -> bool {
    move |p: &std::path::Path| {
        std::fs::metadata(p).is_ok_and(|m| m.len() == bytes_len)
            && std::fs::File::open(p)
                .and_then(crate::runrec::fnv64)
                .is_ok_and(|h| h == hash)
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: the replies of this thread's next operations that succeeded, turned into an I/O error (as a soft NFS
    /// mount may lose one), so many times.
    pub static LOSE_REPLIES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// Tests: this thread's next operations fail with an I/O error before doing anything, so many times.
    pub static FAIL_BEFORE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Before an operation: nothing (or, in a test that asks for it, an I/O error, the operation not done).
pub fn failed_before() -> std::io::Result<()> {
    #[cfg(test)]
    {
        let n = FAIL_BEFORE.with(|c| c.get());
        if n > 0 {
            FAIL_BEFORE.with(|c| c.set(n - 1));
            return Err(std::io::Error::from_raw_os_error(libc::EIO));
        }
    }
    Ok(())
}

/// The reply of an operation that succeeded, kept (or, in a test that asks for it, lost: an I/O error).
pub fn lost_reply() -> std::io::Result<()> {
    #[cfg(test)]
    {
        let n = LOSE_REPLIES.with(|c| c.get());
        if n > 0 {
            LOSE_REPLIES.with(|c| c.set(n - 1));
            return Err(std::io::Error::from_raw_os_error(libc::EIO));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_failures_that_may_pass_are_tried_again() {
        let mut n = 0;
        let e = write("x", || -> anyhow::Result<()> {
            n += 1;
            Err(std::io::Error::from_raw_os_error(libc::EEXIST).into())
        });
        assert!(e.is_err());
        assert_eq!(n, 1);
        assert!(transient(
            &std::io::Error::from_raw_os_error(libc::EACCES).into()
        ));
        assert!(!transient(
            &std::io::Error::from_raw_os_error(libc::ENOENT).into()
        ));
        assert!(!transient(
            &std::io::Error::from_raw_os_error(libc::ENOTEMPTY).into()
        ));
    }
}
