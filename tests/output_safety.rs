use icarus::{outfiles, runrec};
use std::io::Write;

#[test]
fn a_concurrent_destination_is_not_overwritten() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("out");
    let mut writer = outfiles::AtomicFile::create(&p).unwrap();
    writer.write_all(b"ours").unwrap();
    std::fs::write(&p, "theirs").unwrap();
    assert!(writer.commit().is_err());
    assert_eq!(std::fs::read_to_string(&p).unwrap(), "theirs");
}

#[test]
fn concurrent_writers_do_not_share_temporary_files() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("out");
    let mut a = outfiles::AtomicFile::create(&p).unwrap();
    let mut b = outfiles::AtomicFile::create(&p).unwrap();
    a.write_all(b"first").unwrap();
    b.write_all(b"second").unwrap();
    a.commit().unwrap();
    assert!(b.commit().is_err());
    assert_eq!(std::fs::read_to_string(&p).unwrap(), "first");
}

#[test]
fn queued_lock_holders_share_one_persistent_inode() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("out");
    let a = runrec::lock(&p).unwrap();
    let queued = std::fs::OpenOptions::new()
        .write(true)
        .open(d.path().join("out.lock"))
        .unwrap();
    drop(a);
    queued.try_lock().unwrap();
    assert!(
        runrec::lock(&p).is_err(),
        "a queued writer must exclude a later writer"
    );
}

#[test]
fn missing_parent_then_dotdot_cannot_hide_an_input_collision() {
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("input.pdb");
    std::fs::write(&input, "input").unwrap();
    let alias = d.path().join("new/../input.pdb");
    assert!(outfiles::check_distinct(&[alias], &[input.as_path()]).is_err());
    assert!(!d.path().join("new").exists());
}
