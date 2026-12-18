//! Command-line behaviour, running the icarus binary.

mod common;

use common::*;

fn golden(name: &str) -> String {
    std::fs::read_to_string(data(&format!("golden/{name}"))).unwrap()
}

fn local_hostname() -> String {
    icarus::commands::search_parts::host()
        .trim()
        .replace(char::is_whitespace, "_")
}

#[test]
fn legacy_outputs_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let o = run_ok(
        icarus()
            .arg("align")
            .arg(data("d1nls__.pdb"))
            .arg(data("d2bqpa_.pdb"))
            .arg("--tsv"),
    );
    // the E-value columns follow the 2.0 record
    assert_eq!(keep_columns(&stdout(&o), 20), golden("align.tsv"));
    // pairs: column 21 (ms) is a timing
    let o = run_ok(
        icarus()
            .arg("pairs")
            .arg(data("pairs.tsv"))
            .arg("--dir")
            .arg(data(""))
            .args(["--ext", ".pdb", "-t", "2"]),
    );
    assert_eq!(keep_columns(&stdout(&o), 20), golden("pairs.tsv"));
    // search over a database of the two test structures
    let db = dir.path().join("t.icdb");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(data(""))
            .arg(&db)
            .args(["-t", "2"]),
    );
    // every pair, in the order aligned (the order of the golden file)
    let o = run_ok(icarus().arg("search").arg(&db).arg(&db).args([
        "-t",
        "2",
        "--exhaustive",
        "--sort",
        "database",
    ]));
    assert_eq!(keep_columns(&stdout(&o), 20), golden("search.tsv"));
}
use std::path::Path;

fn align_cmd() -> std::process::Command {
    let mut c = icarus();
    c.arg("align")
        .arg(data("d1nls__.pdb"))
        .arg(data("d2bqpa_.pdb"));
    c
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

#[test]
fn align_without_output_dir_writes_nothing() {
    let d = tempfile::tempdir().unwrap();
    let o = run_ok(align_cmd().current_dir(d.path()));
    assert!(stdout(&o).contains("FINDINGS"));
    assert!(names(d.path()).is_empty());
}

#[test]
fn align_writes_the_default_set() {
    let d = tempfile::tempdir().unwrap();
    let out = d.path().join("out");
    let o = run_ok(align_cmd().arg("-o").arg(&out));
    let p = "d1nls___vs_d2bqpa_";
    assert_eq!(
        names(&out),
        [
            format!("{p}.aln.fasta"),
            format!("{p}.json"),
            format!("{p}.pml"),
            format!("{p}.report.txt"),
            format!("{p}.superposed.pdb"),
        ]
    );
    let s = stdout(&o);
    assert!(s.contains("FILES") && s.contains(&format!("{p}.superposed.pdb")));
    let pml = std::fs::read_to_string(out.join(format!("{p}.pml"))).unwrap();
    assert!(pml.contains(&format!("load {p}.superposed.pdb")));
    let report = std::fs::read_to_string(out.join(format!("{p}.report.txt"))).unwrap();
    assert!(!report.contains('\x1b') && report.contains("FILES"));
}

#[test]
fn align_formats_all_writes_eleven_files() {
    let d = tempfile::tempdir().unwrap();
    run_ok(
        align_cmd()
            .arg("-o")
            .arg(d.path())
            .args(["--formats", "all"]),
    );
    assert_eq!(names(d.path()).len(), 11);
}

#[test]
fn align_formats_need_an_output_dir() {
    let o = run_fail(align_cmd().args(["--formats", "pdb"]));
    assert!(stderr(&o).contains("-o DIR"), "{}", stderr(&o));
}

#[test]
fn align_unknown_format_lists_the_available_ones() {
    let d = tempfile::tempdir().unwrap();
    let o = run_fail(
        align_cmd()
            .arg("-o")
            .arg(d.path())
            .args(["--formats", "pdb,nope"]),
    );
    let e = stderr(&o);
    assert!(
        e.contains("unknown format 'nope'") && e.contains("clustal"),
        "{e}"
    );
}

#[test]
fn align_pml_brings_its_pdb() {
    let d = tempfile::tempdir().unwrap();
    run_ok(
        align_cmd()
            .arg("-o")
            .arg(d.path())
            .args(["--formats", "pml", "--prefix", "x"]),
    );
    assert_eq!(names(d.path()), ["x.pml", "x.superposed.pdb"]);
}

#[test]
fn align_refuses_a_prefix_a_script_cannot_hold() {
    let d = tempfile::tempdir().unwrap();
    let o = run_fail(align_cmd().arg("-o").arg(d.path()).args([
        "--formats",
        "pml",
        "--prefix",
        "x;system echo pwned",
    ]));
    assert!(
        stderr(&o).contains("PyMOL or ChimeraX script"),
        "{}",
        stderr(&o)
    );
    assert!(names(d.path()).is_empty());
    // without a script the same prefix is a file name like another
    run_ok(
        align_cmd()
            .arg("-o")
            .arg(d.path())
            .args(["--formats", "fasta", "--prefix", "x;y"]),
    );
}

#[test]
fn align_refuses_to_overwrite_unless_forced() {
    let d = tempfile::tempdir().unwrap();
    run_ok(align_cmd().arg("-o").arg(d.path()));
    let o = run_fail(align_cmd().arg("-o").arg(d.path()));
    let e = stderr(&o);
    assert!(e.contains("already exist") && e.contains("--force"), "{e}");
    run_ok(align_cmd().arg("-o").arg(d.path()).arg("--force"));
    assert_eq!(names(d.path()).len(), 5, "no temporary file left");
}

#[test]
fn align_self_writes_files() {
    let d = tempfile::tempdir().unwrap();
    run_ok(
        icarus()
            .arg("align")
            .arg(data("d1nls__.pdb"))
            .arg(data("d1nls__.pdb"))
            .arg("-o")
            .arg(d.path())
            .args(["--formats", "fasta,pml"]),
    );
    let fa = std::fs::read_to_string(d.path().join("d1nls___vs_d1nls__.aln.fasta")).unwrap();
    let heads: Vec<&str> = fa.lines().filter(|l| l.starts_with('>')).collect();
    assert_eq!(heads.len(), 2);
    assert_ne!(heads[0].split(' ').next(), heads[1].split(' ').next());
}

#[test]
fn align_creates_output_directory() {
    let d = tempfile::tempdir().unwrap();
    let out = d.path().join("a/b/c");
    let o = run_ok(align_cmd().arg("-o").arg(&out).args(["--formats", "json"]));
    assert!(stderr(&o).contains("created directory"));
    assert_eq!(names(&out).len(), 1);
}

#[test]
fn align_quiet_prints_nothing() {
    let o = run_ok(align_cmd().arg("-q"));
    assert!(stdout(&o).is_empty() && stderr(&o).is_empty());
}

#[test]
fn align_reports_the_chains_of_a_file() {
    let o = run_fail(align_cmd().args(["--chain1", "Z"]));
    assert!(
        stderr(&o).contains("protein chains in this file: A"),
        "{}",
        stderr(&o)
    );
}
fn pairs_cmd() -> std::process::Command {
    let mut c = icarus();
    c.arg("pairs")
        .arg(data("pairs.tsv"))
        .arg("--dir")
        .arg(data(""))
        .args(["--ext", ".pdb", "-t", "2"]);
    c
}

#[test]
fn pairs_output_is_not_overwritten_unless_forced() {
    let d = tempfile::tempdir().unwrap();
    let out = d.path().join("r.tsv");
    run_ok(pairs_cmd().arg("-o").arg(&out));
    let e = stderr(&run_fail(pairs_cmd().arg("-o").arg(&out)));
    assert!(e.contains("--force"), "{e}");
    run_ok(pairs_cmd().arg("-o").arg(&out).arg("--force"));
}

#[test]
fn pairs_reports_missing_structures() {
    let d = tempfile::tempdir().unwrap();
    let list = d.path().join("l.tsv");
    std::fs::write(&list, "nope\td1nls__\nd1nls__\td2bqpa_\n").unwrap();
    let o = run_ok(
        icarus()
            .arg("pairs")
            .arg(&list)
            .arg("--dir")
            .arg(data(""))
            .args(["--ext", ".pdb", "-t", "2"]),
    );
    assert_eq!(stdout(&o).lines().count(), 2, "header + one row");
    let e = stderr(&o);
    assert!(
        e.contains("1 structure could not be read and 1 pair skipped"),
        "{e}"
    );
    assert!(e.contains("nope"), "{e}");
}

#[test]
fn pairs_m8_mode_and_progress_lines() {
    let o = run_ok(
        pairs_cmd()
            .args(["--format", "m8"])
            .env("ICARUS_PROGRESS_INTERVAL", "0"),
    );
    for l in stdout(&o).lines() {
        assert_eq!(l.split('\t').count(), 15, "{l}");
    }
    let e = stderr(&o);
    assert!(e.contains("icarus pairs: ") && e.contains("pairs/s"), "{e}");
    let o = run_ok(pairs_cmd().arg("-q"));
    assert!(stderr(&o).is_empty());
}
fn structures_dir(dir: &Path, broken: bool) -> std::path::PathBuf {
    let inp = dir.join("in");
    std::fs::create_dir_all(&inp).unwrap();
    std::fs::copy(data("d1nls__.pdb"), inp.join("d1nls__.pdb")).unwrap();
    std::fs::copy(data("d2bqpa_.pdb"), inp.join("d2bqpa_.pdb")).unwrap();
    if broken {
        std::fs::write(inp.join("broken.pdb"), "not a structure\n").unwrap();
    }
    inp
}

#[test]
fn createdb_refuses_an_existing_database_unless_forced() {
    let d = tempfile::tempdir().unwrap();
    let inp = structures_dir(d.path(), false);
    let db = d.path().join("s.icdb");
    run_ok(icarus().arg("createdb").arg(&inp).arg(&db));
    let e = stderr(&run_fail(icarus().arg("createdb").arg(&inp).arg(&db)));
    assert!(e.contains("already exists") && e.contains("--force"), "{e}");
    run_ok(icarus().arg("createdb").arg(&inp).arg(&db).arg("--force"));
    assert_eq!(names(d.path()), ["in", "s.icdb"], "no temporary file left");
}

#[test]
fn createdb_lists_unreadable_files() {
    let d = tempfile::tempdir().unwrap();
    let inp = structures_dir(d.path(), true);
    let db = d.path().join("s.icdb");
    let o = run_ok(icarus().arg("createdb").arg(&inp).arg(&db));
    let e = stderr(&o);
    assert!(e.contains("1 file could not be read"), "{e}");
    assert!(e.contains("2 structures"), "{e}");
    let skipped = std::fs::read_to_string(d.path().join("s.icdb.skipped.tsv")).unwrap();
    assert_eq!(skipped.lines().count(), 2);
    assert!(skipped.contains("broken.pdb"));
}

#[test]
fn createdb_refuses_output_equal_to_input() {
    let d = tempfile::tempdir().unwrap();
    let list = d.path().join("list.txt");
    std::fs::write(&list, format!("{}\n", data("d1nls__.pdb").display())).unwrap();
    let e = stderr(&run_fail(
        icarus()
            .arg("createdb")
            .arg(&list)
            .arg(&list)
            .arg("--force"),
    ));
    assert!(e.contains("is also an input"), "{e}");
    assert!(std::fs::read_to_string(&list)
        .unwrap()
        .contains("d1nls__.pdb"));
}
/// A tar archive of the files of `dir` (paths relative to it, in the order given), gzipped as a whole if `gz`.
fn tar_of(dir: &Path, members: &[&str], out: &Path, gz: bool) {
    let f = std::fs::File::create(out).unwrap();
    let w: Box<dyn std::io::Write> = if gz {
        Box::new(flate2::write::GzEncoder::new(
            f,
            flate2::Compression::fast(),
        ))
    } else {
        Box::new(f)
    };
    let mut b = tar::Builder::new(w);
    b.append_dir("./", dir).unwrap();
    for m in members {
        b.append_path_with_name(dir.join(m), format!("./{m}"))
            .unwrap();
    }
    b.into_inner().unwrap().flush().unwrap();
}

#[test]
fn createdb_from_a_tar_archive_gives_the_folder_database() {
    use std::io::Write;
    let d = tempfile::tempdir().unwrap();
    let inp = d.path().join("in");
    std::fs::create_dir_all(inp.join("sub")).unwrap();
    std::fs::copy(data("d1nls__.pdb"), inp.join("a1.pdb")).unwrap();
    std::fs::copy(data("d2bqpa_.pdb"), inp.join("sub/b1.pdb")).unwrap();
    // the same name twice (b1): the first path in path order is kept, as in a folder
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    gz.write_all(&std::fs::read(data("d1nls__.pdb")).unwrap())
        .unwrap();
    std::fs::write(inp.join("b1.pdb.gz"), gz.finish().unwrap()).unwrap();
    std::fs::copy(data("d2bqpa_.pdb"), inp.join("c2.pdb")).unwrap();
    std::fs::write(inp.join("broken.pdb"), "not a structure\n").unwrap();
    std::fs::write(inp.join("x.json"), "{}\n").unwrap();
    let members = [
        "x.json",
        "sub/b1.pdb",
        "c2.pdb",
        "broken.pdb",
        "b1.pdb.gz",
        "a1.pdb",
    ];
    let (t, tgz) = (d.path().join("in.tar"), d.path().join("in.tar.gz"));
    tar_of(&inp, &members, &t, false);
    tar_of(&inp, &members, &tgz, true);
    let folder = d.path().join("folder.icdb");
    run_ok(icarus().arg("createdb").arg(&inp).arg(&folder));
    let fdb = std::fs::read(&folder).unwrap();
    for (i, src) in [&t, &tgz].into_iter().enumerate() {
        let db = d.path().join(format!("tar{i}.icdb"));
        let o = run_ok(icarus().arg("createdb").arg(src).arg(&db));
        assert_eq!(std::fs::read(&db).unwrap(), fdb, "{}", stderr(&o));
        let skipped =
            std::fs::read_to_string(d.path().join(format!("tar{i}.icdb.skipped.tsv"))).unwrap();
        assert_eq!(skipped.lines().count(), 2);
        assert!(skipped.contains(":broken.pdb"), "{skipped}");
        assert!(!d.path().join(format!("tar{i}.icdb.spill")).exists());
    }
    // a tar stream on the standard input, and --names
    let names = d.path().join("names.txt");
    std::fs::write(&names, "a1\nc2.pdb\nnot_there\n").unwrap();
    let fnames = d.path().join("fnames.icdb");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(&inp)
            .arg(&fnames)
            .arg("--names")
            .arg(&names),
    );
    let sdb = d.path().join("stdin.icdb");
    let o = run_ok(
        icarus()
            .arg("createdb")
            .arg("-")
            .arg(&sdb)
            .arg("--names")
            .arg(&names)
            .stdin(std::fs::File::open(&t).unwrap()),
    );
    let e = stderr(&o);
    assert!(
        e.contains("1 name of the --names file matches no structure file"),
        "{e}"
    );
    let fb = std::fs::read(&fnames).unwrap();
    assert_eq!(std::fs::read(&sdb).unwrap(), fb);
    assert!(fb.len() < fdb.len());
}

/// Member names of an archive are names only: a member named `../escape.pdb` or `/abs/x.pdb` gives a structure of
/// that name and nothing is written or read at that path.
#[test]
fn createdb_from_a_tar_archive_never_uses_member_names_as_paths() {
    let d = tempfile::tempdir().unwrap();
    let w = d.path().join("w");
    std::fs::create_dir_all(&w).unwrap();
    let pdb = std::fs::read(data("d1nls__.pdb")).unwrap();
    let t = w.join("in.tar");
    {
        let mut b = tar::Builder::new(std::fs::File::create(&t).unwrap());
        for name in ["../escape.pdb", "/abs/dir/absolute.pdb"] {
            let mut h = tar::Header::new_old();
            // the raw name, which `set_path` would refuse
            let n = &mut h.as_old_mut().name;
            n[..name.len()].copy_from_slice(name.as_bytes());
            h.set_size(pdb.len() as u64);
            h.set_mode(0o644);
            h.set_entry_type(tar::EntryType::Regular);
            h.set_cksum();
            b.append(&h, pdb.as_slice()).unwrap();
        }
        b.finish().unwrap();
    }
    let db = w.join("x.icdb");
    let o = run_ok(icarus().arg("createdb").arg(&t).arg(&db).current_dir(&w));
    assert!(stderr(&o).contains("2 structures"), "{}", stderr(&o));
    assert_eq!(names(d.path()), ["w"]);
    assert_eq!(names(&w), ["in.tar", "x.icdb"]);
    assert!(!Path::new("/abs/dir/absolute.pdb").exists());
    let bytes = std::fs::read(&db).unwrap();
    let has = |s: &str| bytes.windows(s.len()).any(|x| x == s.as_bytes());
    assert!(has("escape") && has("absolute"));
}

/// A full disk (here: a limit on the size of the files the process may write) while a database is built from an
/// archive: a clear error, and neither a database nor a temporary file left.
#[cfg(unix)]
#[test]
fn createdb_from_a_tar_archive_on_a_full_disk_leaves_nothing() {
    let d = tempfile::tempdir().unwrap();
    let inp = d.path().join("in");
    std::fs::create_dir_all(&inp).unwrap();
    let mut members = Vec::new();
    for k in 0..40 {
        let m = format!("s{k:02}.pdb");
        std::fs::copy(data("d2bqpa_.pdb"), inp.join(&m)).unwrap();
        members.push(m);
    }
    let refs: Vec<&str> = members.iter().map(|s| s.as_str()).collect();
    let out = d.path().join("w");
    std::fs::create_dir_all(&out).unwrap();
    let t = d.path().join("in.tar");
    tar_of(&inp, &refs, &t, false);
    // files of at most 64 blocks; the signal of a file grown too large ignored, so that the write fails instead
    let o = run_fail(
        std::process::Command::new("sh")
            .arg("-c")
            .arg("ulimit -f 64; trap '' XFSZ; exec \"$0\" \"$@\"")
            .arg(env!("CARGO_BIN_EXE_icarus"))
            .arg("createdb")
            .arg(&t)
            .arg(out.join("x.icdb")),
    );
    let e = stderr(&o);
    assert!(e.contains("disk full or over quota"), "{e}");
    assert!(names(&out).is_empty(), "{:?}", names(&out));
}

/// A database of four structures (two copies of each test file): 6 pairs.
fn four_db(dir: &Path) -> std::path::PathBuf {
    let inp = dir.join("four");
    std::fs::create_dir_all(&inp).unwrap();
    for (src, dst) in [
        ("d1nls__.pdb", "a1.pdb"),
        ("d1nls__.pdb", "a2.pdb"),
        ("d2bqpa_.pdb", "b1.pdb"),
        ("d2bqpa_.pdb", "b2.pdb"),
    ] {
        std::fs::copy(data(src), inp.join(dst)).unwrap();
    }
    let db = dir.join("four.icdb");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(&inp)
            .arg(&db)
            .args(["-t", "2"]),
    );
    db
}

/// A search of `db` against itself, without a level: the default level (in rounds), or `--pairs`.
fn search_base(db: &Path) -> std::process::Command {
    let mut c = icarus();
    c.arg("search")
        .arg(db)
        .arg(db)
        .args(["-t", "2", "--block-size", "2"]);
    c
}

/// A search of every pair of `db` (`--exhaustive`), its rows in the order aligned: what a plain `icarus search`
/// did before the search levels.
fn search_cmd(db: &Path) -> std::process::Command {
    let mut c = search_base(db);
    c.args(["--exhaustive", "--sort", "database"]);
    c
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap()
}

/// `search --pairs`: the rows do not depend on which structures are read with them (only those the list names,
/// for the whole list or part by part with --parts); `--sort list` writes the same rows in the order of the list.
/// A list read part by part has one identity for the whole search, recorded by its first process: a list found
/// changed is an error, wherever it is found, and nothing is changed; the list put back, the search finishes; with
/// --discard-parts it starts again on the list as it is.
#[test]
fn a_split_search_refuses_a_changed_list_and_changes_nothing() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let list = d.path().join("pairs.tsv");
    let cols = "query,target,tm_flex,tm_rigid_max,prob_logodds";
    let cmd = |out: &str, extra: &[&str]| {
        let mut c = search_base(&db);
        c.arg("--pairs")
            .arg(&list)
            .args([
                "--pairs-by-number",
                "--sort",
                "list",
                "--columns",
                cols,
                "--top",
                "0",
                "-q",
                "-o",
            ])
            .arg(d.path().join(out))
            .args(extra);
        c
    };
    let original = "0\t1\n0\t2\n0\t3\n1\t2\n1\t3\n2\t3\n";
    // (the same size, the bytes of part 1 of 3 changed: "0 2" -> "1 0")
    let edited = "0\t1\n1\t0\n0\t3\n1\t2\n1\t3\n2\t3\n";
    for (name, text) in [("fresh_orig.tsv", original), ("fresh_edit.tsv", edited)] {
        std::fs::write(&list, text).unwrap();
        run_ok(&mut cmd(name, &[]));
    }
    std::fs::write(&list, original).unwrap();
    for k in ["1", "2"] {
        run_ok(&mut cmd("out.tsv", &["--parts", "3", "--part", k]));
    }
    let listing = |d: &Path| -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(d.join("out.tsv.parts"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| !n.starts_with(".icarus-alive"))
            .collect();
        v.sort();
        v
    };
    let part1 = read(&d.path().join("out.tsv.parts/1-of-3.done/part.tsv"));
    std::fs::write(&list, edited).unwrap();
    // part 3's lines did not change: it is aligned; the join then finds part 1 changed: an error, OUT not written
    let e = stderr(&run_fail(&mut cmd(
        "out.tsv",
        &["--parts", "3", "--part", "3"],
    )));
    assert!(
        e.contains("part 1/3's lines differ") && e.contains("--discard-parts"),
        "{e}"
    );
    assert!(!d.path().join("out.tsv").exists());
    let before = listing(d.path());
    // found by --part on a complete part, and by the join of a whole run: an error each time, nothing changed
    for extra in [vec!["--part", "1"], vec![]] {
        let mut args = vec!["--parts", "3"];
        args.extend(extra.iter());
        let e = stderr(&run_fail(&mut cmd("out.tsv", &args)));
        assert!(
            e.contains("changed since this split search began") && e.contains("--discard-parts"),
            "{e}"
        );
        assert!(!d.path().join("out.tsv").exists());
        assert_eq!(listing(d.path()), before, "{extra:?}");
        assert_eq!(
            read(&d.path().join("out.tsv.parts/1-of-3.done/part.tsv")),
            part1
        );
    }
    // a part not yet aligned whose lines changed: refused before anything is made for it
    std::fs::write(&list, original).unwrap();
    run_ok(&mut cmd("out3.tsv", &["--parts", "3", "--part", "3"]));
    std::fs::write(&list, edited).unwrap();
    let e = stderr(&run_fail(&mut cmd(
        "out3.tsv",
        &["--parts", "3", "--part", "1"],
    )));
    assert!(e.contains("found by the part taken"), "{e}");
    assert!(!d.path().join("out3.tsv.parts/1-of-3.claim0").exists());
    // the list put back: the search finishes, the rows of the original list
    std::fs::write(&list, original).unwrap();
    run_ok(&mut cmd("out.tsv", &["--parts", "3"]));
    assert_eq!(
        read(&d.path().join("out.tsv")),
        read(&d.path().join("fresh_orig.tsv"))
    );
    // the list changed, and the parts discarded: the rows of the changed list
    std::fs::write(&list, edited).unwrap();
    run_ok(&mut cmd("out2.tsv", &["--parts", "3", "--part", "1"]));
    std::fs::write(&list, original).unwrap();
    run_ok(&mut cmd("out2.tsv", &["--parts", "3", "--discard-parts"]));
    assert_eq!(
        read(&d.path().join("out2.tsv")),
        read(&d.path().join("fresh_orig.tsv"))
    );
    // a complete output, then the list changed: the output is not taken as the search of the list now
    std::fs::write(&list, edited).unwrap();
    let e = stderr(&run_fail(&mut cmd("out2.tsv", &["--parts", "3"])));
    assert!(e.contains("belongs to a run with other settings"), "{e}");
    assert_eq!(
        read(&d.path().join("out2.tsv")),
        read(&d.path().join("fresh_orig.tsv"))
    );
    std::fs::write(&list, original).unwrap();
    let o = run_ok(&mut cmd("out2.tsv", &["--parts", "3"]));
    assert!(o.status.success());
    // parts without the identity of their list (removed by hand, or by a discard cut short): never trusted, and no
    // new identity recorded over them, whatever the list is now
    for k in ["1", "2"] {
        run_ok(&mut cmd("out4.tsv", &["--parts", "3", "--part", k]));
    }
    std::fs::remove_file(d.path().join("out4.tsv.parts/list.identity")).unwrap();
    std::fs::write(&list, edited).unwrap();
    let before = {
        let mut v: Vec<String> = std::fs::read_dir(d.path().join("out4.tsv.parts"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| !n.starts_with(".icarus-alive") && !n.starts_with("list.claim"))
            .collect();
        v.sort();
        v
    };
    for extra in [vec!["--part", "3"], vec![]] {
        let mut args = vec!["--parts", "3"];
        args.extend(extra.iter());
        let e = stderr(&run_fail(&mut cmd("out4.tsv", &args)));
        assert!(
            e.contains("not the identity of the list") && e.contains("--discard-parts"),
            "{e}"
        );
        assert!(!d.path().join("out4.tsv").exists());
        assert!(!d.path().join("out4.tsv.parts/list.identity").exists());
        let mut now: Vec<String> = std::fs::read_dir(d.path().join("out4.tsv.parts"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| !n.starts_with(".icarus-alive") && !n.starts_with("list.claim"))
            .collect();
        now.sort();
        assert_eq!(now, before, "{extra:?}");
    }
    let o = run_ok(&mut cmd("out4.tsv", &["--parts", "3", "--discard-parts"]));
    assert!(stderr(&o).is_empty() || !stderr(&o).contains("error"));
    assert_eq!(
        read(&d.path().join("out4.tsv")),
        read(&d.path().join("fresh_edit.tsv"))
    );
}

/// A file a later run may reuse carries the record of what made it (`FILE.made`: the command, the version, the
/// identity of the databases, the settings): `prefilter -o` and the build files of `cluster` are reused only when the
/// record matches; a file without a record, or with another one, is an error, and is left as it is.
#[test]
fn a_file_of_another_run_is_refused_not_reused() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    run_ok(icarus().arg("index").arg(&db).args(["-t", "2", "-q"]));
    let c = d.path().join("c.tsv");
    let pf = |n: &str, extra: &[&str]| {
        let mut x = icarus();
        x.arg("prefilter")
            .arg(&db)
            .arg(&db)
            .args(["-t", "2", "-n", n, "-o"])
            .arg(&c)
            .args(extra);
        x
    };
    run_ok(&mut pf("2", &[]));
    assert!(d.path().join("c.tsv.made").exists());
    let first = read(&c);
    let o = run_ok(&mut pf("2", &[]));
    assert!(stderr(&o).contains("is complete"), "{}", stderr(&o));
    for extra in [vec![], vec!["--parts", "2"]] {
        let e = stderr(&run_fail(&mut pf("3", &extra)));
        assert!(
            e.contains("made by another run") && e.contains("-n 2 then, -n 3 now"),
            "{e}"
        );
        assert_eq!(read(&c), first);
    }
    // a file of another size than its record says (cut, or another put in its place): refused
    std::fs::write(&c, &first[..first.len() / 2]).unwrap();
    let e = stderr(&run_fail(&mut pf("2", &[])));
    assert!(e.contains("not the file its record describes"), "{e}");
    std::fs::write(&c, &first).unwrap();
    // a record without its file (its maker stopped before publishing, or the file removed): not made yet; the next
    // maker writes its own record over it, whatever it said
    std::fs::remove_file(&c).unwrap();
    run_ok(&mut pf("3", &[]));
    assert!(read(&d.path().join("c.tsv.made")).contains("-n 3"));
    std::fs::remove_file(&c).unwrap();
    run_ok(&mut pf("2", &[]));
    assert_eq!(read(&c), first);
    std::fs::remove_file(d.path().join("c.tsv.made")).unwrap();
    let e = stderr(&run_fail(&mut pf("2", &[])));
    assert!(e.contains("nothing records what made it"), "{e}");
    assert_eq!(read(&c), first);
    // cluster: a build's files kept, then given to the build of another database of the same name
    let b = d.path().join("b");
    std::fs::create_dir_all(&b).unwrap();
    let small = b.join("x.icdb");
    std::fs::copy(&db, &small).unwrap();
    run_ok(
        icarus()
            .arg("cluster")
            .arg(&small)
            .args(["-t", "2", "-q", "--keep-files"]),
    );
    let tree = std::fs::read(b.join("x.ict")).unwrap();
    for f in ["x.ict", "x.clusters.tsv"] {
        std::fs::remove_file(b.join(f)).unwrap();
    }
    // the same database: its own files are reused, the same tree
    run_ok(
        icarus()
            .arg("cluster")
            .arg(&small)
            .args(["-t", "2", "-q", "--keep-files"]),
    );
    assert_eq!(std::fs::read(b.join("x.ict")).unwrap(), tree);
    for f in ["x.ict", "x.clusters.tsv"] {
        std::fs::remove_file(b.join(f)).unwrap();
    }
    // a build file cut short under its record: refused, not taken
    let p1 = b.join("x.ict.pairs.tsv");
    let whole = read(&p1);
    std::fs::write(&p1, &whole[..whole.len() / 2]).unwrap();
    let e = stderr(&run_fail(
        icarus().arg("cluster").arg(&small).args(["-t", "2", "-q"]),
    ));
    assert!(e.contains("not the file its record describes"), "{e}");
    std::fs::write(&p1, &whole).unwrap();
    // another database under the same name: every file of the old build refused, none replaced
    run_ok(
        icarus()
            .arg("createdb")
            .arg(data(""))
            .arg(&small)
            .args(["-t", "2", "-q", "--force"]),
    );
    let _ = std::fs::remove_file(b.join("x.icx"));
    let pairs = read(&b.join("x.ict.pairs.tsv"));
    let e = stderr(&run_fail(
        icarus().arg("cluster").arg(&small).args(["-t", "2", "-q"]),
    ));
    assert!(
        e.contains("made by another run") && e.contains("--force"),
        "{e}"
    );
    assert!(!b.join("x.ict").exists());
    assert_eq!(read(&b.join("x.ict.pairs.tsv")), pairs);
    // with --force the build starts over
    run_ok(
        icarus()
            .arg("cluster")
            .arg(&small)
            .args(["-t", "2", "-q", "--force"]),
    );
    assert!(b.join("x.ict").exists());
}

#[test]
fn search_pairs_by_parts_and_in_list_order_give_the_same_rows() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let list = d.path().join("pairs.tsv");
    // a scrambled list, a pair twice (both ways), a structure with itself
    std::fs::write(
        &list,
        "b2\ta2\na1\tb1\na2\ta1\nb1\tb2\na1\ta2\nb1\tb1\na1\tb2\nb1\ta2\n",
    )
    .unwrap();
    // every column but ms (a time)
    let cols = "query,target,len_q,len_t,tm_flex,tm_flex_q,tm_flex_t,tm_rigid,tm_rigid_max,tm_conn,n_conn,n_bodies,n_aligned,n_core,rmsd_core,seq_id,peeled,bodies,conn_peeled,conn_bodies,transforms,qlen,tlen,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,qaln,taln,topology,body_order,findings,n_indels,max_hinge_angle,mode,alntmscore,qcov,tcov,tm_rigid_min,evalue,bits,evalue_conn,evalue_comb,evalue_upper,evalue_basis,pvalue,pvalue_conn,prob,prob_logodds,prob_gate";
    let rows = |out: &str, extra: &[&str]| {
        let o = d.path().join(out);
        run_ok(
            search_base(&db)
                .arg("--pairs")
                .arg(&list)
                .args(["--columns", cols, "--top", "0", "-q", "-o"])
                .arg(&o)
                .args(extra),
        );
        read(&o)
    };
    let base = rows("base.tsv", &["--sort", "database"]);
    assert_eq!(base.lines().count(), 1 + 6, "{base}");
    for n in ["1", "2", "5"] {
        assert_eq!(
            rows(&format!("p{n}.tsv"), &["--sort", "database", "--parts", n]),
            base,
            "--parts {n}"
        );
    }
    let sorted = |t: &str| {
        let mut l: Vec<&str> = t.lines().collect();
        l.sort();
        l.join("\n")
    };
    // --sort list: every line, in its order (here a list without a pair twice), by name or by number (a1 a2 b1 b2
    // are 0 1 2 3), the list read whole or, by number, part by part
    let by_name = "b2\ta2\na1\tb1\nb1\tb2\na1\ta2\nb1\tb1\na1\tb2\nb1\ta2\n";
    let by_number = "# by number\n3\t1\n0\t2\n2\t3\n0\t1\n2\t2\n0\t3\n2\t1\n";
    for (k, (text, extra)) in [
        (by_name, vec!["--sort", "list"]),
        (by_name, vec!["--sort", "list", "--parts", "3"]),
        (by_number, vec!["--sort", "list", "--pairs-by-number"]),
        (
            by_number,
            vec!["--sort", "list", "--pairs-by-number", "--parts", "1"],
        ),
        (
            by_number,
            vec!["--sort", "list", "--pairs-by-number", "--parts", "3"],
        ),
        (
            by_number,
            vec!["--sort", "list", "--pairs-by-number", "--parts", "20"],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        std::fs::write(&list, text).unwrap();
        let l = rows(&format!("l{k}.tsv"), &extra);
        assert_eq!(sorted(&l), sorted(&base), "{extra:?}");
        // the order of the list: a2-b2 first (each pair: the smaller database number as the query)
        let first: Vec<&str> = l.lines().nth(1).unwrap().split('\t').take(2).collect();
        assert_eq!(first, ["a2", "b2"], "{l}");
    }
    // with a prefilter index (in one piece, in shards): the records are found there
    for extra in [vec![], vec!["--shard-size", "3"]] {
        run_ok(
            icarus()
                .arg("index")
                .arg(&db)
                .args(["-t", "2", "--force"])
                .args(&extra),
        );
        std::fs::write(&list, by_number).unwrap();
        for p in ["1", "3"] {
            let l = rows(
                &format!("ix{}{p}.tsv", extra.len()),
                &["--sort", "list", "--pairs-by-number", "--parts", p],
            );
            assert_eq!(sorted(&l), sorted(&base), "index {extra:?}, {p} parts");
        }
    }
    // a pair twice is aligned twice in the list's order; a number outside the database is an error
    std::fs::write(&list, "0\t1\n1\t0\n").unwrap();
    let l = rows("twice.tsv", &["--sort", "list", "--pairs-by-number"]);
    assert_eq!(l.lines().count(), 3, "{l}");
    std::fs::write(&list, "0\t4\n").unwrap();
    let e = stderr(&run_fail(
        search_base(&db)
            .arg("--pairs")
            .arg(&list)
            .args(["--pairs-by-number", "-o"])
            .arg(d.path().join("bad.tsv")),
    ));
    assert!(e.contains("structure 4"), "{e}");
    let e = stderr(&run_fail(search_base(&db).args([
        "--exhaustive",
        "--sort",
        "list",
        "-o",
        "-",
    ])));
    assert!(e.contains("--sort list"), "{e}");
}

#[test]
fn search_resume_gives_the_same_table() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let full = d.path().join("full.tsv");
    run_ok(search_cmd(&db).arg("-o").arg(&full));
    let part = d.path().join("part.tsv");
    let o = search_cmd(&db)
        .arg("-o")
        .arg(&part)
        .args(["--stop-after-blocks", "1"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(130));
    assert!(
        stderr(&o).contains("run the same command to resume"),
        "{}",
        stderr(&o)
    );
    assert!(!part.exists());
    assert!(d.path().join("part.tsv.partial").exists());
    let meta = read(&d.path().join("part.tsv.meta.json"));
    assert!(
        meta.contains("\"status\": \"running\"") && meta.contains("\"pairs_done\": 2"),
        "{meta}"
    );
    let o = run_ok(search_cmd(&db).arg("-o").arg(&part));
    assert!(stderr(&o).contains("resuming"), "{}", stderr(&o));
    // column 21 (index 20) is the ms timing
    assert_eq!(drop_column(&read(&part), 20), drop_column(&read(&full), 20));
    assert_eq!(read(&full).lines().count(), 7, "header + 6 pairs");
    assert!(read(&d.path().join("part.tsv.meta.json")).contains("\"status\": \"complete\""));
    assert!(!d.path().join("part.tsv.partial").exists());
    assert!(d.path().join("part.tsv.lock").exists());
}

#[test]
fn search_does_not_redo_a_complete_run() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("r.tsv");
    run_ok(search_cmd(&db).arg("-o").arg(&out));
    let before = read(&out);
    let o = run_ok(search_cmd(&db).arg("-o").arg(&out));
    assert!(stderr(&o).contains("already complete"), "{}", stderr(&o));
    assert_eq!(read(&out), before);
}

/// `--parts`: processes started together share the parts, the one that completes the last
/// joins, and the output is the file one process writes (rows and order); no part is aligned
/// twice, OUT.parts is removed, and a process started after the join does nothing.
#[test]
fn search_parts_shared_by_processes_write_what_one_process_writes() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let full = d.path().join("full.tsv");
    run_ok(search_cmd(&db).arg("-o").arg(&full));
    let out = d.path().join("split.tsv");
    let parts = d.path().join("split.tsv.parts");
    let kids: Vec<_> = (0..3)
        .map(|_| {
            search_cmd(&db)
                .arg("-o")
                .arg(&out)
                .args(["--parts", "6"])
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    let outs: Vec<_> = kids
        .into_iter()
        .map(|c| c.wait_with_output().unwrap())
        .collect();
    for o in &outs {
        assert!(o.status.success(), "{}", stderr(o));
    }
    assert_eq!(drop_column(&read(&out), 20), drop_column(&read(&full), 20));
    assert!(!parts.exists());
    let joins = outs
        .iter()
        .filter(|o| stderr(o).contains("joined the 6 parts"))
        .count();
    assert_eq!(joins, 1);
    // "done: N pairs of ... aligned by this process": 6 pairs in all
    let aligned: u64 = outs
        .iter()
        .map(|o| {
            let e = stderr(o);
            let at = e.find("done: ").expect("a done line") + 6;
            e[at..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
                .parse::<u64>()
                .unwrap()
        })
        .sum();
    assert_eq!(aligned, 6);
    let o = run_ok(search_cmd(&db).arg("-o").arg(&out).args(["--parts", "6"]));
    assert!(stderr(&o).contains("already complete"), "{}", stderr(&o));
    assert!(!parts.exists());
}

#[test]
fn search_refuses_changed_settings_and_foreign_files() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("r.tsv");
    run_ok(search_cmd(&db).arg("-o").arg(&out));
    let e = stderr(&run_fail(
        search_cmd(&db)
            .arg("-o")
            .arg(&out)
            .args(["--min-rigid", "0.3"]),
    ));
    assert!(
        e.contains("min_rigid: 0 → 0.3") && e.contains("--force"),
        "{e}"
    );
    run_ok(
        search_cmd(&db)
            .arg("-o")
            .arg(&out)
            .args(["--min-rigid", "0.3", "--force"]),
    );
    let other = d.path().join("other.tsv");
    std::fs::write(&other, "x\n").unwrap();
    let e = stderr(&run_fail(search_cmd(&db).arg("-o").arg(&other)));
    assert!(
        e.contains("not written by a resumable icarus search"),
        "{e}"
    );
}

#[test]
fn search_refuses_a_changed_alignment_mode() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("r.tsv");
    run_ok(
        search_cmd(&db)
            .arg("-o")
            .arg(&out)
            .args(["--mode", "local"]),
    );
    let e = stderr(&run_fail(search_cmd(&db).arg("-o").arg(&out)));
    assert!(e.contains("--mode: local → global"), "{e}");
    let meta = read(&d.path().join("r.tsv.meta.json"));
    assert!(meta.contains("\"alignment_mode\": \"local\""), "{meta}");
}

/// (query, target) -> evalue of a table with an evalue column.
fn evalues(table: &str) -> std::collections::HashMap<(String, String), f64> {
    let mut lines = table.lines();
    let h: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let k = h.iter().position(|c| *c == "evalue").unwrap();
    lines
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            ((f[0].into(), f[1].into()), f[k].parse().unwrap())
        })
        .collect()
}

#[test]
fn search_evalues_count_the_target_database() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let cols = ["--columns", "query,target,evalue"];
    let four = evalues(&stdout(&run_ok(search_cmd(&db).args(cols))));
    let one = evalues(&stdout(&run_ok(
        search_cmd(&db).args(cols).args(["--db-size", "1"]),
    )));
    assert!(!four.is_empty());
    for (k, e) in &four {
        assert!(
            (e / one[k] / 4.0 - 1.0).abs() < 0.01,
            "{k:?} {e} {}",
            one[k]
        );
    }
    // --max-evalue drops the pairs above it
    let cut = four.values().cloned().fold(f64::NAN, f64::min) * 1.01;
    let kept = evalues(&stdout(&run_ok(
        search_cmd(&db)
            .args(cols)
            .args(["--max-evalue", &format!("{cut:e}")]),
    )));
    assert_eq!(kept.len(), four.values().filter(|e| **e <= cut).count());
    // a resumed run must count the same database
    let out = d.path().join("r.tsv");
    run_ok(search_cmd(&db).arg("-o").arg(&out));
    let e = stderr(&run_fail(
        search_cmd(&db)
            .arg("-o")
            .arg(&out)
            .args(["--db-size", "10"]),
    ));
    assert!(e.contains("--db-size): 4 → 10"), "{e}");
}

#[test]
fn align_json_and_report_show_the_evalue() {
    let d = tempfile::tempdir().unwrap();
    run_ok(
        align_cmd()
            .arg("-o")
            .arg(d.path())
            .args(["--formats", "json", "--db-size", "500"]),
    );
    let p = d.path().join("d1nls___vs_d2bqpa_.json");
    let v: serde_json::Value = serde_json::from_str(&read(&p)).unwrap();
    assert_eq!(v["parameters"]["db_size"], 500);
    let sc = &v["scores"];
    assert_eq!(sc["db_size"], 500);
    let (e, ec, eb) = (
        sc["evalue"].as_f64().unwrap(),
        sc["evalue_conn"].as_f64().unwrap(),
        sc["evalue_comb"].as_f64().unwrap(),
    );
    // the combined E-value: twice the smaller of the two P-values, at most
    // 1, times the structures searched
    let want = (2.0 * e.min(ec)).min(500.0);
    assert!((eb / want - 1.0).abs() < 1e-9, "{e} {ec} {eb}");
    // the upper limit is not below the E-value, and what it rests on is said
    let up = sc["evalue_upper"].as_f64().unwrap();
    assert!(up >= e * (1.0 - 1e-12), "{e} {up}");
    assert!(
        ["table", "tail", "range"].contains(&sc["evalue_basis"].as_str().unwrap()),
        "{sc}"
    );
    let o = stdout(&run_ok(align_cmd().args(["--color", "never"])));
    assert!(
        o.lines().any(
            |l| l.trim_start().starts_with("E-value ") && l.contains("connected score E-value")
        ),
        "{o}"
    );
    assert!(
        o.lines()
            .any(|l| l.trim_start().starts_with("upper limit of the E-value ")),
        "{o}"
    );
}

#[test]
fn an_esm_atlas_model_needs_the_key_of_the_user() {
    let d = tempfile::tempdir().unwrap();
    let o = icarus()
        .args(["align", "MGYP002537940442"])
        .arg(data("d1nls__.pdb"))
        .env("ICARUS_CACHE", d.path())
        .env_remove("BIOHUB_API_KEY")
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1));
    let e = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(e.contains("set BIOHUB_API_KEY"), "{e}");
}

/// With `ICARUS_GPU=1` on a machine without a usable GPU, or in a build without GPU support, the search says
/// that it runs on the processor.
#[test]
fn a_search_says_when_the_gpu_asked_for_is_not_used() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let o = icarus()
        .arg("search")
        .arg(data("d1nls__.pdb"))
        .arg(&db)
        .args(["--fast", "-o", "-", "--top", "0"])
        .env("ICARUS_GPU", "1")
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap();
    assert!(o.status.success());
    let e = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(e.matches("the search runs on the CPU").count(), 1, "{e}");
    // rows on stdout: no name of a temporary file
    assert!(!e.contains("rows ->"), "{e}");
}

#[test]
fn the_local_report_compares_the_two_directions_by_objective() {
    let directions = |mode: &str| {
        let o = stdout(&run_ok(
            align_cmd().args(["--color", "never", "--mode", mode]),
        ));
        let l = o.lines().find(|l| l.contains("both directions tried"));
        l.expect("no line on the two directions").to_string()
    };
    assert!(directions("global").contains("scored TM "));
    // the two hits have their own lengths: no TM-scores side by side
    let l = directions("local");
    assert!(l.contains("scored obj ") && !l.contains("TM "), "{l}");
}

#[test]
fn pairs_reports_the_alignment_mode() {
    let o = run_ok(
        icarus()
            .arg("pairs")
            .arg(data("pairs.tsv"))
            .arg("--dir")
            .arg(data(""))
            .args(["--ext", ".pdb", "--mode", "gloloc"])
            .args([
                "--columns",
                "query,target,mode,tm_flex,alntmscore,qcov,tcov",
            ]),
    );
    let out = stdout(&o);
    let mut lines = out.lines();
    assert_eq!(
        lines.next(),
        Some("query\ttarget\tmode\ttm_flex\talntmscore\tqcov\ttcov")
    );
    for l in lines {
        let f: Vec<&str> = l.split('\t').collect();
        assert_eq!(f[2], "gloloc", "{l}");
        for x in &f[3..] {
            let v: f64 = x.parse().unwrap();
            assert!((0.0..=1.0).contains(&v), "{l}");
        }
    }
}

#[test]
fn search_recognises_a_run_finished_before_its_record() {
    // crash between the final rename and the record update: status still running
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("r.tsv");
    run_ok(search_cmd(&db).arg("-o").arg(&out));
    let meta = d.path().join("r.tsv.meta.json");
    std::fs::write(&meta, read(&meta).replace("\"complete\"", "\"running\"")).unwrap();
    let o = run_ok(search_cmd(&db).arg("-o").arg(&out));
    assert!(stderr(&o).contains("already complete"), "{}", stderr(&o));
    assert!(read(&meta).contains("\"status\": \"complete\""));
}

#[test]
fn search_reports_unknown_names_and_duplicates() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let list = d.path().join("p.tsv");
    std::fs::write(&list, "a1\tb1\nb1\ta1\nnope\ta1\na1\ta1\n# comment\n").unwrap();
    let o = run_ok(search_base(&db).arg("--pairs").arg(&list));
    assert_eq!(stdout(&o).lines().count(), 2, "header + one pair");
    let e = stderr(&o);
    assert!(
        e.contains("1 pair skipped: name not found in the database (e.g. nope)"),
        "{e}"
    );
    assert!(e.contains("2 duplicates and self-pairs removed"), "{e}");
}

#[test]
fn search_output_modes_and_transforms() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let o = run_ok(search_cmd(&db).args(["--format", "m8"]));
    assert!(stdout(&o).lines().all(|l| l.split('\t').count() == 15));
    let o = run_ok(search_cmd(&db).args(["--columns", "query,target,topology"]));
    assert_eq!(
        stdout(&o).lines().next().unwrap(),
        "query\ttarget\ttopology"
    );
    let o = run_ok(search_cmd(&db).args(["--columns", "query,target,transforms"]));
    let t = stdout(&o);
    assert!(
        t.lines().all(|l| l.split('\t').count() == 3),
        "every row has the transforms column"
    );
}

#[test]
fn search_progress_lines_and_quiet() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let o = run_ok(search_cmd(&db).env("ICARUS_PROGRESS_INTERVAL", "0"));
    let e = stderr(&o);
    assert!(
        e.contains("icarus search: ") && e.contains("pairs/s"),
        "{e}"
    );
    let o = run_ok(search_cmd(&db).arg("-q"));
    assert!(stderr(&o).is_empty(), "{}", stderr(&o));
}

#[test]
fn search_sidecars_cannot_overwrite_inputs_even_with_force() {
    for suffix in [".lock", ".partial", ".meta.json"] {
        let d = tempfile::tempdir().unwrap();
        let db = four_db(d.path());
        let out = d.path().join("r.tsv");
        let input = d.path().join(format!("r.tsv{suffix}"));
        std::fs::copy(&db, &input).unwrap();
        let before = std::fs::read(&input).unwrap();
        let o = search_cmd(&input)
            .arg("-o")
            .arg(&out)
            .arg("--force")
            .output()
            .unwrap();
        assert!(!o.status.success(), "{suffix}");
        assert_eq!(std::fs::read(&input).unwrap(), before, "{suffix}");
        assert!(stderr(&o).contains("is also an input"), "{}", stderr(&o));
    }
}

#[test]
fn createdb_protects_discovered_inputs_and_skipped_sidecars() {
    let d = tempfile::tempdir().unwrap();
    let inp = structures_dir(d.path(), false);
    let source = inp.join("d1nls__.pdb");
    let before = std::fs::read(&source).unwrap();
    let o = icarus()
        .arg("createdb")
        .arg(&inp)
        .arg(&source)
        .arg("--force")
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert_eq!(std::fs::read(&source).unwrap(), before);
    let db = d.path().join("s.icdb");
    let skipped = d.path().join("s.icdb.skipped.tsv");
    std::fs::write(&skipped, "keep me").unwrap();
    run_fail(icarus().arg("createdb").arg(&inp).arg(&db));
    assert_eq!(read(&skipped), "keep me");
    assert!(!db.exists());
    // a list createdb wrote, left without its database by a createdb stopped before it: replaced without --force
    std::fs::write(&skipped, "path\treason\nx.pdb\tunreadable\n").unwrap();
    let o = run_ok(icarus().arg("createdb").arg(&inp).arg(&db));
    assert!(
        stderr(&o).contains("belonged to no database"),
        "{}",
        stderr(&o)
    );
    assert!(db.exists() && !skipped.exists());
}

/// F41: a `createdb` killed leaves its temporary database (`X.icdb.tmp.<host>.<pid>.<token>.<n>`); the next writer
/// of that output removes it once its writer is known to be gone (a process of this machine that has ended), and
/// leaves a live writer's alone.
#[test]
fn a_dead_writers_temporary_goes_with_the_next_writer() {
    let d = tempfile::tempdir().unwrap();
    let inp = structures_dir(d.path(), false);
    let db = d.path().join("s.icdb");
    let host = local_hostname();
    let dead = d
        .path()
        .join(format!("s.icdb.tmp.{host}.2147483600.deadbeef.0"));
    std::fs::write(&dead, vec![7u8; 4096]).unwrap();
    let mut child = std::process::Command::new("sleep")
        .arg("60")
        .spawn()
        .unwrap();
    let live = d
        .path()
        .join(format!("s.icdb.tmp.{host}.{}.cafe0000.0", child.id()));
    std::fs::write(&live, b"x").unwrap();
    run_ok(icarus().arg("createdb").arg(&inp).arg(&db).arg("-q"));
    assert!(db.exists());
    assert!(!dead.exists());
    assert!(live.exists());
    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn pairs_protects_referenced_structures() {
    let d = tempfile::tempdir().unwrap();
    let inp = structures_dir(d.path(), false);
    let source = inp.join("d1nls__.pdb");
    let before = std::fs::read(&source).unwrap();
    let o = icarus()
        .arg("pairs")
        .arg(data("pairs.tsv"))
        .arg("--dir")
        .arg(&inp)
        .args(["--ext", ".pdb", "--force", "-o"])
        .arg(&source)
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert_eq!(std::fs::read(&source).unwrap(), before);
}

#[test]
fn search_refuses_a_short_checkpoint_without_modifying_it() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("r.tsv");
    let o = search_cmd(&db)
        .arg("-o")
        .arg(&out)
        .args(["--stop-after-blocks", "1"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(130));
    let partial = d.path().join("r.tsv.partial");
    std::fs::write(&partial, "short").unwrap();
    let o = search_cmd(&db).arg("-o").arg(&out).output().unwrap();
    assert!(!o.status.success());
    assert_eq!(read(&partial), "short");
    assert!(stderr(&o).contains("checkpoint"), "{}", stderr(&o));
}

#[test]
fn search_rejects_same_size_database_changes() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("r.tsv");
    run_ok(search_cmd(&db).arg("-o").arg(&out));
    let before = read(&out);
    let mut bytes = std::fs::read(&db).unwrap();
    let pos = bytes.windows(2).position(|s| s == b"a2").unwrap();
    bytes[pos] = b'z';
    std::fs::write(&db, bytes).unwrap();
    let o = search_cmd(&db).arg("-o").arg(&out).output().unwrap();
    assert!(!o.status.success());
    assert_eq!(read(&out), before);
    assert!(stderr(&o).contains("database changed"), "{}", stderr(&o));
}

#[test]
fn search_retains_final_checkpoint_counters_on_resume() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("r.tsv");
    run_ok(search_cmd(&db).arg("-o").arg(&out));
    let meta = d.path().join("r.tsv.meta.json");
    let mut rec: serde_json::Value = serde_json::from_str(&read(&meta)).unwrap();
    let bytes = rec["bytes_written"].as_u64().unwrap();
    rec["status"] = "running".into();
    rec["finished"] = serde_json::Value::Null;
    std::fs::write(&meta, serde_json::to_vec(&rec).unwrap()).unwrap();
    std::fs::rename(&out, d.path().join("r.tsv.partial")).unwrap();
    run_ok(search_cmd(&db).arg("-o").arg(&out));
    let rec: serde_json::Value = serde_json::from_str(&read(&meta)).unwrap();
    assert_eq!(rec["pairs_done"], 6);
    assert_eq!(rec["bytes_written"], bytes);
}

#[test]
fn pairs_keeps_duplicate_rows() {
    let d = tempfile::tempdir().unwrap();
    let list = d.path().join("p.tsv");
    std::fs::write(&list, "d1nls__\td2bqpa_\n".repeat(24)).unwrap();
    let o = run_ok(
        icarus()
            .arg("pairs")
            .arg(&list)
            .arg("--dir")
            .arg(data(""))
            .args(["--ext", ".pdb", "-t", "8"]),
    );
    assert_eq!(stdout(&o).lines().count(), 25);
    assert!(stderr(&o).contains("23 duplicates"), "{}", stderr(&o));
}

#[test]
fn final_search_block_can_be_interrupted_before_publication() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("r.tsv");
    let o = search_cmd(&db)
        .arg("-o")
        .arg(&out)
        .args(["--stop-after-blocks", "3"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(130));
    assert!(!out.exists());
    run_ok(search_cmd(&db).arg("-o").arg(&out));
    assert_eq!(read(&out).lines().count(), 7);
}

#[test]
fn brief_report_retains_evidence_but_omits_residue_level_tables() {
    let o = run_ok(align_cmd().args(["--report", "brief"]));
    let txt = stdout(&o);
    assert!(txt.contains("FINDINGS") && txt.contains("TOPOLOGY"));
    assert!(txt.contains("within 5 Å") && txt.contains("tm_rigid_max"));
    assert!(!txt.contains("PROTEIN UNITS") && !txt.contains("\nALIGNMENT\n"));
    assert!(txt.contains("--report full"));
}

#[cfg(unix)]
#[test]
fn createdb_sigterm_during_its_only_batch_does_not_publish() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    let d = tempfile::tempdir().unwrap();
    let inp = d.path().join("in");
    std::fs::create_dir(&inp).unwrap();
    // Enough real preprocessing for at least one intermediate progress update.
    for i in 0..400 {
        std::fs::copy(data("d1nls__.pdb"), inp.join(format!("s{i}.pdb"))).unwrap();
    }
    let out = d.path().join("s.icdb");
    let mut child = icarus()
        .arg("createdb")
        .arg(&inp)
        .arg(&out)
        .args(["-t", "1"])
        .env("ICARUS_PROGRESS_INTERVAL", "0")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut signalled = false;
    for line in BufReader::new(child.stderr.take().unwrap()).lines() {
        let line = line.unwrap();
        if line.contains("/400 files")
            && !line.contains(" 0/400")
            && !line.contains("400/400")
            && !signalled
        {
            assert!(std::process::Command::new("kill")
                .args(["-TERM", &child.id().to_string()])
                .status()
                .unwrap()
                .success());
            signalled = true;
        }
    }
    let status = child.wait().unwrap();
    assert!(signalled, "fixture must interrupt an in-progress batch");
    assert_eq!(status.code(), Some(130));
    assert!(!out.exists());
    assert_eq!(names(d.path()), ["in"], "temporary database cleaned up");
}

#[cfg(unix)]
#[test]
fn inherited_log_descriptor_retains_status_and_errors() {
    let d = tempfile::tempdir().unwrap();
    let log = d.path().join("createdb.log");
    let db = d.path().join("db");
    let run = |input: &Path| {
        std::process::Command::new("bash")
            .args([
                "-c",
                "ICARUS_LOG_FD=8 \"$1\" createdb \"$2\" \"$3\" 8>>\"$4\"",
                "log-test",
            ])
            .arg(env!("CARGO_BIN_EXE_icarus"))
            .arg(input)
            .arg(&db)
            .arg(&log)
            .env("ICARUS_PROGRESS_INTERVAL", "0")
            .output()
            .unwrap()
    };
    let inp = structures_dir(d.path(), true);
    assert!(run(&inp).status.success());
    let txt = read(&log);
    assert!(
        txt.contains("files/s")
            && txt.contains("could not be read")
            && txt.contains("preprocessed"),
        "{txt}"
    );
    assert!(!run(&inp).status.success());
    assert!(read(&log).contains("already exist"));
}

#[test]
fn search_discards_uncheckpointed_rows_without_duplicating_pairs() {
    use std::io::Write;
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("r.tsv");
    let o = search_cmd(&db)
        .arg("-o")
        .arg(&out)
        .args(["--stop-after-blocks", "1"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(130));
    let partial = d.path().join("r.tsv.partial");
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(&partial)
        .unwrap();
    f.write_all(b"uncheckpointed\trow\npartial bytes").unwrap();
    drop(f);
    run_ok(search_cmd(&db).arg("-o").arg(&out));
    let txt = read(&out);
    assert!(!txt.contains("uncheckpointed") && !txt.contains("partial bytes"));
    let pairs: std::collections::HashSet<_> = txt
        .lines()
        .skip(1)
        .map(|l| l.split('\t').take(2).collect::<Vec<_>>())
        .collect();
    assert_eq!(pairs.len(), 6);
    assert_eq!(txt.lines().count(), 7);
}

#[cfg(unix)]
#[test]
fn search_recovers_a_crash_between_link_and_unlink() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("r.tsv");
    run_ok(search_cmd(&db).arg("-o").arg(&out));
    let before = read(&out);
    let meta = d.path().join("r.tsv.meta.json");
    std::fs::write(&meta, read(&meta).replace("\"complete\"", "\"running\"")).unwrap();
    let partial = d.path().join("r.tsv.partial");
    std::fs::hard_link(&out, &partial).unwrap();
    run_ok(search_cmd(&db).arg("-o").arg(&out));
    assert!(!partial.exists());
    assert_eq!(read(&out), before);
    let v: serde_json::Value = serde_json::from_str(&read(&meta)).unwrap();
    assert_eq!(v["pairs_done"], 6);
    assert_eq!(v["status"], "complete");
}

#[test]
fn search_one_query_structure_against_a_database() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("t.icdb");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(data(""))
            .arg(&db)
            .args(["-t", "2"]),
    );
    let o = run_ok(
        icarus()
            .arg("search")
            .arg(data("d1nls__.pdb"))
            .arg(&db)
            .args(["-t", "2", "-q", "--exhaustive"]),
    );
    let out = stdout(&o);
    let rows: Vec<&str> = out.lines().skip(1).collect();
    assert_eq!(rows.len(), 2, "{out}");
    assert!(rows.iter().all(|r| r.starts_with("d1nls__\t")), "{out}");
}

#[test]
fn search_names_the_file_to_give_instead_of_a_directory() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("structures.icdb");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(data(""))
            .arg(&db)
            .args(["-t", "2"]),
    );
    let o = icarus()
        .arg("search")
        .arg(data("d1nls__.pdb"))
        .arg(dir.path())
        .output()
        .unwrap();
    // a folder is now a target of its own (a folder of structures): one that holds only a database is refused
    // (the hint naming the database to give instead is gone with the folder targets)
    assert!(!o.status.success());
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(e.contains("is a folder without structure files"), "{e}");
    let o = icarus()
        .arg("search")
        .arg("not-a-structure")
        .arg(&db)
        .output()
        .unwrap();
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(
        !o.status.success() && e.contains("UniProt accession"),
        "{e}"
    );
}

/// `icarus index`: built once, recognised as current, refused once the database has changed, rebuilt with
/// --force.
#[test]
fn prefilter_index_is_built_once_and_refused_when_stale() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let ix = d.path().join("four.icx");
    let o = run_ok(icarus().arg("index").arg(&db).args(["-t", "2"]));
    assert!(ix.exists(), "{}", stderr(&o));
    let o = run_ok(icarus().arg("index").arg(&db).args(["-t", "2"]));
    assert!(
        stderr(&o).contains("already the current index"),
        "{}",
        stderr(&o)
    );
    // a copy of the database and its index elsewhere (new file dates) is still recognised
    let elsewhere = d.path().join("copy");
    std::fs::create_dir_all(&elsewhere).unwrap();
    std::fs::copy(&db, elsewhere.join("four.icdb")).unwrap();
    std::fs::copy(&ix, elsewhere.join("four.icx")).unwrap();
    let o = run_ok(
        icarus()
            .arg("prefilter")
            .arg(data("d1nls__.pdb"))
            .arg(elsewhere.join("four.icdb"))
            .args(["-q", "-o", "-"]),
    );
    assert!(!stderr(&o).contains("building"), "{}", stderr(&o));
    // the database rebuilt from other files: the index no longer belongs to it
    run_ok(
        icarus()
            .arg("createdb")
            .arg(data(""))
            .arg(&db)
            .args(["-t", "2", "--force"]),
    );
    let e = stderr(&run_fail(
        icarus().arg("prefilter").arg(data("d1nls__.pdb")).arg(&db),
    ));
    assert!(e.contains("another state") && e.contains("--force"), "{e}");
    run_ok(icarus().arg("index").arg(&db).args(["-t", "2", "--force"]));
    run_ok(
        icarus()
            .arg("prefilter")
            .arg(data("d1nls__.pdb"))
            .arg(&db)
            .args(["-q", "-o", "-"]),
    );
}

/// `icarus index --hub-cap N`: the index in shards gives the candidates of the index in one piece, and an index
/// made with another cap is refused without `--force`.
#[test]
fn prefilter_index_hub_cap_matches_between_whole_and_sharded() {
    let d = tempfile::tempdir().unwrap();
    let inp = d.path().join("in");
    std::fs::create_dir_all(&inp).unwrap();
    for k in 0..9 {
        let src = if k % 3 == 0 {
            "d2bqpa_.pdb"
        } else {
            "d1nls__.pdb"
        };
        std::fs::copy(data(src), inp.join(format!("s{k}.pdb"))).unwrap();
    }
    let db = d.path().join("x.icdb");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(&inp)
            .arg(&db)
            .args(["-t", "2"]),
    );
    let prefilter = |out: &str| {
        let o = d.path().join(out);
        run_ok(
            icarus()
                .arg("prefilter")
                .arg(&db)
                .arg(&db)
                .args(["-n", "5", "-t", "2", "-q", "-o"])
                .arg(&o),
        );
        read(&o)
    };
    run_ok(icarus().arg("index").arg(&db).args(["-t", "2"]));
    let exact = prefilter("exact.tsv");
    run_ok(
        icarus()
            .arg("index")
            .arg(&db)
            .args(["-t", "2", "--force", "--hub-cap", "2"]),
    );
    let one = prefilter("hub_one.tsv");
    // (the header, then at least one row for each of the 9 queries)
    assert!(
        one.lines().count() > 9,
        "every query must hit at least one hub: {one}"
    );
    assert_ne!(
        one, exact,
        "--hub-cap 2 must subsample postings on over-cap keys"
    );
    // Re-running without --force and with a different --hub-cap is refused.
    let err = icarus()
        .arg("index")
        .arg(&db)
        .args(["-t", "2", "--hub-cap", "3"])
        .output()
        .unwrap();
    assert!(
        !err.status.success(),
        "mismatched --hub-cap must fail without --force"
    );
    // Sharded indexes with the same --hub-cap give bit-identical candidates.
    for size in ["2", "4"] {
        run_ok(icarus().arg("index").arg(&db).args([
            "-t",
            "2",
            "--force",
            "--shard-size",
            size,
            "--hub-cap",
            "2",
        ]));
        assert_eq!(
            prefilter(&format!("hub_s{size}.tsv")),
            one,
            "sharded --hub-cap with shard-size {size} must match one-piece"
        );
    }
}

/// `icarus index --shard-size`: the candidates of the index in shards are those of the index in one piece (for any
/// number of shards and of queries at once); a missing shard is named, and built again by the same command.
#[test]
fn prefilter_index_in_shards_gives_the_same_candidates() {
    let d = tempfile::tempdir().unwrap();
    let inp = d.path().join("in");
    std::fs::create_dir_all(&inp).unwrap();
    for k in 0..9 {
        let src = if k % 3 == 0 {
            "d2bqpa_.pdb"
        } else {
            "d1nls__.pdb"
        };
        std::fs::copy(data(src), inp.join(format!("s{k}.pdb"))).unwrap();
    }
    let db = d.path().join("x.icdb");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(&inp)
            .arg(&db)
            .args(["-t", "2"]),
    );
    let prefilter = |out: &str, extra: &[&str]| {
        let o = d.path().join(out);
        run_ok(
            icarus()
                .arg("prefilter")
                .arg(&db)
                .arg(&db)
                .args(["-n", "5", "-t", "2", "-q", "-o"])
                .arg(&o)
                .args(extra),
        );
        read(&o)
    };
    run_ok(icarus().arg("index").arg(&db).args(["-t", "2"]));
    let one = prefilter("one.tsv", &[]);
    assert_eq!(one.lines().count(), 1 + 9 * 5, "{one}");
    assert_eq!(prefilter("one2.tsv", &["--queries-at-once", "2"]), one);
    for size in ["1", "9", "4", "2"] {
        run_ok(
            icarus()
                .arg("index")
                .arg(&db)
                .args(["-t", "2", "--force", "--shard-size", size]),
        );
        assert_eq!(
            prefilter(&format!("s{size}.tsv"), &[]),
            one,
            "shards of {size}"
        );
        assert_eq!(
            prefilter(&format!("s{size}q.tsv"), &["--queries-at-once", "4"]),
            one,
            "shards of {size}, 4 queries at once"
        );
    }
    // the queries shared by parts: one process, or one part a process (the one that sees all done joins them)
    assert_eq!(prefilter("pp.tsv", &["--parts", "4"]), one);
    for k in ["2", "1", "3"] {
        run_ok(
            icarus()
                .arg("prefilter")
                .arg(&db)
                .arg(&db)
                .args([
                    "-n", "5", "-t", "2", "-q", "--parts", "3", "--part", k, "-o",
                ])
                .arg(d.path().join("pk.tsv")),
        );
    }
    // (the process of the last part saw every part done and joined them)
    assert_eq!(read(&d.path().join("pk.tsv")), one);
    assert!(!d.path().join("pk.tsv.parts").exists());
    // B1: each process says how many parts it made again (none in a clean run); a process whose listing shows the
    // joiner's mark (OUT published, though its NFS client may still answer OUT's name from its cache) takes no part
    // and leaves: here a parts folder with the mark and no OUT stands for such a stale view
    let o = run_ok(
        icarus()
            .arg("prefilter")
            .arg(&db)
            .arg(&db)
            .args(["-n", "5", "-t", "2", "--parts", "3", "-o"])
            .arg(d.path().join("pc.tsv")),
    );
    assert!(
        stderr(&o).contains("3 part(s) done by this process; parts made again: 0"),
        "{}",
        stderr(&o)
    );
    let stale = d.path().join("pm.tsv.parts");
    std::fs::create_dir(&stale).unwrap();
    std::fs::write(stale.join("joined"), b"OUT published\n").unwrap();
    // (OUT appears 2 s later, as another host's client would show it; the process waits for it, then ends)
    let pm = d.path().join("pm.tsv");
    let shows = {
        let (src, dst) = (d.path().join("pc.tsv"), pm.clone());
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(2));
            let rec = |p: &Path| {
                p.with_file_name(format!("{}.made", p.file_name().unwrap().to_string_lossy()))
            };
            std::fs::copy(rec(&src), rec(&dst)).unwrap();
            std::fs::copy(&src, &dst).unwrap();
        })
    };
    let o = run_ok(
        icarus()
            .arg("prefilter")
            .arg(&db)
            .arg(&db)
            .args(["-n", "5", "-t", "2", "--parts", "3", "-o"])
            .arg(&pm),
    );
    shows.join().unwrap();
    assert!(
        stderr(&o).contains("0 part(s) done by this process; parts made again: 0"),
        "{}",
        stderr(&o)
    );
    assert!(!stale.exists());
    assert_eq!(read(&pm), one);
    // shards of 2: x.icx.0001 .. x.icx.0005
    let shard = d.path().join("x.icx.0003");
    assert!(shard.exists() && !d.path().join("x.icx.0006").exists());
    std::fs::remove_file(&shard).unwrap();
    let e = stderr(&run_fail(
        icarus()
            .arg("prefilter")
            .arg(&db)
            .arg(&db)
            .args(["-q", "-o", "-"]),
    ));
    assert!(
        e.contains("1 of its 5 shards missing") && e.contains("x.icx.0003"),
        "{e}"
    );
    let o = run_ok(
        icarus()
            .arg("index")
            .arg(&db)
            .args(["-t", "2", "--shard-size", "2"]),
    );
    assert!(stderr(&o).contains("1 built now"), "{}", stderr(&o));
    assert_eq!(prefilter("again.tsv", &[]), one);
    // another shard size needs --force
    run_fail(icarus().arg("index").arg(&db).args(["--shard-size", "3"]));
    // a search with prefilter candidates (the default level, --fast) reads the index in shards: the rows of the
    // index in one piece
    let search = |name: &str, level: &[&str]| -> String {
        let o = d.path().join(name);
        run_ok(
            icarus()
                .arg("search")
                .arg(&db)
                .arg(&db)
                .args(level)
                .args([
                    "--columns",
                    "query,target,tm_flex,tm_rigid_max,prob_logodds,evalue",
                ])
                .args(["-q", "-t", "2", "--top", "0", "-o"])
                .arg(&o),
        );
        read(&o)
    };
    let sh_default = search("sh_default.tsv", &[]);
    let sh_fast = search("sh_fast.tsv", &["--fast"]);
    run_ok(
        icarus()
            .arg("index")
            .arg(&db)
            .args(["-t", "2", "--force", "-q"]),
    );
    assert_eq!(search("one_default.tsv", &[]), sh_default);
    assert_eq!(search("one_fast.tsv", &["--fast"]), sh_fast);
    assert!(sh_default.lines().count() > 9, "{sh_default}");
}

/// An index file may come from elsewhere: a head whose shard names are paths (`../x`, an absolute path) is refused
/// by `prefilter` and by the build that would complete it, and no file is read or written there.
#[test]
fn prefilter_index_in_shards_refuses_shard_names_that_are_paths() {
    let d = tempfile::tempdir().unwrap();
    let w = d.path().join("w");
    std::fs::create_dir_all(&w).unwrap();
    let db = w.join("x.icdb");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(data(""))
            .arg(&db)
            .args(["-t", "2"]),
    );
    run_ok(
        icarus()
            .arg("index")
            .arg(&db)
            .args(["-t", "2", "--shard-size", "1"]),
    );
    let head = w.join("x.icx");
    let orig = std::fs::read(&head).unwrap();
    let outside = d.path().join("outside.icx");
    for bad in ["../x".to_string(), outside.display().to_string()] {
        // the header (JSON) rewritten with the first shard named `bad`, appended, and pointed to
        let mut b = orig.clone();
        let at = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(b[16..24].try_into().unwrap()) as usize;
        let js = String::from_utf8(b[at..at + len].to_vec()).unwrap();
        assert!(js.contains("\"file\":\"x.icx.0001\""), "{js}");
        let js = js.replace("\"file\":\"x.icx.0001\"", &format!("\"file\":{bad:?}"));
        let new_at = b.len() as u64;
        b.extend_from_slice(js.as_bytes());
        b[8..16].copy_from_slice(&new_at.to_le_bytes());
        b[16..24].copy_from_slice(&(js.len() as u64).to_le_bytes());
        std::fs::write(&head, &b).unwrap();
        std::fs::remove_file(w.join("x.icx.0001")).unwrap_or(());
        let before = (names(d.path()), names(&w));
        let e = stderr(&run_fail(
            icarus()
                .arg("prefilter")
                .arg(&db)
                .arg(&db)
                .args(["-q", "-o", "-"])
                .current_dir(&w),
        ));
        assert!(e.contains("not a valid index in shards"), "{e}");
        let e = stderr(&run_fail(
            icarus()
                .arg("index")
                .arg(&db)
                .args(["-t", "2", "--shard-size", "1"])
                .current_dir(&w),
        ));
        assert!(e.contains("not a valid index in shards"), "{e}");
        assert_eq!((names(d.path()), names(&w)), before, "{bad}");
        assert!(!outside.exists() && !d.path().join("x").exists());
    }
}

/// `icarus prefilter`: a structure's own copies come first (the index is built on first use), for a single
/// query and for a query database.
#[test]
fn prefilter_lists_a_structures_copies_first() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("cand.tsv");
    let o = run_ok(
        icarus()
            .arg("prefilter")
            .arg(data("d1nls__.pdb"))
            .arg(&db)
            .args(["-n", "2", "-t", "2", "-o"])
            .arg(&out),
    );
    assert!(
        stderr(&o).contains("building the prefilter index"),
        "{}",
        stderr(&o)
    );
    let t = read(&out);
    let rows: Vec<Vec<&str>> = t.lines().skip(1).map(|l| l.split('\t').collect()).collect();
    assert_eq!(t.lines().next(), Some("query\ttarget\tscore\trank"), "{t}");
    assert_eq!(rows.len(), 2, "{t}");
    assert_eq!((rows[0][1], rows[0][3]), ("a1", "1"), "{t}");
    assert_eq!((rows[1][1], rows[1][3]), ("a2", "2"), "{t}");
    // a query database: each structure's best candidates are itself and its copy
    let o = run_ok(
        icarus()
            .arg("prefilter")
            .arg(&db)
            .arg(&db)
            .args(["-n", "2", "-t", "2", "-q", "-o", "-"]),
    );
    let t = String::from_utf8_lossy(&o.stdout).to_string();
    for l in t.lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        assert_eq!(f[0].chars().next(), f[1].chars().next(), "{t}");
    }
    assert_eq!(t.lines().count(), 1 + 4 * 2, "{t}");
}

/// `icarus search --fast`: only the candidates are aligned, for one query and for a database searched
/// against itself (each pair once, no self-pair).
#[test]
fn search_prefilter_aligns_only_the_candidates() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let out = d.path().join("one.tsv");
    run_ok(
        icarus()
            .arg("search")
            .arg(data("d1nls__.pdb"))
            .arg(&db)
            .args(["--fast", "--candidates", "2", "-t", "2", "-q", "-o"])
            .arg(&out),
    );
    let t = read(&out);
    let targets: Vec<&str> = t
        .lines()
        .skip(1)
        .map(|l| l.split('\t').nth(1).unwrap())
        .collect();
    assert_eq!(targets, vec!["a1", "a2"], "{t}");
    let out = d.path().join("all.tsv");
    run_ok(
        icarus()
            .arg("search")
            .arg(&db)
            .arg(&db)
            .args(["--fast", "--candidates", "2", "-t", "2", "-q", "-o"])
            .arg(&out),
    );
    let t = read(&out);
    let mut pairs: Vec<String> = t
        .lines()
        .skip(1)
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            format!("{}-{}", f[0], f[1])
        })
        .collect();
    pairs.sort();
    assert_eq!(pairs, vec!["a1-a2", "b1-b2"], "{t}");
}

/// `icarus search` in rounds (the default level): a candidate aligned above --lender-tm lends its own candidates,
/// aligned in the next round (one output, the header once, no round file left); the default settings run; a
/// database searched against itself gives each pair once.
#[test]
fn search_expand_aligns_the_candidates_lent() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let targets = |p: &Path| -> Vec<String> {
        let t = read(p);
        assert_eq!(
            t.lines().filter(|l| l.starts_with("query\t")).count(),
            1,
            "{t}"
        );
        t.lines()
            .skip(1)
            .map(|l| l.split('\t').nth(1).unwrap().to_string())
            .collect()
    };
    let one = d.path().join("one.tsv");
    let base = |o: &Path| {
        let mut c = icarus();
        c.arg("search")
            .arg(data("d1nls__.pdb"))
            .arg(&db)
            .args(["--candidates", "1", "-t", "2", "-q", "-o"])
            .arg(o);
        c
    };
    // no round: the prefilter's candidate only
    run_ok(base(&one).args(["--rounds", "0"]));
    assert_eq!(targets(&one), vec!["a1"]);
    // a1 (rigid TM-score 1 with the query) lends its own two best: itself and a2, which is aligned in round 1
    let exp = d.path().join("exp.tsv");
    run_ok(base(&exp).args(["--lender-candidates", "2"]));
    assert_eq!(targets(&exp), vec!["a1", "a2"]);
    let left: Vec<_> = std::fs::read_dir(d.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".round"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
    // the default level with its default settings
    let sens = d.path().join("sens.tsv");
    run_ok(
        icarus()
            .arg("search")
            .arg(data("d1nls__.pdb"))
            .arg(&db)
            .args(["-t", "2", "-q", "-o"])
            .arg(&sens),
    );
    assert!(targets(&sens).contains(&"a2".to_string()));
    // a database against itself: each pair once; lenders of 2 lend nothing new (themselves and their copy),
    // lenders of 100 lend the other structures too
    let pairs_of = |hits: &str| -> Vec<String> {
        let all = d.path().join(format!("all{hits}.tsv"));
        run_ok(
            icarus()
                .arg("search")
                .arg(&db)
                .arg(&db)
                .args([
                    "--candidates",
                    "2",
                    "--lender-candidates",
                    hits,
                    "-t",
                    "2",
                    "-q",
                    "-o",
                ])
                .arg(&all),
        );
        let mut pairs: Vec<String> = read(&all)
            .lines()
            .skip(1)
            .map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                format!("{}-{}", f[0], f[1])
            })
            .collect();
        pairs.sort();
        pairs
    };
    assert_eq!(pairs_of("2"), vec!["a1-a2", "b1-b2"]);
    assert_eq!(
        pairs_of("100"),
        vec!["a1-a2", "a1-b1", "a1-b2", "a2-b1", "a2-b2", "b1-b2"]
    );
}

/// The prefilter's options (--candidates, --rounds) belong to the levels that use the prefilter: refused with
/// --exhaustive and with --pairs; a list of pairs and a level that chooses the pairs: one or the other.
#[test]
fn search_prefilter_options_need_the_prefilter() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let e = stderr(&run_fail(search_cmd(&db).args(["--candidates", "5"])));
    assert!(
        e.contains("--candidates") && e.contains("--exhaustive"),
        "{e}"
    );
    let e = stderr(&run_fail(search_cmd(&db).args(["--rounds", "1"])));
    assert!(e.contains("--rounds") && e.contains("--exhaustive"), "{e}");
    let list = d.path().join("pairs.tsv");
    std::fs::write(&list, "a1\tb1\n").unwrap();
    let e = stderr(&run_fail(
        search_base(&db)
            .args(["--candidates", "5"])
            .arg("--pairs")
            .arg(&list),
    ));
    assert!(e.contains("--pairs"), "{e}");
    for level in ["--fast", "--exhaustive"] {
        let e = stderr(&run_fail(
            search_base(&db).arg(level).arg("--pairs").arg(&list),
        ));
        assert!(e.contains("--pairs"), "{level}: {e}");
    }
}

/// ConA written as a predicted model named `name`: pLDDT 30 for residues
/// 86-115, 90 elsewhere; `title` adds the TITLE record of AlphaFold DB files.
fn predicted_model(dir: &Path, name: &str, title: bool) -> std::path::PathBuf {
    let mut text = String::new();
    if title {
        text.push_str("TITLE     ALPHAFOLD MONOMER V2.0 PREDICTION FOR CONCANAVALIN-A\n");
    }
    for l in read(&data("d1nls__.pdb")).lines() {
        if l.starts_with("ATOM") && l.len() >= 66 {
            let num: i32 = l[22..26].trim().parse().unwrap();
            let b = if (86..=115).contains(&num) {
                30.0
            } else {
                90.0
            };
            text.push_str(&format!("{}{b:6.2}{}\n", &l[..60], &l[66..]));
        } else {
            text.push_str(l);
            text.push('\n');
        }
    }
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p
}

/// A database of one predicted model, built with `createdb ARGS`.
fn model_db(dir: &Path, args: &[&str]) -> std::path::PathBuf {
    let inp = dir.join("models");
    std::fs::create_dir_all(&inp).unwrap();
    predicted_model(&inp, "AF-P02866-F1-model_v6.pdb", false);
    let db = dir.join(format!("models{}.icdb", args.join("")));
    run_ok(icarus().arg("createdb").arg(&inp).arg(&db).args(args));
    db
}

/// `len_q` of the single row of a search, and its stderr.
fn search_len_q(query: &Path, db: &Path, args: &[&str]) -> (usize, String) {
    let o = run_ok(
        icarus()
            .arg("search")
            .arg(query)
            .arg(db)
            .args(["-o", "-"])
            .args(args),
    );
    let rows = stdout(&o);
    let row = rows.lines().nth(1).expect("one row");
    (row.split('\t').nth(2).unwrap().parse().unwrap(), stderr(&o))
}

fn meta_min_plddt(out: &Path) -> serde_json::Value {
    let meta = out.with_file_name(format!(
        "{}.meta.json",
        out.file_name().unwrap().to_string_lossy()
    ));
    let rec: serde_json::Value = serde_json::from_str(&read(&meta)).unwrap();
    rec["settings"]["min_plddt"].clone()
}

#[test]
fn createdb_records_its_plddt_masking() {
    let d = tempfile::tempdir().unwrap();
    let masked = model_db(d.path(), &["--min-plddt", "70"]);
    let whole = model_db(d.path(), &[]);
    use icarus::db::{header, Masking};
    assert_eq!(header(&masked).unwrap().masking, Masking::MinPlddt(70.0));
    assert_eq!(header(&whole).unwrap().masking, Masking::None);
    let o = run_ok(
        icarus()
            .arg("createdb")
            .arg(d.path().join("models"))
            .arg(d.path().join("again.icdb"))
            .args(["--min-plddt", "70"]),
    );
    assert!(
        stderr(&o).contains("207 residues with pLDDT >= 70"),
        "{}",
        stderr(&o)
    );
}

#[test]
fn search_masks_an_alphafold_query_like_its_database() {
    let d = tempfile::tempdir().unwrap();
    let db = model_db(d.path(), &["--min-plddt", "70"]);
    let af = predicted_model(d.path(), "AF-P02866-F1-model_v6.pdb", false);
    // default: the database's threshold, recorded in the run record
    let out = d.path().join("r.tsv");
    let o = run_ok(icarus().arg("search").arg(&af).arg(&db).arg("-o").arg(&out));
    assert!(
        stderr(&o).contains("masked like the target database"),
        "{}",
        stderr(&o)
    );
    assert_eq!(
        read(&out).lines().nth(1).unwrap().split('\t').nth(2),
        Some("207")
    );
    assert_eq!(meta_min_plddt(&out), 70.0);
    let o = run_ok(icarus().arg("search").arg(&af).arg(&db).arg("-o").arg(&out));
    assert!(stderr(&o).contains("already complete"), "{}", stderr(&o));
    // --min-plddt 0 keeps every residue
    let out0 = d.path().join("r0.tsv");
    let o = run_ok(
        icarus()
            .arg("search")
            .arg(&af)
            .arg(&db)
            .arg("-o")
            .arg(&out0)
            .args(["--min-plddt", "0"]),
    );
    assert!(stderr(&o).contains("query not masked"), "{}", stderr(&o));
    assert_eq!(
        read(&out0).lines().nth(1).unwrap().split('\t').nth(2),
        Some("237")
    );
    assert_eq!(meta_min_plddt(&out0), 0.0);
    // another threshold: used, with a warning
    let (n, e) = search_len_q(&af, &db, &["--min-plddt", "50"]);
    assert_eq!(n, 207);
    assert!(
        e.contains("comparable only with the same pLDDT threshold"),
        "{e}"
    );
    // an AlphaFold DB file under another name is recognised by its TITLE
    let titled = predicted_model(d.path(), "model.pdb", true);
    let (n, e) = search_len_q(&titled, &db, &[]);
    assert_eq!(n, 207, "{e}");
    // any other structure is not masked by default, with a hint
    let other = predicted_model(d.path(), "conA_model.pdb", false);
    let (n, e) = search_len_q(&other, &db, &[]);
    assert_eq!(n, 237);
    assert!(e.contains("if the query is a predicted model"), "{e}");
}

#[test]
fn search_warns_when_the_database_masking_differs_or_is_unknown() {
    let d = tempfile::tempdir().unwrap();
    let af = predicted_model(d.path(), "AF-P02866-F1-model_v6.pdb", false);
    // a database kept whole, and a masked query
    let whole = model_db(d.path(), &[]);
    let (n, e) = search_len_q(&af, &whole, &["--min-plddt", "70"]);
    assert_eq!(n, 207);
    assert!(e.contains("is not masked"), "{e}");
    let (n, e) = search_len_q(&af, &whole, &[]);
    assert_eq!(n, 237);
    assert!(!e.contains("warning"), "{e}");
    // a version 1 database (no header extension): masking unknown, and no hash of its records, which identifies a
    // database: refused, with the one-off copy that adds the hash (the copy then records no masking)
    let masked = model_db(d.path(), &["--min-plddt", "70"]);
    let b = std::fs::read(&masked).unwrap();
    let mut old = b[..12].to_vec();
    old[4..8].copy_from_slice(&1u32.to_le_bytes());
    old.extend_from_slice(&b[28..]);
    let v1 = d.path().join("v1.icdb");
    std::fs::write(&v1, old).unwrap();
    let e = stderr(&run_fail(
        icarus().arg("search").arg(&af).arg(&v1).args(["-o", "-"]),
    ));
    assert!(e.contains("does not record whether createdb masked"), "{e}");
    assert!(
        e.contains("holds no hash of its records") && e.contains("icarus createdb"),
        "{e}"
    );
    let v1c = d.path().join("v1c.icdb");
    run_ok(icarus().arg("createdb").arg(&v1).arg(&v1c).arg("-q"));
    let (n, _) = search_len_q(&af, &v1c, &[]);
    assert_eq!(n, 237);
    // two databases masked differently
    let q = d.path().join("q.icdb");
    std::fs::copy(&whole, &q).unwrap();
    let o = run_ok(
        icarus()
            .arg("search")
            .arg(&q)
            .arg(&masked)
            .args(["-o", "-"]),
    );
    assert!(
        stderr(&o).contains("are not masked alike"),
        "{}",
        stderr(&o)
    );
}

#[test]
fn createdb_reads_one_structure_a_list_or_a_directory() {
    let dir = tempfile::tempdir().unwrap();
    // the number of structures, in the database header ("ICDB", version, count)
    let count = |db: &Path| std::fs::read(db).unwrap()[8..12].to_vec();
    // one structure file
    let one = dir.path().join("one.icdb");
    run_ok(icarus().arg("createdb").arg(data("d1nls__.pdb")).arg(&one));
    assert_eq!(count(&one), 1u32.to_le_bytes());
    // a list of paths
    let list = dir.path().join("list.txt");
    std::fs::write(
        &list,
        format!(
            "{}\n{}\n",
            data("d1nls__.pdb").display(),
            data("d2bqpa_.pdb").display()
        ),
    )
    .unwrap();
    let two = dir.path().join("two.icdb");
    run_ok(icarus().arg("createdb").arg(&list).arg(&two));
    assert_eq!(count(&two), 2u32.to_le_bytes());
    // a directory whose name ends like a structure file is still a directory
    let d = dir.path().join("dir.pdb");
    std::fs::create_dir(&d).unwrap();
    std::fs::copy(data("d1nls__.pdb"), d.join("a.pdb")).unwrap();
    std::fs::copy(data("d2bqpa_.pdb"), d.join("b.pdb")).unwrap();
    let three = dir.path().join("three.icdb");
    run_ok(icarus().arg("createdb").arg(&d).arg(&three));
    assert_eq!(count(&three), 2u32.to_le_bytes());
}

/// A database whose records were changed in place by another tool (its header not rewritten): `createdb --verify`
/// says so (exit 1, 0 for the database as written), and so do `icarus cluster` and `icarus index`, before reusing
/// or writing anything; a search trusts the header.
#[test]
fn a_database_changed_in_place_is_found_by_its_verification() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let o = run_ok(icarus().arg("createdb").arg("--verify").arg(&db));
    assert!(
        stderr(&o).contains("agrees with its header"),
        "{}",
        stderr(&o)
    );
    // one byte of the records changed in the middle of the file
    // (the index built before the edit: its verification is recorded, for the database as it was then)
    run_ok(icarus().arg("index").arg(&db).args(["-t", "2", "-q"]));
    assert!(d.path().join("four.icdb.verified").exists());
    let mut b = std::fs::read(&db).unwrap();
    let mid = 28 + (b.len() - 28) / 2;
    b[mid] ^= 0x01;
    std::fs::write(&db, &b).unwrap();
    // every command that writes a file made from the database and kept: refused before writing anything (the edit
    // changed the file's date, so the recorded verification is not this state's)
    let cand = d.path().join("c.tsv");
    let cmds: Vec<Vec<std::ffi::OsString>> = vec![
        vec!["createdb".into(), "--verify".into(), db.clone().into()],
        vec!["index".into(), db.clone().into(), "--force".into()],
        vec!["cluster".into(), db.clone().into()],
        vec![
            "cluster".into(),
            db.clone().into(),
            "--parts".into(),
            "2".into(),
            "--parts-only".into(),
        ],
        vec![
            "prefilter".into(),
            db.clone().into(),
            db.clone().into(),
            "-o".into(),
            cand.clone().into(),
        ],
    ];
    for cmd in &cmds {
        let mut c = icarus();
        c.args(cmd).arg("-q");
        if cmd[0] != "createdb" {
            c.args(["-t", "2"]);
        }
        let e = stderr(&run_fail(&mut c));
        assert!(
            e.contains("do not have the hash its header holds"),
            "{cmd:?}: {e}"
        );
    }
    for f in ["four.ict", "four.ict.candidates.tsv", "c.tsv"] {
        assert!(!d.path().join(f).exists(), "{f}");
    }
    // the database put back: verified once more, then recorded (a second command reads the record)
    b[mid] ^= 0x01;
    std::fs::write(&db, &b).unwrap();
    let o = run_ok(
        icarus()
            .arg("prefilter")
            .arg(&db)
            .arg(&db)
            .arg("-o")
            .arg(&cand)
            .args(["-t", "2"]),
    );
    assert!(stderr(&o).contains("verified in"), "{}", stderr(&o));
    std::fs::remove_file(&cand).unwrap();
    let o = run_ok(
        icarus()
            .arg("prefilter")
            .arg(&db)
            .arg(&db)
            .arg("-o")
            .arg(&cand)
            .args(["-t", "2"]),
    );
    assert!(!stderr(&o).contains("verified in"), "{}", stderr(&o));
}

/// F39: `--remove-build-files` removes nothing while a live process of the build holds a claim in one of its claims
/// folders (named in the error), and everything once that process has ended. F36: a split search found complete
/// also removes what a joiner stopped after publishing left of its parts' folder (a process of this machine that has
/// ended).
#[test]
fn build_files_go_only_when_no_process_of_the_build_lives_and_ended_work_is_cleaned() {
    let dir = tempfile::tempdir().unwrap();
    let db = four_db(dir.path());
    run_ok(
        icarus()
            .arg("cluster")
            .arg(&db)
            .args(["-t", "2", "-q", "--keep-files"]),
    );
    let parts = dir.path().join("four.ict.aligned.tsv.parts");
    let c = parts.join("1-of-2.claim0");
    std::fs::create_dir_all(&c).unwrap();
    std::fs::write(
        c.join("owner"),
        "elsewhere 4242 - - - abcd1234 generation 0\n",
    )
    .unwrap();
    let hb = parts.join(".icarus-alive.elsewhere.4242.abcd1234");
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let beat = {
        let (hb, stop) = (hb.clone(), stop.clone());
        std::thread::spawn(move || {
            let mut n = 0u64;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                n += 1;
                let _ = std::fs::write(&hb, format!("{n}\n"));
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        })
    };
    let e = stderr(&run_fail(
        icarus()
            .arg("cluster")
            .arg(&db)
            .args(["--remove-build-files"]),
    ));
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    beat.join().unwrap();
    assert!(
        e.contains("process 4242 on elsewhere") && e.contains("Nothing was removed"),
        "{e}"
    );
    assert!(dir.path().join("four.ict.pairs.tsv").exists() && c.exists());
    // a process of this machine that still runs but has not beaten for long (stopped): alive all the same (it may
    // hold files open there), named, nothing removed
    std::fs::write(&hb, "ended\n").unwrap();
    #[cfg(target_os = "linux")]
    {
        let mut child = std::process::Command::new("sleep")
            .arg("60")
            .spawn()
            .unwrap();
        let pid = child.id();
        let host = local_hostname();
        let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
            .unwrap()
            .trim()
            .to_string();
        let ns = std::fs::read_link("/proc/self/ns/pid")
            .unwrap()
            .display()
            .to_string();
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
        let start = stat[stat.rfind(')').unwrap() + 1..]
            .split_whitespace()
            .nth(19)
            .unwrap()
            .to_string();
        let c2 = parts.join("2-of-2.claim0");
        std::fs::create_dir_all(&c2).unwrap();
        std::fs::write(
            c2.join("owner"),
            format!("{host} {pid} {boot} {ns} {start} 0badf00d generation 0\n"),
        )
        .unwrap();
        std::fs::write(
            parts.join(format!(".icarus-alive.{host}.{pid}.0badf00d")),
            "7\n",
        )
        .unwrap();
        let e = stderr(&run_fail(
            icarus()
                .arg("cluster")
                .arg(&db)
                .args(["--remove-build-files"]),
        ));
        assert!(
            e.contains(&format!("process {pid} on {host}"))
                && e.contains("still runs on this machine"),
            "{e}"
        );
        assert!(dir.path().join("four.ict.pairs.tsv").exists() && c2.exists());
        let _ = child.kill();
        let _ = child.wait();
    }
    // those processes ended: everything goes, their files included
    run_ok(
        icarus()
            .arg("cluster")
            .arg(&db)
            .args(["--remove-build-files", "-q"]),
    );
    let left: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("four.ict.") && n != "four.ict.made")
        .collect();
    assert!(left.is_empty(), "{left:?}");
    // F36
    let out = dir.path().join("rows.tsv");
    let search = || {
        let mut c = search_cmd(&db);
        c.args(["--parts", "2", "-q", "-o"]).arg(&out);
        c
    };
    run_ok(&mut search());
    let host = local_hostname();
    let p = dir.path().join("rows.tsv.parts");
    std::fs::create_dir_all(p.join("1-of-2.done")).unwrap();
    std::fs::write(p.join("1-of-2.done/part.tsv"), read(&out)).unwrap();
    let dead = p.join("join.claim0");
    std::fs::create_dir(&dead).unwrap();
    std::fs::write(
        dead.join("owner"),
        format!("{host} 2147483600 - - - deadbeef generation 0\n"),
    )
    .unwrap();
    std::fs::write(
        p.join(format!(".icarus-alive.{host}.2147483600.deadbeef")),
        "9\n",
    )
    .unwrap();
    let o = run_ok(&mut search());
    assert!(stderr(&o).is_empty() || !stderr(&o).contains("error"));
    assert!(
        !p.exists(),
        "{:?}",
        std::fs::read_dir(&p).map(|r| r.count())
    );
}

/// `icarus cluster DB` writes the tree (DB.ict) and the families (DB.clusters.tsv), removes its searches, refuses to
/// replace a tree without --force; a search against the database then gets the column tree (not with --no-tree).
#[test]
fn the_tree_of_a_database_adds_its_column() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("t.icdb");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(data(""))
            .arg(&db)
            .args(["-t", "2", "-q"]),
    );
    run_ok(icarus().arg("cluster").arg(&db).args(["-t", "2", "-q"]));
    assert!(dir.path().join("t.ict").exists());
    let cl = std::fs::read_to_string(dir.path().join("t.clusters.tsv")).unwrap();
    assert_eq!(cl.lines().next().unwrap(), "representative\tmember");
    assert_eq!(cl.lines().count(), 3, "{cl}");
    let left: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        // (the tree's own record stays with it: what it was built from, with which settings)
        .filter(|n| n.starts_with("t.ict.") && n != "t.ict.made")
        .collect();
    assert!(left.is_empty(), "{left:?}");
    // B3: the same command with the tree in place, the tree of this database built with these settings: nothing to
    // do, exit 0 (a late helper of a split build too); a tree of another database there: an error; --force rebuilds
    let tree = std::fs::read(dir.path().join("t.ict")).unwrap();
    let o = run_ok(icarus().arg("cluster").arg(&db).args(["-t", "2"]));
    assert!(stderr(&o).contains("nothing to do"), "{}", stderr(&o));
    run_ok(icarus().arg("index").arg(&db).args(["-t", "2", "-q"]));
    let o =
        run_ok(
            icarus()
                .arg("cluster")
                .arg(&db)
                .args(["-t", "2", "--parts", "2", "--parts-only"]),
        );
    assert!(stderr(&o).contains("nothing to do"), "{}", stderr(&o));
    assert_eq!(std::fs::read(dir.path().join("t.ict")).unwrap(), tree);
    let rec = dir.path().join("t.ict.made");
    let kept = std::fs::read(&rec).unwrap();
    std::fs::write(
        &rec,
        String::from_utf8(kept.clone())
            .unwrap()
            .replace("random pairs", "random  pairs"),
    )
    .unwrap();
    let e = run_fail(icarus().arg("cluster").arg(&db).args(["-t", "2", "-q"]));
    assert!(
        stderr(&e).contains("made by another run") && stderr(&e).contains("--force"),
        "{}",
        stderr(&e)
    );
    std::fs::write(&rec, &kept).unwrap();
    // one bit of the tree flipped, its size the same: the hash in its record says so (not "nothing to do")
    let mut flipped = tree.clone();
    let mid = flipped.len() / 2;
    flipped[mid] ^= 1;
    std::fs::write(dir.path().join("t.ict"), &flipped).unwrap();
    let e = run_fail(icarus().arg("cluster").arg(&db).args(["-t", "2", "-q"]));
    assert!(
        stderr(&e).contains("its content hashes to") && stderr(&e).contains("--force"),
        "{}",
        stderr(&e)
    );
    std::fs::write(dir.path().join("t.ict"), &tree).unwrap();
    run_ok(
        icarus()
            .arg("cluster")
            .arg(&db)
            .args(["-t", "2", "-q", "--force"]),
    );
    for (name, extra) in [("one.tsv", vec![]), ("fast.tsv", vec!["--fast"])] {
        let out = dir.path().join(name);
        // the column is added through a file of this process only: a file at a name that all the processes of a split
        // search would share is not touched
        let shared = dir.path().join(format!("{name}.tree.tmp"));
        std::fs::write(&shared, "another process's rows\n").unwrap();
        run_ok(
            icarus()
                .arg("search")
                .arg(data("d1nls__.pdb"))
                .arg(&db)
                .arg("-o")
                .arg(&out)
                .args(["-t", "2", "-q"])
                .args(&extra),
        );
        let text = std::fs::read_to_string(&out).unwrap();
        let head: Vec<&str> = text.lines().next().unwrap().split('\t').collect();
        assert_eq!(*head.last().unwrap(), "tree", "{name}");
        for l in text.lines().skip(1) {
            let f: Vec<&str> = l.split('\t').collect();
            assert_eq!(f.len(), head.len());
            assert!(f[f.len() - 1].parse::<f64>().is_ok(), "{l}");
        }
        assert_eq!(
            std::fs::read_to_string(&shared).unwrap(),
            "another process's rows\n"
        );
        std::fs::remove_file(&shared).unwrap();
        let left: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(&format!("{name}.tmp")))
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }
    let not = dir.path().join("not.tsv");
    run_ok(
        icarus()
            .arg("search")
            .arg(data("d1nls__.pdb"))
            .arg(&db)
            .arg("-o")
            .arg(&not)
            .args(["-t", "2", "-q", "--no-tree"]),
    );
    let text = std::fs::read_to_string(&not).unwrap();
    assert!(!text.lines().next().unwrap().contains("tree"));
    // a tree is refused for another database (here: one structure of the two)
    let one_dir = dir.path().join("one");
    std::fs::create_dir(&one_dir).unwrap();
    std::fs::copy(data("d2bqpa_.pdb"), one_dir.join("d2bqpa_.pdb")).unwrap();
    let other = dir.path().join("u.icdb");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(&one_dir)
            .arg(&other)
            .args(["-t", "2", "-q"]),
    );
    std::fs::copy(dir.path().join("t.ict"), dir.path().join("u.ict")).unwrap();
    let e = run_fail(
        icarus()
            .arg("search")
            .arg(data("d1nls__.pdb"))
            .arg(&other)
            .arg("-o")
            .arg(dir.path().join("u.tsv"))
            .args(["-t", "2", "-q"]),
    );
    assert!(
        stderr(&e).contains("is not the tree of") && stderr(&e).contains("--no-tree"),
        "{}",
        stderr(&e)
    );
}

/// The pairs (query, target) of a table, sorted.
fn pair_set(table: &str) -> Vec<String> {
    let mut v: Vec<String> = table
        .lines()
        .skip(1)
        .map(|l| l.split('\t').take(2).collect::<Vec<_>>().join("-"))
        .collect();
    v.sort();
    v
}

/// The three levels of `icarus search` (--fast, the default in rounds, --exhaustive) run; on a database this small
/// each finds every pair. --fast and --exhaustive are one or the other, and a search in rounds is not shared with
/// --parts.
#[test]
fn search_levels_are_accepted_and_exclusive() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let every = vec!["a1-a2", "a1-b1", "a1-b2", "a2-b1", "a2-b2", "b1-b2"];
    for level in [&["--fast"][..], &[], &["--exhaustive"]] {
        let o = run_ok(search_base(&db).args(level).args(["-q", "-o", "-"]));
        assert_eq!(pair_set(&stdout(&o)), every, "{level:?}");
    }
    let e = stderr(&run_fail(search_base(&db).args(["--fast", "--exhaustive"])));
    assert!(e.contains("--fast") && e.contains("--exhaustive"), "{e}");
    let out = d.path().join("r.tsv");
    let e = stderr(&run_fail(
        search_base(&db).arg("-o").arg(&out).args(["--parts", "2"]),
    ));
    assert!(e.contains("--parts") && e.contains("rounds"), "{e}");
}

/// By default each query's rows come best first; `--sort database` gives the same rows in the order aligned.
#[test]
fn search_rows_are_ranked_unless_sorted_by_database() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let run = |extra: &[&str]| -> String {
        stdout(&run_ok(
            icarus()
                .arg("search")
                .arg(data("d2bqpa_.pdb"))
                .arg(&db)
                .args(["-t", "2", "-q", "--exhaustive", "-o", "-"])
                .args(extra),
        ))
    };
    let targets = |t: &str| -> Vec<String> {
        t.lines()
            .skip(1)
            .map(|l| l.split('\t').nth(1).unwrap().to_string())
            .collect()
    };
    let best = run(&[]);
    let aligned = run(&["--sort", "database"]);
    // the copies of the query (b1, b2) first, ties by target name; the database's order is a1, a2, b1, b2
    assert_eq!(targets(&best), ["b1", "b2", "a1", "a2"], "{best}");
    assert_eq!(targets(&aligned), ["a1", "a2", "b1", "b2"], "{aligned}");
    // the same rows (the column ms, index 20, is a timing)
    let rows = |t: &str| -> Vec<String> {
        let mut v: Vec<String> = drop_column(t, 20).lines().map(String::from).collect();
        v.sort();
        v
    };
    assert_eq!(rows(&best), rows(&aligned));
    // the probability's log-odds is a default column, after prob
    let head: Vec<&str> = best.lines().next().unwrap().split('\t').collect();
    let p = head.iter().position(|c| *c == "prob").unwrap();
    assert_eq!(head[p + 1], "prob_logodds", "{head:?}");
}

/// A folder of structures as the target: its database is built once into $ICARUS_CACHE/folders and taken from the
/// cache the next time.
#[test]
fn search_a_folder_of_structures_through_the_cache() {
    let d = tempfile::tempdir().unwrap();
    let cache = d.path().join("cache");
    let folder = structures_dir(d.path(), false);
    let run = || {
        run_ok(
            icarus()
                .arg("search")
                .arg(data("d1nls__.pdb"))
                .arg(&folder)
                .args(["-t", "2", "--exhaustive", "--top", "0", "-o", "-"])
                .env("ICARUS_CACHE", &cache),
        )
    };
    let first = run();
    assert!(
        stderr(&first).contains("its database is built once"),
        "{}",
        stderr(&first)
    );
    let dbs = || -> Vec<String> {
        names(&cache.join("folders"))
            .into_iter()
            .filter(|n| n.ends_with(".icdb"))
            .collect()
    };
    assert_eq!(dbs().len(), 1, "{:?}", dbs());
    let second = run();
    assert!(
        stderr(&second).contains("its database from the cache"),
        "{}",
        stderr(&second)
    );
    assert!(
        !stderr(&second).contains("icarus createdb:"),
        "{}",
        stderr(&second)
    );
    assert_eq!(dbs().len(), 1, "{:?}", dbs());
    assert_eq!(pair_set(&stdout(&first)), pair_set(&stdout(&second)));
    // the cache's name holds the database format: a database of an earlier format left under this version's name
    // (an older cache) is not taken, the folder's database is made again under its own name
    let name = dbs().remove(0);
    assert!(name.contains("-db3-"), "{name}");
    let old = name.replace("-db3-", "-");
    std::fs::rename(
        cache.join("folders").join(&name),
        cache.join("folders").join(&old),
    )
    .unwrap();
    let third = run();
    assert!(
        stderr(&third).contains("its database is built once"),
        "{}",
        stderr(&third)
    );
    assert_eq!(pair_set(&stdout(&third)), pair_set(&stdout(&first)));
    assert_eq!(
        pair_set(&stdout(&first)),
        ["d1nls__-d1nls__", "d1nls__-d2bqpa_"]
    );
}

/// A search in rounds (the default level) interrupted in its second round resumes with the same command, and gives
/// the rows of a search that was not interrupted.
#[test]
fn search_in_rounds_resumes_where_it_stopped() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    // one candidate (a1), whose own three best are lent in round 1
    let cmd = |out: &Path| {
        let mut c = icarus();
        c.arg("search")
            .arg(data("d1nls__.pdb"))
            .arg(&db)
            .args([
                "-t",
                "2",
                "--block-size",
                "1",
                "--candidates",
                "1",
                "--lender-candidates",
                "3",
                "--top",
                "0",
                "-o",
            ])
            .arg(out);
        c
    };
    let full = d.path().join("full.tsv");
    run_ok(&mut cmd(&full));
    assert!(read(&full).lines().count() > 2, "{}", read(&full));
    let out = d.path().join("r.tsv");
    let o = cmd(&out)
        .args(["--stop-after-blocks", "2"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(130), "{}", stderr(&o));
    assert!(
        stderr(&o).contains("run the same command to resume"),
        "{}",
        stderr(&o)
    );
    assert!(!out.exists());
    assert!(d.path().join("r.tsv.round1.partial").exists());
    let o = run_ok(&mut cmd(&out));
    assert!(stderr(&o).contains("resuming"), "{}", stderr(&o));
    assert_eq!(drop_column(&read(&out), 20), drop_column(&read(&full), 20));
    let left: Vec<String> = names(d.path())
        .into_iter()
        .filter(|n| n.contains(".round"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
    assert!(read(&d.path().join("r.tsv.meta.json")).contains("\"status\": \"complete\""));
}

/// The same command run again on a finished search does nothing and says so, at every level, also when the
/// database has a tree (whose column the first run added to the output).
#[test]
fn a_finished_search_is_already_complete() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let again = |level: &[&str], tag: &str| {
        let out = d.path().join(format!("r{tag}.tsv"));
        run_ok(search_base(&db).args(level).arg("-q").arg("-o").arg(&out));
        let before = read(&out);
        let o = run_ok(search_base(&db).args(level).arg("-o").arg(&out));
        assert!(
            stderr(&o).contains("already complete"),
            "{tag}: {}",
            stderr(&o)
        );
        assert_eq!(read(&out), before, "{tag}");
        before
    };
    for (level, tag) in [
        (&["--fast"][..], "fast"),
        (&[], "rounds"),
        (&["--exhaustive"], "all"),
    ] {
        again(level, tag);
    }
    run_ok(icarus().arg("cluster").arg(&db).args(["-t", "2", "-q"]));
    for (level, tag) in [
        (&["--fast"][..], "fast"),
        (&[], "rounds"),
        (&["--exhaustive"], "all"),
    ] {
        let t = again(level, &format!("{tag}-tree"));
        assert!(t.lines().next().unwrap().ends_with("\ttree"), "{t}");
    }
}

#[test]
fn align_reference_pinning_model_selection_and_truncation_warning() {
    let d = tempfile::tempdir().unwrap();
    // 1. Reference pinning (--reference 1 vs --reference 2)
    let out1 = d.path().join("ref1");
    run_ok(
        icarus()
            .arg("align")
            .arg(data("d1nls__.pdb"))
            .arg(data("d2bqpa_.pdb"))
            .args(["--reference", "1", "-o"])
            .arg(&out1)
            .args(["--formats", "json", "-q"]),
    );
    let j1: serde_json::Value =
        serde_json::from_str(&read(&out1.join("d1nls___vs_d2bqpa_.json"))).unwrap();
    assert_eq!(j1["rigid"], 1);
    assert_eq!(j1["peeled"], 2);
    assert_eq!(j1["parameters"]["reference"], "1");

    let out2 = d.path().join("ref2");
    run_ok(
        icarus()
            .arg("align")
            .arg(data("d1nls__.pdb"))
            .arg(data("d2bqpa_.pdb"))
            .args(["--reference", "2", "-o"])
            .arg(&out2)
            .args(["--formats", "json", "-q"]),
    );
    let j2: serde_json::Value =
        serde_json::from_str(&read(&out2.join("d1nls___vs_d2bqpa_.json"))).unwrap();
    assert_eq!(j2["rigid"], 2);
    assert_eq!(j2["peeled"], 1);
    assert_eq!(j2["parameters"]["reference"], "2");

    // 2. Multi-model PDB selection (--model1 2) and model count in report + JSON
    let body = read(&data("d1nls__.pdb"));
    let body_no_end = body.replace("END\n", "");
    let multi = d.path().join("two_models.pdb");
    std::fs::write(
        &multi,
        format!("MODEL        1\n{body_no_end}ENDMDL\nMODEL        2\n{body_no_end}ENDMDL\nEND\n"),
    )
    .unwrap();
    let outm = d.path().join("multi");
    let om = run_ok(
        icarus()
            .arg("align")
            .arg(&multi)
            .arg(data("d1nls__.pdb"))
            .args(["--model1", "2", "-o"])
            .arg(&outm)
            .args(["--formats", "json", "--color", "never"]),
    );
    assert!(stdout(&om).contains("model 2 of 2"), "{}", stdout(&om));
    let jm: serde_json::Value =
        serde_json::from_str(&read(&outm.join("two_models_vs_d1nls__.json"))).unwrap();
    assert_eq!(jm["inputs"][0]["model"], 2);
    assert_eq!(jm["inputs"][0]["models_total"], 2);

    // 3. Truncated PDB triggers warning on stderr, report, and JSON
    let trunc = d.path().join("trunc.pdb");
    std::fs::write(&trunc, &body[..25_000]).unwrap();
    let outt = d.path().join("trunc");
    let ot = run_ok(
        icarus()
            .arg("align")
            .arg(&trunc)
            .arg(data("d2bqpa_.pdb"))
            .args(["-o"])
            .arg(&outt)
            .args(["--formats", "json", "--color", "never"]),
    );
    assert!(stderr(&ot).contains("truncated"), "{}", stderr(&ot));
    assert!(stdout(&ot).contains("! warning"), "{}", stdout(&ot));
    let jt: serde_json::Value =
        serde_json::from_str(&read(&outt.join("trunc_vs_d2bqpa_.json"))).unwrap();
    assert!(
        !jt["inputs"][0]["warnings"].as_array().unwrap().is_empty(),
        "{}",
        jt["inputs"][0]
    );
}

/// F30: the post step of a search (column tree, ranking) runs before OUT is published: an error there is the
/// search's error (exit non-zero), no OUT is published, and a published OUT is always complete. The tree is valid
/// when the search starts and damaged before its post step (`--wait-before-post`, a hidden option for tests: the
/// search creates the file and waits until it is removed). Split search: no join file is left; the tree made whole
/// again, the same command publishes without aligning again. Search in one piece: its rows are kept (OUT.partial,
/// OUT.post), and the same command does only the post step and publishes.
#[test]
fn an_error_of_the_post_step_of_a_search_is_reported_and_nothing_is_published() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("t.icdb");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(data(""))
            .arg(&db)
            .args(["-t", "2", "-q"]),
    );
    run_ok(icarus().arg("cluster").arg(&db).args(["-t", "2", "-q"]));
    let t = dir.path().join("t.ict");
    let good = std::fs::read(&t).unwrap();
    let wait = dir.path().join("wait");
    // the search started with the tree whole; the tree cut in half while the search waits before its post step
    let damaged_at_post = |extra: &[&str], out: &Path| -> std::process::Output {
        let child = icarus()
            .arg("search")
            .arg(&db)
            .arg(&db)
            .args(["--fast", "-t", "2", "-q", "--wait-before-post"])
            .arg(&wait)
            .args(extra)
            .arg("-o")
            .arg(out)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let start = std::time::Instant::now();
        while !wait.exists() {
            assert!(
                start.elapsed().as_secs() < 300,
                "the search never reached its post step"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        std::fs::write(&t, &good[..good.len() / 2]).unwrap();
        std::fs::remove_file(&wait).unwrap();
        child.wait_with_output().unwrap()
    };
    let not_a_tree = |o: &std::process::Output| {
        assert!(!o.status.success());
        assert!(
            stderr(o).contains("is not a tree written by `icarus cluster`"),
            "{}",
            stderr(o)
        );
    };
    // split search
    let out = dir.path().join("rows.tsv");
    let e = damaged_at_post(&["--parts", "2"], &out);
    not_a_tree(&e);
    assert!(!out.exists());
    let left: Vec<String> = names(dir.path())
        .into_iter()
        .filter(|n| n.starts_with("rows.tsv.join-"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
    std::fs::write(&t, &good).unwrap();
    let o = run_ok(
        icarus()
            .arg("search")
            .arg(&db)
            .arg(&db)
            .args(["--fast", "--parts", "2", "-t", "2", "-o"])
            .arg(&out),
    );
    assert!(stderr(&o).contains("0 pairs of 0 parts"), "{}", stderr(&o));
    let head = read(&out).lines().next().unwrap().to_string();
    assert!(head.ends_with("\ttree"), "{head}");
    let rec: serde_json::Value =
        serde_json::from_str(&read(&dir.path().join("rows.tsv.meta.json"))).unwrap();
    assert_eq!(rec["status"], "complete");
    // search in one piece
    let one = dir.path().join("one.tsv");
    let e = damaged_at_post(&[], &one);
    not_a_tree(&e);
    assert!(!one.exists());
    assert!(
        dir.path().join("one.tsv.partial").exists() || dir.path().join("one.tsv.post").exists()
    );
    std::fs::write(&t, &good).unwrap();
    let o = run_ok(
        icarus()
            .arg("search")
            .arg(&db)
            .arg(&db)
            .args(["--fast", "-t", "2", "-o"])
            .arg(&one),
    );
    assert!(
        !stderr(&o).contains("pairs aligned in") || stderr(&o).contains("0 pairs aligned"),
        "{}",
        stderr(&o)
    );
    let head = read(&one).lines().next().unwrap().to_string();
    assert!(head.ends_with("\ttree"), "{head}");
    for f in ["one.tsv.partial", "one.tsv.post"] {
        assert!(!dir.path().join(f).exists(), "{f}");
    }
    // (the same rows as the split search, the column ms aside)
    let no_ms = |t: String| -> Vec<String> {
        t.lines()
            .map(|l| {
                l.split('\t')
                    .enumerate()
                    .filter(|(i, _)| *i != 20)
                    .map(|(_, x)| x)
                    .collect::<Vec<_>>()
                    .join("\t")
            })
            .collect()
    };
    assert_eq!(no_ms(read(&one)), no_ms(read(&out)));
}

/// `icarus cluster --parts` needs the prefilter index built first, by one command, not by every process.
#[test]
fn cluster_in_parts_is_refused_without_the_prefilter_index() {
    let d = tempfile::tempdir().unwrap();
    let db = four_db(d.path());
    let e = stderr(&run_fail(
        icarus()
            .arg("cluster")
            .arg(&db)
            .args(["--parts", "2", "-t", "2", "-q"]),
    ));
    assert!(
        e.contains("has no prefilter index: build it first (icarus index"),
        "{e}"
    );
    assert!(!d.path().join("four.ict").exists());
}

/// ICARUS2's own files in a folder of structures (here a tree and an index) are never taken for structures:
/// `createdb` of the folder reads the structures only, with no warning.
#[test]
fn its_own_files_in_a_folder_are_not_structures() {
    let d = tempfile::tempdir().unwrap();
    let inp = d.path().join("in");
    std::fs::create_dir_all(&inp).unwrap();
    std::fs::copy(data("d1nls__.pdb"), inp.join("a.pdb")).unwrap();
    std::fs::copy(data("d2bqpa_.pdb"), inp.join("b.pdb")).unwrap();
    std::fs::write(
        inp.join("old.ict"),
        b"\x10\x00\x00\x00\x00\x00\x00\x00binary",
    )
    .unwrap();
    std::fs::write(inp.join("old.icx"), "text\n").unwrap();
    let db = d.path().join("x.icdb");
    let o = run_ok(
        icarus()
            .arg("createdb")
            .arg(&inp)
            .arg(&db)
            .args(["-t", "2"]),
    );
    assert!(!stderr(&o).contains("could not be read"), "{}", stderr(&o));
    assert!(!d.path().join("x.icdb.skipped.tsv").exists());
    let n = std::fs::read(&db).unwrap();
    assert_eq!(u32::from_le_bytes(n[8..12].try_into().unwrap()), 2);
}

#[test]
fn columns_help_works_without_positional_arguments() {
    for sub in ["search", "pairs"] {
        let o = run_ok(icarus().args([sub, "--columns", "help"]));
        let out = stdout(&o);
        assert!(out.contains("prob_logodds"), "{sub}: {out}");
        assert!(
            out.contains("(query, target, prob_logodds)"),
            "{sub} tree columns help should not list len_q: {out}"
        );
        // Missing positional args without `--columns help` must still exit with clap code 2.
        let fail = icarus().arg(sub).output().unwrap();
        assert_eq!(fail.status.code(), Some(2), "{sub} without args");
    }
    let o = run_ok(icarus().args(["score", "--columns", "help"]));
    assert!(stdout(&o).contains("gdt_ts"), "{}", stdout(&o));
    let fail = icarus().arg("score").output().unwrap();
    assert_eq!(fail.status.code(), Some(2), "score without args");
}
