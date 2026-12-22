//! End-to-end CLI tests for tool-agnostic tree construction (`icarus cluster --from-scores`)
//! and hit reranking (`icarus rerank`).

mod common;

use std::io::Write;
use std::process::Stdio;

use common::*;
use icarus::tree::TreeFile;

/// Write a gzip-compressed file from UTF-8 text.
fn write_gz(path: &std::path::Path, text: &str) {
    let f = std::fs::File::create(path).unwrap();
    let mut gz = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
    gz.write_all(text.as_bytes()).unwrap();
    gz.finish().unwrap();
}

#[test]
fn cluster_from_scores_one_stage_and_rerank_external_and_in_tree() {
    let d = tempfile::tempdir().unwrap();
    let scores = d.path().join("pairs.tsv");
    let ict = d.path().join("scores.ict");

    // Two clusters: {A, B, C} (score 15) and {D, E} (score 15), linked at 2.0, plus loner F.
    // Includes asymmetric directed scores (A->B=16, B->A=14 => avg 15), duplicate directed rows
    // (lower duplicate must lose to max), self-hits, and NaN/inf/-2147483648 sentinels.
    let pairs_tsv = "\
query\ttarget\tcustom_score\textra
A\tA\t99.0\tself
A\tB\t16.0\tbest
A\tB\t5.0\tdup_lower
B\tA\t14.0\trev
A\tC\t15.0\tx
C\tA\t15.0\tx
B\tC\t15.0\tx
D\tE\t15.0\tx
C\tD\t2.0\tx
A\tD\t2.0\tx
B\tD\t2.0\tx
A\tE\t2.0\tx
B\tE\t2.0\tx
C\tE\t2.0\tx
F\tA\tNaN\tbad
F\tB\tinf\tbad
F\tC\t-2147483648\tsentinel
F\tF\t80.0\tself
";
    std::fs::write(&scores, pairs_tsv).unwrap();

    // Build 1-stage UPGMA tree with explicit floor -7.0 and column name selector.
    run_ok(
        icarus()
            .args(["cluster", "--from-scores"])
            .arg(&scores)
            .args([
                "--score-col",
                "custom_score",
                "--floor",
                "-7.0",
                "--sym",
                "-o",
            ])
            .arg(&ict)
            .arg("-q"),
    );
    let tf = TreeFile::load(&ict).unwrap();
    assert_eq!(tf.names, vec!["A", "B", "C", "D", "E", "F"]);
    assert_eq!(tf.db_hash, 0);
    assert_eq!(tf.floor, -7.0);
    assert_eq!(tf.merges.len(), 5);
    assert!((tf.merges[0].height - 15.0).abs() < 1e-12);
    assert!((tf.merges[3].height - 2.0).abs() < 1e-12);
    assert!((tf.merges[4].height - (-7.0)).abs() < 1e-12);

    // Overwrite guard unless --force
    let err = stderr(&run_fail(
        icarus()
            .args(["cluster", "--from-scores"])
            .arg(&scores)
            .args(["--score-col", "custom_score", "--floor", "-7.0", "-o"])
            .arg(&ict),
    ));
    assert!(err.contains("--force"), "{err}");
    run_ok(
        icarus()
            .args(["cluster", "--from-scores"])
            .arg(&scores)
            .args(["--score-col", "custom_score", "--floor", "-7.0", "-o"])
            .arg(&ict)
            .args(["--force", "-q"]),
    );

    // External query placement (`icarus rerank` default):
    // Query Q1 matches {A, B, C} strongly (12, 11, 13 -> branch mean 12.0), has a moderate hit to
    // D (-1.0) and E (0.0) in the neighbouring branch (T = (-0.5 + 3*2)/4 = 1.375), and a noisy
    // high hit to loner F (4.0 -> T = (4.0 + 5*(-7))/6 = -5.166667, tree = -0.583333).
    // After reranking, D (tree = 0.1875) and E (tree = 0.6875) MUST outrank loner F (-0.583333)!
    let hits = d.path().join("hits.tsv");
    std::fs::write(
        &hits,
        "\
query\ttarget\tcustom_score
Q1\tF\t4.0
Q1\tA\t12.0
Q1\tB\t11.0
Q1\tC\t13.0
Q1\tD\t-1.0
Q1\tE\t0.0
Q1\tOUTSIDE\t3.5
Q1\tA\t-2147483648
",
    )
    .unwrap();

    let reranked = d.path().join("reranked.tsv");
    run_ok(
        icarus()
            .arg("rerank")
            .arg(&hits)
            .arg(&ict)
            .args(["--score-col", "custom_score", "-o"])
            .arg(&reranked)
            .arg("-q"),
    );
    let text = std::fs::read_to_string(&reranked).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "query\ttarget\tcustom_score\ttree");
    let rows: Vec<(&str, &str)> = lines[1..]
        .iter()
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (f[1], f[3])
        })
        .collect();
    // Exact order: C (12.5), A (12.0), B (11.5), OUTSIDE (3.5), E (0.6875), D (0.1875), F (-0.583333), sentinel NA last!
    let targets: Vec<&str> = rows.iter().map(|r| r.0).collect();
    assert_eq!(targets, vec!["C", "A", "B", "OUTSIDE", "E", "D", "F", "A"]);
    assert!((rows[0].1.parse::<f64>().unwrap() - 12.5).abs() < 1e-6);
    assert!((rows[1].1.parse::<f64>().unwrap() - 12.0).abs() < 1e-6);
    assert!((rows[2].1.parse::<f64>().unwrap() - 11.5).abs() < 1e-6);
    assert!((rows[3].1.parse::<f64>().unwrap() - 3.5).abs() < 1e-6);
    assert!((rows[4].1.parse::<f64>().unwrap() - 0.6875).abs() < 1e-6);
    assert!((rows[5].1.parse::<f64>().unwrap() - 0.1875).abs() < 1e-6);
    assert!((rows[6].1.parse::<f64>().unwrap() - (-0.583333)).abs() < 1e-5);
    assert_eq!(rows[7].1, "NA");

    // In-tree mode (`--in-tree`): query A uses Tree::joined (self-hit A keeps 99.0; B/C join at 15.0;
    // D joins at 2.0; F joins at -7.0), while unknown query Q_EXT falls back gracefully to Tree::place.
    let in_hits = d.path().join("in_hits.tsv");
    std::fs::write(
        &in_hits,
        "\
query\ttarget\tscore
A\tF\t4.0
A\tD\t2.0
A\tB\t15.0
A\tA\t99.0
Q_EXT\tA\t12.0
Q_EXT\tB\t11.0
Q_EXT\tC\t13.0
",
    )
    .unwrap();
    let out_in = stdout(&run_ok(
        icarus()
            .arg("rerank")
            .arg(&in_hits)
            .arg(&ict)
            .args(["--in-tree", "-q"]),
    ));
    let in_lines: Vec<&str> = out_in.lines().collect();
    assert_eq!(in_lines[0], "query\ttarget\tscore\ttree");
    // Query A rows: A (99.0), B (15.0), D (2.0), F (-1.5)
    let a_rows: Vec<(&str, f64)> = in_lines[1..5]
        .iter()
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            assert_eq!(f[0], "A");
            (f[1], f[3].parse::<f64>().unwrap())
        })
        .collect();
    assert_eq!(a_rows[0].0, "A");
    assert!((a_rows[0].1 - 99.0).abs() < 1e-6);
    assert_eq!(a_rows[1].0, "B");
    assert!((a_rows[1].1 - 15.0).abs() < 1e-6);
    assert_eq!(a_rows[2].0, "D");
    assert!((a_rows[2].1 - 2.0).abs() < 1e-6);
    assert_eq!(a_rows[3].0, "F");
    assert!((a_rows[3].1 - (-1.5)).abs() < 1e-6);
    // Query Q_EXT fell back to external placement: C (12.5), A (12.0), B (11.5)
    let q_rows: Vec<(&str, f64)> = in_lines[5..8]
        .iter()
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            assert_eq!(f[0], "Q_EXT");
            (f[1], f[3].parse::<f64>().unwrap())
        })
        .collect();
    assert_eq!(q_rows[0].0, "C");
    assert!((q_rows[0].1 - 12.5).abs() < 1e-6);
}

#[test]
fn cluster_from_scores_two_stage_dual_cov_and_sym_modes() {
    let d = tempfile::tempdir().unwrap();
    let scores = d.path().join("lol.tsv");
    let ict = d.path().join("lol.ict");
    let clusters = d.path().join("lol.clusters.tsv");

    // A,B,C form a family (score >= 8, min(qtm, ttm) >= 0.5).
    // D,E have high score (14) but low ttmscore (0.3 < 0.5), so they must NOT collapse in stage 1!
    let tsv = "\
query\ttarget\tlolscore\tqtmscore\tttmscore
A\tB\t16.0\t0.85\t0.80
B\tA\t14.0\t0.80\t0.85
A\tC\t15.0\t0.90\t0.88
B\tC\t15.0\t0.90\t0.88
D\tE\t14.0\t0.90\t0.30
A\tD\t2.0\t0.20\t0.20
";
    std::fs::write(&scores, tsv).unwrap();

    run_ok(
        icarus()
            .args(["cluster", "--from-scores"])
            .arg(&scores)
            .args([
                "--score-col",
                "lolscore",
                "--fam-thresh",
                "8.0",
                "--cov-col",
                "qtmscore,ttmscore",
                "--cov-min",
                "0.5",
                "--floor",
                "-5.0",
                "-o",
            ])
            .arg(&ict)
            .arg("--clusters")
            .arg(&clusters)
            .arg("-q"),
    );

    let tf = TreeFile::load(&ict).unwrap();
    assert_eq!(tf.names, vec!["A", "B", "C", "D", "E"]);
    // A, B, C share one representative; D and E remain distinct singleton families
    assert_eq!(tf.representative[0], tf.representative[1]);
    assert_eq!(tf.representative[1], tf.representative[2]);
    assert_eq!(tf.representative[3], 3);
    assert_eq!(tf.representative[4], 4);

    let cl_text = std::fs::read_to_string(&clusters).unwrap();
    assert_eq!(cl_text.lines().next().unwrap(), "representative\tmember");
    assert_eq!(cl_text.lines().count(), 6);

    // Check --sym max merges (A,B) at 16.0 instead of 15.0
    let ict_max = d.path().join("max.ict");
    run_ok(
        icarus()
            .args(["cluster", "--from-scores"])
            .arg(&scores)
            .args(["--score-col", "2", "--sym", "max", "--floor", "-5.0", "-o"])
            .arg(&ict_max)
            .arg("-q"),
    );
    let tf_max = TreeFile::load(&ict_max).unwrap();
    assert!((tf_max.merges[0].height - 16.0).abs() < 1e-12);
}

#[test]
fn cluster_from_scores_and_rerank_headerless_gzip_foldseek_format() {
    let d = tempfile::tempdir().unwrap();
    let m8_gz = d.path().join("foldseek.m8.gz");
    let ict = d.path().join("foldseek.ict");

    // 12-column headerless Foldseek m8 (col 0=query, col 1=target, col 11=bits)
    let m8 = "\
p1\tp2\t0.5\t100\t0\t0\t1\t100\t1\t100\t1e-20\t220
p2\tp1\t0.5\t100\t0\t0\t1\t100\t1\t100\t1e-18\t200
p1\tp3\t0.4\t100\t0\t0\t1\t100\t1\t100\t1e-15\t180
p2\tp3\t0.4\t100\t0\t0\t1\t100\t1\t100\t1e-15\t180
p4\tp5\t0.4\t100\t0\t0\t1\t100\t1\t100\t1e-10\t150
p1\tp4\t0.2\t50\t0\t0\t1\t50\t1\t50\t0.5\t20
p4\tp1\t0.0\t10\t0\t0\t1\t10\t1\t10\t10.0\t-2147483648
";
    write_gz(&m8_gz, m8);

    run_ok(
        icarus()
            .args(["cluster", "--from-scores"])
            .arg(&m8_gz)
            .args(["--no-header", "--score-col", "11", "--top-k", "100", "-o"])
            .arg(&ict)
            .arg("-q"),
    );
    let tf = TreeFile::load(&ict).unwrap();
    assert_eq!(tf.names, vec!["p1", "p2", "p3", "p4", "p5"]);
    // Floor must NOT be poisoned by -2147483648!
    assert!(tf.floor >= 0.0, "floor poisoned by sentinel: {}", tf.floor);

    let out = stdout(&run_ok(
        icarus().arg("rerank").arg(&m8_gz).arg(&ict).args([
            "--no-header",
            "--score-col",
            "11",
            "--in-tree",
            "-q",
        ]),
    ));
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 7);
    for l in &lines {
        assert_eq!(l.split('\t').count(), 13, "expected 12 + 1 columns: {l}");
    }
    // The sentinel row (p4 -> p1, -2147483648) must get NA as its tree score
    let p4_sentinel = lines
        .iter()
        .find(|l| l.starts_with("p4\tp1\t"))
        .expect("p4->p1 row present");
    assert!(p4_sentinel.ends_with("\tNA"), "{p4_sentinel}");
}

#[test]
fn rerank_matches_icarus_search_tree_column_on_icdb_tree_without_needing_icdb() {
    let d = tempfile::tempdir().unwrap();
    let db = d.path().join("t.icdb");
    let ict = d.path().join("t.ict");
    run_ok(
        icarus()
            .arg("createdb")
            .arg(data(""))
            .arg(&db)
            .args(["-t", "2", "-q"]),
    );
    run_ok(icarus().arg("cluster").arg(&db).args(["-t", "2", "-q"]));

    // 1. External single-query search with tree vs --no-tree + `icarus rerank`
    let with_tree = d.path().join("ext_with.tsv");
    let no_tree = d.path().join("ext_no.tsv");
    run_ok(
        icarus()
            .arg("search")
            .arg(data("d1nls__.pdb"))
            .arg(&db)
            .arg("-o")
            .arg(&with_tree)
            .args(["--exhaustive", "-t", "2", "-q"]),
    );
    run_ok(
        icarus()
            .arg("search")
            .arg(data("d1nls__.pdb"))
            .arg(&db)
            .arg("-o")
            .arg(&no_tree)
            .args(["--exhaustive", "--no-tree", "-t", "2", "-q"]),
    );

    // 2. Same-DB search with tree vs --no-tree + `icarus rerank --in-tree`
    let same_with = d.path().join("same_with.tsv");
    let same_no = d.path().join("same_no.tsv");
    run_ok(
        icarus()
            .arg("search")
            .arg(&db)
            .arg(&db)
            .arg("-o")
            .arg(&same_with)
            .args(["--exhaustive", "-t", "2", "-q"]),
    );
    run_ok(
        icarus()
            .arg("search")
            .arg(&db)
            .arg(&db)
            .arg("-o")
            .arg(&same_no)
            .args(["--exhaustive", "--no-tree", "-t", "2", "-q"]),
    );

    // Delete the .icdb completely to prove `icarus rerank` does NOT need `.icdb`!
    std::fs::remove_file(&db).unwrap();

    for (ref_path, raw_path, extra) in [
        (&with_tree, &no_tree, vec![]),
        (&same_with, &same_no, vec!["--in-tree"]),
    ] {
        let got = stdout(&run_ok(
            icarus()
                .arg("rerank")
                .arg(raw_path)
                .arg(&ict)
                .args(&extra)
                .arg("-q"),
        ));
        let want = std::fs::read_to_string(ref_path).unwrap();
        let wlines: Vec<&str> = want.lines().collect();
        let glines: Vec<&str> = got.lines().collect();
        assert_eq!(glines.len(), wlines.len());
        assert_eq!(glines[0], wlines[0]);
        for (gl, wl) in glines[1..].iter().zip(&wlines[1..]) {
            let gf: Vec<&str> = gl.split('\t').collect();
            let wf: Vec<&str> = wl.split('\t').collect();
            assert_eq!(gf[0], wf[0], "query mismatch");
            assert_eq!(gf[1], wf[1], "target order mismatch");
            let gv: f64 = gf.last().unwrap().parse().unwrap();
            let wv: f64 = wf.last().unwrap().parse().unwrap();
            // `icarus search` formats `tree` to 3 decimals (:.3), `rerank` to 6 (:.6).
            assert!(
                (gv - wv).abs() <= 5.5e-4,
                "tree score mismatch: got {gv} vs want {wv} ({gl} vs {wl})"
            );
        }
    }
}

#[test]
fn rerank_handles_non_contiguous_queries_no_sort_stdin_and_guards() {
    let d = tempfile::tempdir().unwrap();
    let scores = d.path().join("p.tsv");
    let ict = d.path().join("p.ict");
    std::fs::write(
        &scores,
        "query\ttarget\tscore\nA\tB\t10.0\nA\tC\t10.0\nB\tC\t10.0\nD\tE\t10.0\n",
    )
    .unwrap();
    run_ok(
        icarus()
            .args(["cluster", "--from-scores"])
            .arg(&scores)
            .args(["--floor", "0.0", "-o"])
            .arg(&ict)
            .arg("-q"),
    );

    // Interleaved (non-contiguous) queries Q1 and Q2
    let interleaved = "\
query\ttarget\tscore
Q1\tD\t1.0
Q2\tA\t1.0
Q1\tA\t9.0
Q2\tD\t9.0
Q1\tB\t8.0
Q2\tE\t8.0
";
    let contiguous = "\
query\ttarget\tscore
Q1\tD\t1.0
Q1\tA\t9.0
Q1\tB\t8.0
Q2\tA\t1.0
Q2\tD\t9.0
Q2\tE\t8.0
";
    let f_int = d.path().join("int.tsv");
    let f_con = d.path().join("con.tsv");
    std::fs::write(&f_int, interleaved).unwrap();
    std::fs::write(&f_con, contiguous).unwrap();

    let out_int = stdout(&run_ok(
        icarus().arg("rerank").arg(&f_int).arg(&ict).arg("-q"),
    ));
    let out_con = stdout(&run_ok(
        icarus().arg("rerank").arg(&f_con).arg(&ict).arg("-q"),
    ));
    assert_eq!(
        out_int, out_con,
        "non-contiguous grouping must match contiguous"
    );

    // Stdin (`-`) piping produces identical output
    let mut child = icarus()
        .args(["rerank", "-"])
        .arg(&ict)
        .arg("-q")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(interleaved.as_bytes())
        .unwrap();
    let stdin_out = child.wait_with_output().unwrap();
    assert!(stdin_out.status.success(), "{}", stderr(&stdin_out));
    assert_eq!(stdout(&stdin_out), out_con);

    // --no-sort keeps the exact input target order per query
    let out_nosort = stdout(&run_ok(
        icarus()
            .arg("rerank")
            .arg(&f_con)
            .arg(&ict)
            .args(["--no-sort", "-q"]),
    ));
    let targets: Vec<&str> = out_nosort
        .lines()
        .skip(1)
        .map(|l| l.split('\t').nth(1).unwrap())
        .collect();
    assert_eq!(targets, vec!["D", "A", "B", "A", "D", "E"]);

    // Guard: refusing input already having `tree` column
    let has_tree = d.path().join("has_tree.tsv");
    std::fs::write(&has_tree, out_con).unwrap();
    let e = stderr(&run_fail(icarus().arg("rerank").arg(&has_tree).arg(&ict)));
    assert!(e.contains("already has a 'tree' column"), "{e}");

    // Guard: refusing -o equal to input hits file
    let e = stderr(&run_fail(
        icarus()
            .arg("rerank")
            .arg(&f_con)
            .arg(&ict)
            .arg("-o")
            .arg(&f_con)
            .arg("--force"),
    ));
    assert!(e.contains("also the input"), "{e}");
}

#[test]
fn cluster_from_scores_names_restriction_and_cli_conflicts() {
    let d = tempfile::tempdir().unwrap();
    let scores = d.path().join("s.tsv");
    let names = d.path().join("keep.names");
    let ict = d.path().join("sub.ict");

    std::fs::write(
        &scores,
        "query\ttarget\tscore\nX\tY\t12.0\nX\tEXTRA\t20.0\nY\tEXTRA\t20.0\n",
    )
    .unwrap();
    // Explicit order Z, Y, X (Z is isolated -> joins at floor; EXTRA is excluded)
    std::fs::write(&names, "Z\nY\nX\n").unwrap();

    run_ok(
        icarus()
            .args(["cluster", "--from-scores"])
            .arg(&scores)
            .arg("--names")
            .arg(&names)
            .args(["--floor", "-2.0", "-o"])
            .arg(&ict)
            .arg("-q"),
    );
    let tf = TreeFile::load(&ict).unwrap();
    assert_eq!(tf.names, vec!["Z", "Y", "X"]);
    assert_eq!(tf.merges.len(), 2);
    assert!((tf.merges[0].height - 12.0).abs() < 1e-12);
    assert!((tf.merges[1].height - (-2.0)).abs() < 1e-12);

    // Conflicts: positional DB + --from-scores
    let e = stderr(&run_fail(
        icarus()
            .args(["cluster", "dummy.icdb", "--from-scores"])
            .arg(&scores),
    ));
    assert!(e.contains("cannot be used with"), "{e}");

    // Requires: --cov-col without --fam-thresh
    let e = stderr(&run_fail(
        icarus()
            .args(["cluster", "--from-scores"])
            .arg(&scores)
            .args(["--cov-col", "2"]),
    ));
    assert!(e.contains("--fam-thresh"), "{e}");
}
