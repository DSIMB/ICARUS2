//! Alignment of complexes on cases with a known answer: complexes built from
//! the two test chains, moved as a whole or chain by chain.

mod common;

use common::*;
use icarus::geom::Transform;
use icarus::multimer::{align_complexes, Complex, ComplexResult, MultimerParams};
use icarus::prep::PrepParams;
use icarus::structure::{read_complex, Structure};

/// A chain moved as a whole, under another name.
fn moved(s: &Structure, tr: &Transform, chain: &str) -> Structure {
    let mut c = s.clone();
    transform_residues(&mut c, 0, tr);
    c.chain = chain.to_string();
    c
}

fn shift(x: f64, y: f64, z: f64) -> Transform {
    Transform {
        t: [x, y, z],
        ..Transform::identity()
    }
}

/// Three chains: two copies of the first test chain and the second one.
fn trimer() -> Vec<Structure> {
    let (a, b) = (load("d1nls__.pdb"), load("d2bqpa_.pdb"));
    let turn = rotation_about(a.ca[0], [0.0, 0.0, 1.0], 70.0);
    vec![
        moved(&a, &Transform::identity(), "A"),
        moved(&a, &turn.then(&shift(55.0, 5.0, -10.0)), "B"),
        moved(&b, &shift(-20.0, 60.0, 15.0), "C"),
    ]
}

fn complex(name: &str, chains: Vec<Structure>, copies: bool) -> Complex {
    Complex::new(name.to_string(), chains, &PrepParams::default(), copies)
}

fn run_complexes(q: Vec<Structure>, t: Vec<Structure>, copies: bool) -> ComplexResult {
    align_complexes(
        &complex("q", q, copies),
        &complex("t", t, copies),
        &MultimerParams::default(),
    )
}

/// The same complex in another frame, its chains in another order.
fn elsewhere(q: &[Structure]) -> Vec<Structure> {
    let frame =
        rotation_about([3.0, -8.0, 20.0], [0.6, 0.0, 0.8], 115.0).then(&shift(12.0, -30.0, 7.0));
    [2, 1, 0]
        .iter()
        .zip(["X", "Y", "Z"])
        .map(|(&k, name)| moved(&q[k], &frame, name))
        .collect()
}

#[test]
fn a_complex_moved_as_a_whole_is_one_rigid_body() {
    let q = trimer();
    let r = run_complexes(q.clone(), elsewhere(&q), true);
    assert!(r.tm1 > 0.999 && r.tm2 > 0.999, "TM {} {}", r.tm1, r.tm2);
    // the two copies keep their places: the first chain is the last of the other complex
    assert_eq!(r.rigid.map(3), vec![Some(2), Some(1), Some(0)]);
    assert_eq!(r.flex.groups.len(), 1);
    assert_eq!(
        r.rigid.matches.iter().map(|c| c.pairs.len()).sum::<usize>(),
        r.len1
    );
    // one group is the complex as one rigid body: the same score
    assert_eq!(r.tm_flex(), r.tm_rigid());
}

#[test]
fn a_chain_that_turned_is_a_rigid_group_of_its_own() {
    let q = trimer();
    let mut t = elsewhere(&q);
    // the chain of the second fold (first of `t`) turned by 40 degrees about its middle
    let mid = t[0].ca[t[0].len() / 2];
    let turn = rotation_about(mid, [0.0, 1.0, 0.0], 40.0);
    transform_residues(&mut t[0], 0, &turn);
    let r = run_complexes(q, t, true);
    assert_eq!(r.rigid.map(3), vec![Some(2), Some(1), Some(0)]);
    assert!(r.tm_rigid() < 0.9, "rigid TM {}", r.tm_rigid());
    assert_eq!(r.flex.groups.len(), 2, "groups");
    assert!(r.tm_flex() > 0.99, "TM of the groups {}", r.tm_flex());
    // the two copies in the first group, the chain that turned in the second
    for c in &r.flex.matches {
        let want = u16::from(c.q == 2);
        assert!(c.pair_group.iter().all(|&g| g == want), "chain {}", c.q);
    }
    let angle = r.flex.groups[1]
        .rotation_angle_to(&r.flex.groups[0])
        .to_degrees();
    assert!((angle - 40.0).abs() < 1.0, "angle {angle}");
}

#[test]
fn pairs_beyond_d8_are_no_part_of_the_rigid_alignment() {
    // the same complex with its third chain (the second fold) moved 60 A away: as one rigid body
    // the two copies superpose, the third chain's pairs lie beyond d8 and leave the alignment
    // (TM-align's and US-align's rule); the groups bring it back under its own superposition
    let q = trimer();
    let mut t = elsewhere(&q);
    transform_residues(&mut t[0], 0, &shift(60.0, 0.0, 0.0));
    let (qc, tc) = (complex("q", q, true), complex("t", t, true));
    let r = align_complexes(&qc, &tc, &MultimerParams::default());
    let cut2 = icarus::multimer::d8(r.lnorm).powi(2);
    let tr = r.rigid.groups[0];
    for c in &r.rigid.matches {
        for &(i, j) in &c.pairs {
            let d2 = icarus::geom::dist2(&tr.apply(&qc.ca[i as usize]), &tc.ca[j as usize]);
            assert!(d2 <= cut2 + 1e-6, "a pair {:.1} A apart", d2.sqrt());
        }
    }
    assert_eq!(r.paired(&qc, &tc), 2, "{:?}", r.rigid.map(3));
    // what the two copies weigh in the complex, and no more
    let copies = 2.0 * qc.chains[0].len() as f64 / r.len1 as f64;
    assert!(
        r.tm1 <= copies + 1e-6 && r.tm1 > copies - 0.05,
        "tm1 {} copies {copies}",
        r.tm1
    );
    assert!(r.tm_flex() > 0.99, "groups {}", r.tm_flex());
}

#[test]
fn the_movement_of_a_group_is_a_turn_about_an_axis_and_a_slide_along_it() {
    let q = trimer();
    let mut t = elsewhere(&q);
    // the chain of the second fold turned by 40 degrees about an axis through its middle and
    // moved by 6 A along that axis
    let mid = t[0].ca[t[0].len() / 2];
    let axis = [0.6, 0.0, 0.8];
    let screw = rotation_about(mid, axis, 40.0).then(&shift(3.6, 0.0, 4.8));
    transform_residues(&mut t[0], 0, &screw);
    let (a, b) = (complex("q", q, true), complex("t", t, true));
    let r = align_complexes(&a, &b, &MultimerParams::default());
    assert_eq!(r.flex.groups.len(), 2, "groups");
    let m = r.flex.motion(&a, 1, &r.flex.groups[0]);
    assert!((m.turn - 40.0).abs() < 1.0, "turn {}", m.turn);
    assert!((m.along - 6.0).abs() < 0.5, "slide {}", m.along);
    let cos = m.axis[0] * axis[0] + m.axis[1] * axis[1] + m.axis[2] * axis[2];
    assert!(cos > 0.99, "axis {:?}", m.axis);
    // the axis goes through the middle of the chain: the point given is on it
    let d = [
        m.point[0] - mid[0],
        m.point[1] - mid[1],
        m.point[2] - mid[2],
    ];
    let k = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2];
    let off = ((d[0] - k * axis[0]).powi(2)
        + (d[1] - k * axis[1]).powi(2)
        + (d[2] - k * axis[2]).powi(2))
    .sqrt();
    assert!(
        off < 1.5,
        "the axis passes {off} A from the point the chain turned about"
    );
}

#[test]
fn a_permuted_chain_is_counted_in_sequence_order_and_reported_beside() {
    let q = trimer();
    let mut t = elsewhere(&q);
    // the last chain of `t` (the first of `q`) with the same atoms in another order along the
    // chain: its last residues first (a circular permutation, cut after 100 residues)
    let k = 100;
    let c = &mut t[2];
    c.ca.rotate_left(k);
    c.seq.rotate_left(k);
    c.resn.rotate_left(k);
    c.resid.rotate_left(k);
    c.bfac.rotate_left(k);
    c.backbone.rotate_left(k);
    let (len, chain) = (q.iter().map(|c| c.len()).sum::<usize>(), q[0].len());
    let r = run_complexes(q, t, true);
    assert_eq!(r.rigid.map(3), vec![Some(2), Some(1), Some(0)]);
    // in sequence order the chain keeps its longer part only; with its pieces in any order, all
    let in_order = (len - k) as f64 / len as f64;
    assert!(
        (r.tm1 - in_order).abs() < 0.02,
        "in order {} against {in_order}",
        r.tm1
    );
    assert!(
        r.tm1_permuted > 0.99,
        "pieces in any order {}",
        r.tm1_permuted
    );
    let pairs =
        |s: &icarus::multimer::Solution| s.matches.iter().map(|c| c.pairs.len()).sum::<usize>();
    assert!(pairs(&r.rigid) <= len - k + 5 && pairs(&r.permuted) >= len - 5);
    assert!(chain > 2 * k);
    // every chain pair of the rigid solution has its residue pairs in order in both chains
    for c in &r.rigid.matches {
        let mut prs = c.pairs.clone();
        prs.sort_unstable();
        assert!(prs.windows(2).all(|w| w[0].1 < w[1].1), "chain {}", c.q);
    }
}

#[test]
fn copies_of_a_chain_are_aligned_once_for_the_same_result() {
    let q = trimer();
    let t = elsewhere(&q);
    let (once, every) = (
        run_complexes(q.clone(), t.clone(), true),
        run_complexes(q, t, false),
    );
    // two distinct chains in each complex, three chains in each
    assert_eq!((once.aligned, every.aligned), (4, 9));
    assert!((once.tm1 - every.tm1).abs() < 1e-3);
    assert_eq!(once.rigid.map(3), every.rigid.map(3));
}

#[test]
fn a_ring_of_copies_is_given_its_least_turn() {
    // a ring of three copies of one chain about an axis, and a chain of another fold beside it
    let (a, b) = (load("d1nls__.pdb"), load("d2bqpa_.pdb"));
    let n = a.len() as f64;
    let mut centre = [0.0; 3];
    for x in &a.ca {
        for d in 0..3 {
            centre[d] += x[d] / n;
        }
    }
    let (on_axis, axis) = ([centre[0] + 26.0, centre[1], centre[2]], [0.0, 0.0, 1.0]);
    let ring = |turn: f64| -> Vec<Structure> {
        (0..3)
            .map(|k| {
                moved(
                    &a,
                    &rotation_about(on_axis, axis, 120.0 * k as f64 + turn),
                    ["A", "B", "C"][k],
                )
            })
            .collect()
    };
    let beside = moved(&b, &shift(95.0, 10.0, 25.0), "D");
    let mut q = ring(0.0);
    q.push(beside.clone());
    // the same with the ring turned by 12 degrees about its axis against the fourth chain, the
    // chains in another order, the whole in another frame
    let frame =
        rotation_about([3.0, -8.0, 20.0], [0.6, 0.0, 0.8], 115.0).then(&shift(12.0, -30.0, 7.0));
    let mut t = ring(12.0);
    t.push(beside);
    let t: Vec<Structure> = [2, 0, 3, 1]
        .iter()
        .zip(["W", "X", "Y", "Z"])
        .map(|(&k, name)| moved(&t[k], &frame, name))
        .collect();
    let (qc, tc) = (complex("q", q, true), complex("t", t, true));
    let r = align_complexes(&qc, &tc, &MultimerParams::default());
    assert_eq!(r.flex.groups.len(), 2, "groups");
    // the ring fits its partner as well a third of a turn further round (132 degrees, or 108 the
    // other way): the turn reported is the least one
    let m = r.flex.motion(&qc, 1, &r.flex.groups[0]);
    assert!((m.turn - 12.0).abs() < 1.5, "turn {}", m.turn);
    assert!(r.tm_flex() > 0.99, "TM of the groups {}", r.tm_flex());
}

#[test]
fn a_complex_within_a_larger_one() {
    let q = trimer();
    let t = elsewhere(&q);
    // the two copies alone against the three chains
    let r = run_complexes(q[..2].to_vec(), t, true);
    assert!(r.tm1 > 0.999, "by the smaller complex {}", r.tm1);
    assert!(r.tm2 < 0.75, "by the larger complex {}", r.tm2);
    assert_eq!(r.rigid.map(2), vec![Some(2), Some(1)]);
}

fn pdb_lines(chain: char, first: usize, x0: f64) -> String {
    (0..12)
        .map(|k| {
            format!(
                "ATOM  {:>5}  CA  ALA {}{:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           C\n",
                first + k,
                chain,
                k + 1,
                x0 + 3.8 * k as f64,
                0.0,
                0.0
            )
        })
        .collect()
}

#[test]
fn complexes_of_chains_too_short_to_pair_give_a_record() {
    // two residues a chain: nothing is aligned, the record says so (no failure)
    let dir = tempfile::tempdir().unwrap();
    let tiny = |name: &str| {
        let text: String = ['A', 'B']
            .iter()
            .enumerate()
            .map(|(c, &id)| {
                (0..2)
                    .map(|k| {
                        format!(
                            "ATOM  {:>5}  CA  ALA {}{:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           C\n",
                            c * 2 + k + 1,
                            id,
                            k + 1,
                            3.8 * k as f64,
                            10.0 * c as f64,
                            0.0
                        )
                    })
                    .collect::<String>()
            })
            .collect();
        let p = dir.path().join(name);
        std::fs::write(&p, text + "END\n").unwrap();
        p
    };
    let (a, b) = (tiny("a.pdb"), tiny("b.pdb"));
    let o = run_ok(icarus().args(["multimer", "--tsv"]).arg(&a).arg(&b));
    assert_eq!(stdout(&o).lines().count(), 2, "{}", stdout(&o));
}

#[test]
fn the_reader_takes_every_chain_and_every_model_when_asked() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unit.pdb1");
    let model = |shift: f64| {
        format!(
            "{}TER\n{}TER\nHETATM  900  O   HOH A 900       0.000   0.000   0.000  1.00 20.00           O\n",
            pdb_lines('A', 1, shift),
            pdb_lines('B', 13, shift + 100.0)
        )
    };
    let text = format!(
        "MODEL        1\n{}ENDMDL\nMODEL        2\n{}ENDMDL\nEND\n",
        model(0.0),
        model(500.0)
    );
    std::fs::write(&path, text).unwrap();
    let names = |all: bool| -> Vec<String> {
        read_complex(&path, all, false)
            .unwrap()
            .iter()
            .map(|s| format!("{}:{}", s.chain, s.len()))
            .collect()
    };
    assert_eq!(names(false), ["A:12", "B:12"]);
    assert_eq!(names(true), ["A:12", "B:12", "A-2:12", "B-2:12"]);
}

/// The ATOM records of a test chain as chain `id`, moved by `dx` along x.
fn chain_records(file: &str, id: char, dx: f64) -> String {
    std::fs::read_to_string(data(file))
        .unwrap()
        .lines()
        .filter(|l| l.starts_with("ATOM"))
        .map(|l| {
            let x: f64 = l[30..38].trim().parse().unwrap();
            format!(
                "{}{}{}{:>8.3}{}\n",
                &l[..21],
                id,
                &l[22..30],
                x + dx,
                &l[38..]
            )
        })
        .collect::<String>()
        + "TER\n"
}

#[test]
fn the_command_writes_the_moved_complex_and_the_alignments() {
    let dir = tempfile::tempdir().unwrap();
    let complex = |name: &str, dx: f64| {
        let path = dir.path().join(name);
        let text =
            chain_records("d1nls__.pdb", 'A', dx) + &chain_records("d2bqpa_.pdb", 'B', dx + 70.0);
        std::fs::write(&path, text + "END\n").unwrap();
        path
    };
    let (q, t) = (complex("q.pdb", 0.0), complex("t.pdb", 25.0));
    let (moved, doc) = (dir.path().join("moved.pdb"), dir.path().join("aln.json"));
    run_ok(
        icarus()
            .args(["multimer", "--quiet", "--out-pdb"])
            .arg(&moved)
            .arg("--json")
            .arg(&doc)
            .arg(&q)
            .arg(&t),
    );
    // the same complex 25 A further: every atom of the moved model is where the target has it
    let xs = |p: &std::path::Path| -> Vec<f64> {
        std::fs::read_to_string(p)
            .unwrap()
            .lines()
            .filter(|l| l.starts_with("ATOM"))
            .map(|l| l[30..38].trim().parse().unwrap())
            .collect()
    };
    let (got, want) = (xs(&moved), xs(&t));
    assert_eq!(got.len(), want.len());
    assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 0.01));
    assert!(std::fs::read_to_string(&moved)
        .unwrap()
        .contains("      G1  "));
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&doc).unwrap()).unwrap();
    assert!(v["tm1"].as_f64().unwrap() > 0.999);
    assert_eq!(v["rigid"]["chain_pairs"].as_array().unwrap().len(), 2);
    assert_eq!(v["rigid"]["chain_pairs"][0]["pairs"][0][2], 1);

    // a list of pairs: one row and one alignment a pair
    let list = dir.path().join("pairs.tsv");
    std::fs::write(&list, "q\tt\nt\tq\n").unwrap();
    let (rows, alns) = (dir.path().join("rows.tsv"), dir.path().join("alns.jsonl"));
    run_ok(
        icarus()
            .args(["multimer", "--quiet", "--ext", ".pdb", "--pairs"])
            .arg(&list)
            .arg("--dir")
            .arg(dir.path())
            .arg("-o")
            .arg(&rows)
            .arg("--alignments")
            .arg(&alns),
    );
    assert_eq!(std::fs::read_to_string(&rows).unwrap().lines().count(), 3);
    let lines = std::fs::read_to_string(&alns).unwrap();
    assert_eq!(lines.lines().count(), 2);
    for l in lines.lines() {
        let v: serde_json::Value = serde_json::from_str(l).unwrap();
        assert_eq!(v["flex"]["groups"].as_array().unwrap().len(), 1);
    }
}

/// Four complexes in a folder: `same` (the query's chains, 25 A further), `query` itself, `first`
/// (the first chain of the query twice, arranged otherwise) and `second` (its second chain twice).
fn four_complexes(dir: &std::path::Path) -> std::path::PathBuf {
    let folder = dir.join("complexes");
    std::fs::create_dir(&folder).unwrap();
    let write = |name: &str, chains: [(&str, f64); 2]| {
        let text: String = chains
            .iter()
            .zip(['A', 'B'])
            .map(|(&(file, dx), id)| chain_records(file, id, dx))
            .collect();
        std::fs::write(folder.join(name), text + "END\n").unwrap();
    };
    write("query.pdb", [("d1nls__.pdb", 0.0), ("d2bqpa_.pdb", 70.0)]);
    write("same.pdb", [("d1nls__.pdb", 25.0), ("d2bqpa_.pdb", 95.0)]);
    write("first.pdb", [("d1nls__.pdb", 0.0), ("d1nls__.pdb", -55.0)]);
    write("second.pdb", [("d2bqpa_.pdb", 0.0), ("d2bqpa_.pdb", 48.0)]);
    folder
}

/// The rows of a search: (target, tm1, tm2), in the order they are written.
fn hits(tsv: &str) -> Vec<(String, f64, f64)> {
    let mut lines = tsv.lines();
    let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let at = |name: &str| header.iter().position(|h| *h == name).unwrap();
    lines
        .map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            (
                c[at("target")].to_string(),
                c[at("tm1")].parse().unwrap(),
                c[at("tm2")].parse().unwrap(),
            )
        })
        .collect()
}

#[test]
fn a_database_of_complexes_is_searched() {
    let dir = tempfile::tempdir().unwrap();
    let folder = four_complexes(dir.path());
    let db = dir.path().join("four.icdb");
    run_ok(
        icarus()
            .args(["createdb", "--quiet", "--complexes"])
            .arg(&folder)
            .arg(&db),
    );
    // F37: a table without its database (a createdb stopped between the two) is not an output: the same command
    // replaces it without --force, and gives the same database
    let made = std::fs::read(&db).unwrap();
    let table_bytes = std::fs::read(dir.path().join("four.icm")).unwrap();
    std::fs::remove_file(&db).unwrap();
    run_ok(
        icarus()
            .args(["createdb", "--quiet", "--complexes"])
            .arg(&folder)
            .arg(&db),
    );
    assert_eq!(std::fs::read(&db).unwrap(), made);
    assert_eq!(
        std::fs::read(dir.path().join("four.icm")).unwrap(),
        table_bytes
    );
    // (the database there: --force is still needed)
    let e = icarus()
        .args(["createdb", "--quiet", "--complexes"])
        .arg(&folder)
        .arg(&db)
        .output()
        .unwrap();
    assert!(!e.status.success() && String::from_utf8_lossy(&e.stderr).contains("--force"));
    // the table of the complexes: four, two chains each; the second chain of `first` and of
    // `second` is a copy of the first
    let table: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.path().join("four.icm")).unwrap())
            .unwrap();
    let list = table["complexes"].as_array().unwrap();
    assert_eq!(list.len(), 4);
    for c in list {
        let copies = c["copy_of"].as_array().unwrap();
        let name = c["name"].as_str().unwrap();
        let want = if name == "first" || name == "second" {
            [0, 0]
        } else {
            [0, 1]
        };
        assert_eq!(
            [copies[0].as_u64().unwrap(), copies[1].as_u64().unwrap()],
            want,
            "{name}"
        );
    }
    let query = folder.join("query.pdb");
    let search = |extra: &[&str]| -> Vec<(String, f64, f64)> {
        let o = run_ok(
            icarus()
                .args(["multimer", "--quiet"])
                .args(extra)
                .arg(&query)
                .arg(&db),
        );
        hits(&stdout(&o))
    };
    // every complex aligned and reported: the query and its copy first (which of the two is a
    // matter of their names), then the two complexes that hold one of its chains
    let all = search(&["--min-tm", "0"]);
    assert_eq!(all.len(), 4, "{all:?}");
    assert_eq!(
        [all[0].0.as_str(), all[1].0.as_str()],
        ["query", "same"],
        "{all:?}"
    );
    assert!(all[0].1 > 0.999 && all[1].1 > 0.999, "{all:?}");
    assert!(
        all[2].1 < 0.75 && all[3].1 < 0.75 && all[2].1 >= all[3].1,
        "{all:?}"
    );
    // a threshold keeps the complexes that are the query: `first` and `second` hold one of its
    // two chains (a TM-score of about a half by either complex)
    let close = search(&["--min-tm", "0.9"]);
    assert_eq!(
        close.iter().map(|h| h.0.as_str()).collect::<Vec<_>>(),
        ["query", "same"]
    );
    assert!(all[2].1.max(all[2].2) < 0.9 && all[3].1.max(all[3].2) < 0.9);
    // the candidates are taken best first: ending the query at the first candidate that is no
    // hit loses nothing here (the two hits are the two best candidates)
    let ended = search(&["--min-tm", "0.9", "--end-after", "1"]);
    assert_eq!(
        ended.iter().map(|h| h.0.as_str()).collect::<Vec<_>>(),
        ["query", "same"]
    );
    // without the prefilter, the same hits with the same scores
    let exhaustive = search(&["--exhaustive", "--min-tm", "0"]);
    assert_eq!(exhaustive.len(), 4);
    for (a, b) in all.iter().zip(&exhaustive) {
        assert_eq!(a.0, b.0);
        assert!(
            (a.1 - b.1).abs() < 1e-4 && (a.2 - b.2).abs() < 1e-4,
            "{a:?} {b:?}"
        );
    }
    // a database of queries: every complex of it is searched, the queries in the order of the
    // database; the rows do not depend on how the work is shared between threads (with one
    // thread the queries run side by side, with eight one after the other)
    let all_queries = |threads: &str| -> Vec<(String, String)> {
        let o = run_ok(
            icarus()
                .args(["multimer", "--quiet", "--min-tm", "0.9", "-t", threads])
                .arg(&db)
                .arg(&db),
        );
        let out = stdout(&o);
        out.lines()
            .skip(1)
            .map(|l| {
                let c: Vec<&str> = l.split('\t').collect();
                (c[0].to_string(), c[1].to_string())
            })
            .collect()
    };
    let rows = all_queries("1");
    let want = [
        ("first", "first"),
        ("query", "query"),
        ("query", "same"),
        ("same", "same"),
        ("same", "query"),
        ("second", "second"),
    ];
    assert_eq!(
        rows.iter()
            .map(|(q, t)| (q.as_str(), t.as_str()))
            .collect::<Vec<_>>(),
        want
    );
    assert_eq!(rows, all_queries("8"));
    // a pair of complexes is not a search: its options are refused with a database
    let o = run_fail(
        icarus()
            .args(["multimer", "--quiet", "--tsv"])
            .arg(&query)
            .arg(&db),
    );
    assert!(
        stderr(&o).contains("--tsv is for a pair of complexes"),
        "{}",
        stderr(&o)
    );
}

#[test]
fn a_folder_of_complexes_is_searched_as_its_database() {
    let dir = tempfile::tempdir().unwrap();
    let folder = four_complexes(dir.path());
    let o = run_ok(
        icarus()
            .env("ICARUS_CACHE", dir.path().join("cache"))
            .args(["multimer", "--quiet", "--min-tm", "0.9"])
            .arg(folder.join("query.pdb"))
            .arg(&folder),
    );
    let got = hits(&stdout(&o));
    assert_eq!(
        got.iter().map(|h| h.0.as_str()).collect::<Vec<_>>(),
        ["query", "same"]
    );
    // the database of the folder is kept, with its table and its index
    let kept: Vec<String> = std::fs::read_dir(dir.path().join("cache").join("folders"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    for ext in [".icdb", ".icm", ".icx"] {
        assert!(kept.iter().any(|n| n.ends_with(ext)), "{ext} in {kept:?}");
    }
}

#[test]
fn a_query_of_several_chains_finds_assemblies_not_single_chains() {
    let dir = tempfile::tempdir().unwrap();
    let folder = four_complexes(dir.path());
    // a complex of one chain: the first chain of the query, alone
    std::fs::write(
        folder.join("alone.pdb"),
        chain_records("d1nls__.pdb", 'A', 0.0) + "END\n",
    )
    .unwrap();
    let db = dir.path().join("five.icdb");
    run_ok(
        icarus()
            .args(["createdb", "--quiet", "--complexes"])
            .arg(&folder)
            .arg(&db),
    );
    let search = |query: &str, extra: &[&str]| -> Vec<String> {
        let o = run_ok(
            icarus()
                .args(["multimer", "--quiet", "--min-tm", "0.9"])
                .args(extra)
                .arg(folder.join(query))
                .arg(&db),
        );
        hits(&stdout(&o)).into_iter().map(|h| h.0).collect()
    };
    // by the smaller complex the chain alone scores 1 against the query; it pairs one chain of
    // two: no hit by default, a hit with --min-chains 1
    assert_eq!(search("query.pdb", &[]), ["query", "same"]);
    let one = search("query.pdb", &["--min-chains", "1"]);
    assert_eq!(one.len(), 3, "{one:?}");
    assert!(one.iter().any(|t| t == "alone"), "{one:?}");
    // without the prefilter, the same; and no end of the query there (the complexes come in the
    // order of the database, `first` before the query: a miss)
    assert_eq!(search("query.pdb", &["--exhaustive"]), ["query", "same"]);
    assert_eq!(
        search("query.pdb", &["--exhaustive", "--end-after", "1"]),
        ["query", "same"]
    );
    // a query of one chain finds the complexes that hold its chain, itself among them
    let single = search("alone.pdb", &[]);
    assert!(single.iter().any(|t| t == "alone"), "{single:?}");
    assert!(single.iter().any(|t| t == "query"), "{single:?}");
}

#[test]
fn the_command_prints_a_record() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unit.pdb1");
    std::fs::write(
        &path,
        format!(
            "{}TER\n{}TER\nEND\n",
            pdb_lines('A', 1, 0.0),
            pdb_lines('B', 13, 100.0)
        ),
    )
    .unwrap();
    let o = run_ok(icarus().args(["multimer", "--tsv"]).arg(&path).arg(&path));
    let out = stdout(&o);
    let mut lines = out.lines();
    let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let row: Vec<&str> = lines.next().unwrap().split('\t').collect();
    assert_eq!(header.len(), row.len());
    let col = |name: &str| row[header.iter().position(|h| *h == name).unwrap()];
    assert_eq!(
        (col("chains1"), col("chains2"), col("len1")),
        ("2", "2", "24")
    );
    assert_eq!(col("chains_similar"), "2");
    assert!(col("min_chain_tm").parse::<f64>().unwrap() >= 0.99);
    assert!(col("max_chain_rmsd").parse::<f64>().unwrap() <= 0.1);
    assert!(col("chain_evidence").contains("A:A="));

    // Distinct sequences + JSON fields + --out-rigid-pdb with ligand preservation
    let lig_path = dir.path().join("with_lig.pdb1");
    let mut txt = std::fs::read_to_string(&path).unwrap();
    txt = txt.replace(
        "END\n",
        "HETATM   99 ZN    ZN A 200       2.000   1.000   0.000  1.00 10.00          ZN\nEND\n",
    );
    std::fs::write(&lig_path, &txt).unwrap();
    let rig_out = dir.path().join("rigid.pdb");
    let json_out = dir.path().join("out.json");
    run_ok(
        icarus()
            .args(["multimer", "-q", "--json"])
            .arg(&json_out)
            .arg("--out-rigid-pdb")
            .arg(&rig_out)
            .arg(&lig_path)
            .arg(&lig_path),
    );
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(v["complex1"]["distinct_sequences"], 1);
    assert_eq!(v["chains_similar"], 2);
    assert!(v["rigid"]["groups"][0]["rmsd"].as_f64().is_some());
    assert!(v["rigid"]["chain_pairs"][0]["similar"].as_bool() == Some(true));
    let rig_pdb = std::fs::read_to_string(&rig_out).unwrap();
    assert!(rig_pdb.contains("HETATM") && rig_pdb.contains("ZN"));
}
