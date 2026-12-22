//! Multiple flexible alignment (`icarus msa`).

mod common;

use std::borrow::Cow;

use common::*;
use icarus::align::{AlignParams, Mode};
use icarus::mc::{self, McParams};
use icarus::mc_large::{self, Inputs, Outputs};
use icarus::msa::{self, CenterChoice, Msa, MsaOptions};
use icarus::prep::Prepared;
use icarus::structure::Structure;

/// `s` without residues `from..to`.
fn without(s: &Structure, from: usize, to: usize) -> Structure {
    let mut t = s.clone();
    let keep: Vec<usize> = (0..s.len()).filter(|&i| i < from || i >= to).collect();
    t.seq = keep.iter().map(|&i| s.seq[i]).collect();
    t.resn = keep.iter().map(|&i| s.resn[i]).collect();
    t.ca = keep.iter().map(|&i| s.ca[i]).collect();
    t.resid = keep.iter().map(|&i| s.resid[i]).collect();
    t.bfac = keep.iter().map(|&i| s.bfac[i]).collect();
    t.backbone = keep.iter().map(|&i| s.backbone[i]).collect();
    t.atoms.clear();
    t
}

fn named(mut s: Structure, name: &str) -> Structure {
    s.name = name.to_string();
    s
}

/// ConA, ConA turned at a hinge, ConA without residues 60..72, pea lectin
/// (a circular permutation of ConA).
fn family() -> Vec<Prepared> {
    let cona = load("d1nls__.pdb");
    vec![
        prep(named(cona.clone(), "cona")),
        prep(named(hinged(&cona), "cona_hinge")),
        prep(named(without(&cona, 60, 72), "cona_del")),
        prep(named(load("d2bqpa_.pdb"), "pea")),
    ]
}

fn build(inputs: &[Prepared], center: usize, o: &MsaOptions) -> Msa {
    let q = msa::member_params(&AlignParams::default());
    let results = msa::align_members(inputs, center, &q, &|| {});
    msa::build(inputs, center, Mode::Global, results, o)
}

/// Every residue of every row is in exactly one column; cells are sorted by
/// row, one per row.
fn check_cells(m: &Msa, inputs: &[Prepared]) {
    for (k, r) in m.rows.iter().enumerate() {
        let mut seen = vec![0usize; inputs[r.input].len()];
        for c in &m.columns {
            if let Some(i) = c.residue(k) {
                seen[i] += 1;
            }
        }
        assert!(seen.iter().all(|&x| x == 1), "row {k}: {seen:?}");
    }
    for c in &m.columns {
        assert!(c.cells.windows(2).all(|w| w[0].0 < w[1].0), "{c:?}");
    }
}

#[test]
fn members_follow_the_center_and_keep_every_residue() {
    let inputs = family();
    let m = build(
        &inputs,
        0,
        &MsaOptions {
            merge_dist: 0.0,
            ..MsaOptions::default()
        },
    );
    assert_eq!(m.rows.len(), 4);
    assert_eq!(m.rows[0].input, 0);
    check_cells(&m, &inputs);
    // the hinged copy: two bodies, residues back on themselves
    let hinge = &m.rows[1];
    let same = hinge
        .matched
        .iter()
        .enumerate()
        .filter(|(j, x)| **x == Some(*j))
        .count();
    assert!(same * 10 >= 9 * inputs[0].len(), "{same}");
    assert!(m.summaries[0].bodies.len() >= 2);
    // the copy without a loop: residues paired to their own numbers
    let del = &m.rows[2];
    let s = &inputs[2].s;
    let own = del
        .matched
        .iter()
        .enumerate()
        .filter(|(j, x)| x.is_some_and(|i| s.resid[i] == inputs[0].s.resid[*j]))
        .count();
    assert!(own * 10 >= 9 * s.len(), "{own}");
    // the circular permutation is aligned in two pieces
    assert!(m.summaries[2].bodies.len() >= 2);
    assert!(
        m.scores.lddt > 0.5 && m.scores.lddt <= 1.0,
        "{:?}",
        m.scores
    );
    assert!(m.scores.pair_tm > 0.5, "{:?}", m.scores);
    assert!(m.scores.core > inputs[0].len() / 2, "{:?}", m.scores);
    // A3M: the center in upper case over its own residues
    let a3m = m.a3m(0, &inputs[0].s.seq);
    assert_eq!(a3m, String::from_utf8_lossy(&inputs[0].s.seq));
}

#[test]
fn insertions_of_members_merge_when_close() {
    let inputs = family();
    // center: the copy without the loop; ConA and its hinged copy both carry
    // the loop as an insertion at the same place
    let apart = build(
        &inputs,
        2,
        &MsaOptions {
            merge_dist: 0.0,
            ..MsaOptions::default()
        },
    );
    let merged = build(
        &inputs,
        2,
        &MsaOptions {
            merge_dist: 6.0,
            ..MsaOptions::default()
        },
    );
    check_cells(&apart, &inputs);
    check_cells(&merged, &inputs);
    let shared = |m: &Msa| {
        m.columns
            .iter()
            .filter(|c| c.center.is_none() && c.cells.len() > 1)
            .count()
    };
    assert_eq!(shared(&apart), 0);
    assert!(shared(&merged) >= 10, "{}", shared(&merged));
    assert!(merged.columns.len() < apart.columns.len());
    assert!(merged.scores.lddt > apart.scores.lddt);
}

#[test]
fn medoid_scores_every_sampled_structure() {
    let inputs = family();
    let mut p = AlignParams::default().one_direction();
    p.mode = Mode::Global;
    let (c, choice) = msa::medoid(&inputs, &p, &|| {});
    let CenterChoice::Medoid { score, pairs, .. } = choice else {
        panic!("medoid")
    };
    assert_eq!(pairs, 6);
    assert!(score.iter().all(|x| x.is_some()));
    let best = score[c].unwrap();
    assert!(score.iter().all(|x| x.unwrap() <= best));
}

struct InMemory(Vec<Prepared>);

impl Inputs for InMemory {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn sequence(&self, k: usize) -> anyhow::Result<(String, Vec<u8>)> {
        Ok((self.0[k].s.name.clone(), self.0[k].s.seq.clone()))
    }
    fn prepared(&self, k: usize) -> anyhow::Result<Cow<'_, Prepared>> {
        Ok(Cow::Borrowed(&self.0[k]))
    }
}

/// The significance of every member is the same held in memory (`m`) and in
/// chunks (`big`, whose members' table is `tsv`): P-value, upper limit,
/// alignments counted, what the smallest is with, and the name printed.
fn same_significance(m: &Msa, inputs: &[Prepared], big: &mc_large::Large, tsv: &str) {
    let rows = member_columns(tsv);
    assert_eq!(rows.len(), m.members.len());
    for (k, g) in m.members.iter().enumerate() {
        assert_eq!(&big.members[k].sig, g, "member {k}");
        let name = icarus::formats::msa::closest_name(m, inputs, k + 1);
        assert_eq!(rows[k]["closest"], name, "member {k}");
        assert_eq!(rows[k]["evalue_by"], g.by.name(), "member {k}");
        assert_eq!(rows[k]["evalue_tests"], g.tests.to_string(), "member {k}");
        assert_eq!(rows[k]["evalue_basis"], g.basis.name(), "member {k}");
    }
}

/// With several consensus models: no member is judged by a model that holds
/// it (one it is a seed of), the model named is the one of its smallest
/// P-value, and every alignment that could be the smallest is counted.
fn check_models_of_the_significance(m: &Msa, inputs: &[Prepared], choice: &CenterChoice) {
    let CenterChoice::Model { seeds, models, .. } = choice else {
        panic!("no model");
    };
    let n = m.members.len();
    // the seeds of each model
    let mut of: Vec<&[usize]> = Vec::new();
    let mut at = 0;
    for &k in models {
        of.push(&seeds[at..at + k]);
        at += k;
    }
    for (k, g) in m.members.iter().enumerate() {
        match g.closest {
            msa::Closest::Structure(j) => {
                assert_eq!(g.by, msa::SigBy::Pairs, "member {k}");
                assert!(j != k && j < n, "member {k}: closest {j}");
            }
            msa::Closest::Model(j) => {
                assert_eq!(g.by, msa::SigBy::Model, "member {k}");
                assert!(j < of.len(), "member {k}: model {j}");
                assert!(!of[j].contains(&k), "member {k} is a seed of model {j}");
                let name = icarus::formats::msa::closest_name(m, inputs, k + 1);
                assert_eq!(name, m.targets[j].s.name, "member {k}");
            }
            msa::Closest::Nothing => panic!("member {k}: no alignment"),
        }
        // a structure that is no seed is aligned to the first model at least
        let seed = of.iter().any(|x| x.contains(&k));
        assert!(seed || g.tests >= 1, "member {k}");
        assert!(g.ln_p <= 0.0 && g.ln_upper >= g.ln_p && g.ln_upper <= 0.0);
    }
}

/// The alignment of many structures (`mc_large`: structures read on demand,
/// rows reduced to text) is the alignment held in memory with its insertions
/// stacked: same rows, same columns, same scores.
#[test]
fn large_alignment_is_the_stacked_alignment_held_in_memory() {
    let p = AlignParams::default();
    let mcp = McParams {
        seeds: 3,
        all_seeds: 0,
        founders: 0,
        ..McParams::default()
    };
    let o = MsaOptions {
        full_rows: 0,
        ..MsaOptions::default()
    };
    let mut inputs = family();
    let n = inputs.len();
    let src = InMemory(inputs.clone());
    let (m, _) = mc::align(&mut inputs, &p, &mcp, &o, &|| {});

    let (mut a3m, mut tsv) = (Vec::new(), Vec::new());
    let spec = icarus::columns::OutputSpec::new(
        icarus::columns::FormatMode::Tsv,
        Some("query,target,tm_flex"),
    )
    .unwrap();
    let sc = mc_large::scan(&src, &|| {}).unwrap();
    let big = mc_large::align(
        &src,
        sc,
        &p,
        &mcp,
        &o,
        Outputs {
            a3m: Some(&mut a3m),
            members: Some((&mut tsv, &spec)),
            keep_rows: true,
        },
        &|| {},
    )
    .unwrap();

    assert_eq!(big.members.len(), n);
    assert_eq!(big.model, "consensus");
    let a3m = String::from_utf8(a3m).unwrap();
    let rows: Vec<&str> = a3m.lines().collect();
    assert_eq!(rows.len(), 2 * n);
    assert_eq!(std::str::from_utf8(&tsv).unwrap().lines().count(), n + 1);
    for k in 0..n {
        let seq = &inputs[k].s.seq;
        assert_eq!(rows[2 * k], format!(">{}", inputs[k].s.name));
        assert_eq!(rows[2 * k + 1], m.a3m(k + 1, seq), "row {k}");
        assert_eq!(
            String::from_utf8(big.text(k).unwrap()).unwrap(),
            m.text(k + 1, seq),
            "row {k}"
        );
        let s = &m.summaries[k];
        assert_eq!(big.members[k].tm_flex, s.scores.tm_flex);
        assert_eq!(big.members[k].ln_evalue, s.scores.ln_evalue());
    }
    same_significance(&m, &inputs, &big, &String::from_utf8(tsv).unwrap());
    assert_eq!(big.scores.columns, m.scores.columns);
    assert_eq!(big.scores.match_columns, m.scores.match_columns);
    assert_eq!(big.scores.core, m.scores.core);
    assert!(big.scores.sampled.is_none());
    assert!(
        (big.scores.lddt - m.scores.lddt).abs() < 1e-9,
        "{:?}",
        big.scores
    );
    assert!((big.scores.pair_tm - m.scores.pair_tm).abs() < 1e-9);
    assert!(big.scores.lddt > 0.5);
}

fn msa_cmd(out: &std::path::Path) -> std::process::Command {
    let mut c = icarus();
    c.arg("msa")
        .arg(data("d1nls__.pdb"))
        .arg(data("d2bqpa_.pdb"))
        .arg("-o")
        .arg(out)
        .args(["-t", "2"]);
    c
}

#[test]
fn msa_writes_the_default_files() {
    let d = tempfile::tempdir().unwrap();
    let out = d.path().join("m");
    let o = run_ok(&mut msa_cmd(&out));
    assert!(stdout(&o).contains("MSA-LDDT"));
    for f in ["report.txt", "fasta", "a3m", "pdb", "pml", "json"] {
        assert!(out.join(format!("msa.{f}")).exists(), "{f}");
    }
    let fasta = std::fs::read_to_string(out.join("msa.fasta")).unwrap();
    let rows: Vec<String> = fasta
        .split('>')
        .skip(1)
        .map(|r| r.lines().skip(1).collect::<String>())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].len(), rows[1].len());
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("msa.json")).unwrap()).unwrap();
    assert_eq!(v["schema"], "icarus-msa/1");
    assert_eq!(v["rows"].as_array().unwrap().len(), 2);
    assert!(v["rows"][1]["pairwise"]["scores"]["evalue"].is_number());
    let pdb = std::fs::read_to_string(out.join("msa.pdb")).unwrap();
    assert_eq!(pdb.matches("\nMODEL ").count(), 2);
    let pml = std::fs::read_to_string(out.join("msa.pml")).unwrap();
    assert!(
        pml.contains("create d1nls__, icarus_msa, ")
            || pml.contains("create d2bqpa_, icarus_msa, ")
    );
    // PyMOL splits every line at ';', comments included
    assert!(!pml.contains(';'), "a ';' in msa.pml");
}

#[test]
fn msa_center_formats_and_errors() {
    let d = tempfile::tempdir().unwrap();
    let out = d.path().join("m");
    run_ok(msa_cmd(&out).args([
        "--center",
        "d2bqpa_",
        "--formats",
        "members,sto,clustal,cxc",
        "-q",
    ]));
    let tsv = std::fs::read_to_string(out.join("msa.members.tsv")).unwrap();
    let lines: Vec<&str> = tsv.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].starts_with("query\ttarget"));
    assert!(lines[1].starts_with("d1nls__\td2bqpa_\t"));
    let sto = std::fs::read_to_string(out.join("msa.sto")).unwrap();
    assert!(sto.contains("#=GR d1nls__ body") && sto.contains("#=GC core"));
    assert!(out.join("msa.pdb").exists(), "cxc brings the PDB it opens");
    // existing outputs are refused
    let e = stderr(&run_fail(msa_cmd(&out).args(["--formats", "members"])));
    assert!(e.contains("exist"), "{e}");
    let e = stderr(&run_fail(
        msa_cmd(&d.path().join("x")).args(["--center", "nope"]),
    ));
    assert!(e.contains("--center nope"), "{e}");
    let e = stderr(&run_fail(
        icarus()
            .arg("msa")
            .arg(data("d1nls__.pdb"))
            .arg("-o")
            .arg(d.path().join("y")),
    ));
    assert!(e.contains("at least 2 structures"), "{e}");
}

/// Without --method: the consensus method, and the star alignment where only it
/// applies (a center is given, or a mode in which mc is not validated).
#[test]
fn msa_default_method_is_mc_and_star_where_only_it_applies() {
    let d = tempfile::tempdir().unwrap();
    let run = |dir: &str, extra: &[&str]| {
        let out = d.path().join(dir);
        let o = run_ok(msa_cmd(&out).args(["--formats", "json"]).args(extra));
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("msa.json")).unwrap()).unwrap();
        (
            v["center"]["chosen"].as_str().unwrap().to_string(),
            stderr(&o),
        )
    };
    // (two structures: mc gives their re-aligned pairwise alignment)
    let (chosen, e) = run("default", &[]);
    assert_eq!(chosen, "pair");
    assert!(!e.contains("method star"), "{e}");
    assert_eq!(run("mc", &["--method", "consensus"]).0, "pair");
    assert_eq!(run("star", &["--method", "star"]).0, "medoid");
    let (chosen, e) = run("center", &["--center", "d1nls__"]);
    assert_eq!(chosen, "given");
    assert!(e.contains("method star (--center is given)"), "{e}");
    let (chosen, e) = run("local", &["--mode", "local"]);
    assert_eq!(chosen, "medoid");
    assert!(
        e.contains("method star (--method consensus is validated in global mode only)"),
        "{e}"
    );
    // asked for by name, mc keeps its own rules
    let e = stderr(&run_fail(msa_cmd(&d.path().join("x")).args([
        "--method",
        "consensus",
        "--center",
        "d1nls__",
    ])));
    assert!(
        e.contains("--center chooses the center of --method star"),
        "{e}"
    );
}

/// The keys of the probability of homology (`prob`, `prob_logodds`…) of a
/// JSON `scores` object.
fn prob_keys(scores: &serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
    scores
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| k.starts_with("prob"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// No member of `m` carries a probability of homology: every key of it is
/// null in the members' scores, as msa.json writes them.
fn no_prob(m: &Msa) {
    for s in &m.summaries {
        let p = prob_keys(&serde_json::to_value(&s.scores).unwrap());
        assert!(p.len() >= 2 && p.values().all(|v| v.is_null()), "{p:?}");
    }
}

#[test]
fn mc_rows_follow_their_sequences() {
    let mut inputs = family();
    let n = inputs.len();
    let (m, choice) = mc::align(
        &mut inputs,
        &AlignParams::default(),
        &McParams::default(),
        &MsaOptions::default(),
        &|| {},
    );
    assert!(m.model && inputs.len() == n + 1 && m.rows.len() == n + 1);
    assert!(matches!(choice, CenterChoice::Model { .. }));
    // every residue of every structure in one column, in sequence order:
    // the circular permutation too, whichever side of an alignment was peeled
    for (k, r) in m.rows.iter().enumerate().skip(1) {
        let res: Vec<usize> = m.columns.iter().filter_map(|c| c.residue(k)).collect();
        let all: Vec<usize> = (0..inputs[r.input].len()).collect();
        assert_eq!(res, all, "row {k}");
    }
    // the hinged copy keeps its flexible solution: residues on their own
    let (cona, hinge) = (1, 2);
    assert_eq!((m.rows[cona].input, m.rows[hinge].input), (0, 1));
    let same = m
        .columns
        .iter()
        .filter(|c| c.residue(cona).is_some() && c.residue(cona) == c.residue(hinge))
        .count();
    assert!(same * 10 >= 9 * inputs[0].len(), "{same}");
    assert!(
        m.scores.lddt > 0.5 && m.scores.lddt <= 1.0,
        "{:?}",
        m.scores
    );
    // aligned onto a model: no probability of homology
    no_prob(&m);
}

/// A C-alpha trace that is no lectin: a spiral that widens.
fn spiral(name: &str, n: usize, cut: std::ops::Range<usize>) -> Prepared {
    let ca: Vec<[f64; 3]> = (0..n)
        .filter(|i| !cut.contains(i))
        .map(|i| {
            let (a, r) = (0.6 * i as f64, 5.0 + 0.08 * i as f64);
            [r * a.cos(), r * a.sin(), 1.2 * i as f64]
        })
        .collect();
    prep(Structure {
        name: name.into(),
        chain: "A".into(),
        seq: vec![b'A'; ca.len()],
        resn: vec![*b"ALA"; ca.len()],
        resid: (1..=ca.len() as i32)
            .map(|num| icarus::structure::ResId { num, icode: b' ' })
            .collect(),
        bfac: vec![0.0; ca.len()],
        backbone: ca
            .iter()
            .map(|&p| icarus::dssp::Backbone {
                n: None,
                ca: Some(p),
                c: None,
                o: None,
            })
            .collect(),
        ca,
        ..Default::default()
    })
}

/// Structures the model does not describe (`McParams::own_model`) get a
/// model of their own: they are aligned among themselves, in columns of
/// their own when they are of another fold; in memory and in chunks alike.
#[test]
fn mc_structures_of_another_fold_get_a_model_of_their_own() {
    let cona = load("d1nls__.pdb");
    let set = || {
        vec![
            prep(named(cona.clone(), "cona")),
            prep(named(hinged(&cona), "cona_hinge")),
            prep(named(without(&cona, 60, 72), "cona_del")),
            prep(named(without(&cona, 120, 135), "cona_del2")),
            prep(named(without(&cona, 180, 190), "cona_del3")),
            spiral("spiral", 140, 0..0),
            spiral("spiral_del", 140, 30..40),
            spiral("spiral_del2", 140, 90..100),
        ]
    };
    let p = AlignParams::default();
    let o = MsaOptions {
        full_rows: 0,
        ..MsaOptions::default()
    };
    let mcp = McParams {
        seeds: 3,
        all_seeds: 0,
        founders: 0,
        ..McParams::default()
    };
    let mut inputs = set();
    let n = inputs.len();
    let (m, choice) = mc::align(&mut inputs, &p, &mcp, &o, &|| {});
    // every residue of every structure in one column, in sequence order
    for (k, r) in m.rows.iter().enumerate().skip(1) {
        let res: Vec<usize> = m.columns.iter().filter_map(|c| c.residue(k)).collect();
        let all: Vec<usize> = (0..inputs[r.input].len()).collect();
        assert_eq!(res, all, "row {k}");
    }
    // two models: of two lectins, then of two spirals
    let CenterChoice::Model { seeds, models, .. } = &choice else {
        panic!("no model");
    };
    let lectin = |k: usize| k < 5;
    assert_eq!(models, &[2, 2], "{seeds:?}");
    assert!(seeds[..2].iter().all(|&k| lectin(k)), "{seeds:?}");
    assert!(seeds[2..].iter().all(|&k| !lectin(k)), "{seeds:?}");
    // no column holds a lectin and a spiral
    for c in &m.columns {
        let kinds: Vec<bool> = c.cells.iter().map(|&(k, _)| lectin(k - 1)).collect();
        assert!(kinds.windows(2).all(|w| w[0] == w[1]), "{:?}", c.cells);
    }
    // the spirals are aligned with each other: a residue with the one it is
    let with = |row: usize, cut: std::ops::Range<usize>| {
        let hit = m
            .columns
            .iter()
            .filter(|c| match (c.residue(6), c.residue(row)) {
                (Some(i), Some(j)) => i == if j < cut.start { j } else { j + cut.len() },
                _ => false,
            })
            .count();
        hit as f64 / inputs[row - 1].len() as f64
    };
    assert!(with(7, 30..40) > 0.9, "{}", with(7, 30..40));
    assert!(with(8, 90..100) > 0.9, "{}", with(8, 90..100));
    // as are the lectins
    let same = m
        .columns
        .iter()
        .filter(|c| c.residue(1).is_some() && c.residue(1) == c.residue(2))
        .count();
    assert!(same > 200, "{same}");
    // the spirals stand apart in space too, where their rows are
    check_frames(&m, &inputs);
    let far = icarus::geom::dist(&m.rows[1].xyz[0], &m.rows[6].xyz[0]);
    assert!(far > 100.0, "{far}");

    check_models_of_the_significance(&m, &inputs, &choice);
    // aligned onto their models: no probability of homology
    no_prob(&m);
    // a spiral that is no seed of the spirals' model is judged by it, not by
    // the model of the lectins it was first aligned to
    let follower = (5..n)
        .find(|k| !seeds[2..].contains(k))
        .expect("three spirals, two seeds");
    assert_eq!(m.members[follower].closest, msa::Closest::Model(1));
    assert_eq!(
        icarus::formats::msa::closest_name(&m, &inputs, follower + 1),
        "consensus.2"
    );
    assert!(m.members[follower].tests >= 2);

    // one model for all: the seeds are three, of both kinds
    let mut one = set();
    let off = McParams {
        own_model: 0.0,
        ..mcp
    };
    let (_, choice) = mc::align(&mut one, &p, &off, &o, &|| {});
    let CenterChoice::Model { seeds, models, .. } = &choice else {
        panic!("no model");
    };
    assert_eq!((seeds.len(), models.as_slice()), (3, &[3][..]));

    // in chunks: the same rows, the same columns
    let src = InMemory(set());
    let (mut a3m, mut tsv) = (Vec::new(), Vec::new());
    let spec = icarus::columns::OutputSpec::new(
        icarus::columns::FormatMode::Tsv,
        Some("query,target,tm_flex"),
    )
    .unwrap();
    let sc = mc_large::scan(&src, &|| {}).unwrap();
    let big = mc_large::align(
        &src,
        sc,
        &p,
        &mcp,
        &o,
        Outputs {
            a3m: Some(&mut a3m),
            members: Some((&mut tsv, &spec)),
            keep_rows: true,
        },
        &|| {},
    )
    .unwrap();
    same_significance(&m, &inputs, &big, &String::from_utf8(tsv).unwrap());
    assert_eq!(big.models, ["consensus", "consensus.2"]);
    let a3m = String::from_utf8(a3m).unwrap();
    let rows: Vec<&str> = a3m.lines().collect();
    assert_eq!(rows.len(), 2 * n);
    for k in 0..n {
        let seq = &inputs[k].s.seq;
        assert_eq!(rows[2 * k + 1], m.a3m(k + 1, seq), "row {k}");
        assert_eq!(
            String::from_utf8(big.text(k).unwrap()).unwrap(),
            m.text(k + 1, seq),
            "row {k}"
        );
        assert_eq!(big.members[k].tm_flex, m.summaries[k].scores.tm_flex);
        assert_eq!(big.members[k].ln_evalue, m.summaries[k].scores.ln_evalue());
    }
    assert_eq!(big.scores.columns, m.scores.columns);
    assert_eq!(big.scores.match_columns, m.scores.match_columns);
    assert_eq!(big.scores.core, m.scores.core);
    assert!((big.scores.lddt - m.scores.lddt).abs() < 1e-9);
    assert!((big.scores.pair_tm - m.scores.pair_tm).abs() < 1e-9);
}

/// The superposition files move a member by the bodies of its summary: they
/// must take it where its row is, in the frame of the center, whatever the
/// model it was aligned to.
fn check_frames(m: &Msa, inputs: &[Prepared]) {
    for (k, r) in m.rows.iter().enumerate().skip(1) {
        let ca = &inputs[r.input].s.ca;
        let bodies = &m.summaries[k - 1].bodies;
        assert!(!bodies.is_empty());
        for b in bodies {
            for (i, (c, x)) in ca.iter().zip(&r.xyz).enumerate().take(b.e + 1).skip(b.s) {
                let d = icarus::geom::dist(&b.tr.apply(c), x);
                assert!(d < 1e-6, "row {k}, residue {i}: {d}");
            }
        }
    }
}

/// `s` followed by `n` residues of a spiral (`spiral`), `cut` of them left out.
fn tailed(s: &Structure, n: usize, cut: std::ops::Range<usize>) -> Structure {
    let mut t = without(s, 0, 0);
    let tail = spiral("tail", n, cut).s;
    let last = *t.ca.last().unwrap();
    let from = tail.ca[0];
    for i in 0..tail.len() {
        let p = std::array::from_fn(|d| last[d] + tail.ca[i][d] - from[d] + [3.8, 0.0, 0.0][d]);
        t.seq.push(tail.seq[i]);
        t.resn.push(tail.resn[i]);
        t.ca.push(p);
        t.resid.push(icarus::structure::ResId {
            num: t.resid.len() as i32 + 1,
            icode: b' ',
        });
        t.bfac.push(0.0);
        t.backbone.push(icarus::dssp::Backbone {
            n: None,
            ca: Some(p),
            c: None,
            o: None,
        });
    }
    t
}

/// Structures the first model does not describe but that are of its fold
/// (a lectin turned at a hinge, with a long tail) get a model whose
/// positions are, where the two are paired, those of the first. Each
/// structure keeps the scores of its alignment to its own model, which is
/// named: the root holds the coordinates of the first model there, which
/// the turned half of these structures is far from. In memory and in chunks
/// alike.
#[test]
fn mc_scores_are_those_of_a_structure_with_its_own_model() {
    let cona = load("d1nls__.pdb");
    let long = hinged(&cona);
    let set = || {
        vec![
            prep(named(cona.clone(), "cona")),
            prep(named(without(&cona, 60, 72), "cona_del")),
            prep(named(without(&cona, 120, 135), "cona_del2")),
            prep(named(without(&cona, 180, 190), "cona_del3")),
            prep(named(without(&cona, 20, 30), "cona_del4")),
            prep(named(tailed(&long, 300, 0..0), "long")),
            prep(named(tailed(&long, 300, 100..110), "long_del")),
            prep(named(tailed(&long, 300, 200..210), "long_del2")),
        ]
    };
    let p = AlignParams::default();
    let o = MsaOptions {
        full_rows: 0,
        ..MsaOptions::default()
    };
    let mcp = McParams {
        seeds: 3,
        all_seeds: 0,
        founders: 0,
        ..McParams::default()
    };
    let mut inputs = set();
    let n = inputs.len();
    let (m, choice) = mc::align(&mut inputs, &p, &mcp, &o, &|| {});
    let CenterChoice::Model { models, .. } = &choice else {
        panic!("no model");
    };
    assert_eq!(models.len(), 2, "{models:?}");
    // the lectins with the first model, the long ones with theirs: one of
    // them is no seed of it and follows it
    assert_eq!(m.on, [0, 0, 0, 0, 0, 1, 1, 1]);
    let names: Vec<&str> = m.targets.iter().map(|t| t.s.name.as_str()).collect();
    assert_eq!(names, ["consensus", "consensus.2"]);
    assert!(m.targets[1].len() > 500 && m.targets[0].len() < 260);
    for k in 0..n {
        let s = &m.summaries[k].scores;
        assert_eq!(m.target(k, &inputs).s.name, names[m.on[k]]);
        assert!(s.tm_flex > 0.9, "{}: {}", inputs[k].s.name, s.tm_flex);
    }
    check_frames(&m, &inputs);
    // (against the coordinates of the root the long ones would score less)
    let on_root = |k: usize| {
        let (row, root) = (&m.rows[k + 1], &inputs[n].s.ca);
        let d0 = icarus::tm::d0(inputs[k].len());
        let sum: f64 = (0..root.len())
            .filter_map(|j| row.matched[j].map(|i| icarus::geom::dist(&row.xyz[i], &root[j])))
            .map(|d| 1.0 / (1.0 + (d / d0).powi(2)))
            .sum();
        sum / inputs[k].len() as f64
    };
    assert!(on_root(0) > 0.9, "{}", on_root(0));
    assert!(on_root(5) < 0.85, "{}", on_root(5));
    // of one fold: the lectin of the long ones is in the lectins' columns
    let shared = m
        .columns
        .iter()
        .filter(|c| c.residue(1).is_some() && c.residue(6).is_some())
        .count();
    assert!(shared > 200, "{shared}");
    assert!(inputs[n].len() < m.targets[0].len() + m.targets[1].len() - 200);

    check_models_of_the_significance(&m, &inputs, &choice);

    // in chunks: the same rows, the same scores
    let src = InMemory(set());
    let mut tsv = Vec::new();
    let spec = icarus::columns::OutputSpec::new(
        icarus::columns::FormatMode::Tsv,
        Some("query,target,tm_flex"),
    )
    .unwrap();
    let sc = mc_large::scan(&src, &|| {}).unwrap();
    let big = mc_large::align(
        &src,
        sc,
        &p,
        &mcp,
        &o,
        Outputs {
            a3m: None,
            members: Some((&mut tsv, &spec)),
            keep_rows: true,
        },
        &|| {},
    )
    .unwrap();
    same_significance(&m, &inputs, &big, &String::from_utf8(tsv).unwrap());
    for (k, x) in inputs.iter().enumerate().take(n) {
        assert_eq!(
            String::from_utf8(big.text(k).unwrap()).unwrap(),
            m.text(k + 1, &x.s.seq),
            "row {k}"
        );
        assert_eq!(big.members[k].tm_flex, m.summaries[k].scores.tm_flex);
        assert_eq!(big.members[k].n_core, m.summaries[k].scores.n_core);
        assert_eq!(big.members[k].ln_evalue, m.summaries[k].scores.ln_evalue());
    }
    assert_eq!(big.scores.columns, m.scores.columns);
    assert_eq!(big.scores.core, m.scores.core);
    assert!((big.scores.lddt - m.scores.lddt).abs() < 1e-9);
    assert!((big.scores.pair_tm - m.scores.pair_tm).abs() < 1e-9);
}

#[test]
fn msa_mc_of_two_structures_is_their_pairwise_alignment() {
    let d = tempfile::tempdir().unwrap();
    let mut seqs: Vec<String> = ["d1nls__.pdb", "d2bqpa_.pdb"]
        .iter()
        .map(|f| String::from_utf8(load(f).seq).unwrap())
        .collect();
    seqs.sort();
    let out = d.path().join("pair");
    run_ok(msa_cmd(&out).args(["--method", "consensus", "--formats", "fasta", "-q"]));
    let fasta = std::fs::read_to_string(out.join("msa.fasta")).unwrap();
    let rows: Vec<String> = fasta
        .split('>')
        .skip(1)
        .map(|r| r.lines().skip(1).collect::<String>())
        .collect();
    // the two structures, each residue once, in order
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].len(), rows[1].len());
    let mut got: Vec<String> = rows.iter().map(|r| r.replace('-', "")).collect();
    got.sort();
    assert_eq!(got, seqs);
}

/// Bodies of the row of input `k`.
fn bodies(m: &Msa, k: usize) -> usize {
    let row = &m.rows[m.row_of(k).unwrap()];
    row.body.iter().flatten().max().copied().unwrap_or(0)
}

#[test]
fn mc_speed_options_keep_the_alignment() {
    // early exit and screened Protein Units against every alignment
    // computed in full
    let run = |mc: &McParams| {
        let mut inputs = family();
        let p = AlignParams::default();
        let (m, _) = mc::align(&mut inputs, &p, mc, &MsaOptions::default(), &|| {});
        assert!(m.model && m.rows.len() == 5);
        let bodies: Vec<usize> = (0..4).map(|k| bodies(&m, k)).collect();
        (m.scores.lddt, bodies)
    };
    let (fast, bodies) = run(&McParams::default());
    let (full, bodies_full) = run(&McParams {
        rigid_exit: 0.0,
        ..McParams::default()
    });
    // ConA and its hinged copy differ by a hinge: one of them is the model's
    // frame, the other needs two bodies (which one may differ: one-way
    // seed pairs peel the longer seed)
    assert_eq!(bodies[0].max(bodies[1]), 2, "hinge bodies {bodies:?}");
    assert_eq!(
        bodies_full[0].max(bodies_full[1]),
        2,
        "hinge bodies {bodies_full:?}"
    );
    assert!(full > 0.5, "MSA-LDDT {full}");
    assert!((fast - full).abs() < 0.02, "MSA-LDDT {fast} vs {full}");
}

/// Above --full-rows structures the consensus method reads the structures on
/// demand: the same rows, the files written for any number of rows, the
/// others refused.
#[test]
fn msa_large_writes_the_same_rows_and_refuses_heavy_formats() {
    let d = tempfile::tempdir().unwrap();
    let (full, large) = (d.path().join("full"), d.path().join("large"));
    // (four structures: through the model in memory too, as the large path)
    let files = write_family(d.path());
    let msa = |out: &std::path::Path| {
        let mut c = icarus();
        c.arg("msa")
            .args(&files)
            .arg("-o")
            .arg(out)
            .args(["-t", "2"]);
        c
    };
    let formats = [
        "--method",
        "consensus",
        "--formats",
        "a3m,fasta,members,report",
        "-q",
    ];
    run_ok(msa(&full).args(formats));
    run_ok(msa(&large).args(formats).args(["--full-rows", "1"]));
    for f in ["a3m", "members.tsv"] {
        let read = |dir: &std::path::Path| std::fs::read(dir.join(format!("msa.{f}"))).unwrap();
        assert_eq!(read(&full), read(&large), "{f}");
    }
    let fasta = std::fs::read_to_string(large.join("msa.fasta")).unwrap();
    let rows: Vec<String> = fasta
        .split('>')
        .skip(1)
        .map(|r| r.lines().skip(1).collect::<String>())
        .collect();
    assert_eq!(rows.len(), 4);
    assert!(rows.iter().all(|r| r.len() == rows[0].len()));
    let report = std::fs::read_to_string(large.join("msa.report.txt")).unwrap();
    assert!(
        report.contains("stacked, not aligned to each other"),
        "{report}"
    );

    // the default files of a large alignment; heavy ones are refused by name
    let dflt = d.path().join("default");
    let o = run_ok(msa(&dflt).args(["--method", "consensus", "--full-rows", "1"]));
    assert!(stderr(&o).contains("above 1 rows the files are report, a3m, members"));
    for (f, there) in [
        ("report.txt", true),
        ("a3m", true),
        ("members.tsv", true),
        ("pdb", false),
    ] {
        assert_eq!(dflt.join(format!("msa.{f}")).exists(), there, "{f}");
    }
    let e = stderr(&run_fail(msa(&d.path().join("x")).args([
        "--method",
        "consensus",
        "--full-rows",
        "1",
        "--formats",
        "a3m,pdb,json",
    ])));
    assert!(
        e.contains("--formats pdb,json: not written for 4 structures"),
        "{e}"
    );
    assert!(!d.path().join("x").exists());
}

/// The structures of `family` as files of C-alpha traces (all the alignment
/// reads) in `dir`.
fn write_family(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    write_structures(dir, &family())
}

/// Split in parts that run apart (`--split`, `--part`, `--join`), the
/// alignment is the one a machine writes alone: the same rows, members'
/// table and FASTA, the same report but for the paths of its files.
#[test]
fn msa_split_parts_and_join_write_what_one_machine_writes() {
    let d = tempfile::tempdir().unwrap();
    // more than 64 structures: spirals with a deletion each (16 seeds, the
    // others aligned onto their model by the parts), and the lectins of
    // `family`, of another fold (a model of their own, built at the join)
    let mut set: Vec<Prepared> = (0..66)
        .map(|k| {
            let at = 10 + k % 30;
            spiral(&format!("s{k:02}"), 60 + k % 7, at..at + 2 + k % 3)
        })
        .collect();
    set.extend(family());
    let files = write_structures(d.path(), &set);
    let (one, split) = (d.path().join("one"), d.path().join("split"));
    let formats = ["--formats", "report,a3m,members,fasta", "-q", "-t", "2"];
    let mut c = icarus();
    c.arg("msa").args(&files).arg("-o").arg(&one).args(formats);
    run_ok(c.args(["--full-rows", "1"]));
    let mut c = icarus();
    c.arg("msa")
        .args(&files)
        .arg("-o")
        .arg(&split)
        .args(formats);
    run_ok(c.args(["--split", "3"]));
    let step = |args: &[&str]| {
        let mut c = icarus();
        c.arg("msa")
            .args(args)
            .arg("-o")
            .arg(&split)
            .args(["-q", "-t", "2"]);
        c
    };
    // a part that is not in the plan; the join before every part is done
    assert!(stderr(&run_fail(&mut step(&["--part", "4"]))).contains("the plan has parts 1 to 3"));
    for k in ["1", "3"] {
        run_ok(&mut step(&["--part", k]));
    }
    let e = stderr(&run_fail(&mut step(&["--join"])));
    assert!(e.contains("part 2 is missing"), "{e}");
    run_ok(&mut step(&["--part", "2"]));
    run_ok(&mut step(&["--join"]));
    for f in ["a3m", "members.tsv", "fasta"] {
        let read = |dir: &std::path::Path| std::fs::read(dir.join(format!("msa.{f}"))).unwrap();
        assert_eq!(read(&one), read(&split), "{f}");
    }
    let report = |dir: &std::path::Path| -> String {
        std::fs::read_to_string(dir.join("msa.report.txt"))
            .unwrap()
            .replace(&dir.display().to_string(), "DIR")
            .lines()
            .filter(|l| !l.contains("done in"))
            .collect()
    };
    assert_eq!(report(&one), report(&split));
    assert!(
        report(&one).contains("2 consensus models"),
        "{}",
        report(&one)
    );
}

/// The structures `set` as files of C-alpha traces in `dir`.
fn write_structures(dir: &std::path::Path, set: &[Prepared]) -> Vec<std::path::PathBuf> {
    set.iter()
        .map(|x| {
            let p = dir.join(format!("{}.pdb", x.s.name));
            let text: String = (0..x.s.len())
                .map(|i| {
                    let c = x.s.ca[i];
                    format!(
                        "ATOM  {:>5}  CA  {} A{:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00  0.00           C\n",
                        i + 1,
                        std::str::from_utf8(&x.s.resn[i]).unwrap(),
                        i + 1,
                        c[0],
                        c[1],
                        c[2]
                    )
                })
                .collect();
            std::fs::write(&p, text + "END\n").unwrap();
            p
        })
        .collect()
}

/// The columns of the significance of the members' table, by name.
fn member_columns(tsv: &str) -> Vec<std::collections::HashMap<String, String>> {
    let mut lines = tsv.lines();
    let head: Vec<&str> = lines.next().unwrap().split('\t').collect();
    lines
        .map(|l| {
            head.iter()
                .zip(l.split('\t'))
                .map(|(h, v)| (h.to_string(), v.to_string()))
                .collect()
        })
        .collect()
}

#[test]
fn a_member_is_never_compared_with_itself() {
    // four structures, every one a seed: each is judged by its three
    // alignments with the others, never by the model that holds it
    let mut inputs = family();
    let n = inputs.len();
    let p = AlignParams::default();
    let (m, _) = mc::align(
        &mut inputs,
        &p,
        &McParams::default(),
        &MsaOptions::default(),
        &|| {},
    );
    assert_eq!(m.members.len(), n);
    for (k, g) in m.members.iter().enumerate() {
        assert_eq!(g.by, msa::SigBy::Pairs, "member {k}");
        assert_eq!(g.tests as usize, n - 1, "member {k}");
        let msa::Closest::Structure(closest) = g.closest else {
            panic!("member {k}: {:?}", g.closest)
        };
        assert!(closest != k && closest < n, "member {k}: closest {closest}");
        assert!(g.ln_p <= 0.0 && g.ln_upper >= g.ln_p && g.ln_upper <= 0.0);
        // the E-values of its summary are those of its significance
        let s = &m.summaries[k].scores;
        assert_eq!(s.ln_evalue(), g.ln_evalue(n as u64));
        assert_eq!(s.evalue, s.evalue_conn);
        assert_eq!(s.evalue, s.evalue_comb);
    }
    // two structures that are each other's closest have the same P-value
    for (k, g) in m.members.iter().enumerate() {
        let msa::Closest::Structure(j) = g.closest else {
            unreachable!()
        };
        if m.members[j].closest == msa::Closest::Structure(k) {
            assert_eq!(g.ln_p, m.members[j].ln_p);
        }
    }
}

/// The two nulls of the consensus method were fitted for global mode, the
/// one it is validated in: forced in another mode, it prints no P-value of
/// theirs.
#[test]
fn consensus_outside_global_mode_prints_no_fitted_p_value() {
    let d = tempfile::tempdir().unwrap();
    let files = write_family(d.path());
    let out = d.path().join("m");
    let mut c = icarus();
    c.arg("msa").args(&files).arg("-o").arg(&out).args([
        "-t",
        "2",
        "--formats",
        "members,json",
        "--method",
        "consensus",
        "--mode",
        "local",
    ]);
    let o = run_ok(&mut c);
    let rows = member_columns(&std::fs::read_to_string(out.join("msa.members.tsv")).unwrap());
    assert_eq!(rows.len(), 4);
    for r in &rows {
        assert_eq!(r["evalue_basis"], "none");
        assert_eq!(r["evalue_by"], "none");
        assert_eq!(r["closest"], "-");
        assert_eq!(r["pvalue"].parse::<f64>().unwrap(), 1.0);
        assert_eq!(r["evalue"].parse::<f64>().unwrap(), 4.0);
    }
    assert!(
        stdout(&o).contains("4 without a null (P = 1)"),
        "{}",
        stdout(&o)
    );
}

#[test]
fn members_table_says_what_each_e_value_rests_on() {
    let d = tempfile::tempdir().unwrap();
    // a set of two: the pair, as `icarus align` scores it
    let out = d.path().join("pair");
    run_ok(msa_cmd(&out).args(["--formats", "members,json", "-q"]));
    let rows = member_columns(&std::fs::read_to_string(out.join("msa.members.tsv")).unwrap());
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["evalue_by"], "pair");
    assert_eq!(rows[0]["evalue_tests"], "1");
    assert_ne!(rows[0]["closest"], rows[0]["query"]);
    let (e, pv): (f64, f64) = (
        rows[0]["evalue"].parse().unwrap(),
        rows[0]["pvalue"].parse().unwrap(),
    );
    assert!((e / (2.0 * pv) - 1.0).abs() < 0.01, "{e} {pv}");
    let (r, a, b) = aligned(load("d1nls__.pdb"), load("d2bqpa_.pdb"));
    let pair = icarus::output::significance(&r, &a, &b).ln_p_rigid.exp();
    assert!((pv / pair - 1.0).abs() < 1e-3, "{pv} {pair}");
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("msa.json")).unwrap()).unwrap();
    let g = &v["rows"][1]["significance"];
    assert_eq!(g["by"], "pair");
    assert_eq!(g["tests"], 1);
    assert_eq!(g["evalue"], v["rows"][1]["pairwise"]["scores"]["evalue"]);
    assert!(v["rows"][0]["significance"].is_null());

    // a star: the alignment of each member with the center
    let out = d.path().join("star");
    run_ok(msa_cmd(&out).args(["--center", "d2bqpa_", "--formats", "members", "-q"]));
    let rows = member_columns(&std::fs::read_to_string(out.join("msa.members.tsv")).unwrap());
    assert_eq!(rows[0]["evalue_by"], "center");
    assert_eq!(rows[0]["closest"], "d2bqpa_");
    assert_eq!(rows[0]["evalue_tests"], "1");
}

/// The probability of homology was learned on pairs aligned in global mode
/// with the default settings (`AlignParams::learned_for_prob`). The members
/// of a multiple alignment are aligned otherwise (one direction; the
/// consensus method's settings and re-alignment; onto a model), so msa.json
/// gives them none, except a set of two aligned with the default settings:
/// its pair is aligned once more as `icarus align` aligns it, for its
/// E-value, and gets that alignment's probability too.
#[test]
fn msa_json_gives_the_probability_only_with_the_learned_settings() {
    let d = tempfile::tempdir().unwrap();
    let pair = d.path().join("align");
    run_ok(
        icarus()
            .arg("align")
            .arg(data("d1nls__.pdb"))
            .arg(data("d2bqpa_.pdb"))
            .arg("-o")
            .arg(&pair)
            .args(["--formats", "json", "--prefix", "pair", "-q"]),
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(pair.join("pair.json")).unwrap()).unwrap();
    let want = prob_keys(&doc["scores"]);
    assert!(
        want.contains_key("prob") && want.contains_key("prob_logodds"),
        "{want:?}"
    );
    assert!(want.values().all(|v| v.is_number()), "{want:?}");
    // the probability keys of the members' scores in msa.json
    let members = |dir: &str, extra: &[&str]| -> Vec<serde_json::Map<String, serde_json::Value>> {
        let out = d.path().join(dir);
        run_ok(msa_cmd(&out).args(["--formats", "json", "-q"]).args(extra));
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("msa.json")).unwrap()).unwrap();
        v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| !r["pairwise"].is_null())
            .map(|r| prob_keys(&r["pairwise"]["scores"]))
            .collect()
    };
    // a set of two with the default settings: the pair's, as `icarus align` gives it
    assert_eq!(members("pair", &[]), std::slice::from_ref(&want));
    // other settings, or members aligned otherwise: null
    for (dir, extra) in [
        ("bodies", &["--shared-bodies", "0"][..]),
        ("star", &["--method", "star"]),
        ("center", &["--center", "d2bqpa_"]),
    ] {
        let got = members(dir, extra);
        assert!(!got.is_empty(), "{dir}");
        for p in got {
            assert!(p.keys().eq(want.keys()), "{dir}: {p:?}");
            assert!(p.values().all(|v| v.is_null()), "{dir}: {p:?}");
        }
    }
}

#[test]
fn msa_core_fasta_and_member_normalised_rigid_tm() {
    let d = tempfile::tempdir().unwrap();
    let files = write_family(d.path());
    let out = d.path().join("m");
    run_ok(icarus().arg("msa").args(&files).arg("-o").arg(&out).args([
        "-t",
        "2",
        "--formats",
        "core-fasta,members,json",
        "-q",
    ]));
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("msa.json")).unwrap()).unwrap();
    let core_cols = json["scores"]["core_columns"].as_u64().unwrap() as usize;
    assert!(core_cols > 0);
    for row in json["rows"].as_array().unwrap() {
        assert!(row["tm_rigid_member"].as_f64().is_some(), "{row}");
        assert!(row["model_coverage"].as_f64().is_some(), "{row}");
    }
    let cf = std::fs::read_to_string(out.join("msa.core.fasta")).unwrap();
    let seqs: Vec<String> = cf
        .split('>')
        .filter(|s| !s.is_empty())
        .map(|rec| rec.split_once('\n').unwrap().1.replace('\n', ""))
        .collect();
    assert_eq!(seqs.len(), files.len());
    for s in &seqs {
        assert_eq!(s.len(), core_cols);
    }
    let rows = member_columns(&std::fs::read_to_string(out.join("msa.members.tsv")).unwrap());
    assert_eq!(rows.len(), files.len());
    for r in &rows {
        assert!(r.contains_key("tm_rigid_q"));
        assert!(r.contains_key("tm_rigid_t"));
    }
}
