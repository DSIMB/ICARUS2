//! Output columns and modes of `pairs` and `search`.

mod common;

use common::*;
use icarus::align::PairResult;
use icarus::columns::{self, FormatMode, OutputSpec};
use icarus::output;
use icarus::prep::Prepared;

fn pair() -> (PairResult, Prepared, Prepared) {
    aligned(load("d1nls__.pdb"), load("d2bqpa_.pdb"))
}

/// The structures of the contact-gate tests, apart from tests/data (whose two structures other tests make a database
/// of).
fn load_gate(name: &str) -> icarus::structure::Structure {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/gate")
        .join(name);
    icarus::structure::read_structure(&path, None, false).unwrap()
}

#[test]
fn default_columns_are_the_2_0_record_then_the_evalues_and_prob() {
    let (r, a, b) = pair();
    let spec = OutputSpec::new(FormatMode::Tsv, None).unwrap();
    assert_eq!(
        spec.header().unwrap(),
        format!(
            "{}\tms\t{}\t{}",
            output::TSV_HEADER,
            columns::EVALUE.join("\t"),
            columns::PROB.join("\t")
        )
    );
    let row = spec.row(&r, &a, &b, 12.5).unwrap();
    assert!(row.starts_with(&format!("{}\t12.50\t", output::tsv_line(&r, &a, &b))));
    let f: Vec<&str> = row.split('\t').collect();
    assert_eq!(f.len(), 25);
    let p: f64 = f[24].parse().unwrap();
    assert!((0.0..=1.0).contains(&p), "{p}");
    let (e, bits, ec): (f64, f64, f64) = (
        f[21].parse().unwrap(),
        f[22].parse().unwrap(),
        f[23].parse().unwrap(),
    );
    // bits are rounded to 0.1 (3.5 %)
    assert!((e - 2f64.powf(-bits)).abs() / e < 0.04, "{e} {bits}");
    // one comparison (N = 1): the E-values are the P-values
    assert!(e > 0.0 && e <= 1.0 && ec > 0.0 && ec <= 1.0, "{e} {ec}");
}

#[test]
fn evalues_scale_with_the_database_and_filter() {
    let (r, a, b) = pair();
    let cols = Some("evalue,evalue_comb,bits");
    let one = OutputSpec::new(FormatMode::Tsv, cols).unwrap();
    let many = OutputSpec::new(FormatMode::Tsv, cols)
        .unwrap()
        .with_evalue(1000, None)
        .unwrap();
    let parse = |s: String| -> Vec<f64> { s.split('\t').map(|x| x.parse().unwrap()).collect() };
    let (x, y) = (
        parse(one.row(&r, &a, &b, 0.0).unwrap()),
        parse(many.row(&r, &a, &b, 0.0).unwrap()),
    );
    assert!((y[0] / x[0] / 1000.0 - 1.0).abs() < 0.01, "{x:?} {y:?}");
    assert!((y[1] / x[1] / 1000.0 - 1.0).abs() < 0.01, "{x:?} {y:?}");
    assert_eq!(x[2], y[2]);
    // --max-evalue keeps the pair at or under the cut-off, in every mode
    for mode in [FormatMode::Tsv, FormatMode::Jsonl, FormatMode::M8] {
        let spec = |m: f64| {
            OutputSpec::new(mode, None)
                .unwrap()
                .with_evalue(1000, Some(m))
                .unwrap()
        };
        assert!(spec(y[0] * 1.01).row(&r, &a, &b, 0.0).is_some());
        assert!(spec(y[0] * 0.99).row(&r, &a, &b, 0.0).is_none());
    }
    assert!(OutputSpec::new(FormatMode::Tsv, None)
        .unwrap()
        .with_evalue(1, Some(-1.0))
        .is_err());
}

#[test]
fn transforms_column_has_a_value_per_row() {
    let (r, a, b) = pair();
    let spec = OutputSpec::new(FormatMode::Tsv, Some("query,target,transforms")).unwrap();
    let h = spec.header().unwrap();
    assert_eq!(h, "query\ttarget\ttransforms");
    let row = spec.row(&r, &a, &b, 1.0).unwrap();
    assert_eq!(row.split('\t').count(), 3);
    let last = row.split('\t').next_back().unwrap();
    assert_eq!(last.split(';').count(), r.flex.segs.len());
}

#[test]
fn chosen_columns_are_computed() {
    let (r, a, b) = pair();
    let spec = OutputSpec::new(
        FormatMode::Tsv,
        Some("query,target,topology,body_order,findings,fident,qstart,qend,qlen"),
    )
    .unwrap();
    let row = spec.row(&r, &a, &b, 1.0).unwrap();
    let f: Vec<&str> = row.split('\t').collect();
    assert_eq!(f[0], "d1nls__");
    assert_eq!(f[1], "d2bqpa_");
    assert_eq!(f[2], "circular_permutation");
    assert_eq!(f[3], "2,1");
    assert!(f[4].starts_with("CP+"), "{}", f[4]);
    let fident: f64 = f[5].parse().unwrap();
    assert!((0.0..=1.0).contains(&fident));
    let (qs, qe): (usize, usize) = (f[6].parse().unwrap(), f[7].parse().unwrap());
    assert!(1 <= qs && qs < qe && qe <= a.len());
    assert_eq!(f[8], a.len().to_string());
}

#[test]
fn unknown_columns_and_misplaced_options_are_errors() {
    let e = OutputSpec::new(FormatMode::Tsv, Some("query,nope"))
        .unwrap_err()
        .to_string();
    assert!(e.contains("unknown column 'nope'"), "{e}");
    assert!(OutputSpec::new(FormatMode::M8, Some("query")).is_err());
    assert!(OutputSpec::new(FormatMode::Tsv, Some(" , ")).is_err());
}

#[test]
fn jsonl_and_m8_modes() {
    let (r, a, b) = pair();
    let spec = OutputSpec::new(FormatMode::Jsonl, None).unwrap();
    assert!(spec.header().is_none());
    let row = spec.row(&r, &a, &b, 3.0).unwrap();
    let v: serde_json::Value = serde_json::from_str(&row).unwrap();
    assert_eq!(v["schema"], "icarus-pair/1");
    let spec = OutputSpec::new(FormatMode::M8, None).unwrap();
    let row = spec.row(&r, &a, &b, 3.0).unwrap();
    assert_eq!(row.lines().count(), r.flex.segs.len());
    for l in row.lines() {
        assert_eq!(l.split('\t').count(), 15);
    }
}

#[test]
fn help_lists_every_column() {
    let h = columns::help();
    for (c, _) in columns::COLUMNS {
        assert!(h.contains(c), "{c}");
    }
}

#[test]
fn probability_columns_agree_and_need_global_mode() {
    let (r, a, b) = pair();
    let spec = OutputSpec::new(FormatMode::Tsv, Some("prob,prob_logodds")).unwrap();
    let row = spec.row(&r, &a, &b, 0.0).unwrap();
    let v: Vec<f64> = row.split('\t').map(|x| x.parse().unwrap()).collect();
    // both printed from the summary's unrounded log-odds
    let s = icarus::summary::build(&r, &a, &b, [None, None]);
    let lo = s.scores.prob_logodds.unwrap();
    assert!(
        (v[0] - icarus::homology::prob(lo)).abs() <= 5e-5,
        "{row} {lo}"
    );
    assert!((v[1] - lo).abs() <= 5e-4, "{row} {lo}");
    // outside global mode the model has not been learned: NA
    let (pa, pb) = (prep(load("d1nls__.pdb")), prep(load("d2bqpa_.pdb")));
    let params = icarus::align::AlignParams {
        mode: icarus::align::Mode::Local,
        ..Default::default()
    };
    let mut w = icarus::dp::DpWork::default();
    let rl = icarus::align::align_pair(&pa, &pb, &params, &mut w);
    assert_eq!(spec.row(&rl, &pa, &pb, 0.0).unwrap(), "NA\tNA");
    // nor with other alignment settings
    assert!(icarus::align::AlignParams::default().learned_for_prob());
    assert!(!icarus::align::AlignParams::default()
        .one_direction()
        .learned_for_prob());
    let other = OutputSpec::new(FormatMode::Tsv, Some("prob,prob_logodds"))
        .unwrap()
        .with_prob_learned(false);
    assert_eq!(other.row(&r, &a, &b, 0.0).unwrap(), "NA\tNA");
}

/// The 17 features of the probability are the columns the model was learned from: for this pair, the values the
/// program of the training data printed, within half of their last printed digit. In this pair the flexible solution peels structure 2 and the rigid one structure 1.
#[test]
fn probability_features_are_the_columns_it_was_learned_from() {
    let (r, a, b) = pair();
    assert!(r.reversed && !r.rigid_reversed);
    let s = icarus::summary::build(&r, &a, &b, [None, None]);
    let (pairs, _) = s.aligned_pairs();
    let (ia, ib) = (
        icarus::fold_inputs::StructInputs::of(&a.s.ca),
        icarus::fold_inputs::StructInputs::of(&b.s.ca),
    );
    let x = output::homology_features(
        &r,
        &a,
        &b,
        &s.scores,
        s.aln_stats(&s.columns).fident,
        s.n_indels(),
        &pairs,
        (&ia, &ib),
    );
    let (lq, lt) = (237.0f64, 228.0f64);
    let printed: [(f64, f64); 17] = [
        // printed to four significant digits: half a unit of the last is 0.0005 / mantissa in ln
        (7.425e-04f64.ln(), 0.0005 / 7.425),
        (2.454e-09f64.ln(), 0.0005 / 2.454),
        (0.4717, 5e-5),
        (0.8785, 5e-5),
        (0.423, 5e-4),
        (0.419, 5e-4),
        (213.0 / lt, 1e-12),
        (1.14, 5e-3),
        (0.899, 5e-4),
        (0.934, 5e-4),
        (lt.ln(), 1e-12),
        (lq.ln(), 1e-12),
        (83.0 / 116.0, 1e-12),
        (108.0 / 116.0, 1e-12),
        (114.0 / 116.0, 1e-12),
        (2.0, 0.0),
        (3.0, 0.0),
    ];
    for (k, (v, (want, tol))) in x[..17].iter().zip(printed).enumerate() {
        assert!(
            (v - want).abs() <= tol,
            "feature {k} ({}): {v} != {want}",
            icarus::homology_coef::FEATURES[k]
        );
    }
    assert!((icarus::homology::logodds(&x) - 9.568493).abs() < 1e-5);
}

#[test]
fn probability_does_not_depend_on_the_order_of_the_pair() {
    let (r, a, b) = pair();
    let one = icarus::summary::build(&r, &a, &b, [None, None])
        .scores
        .prob_logodds
        .unwrap();
    let (r2, b2, a2) = aligned(load("d2bqpa_.pdb"), load("d1nls__.pdb"));
    let two = icarus::summary::build(&r2, &b2, &a2, [None, None])
        .scores
        .prob_logodds
        .unwrap();
    assert!((one - two).abs() < 1e-6, "{one} {two}");
}

#[test]
fn json_lines_carry_the_probability() {
    let (r, a, b) = pair();
    let line = OutputSpec::new(FormatMode::Jsonl, None)
        .unwrap()
        .row(&r, &a, &b, 0.0)
        .unwrap();
    let v: serde_json::Value = serde_json::from_str(&line).unwrap();
    let sc = &v["scores"];
    let (p, lo) = (
        sc["prob"].as_f64().unwrap(),
        sc["prob_logodds"].as_f64().unwrap(),
    );
    assert!((p - icarus::homology::prob(lo)).abs() < 1e-12, "{sc}");
    let none = OutputSpec::new(FormatMode::Jsonl, None)
        .unwrap()
        .with_prob_learned(false)
        .row(&r, &a, &b, 0.0)
        .unwrap();
    let v: serde_json::Value = serde_json::from_str(&none).unwrap();
    assert!(v["scores"]["prob"].is_null());
}

/// The contact gate on two development pairs whose alignment keeps no contact or almost none (helical
/// domains), pinned to the sequence model (`SEQ_P0 = 0.072971`).
/// Catches the wiring: which structure is 1, the contact definition, the identity count, the lengths
/// given to the sequence model, and exact orientation symmetry.
#[test]
fn the_contact_gate_decides_where_no_contact_is_kept() {
    // (structure 1, structure 2, contacts kept, aligned pairs, identical, gate, log-odds)
    let pinned = [
        (
            "d1q90r_.pdb",
            "d4pv1d1.pdb",
            0,
            37,
            12,
            1.0,
            -0.4765240888905351,
        ),
        (
            "3l0oA01.pdb",
            "d2outa1.pdb",
            1,
            33,
            8,
            0.3939393939393939,
            -1.8695664695116154,
        ),
    ];
    for (one, two, kept, n, ident, gate, lo) in pinned {
        let (r, a, b) = aligned(load_gate(one), load_gate(two));
        let s = icarus::summary::build(&r, &a, &b, [None, None]);
        let (pairs, id) = s.aligned_pairs();
        assert_eq!(
            (
                icarus::homology::contacts_kept(&pairs, &a.s.ca, &b.s.ca),
                pairs.len(),
                id
            ),
            (kept, n, ident),
            "{one} {two}"
        );
        let g = s.scores.prob_gate.unwrap();
        assert!((g - gate).abs() < 1e-15, "{one} {two}: gate {g}");
        let got = s.scores.prob_logodds.unwrap();
        assert!((got - lo).abs() < 1e-9, "{one} {two}: {got} != {lo}");
        // the same the other way round
        let (r2, b2, a2) = aligned(load_gate(two), load_gate(one));
        let s2 = icarus::summary::build(&r2, &b2, &a2, [None, None]);
        assert!((s2.scores.prob_gate.unwrap() - gate).abs() < 1e-15);
        assert!((s2.scores.prob_logodds.unwrap() - lo).abs() < 1e-6);
        // the columns
        let spec = OutputSpec::new(FormatMode::Tsv, Some("prob_logodds,prob_gate")).unwrap();
        assert_eq!(
            spec.row(&r, &a, &b, 0.0).unwrap(),
            format!("{lo:.3}\t{gate:.3}")
        );
    }
}

#[test]
fn the_gate_column_needs_global_mode_and_the_learned_settings() {
    let (pa, pb) = (
        prep(load_gate("d1q90r_.pdb")),
        prep(load_gate("d4pv1d1.pdb")),
    );
    let spec = OutputSpec::new(FormatMode::Tsv, Some("prob,prob_gate")).unwrap();
    let params = icarus::align::AlignParams {
        mode: icarus::align::Mode::Local,
        ..Default::default()
    };
    let mut w = icarus::dp::DpWork::default();
    let rl = icarus::align::align_pair(&pa, &pb, &params, &mut w);
    assert_eq!(spec.row(&rl, &pa, &pb, 0.0).unwrap(), "NA\tNA");
    let (r, a, b) = aligned(load_gate("d1q90r_.pdb"), load_gate("d4pv1d1.pdb"));
    let other = OutputSpec::new(FormatMode::Tsv, Some("prob,prob_gate"))
        .unwrap()
        .with_prob_learned(false);
    assert_eq!(other.row(&r, &a, &b, 0.0).unwrap(), "NA\tNA");
    // JSON Lines: the gate beside the probability, null with it
    let line = OutputSpec::new(FormatMode::Jsonl, None)
        .unwrap()
        .row(&r, &a, &b, 0.0)
        .unwrap();
    let v: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(v["scores"]["prob_gate"].as_f64(), Some(1.0));
    let none = OutputSpec::new(FormatMode::Jsonl, None)
        .unwrap()
        .with_prob_learned(false)
        .row(&r, &a, &b, 0.0)
        .unwrap();
    let v: serde_json::Value = serde_json::from_str(&none).unwrap();
    assert!(v["scores"]["prob_gate"].is_null());
}
