//! The structured summary of real alignments.

mod common;

use common::*;
use icarus::output;
use icarus::summary::{self, GapKind, Summary};

fn lectin() -> Summary {
    let (r, a, b) = aligned(load("d1nls__.pdb"), load("d2bqpa_.pdb"));
    summary::build(&r, &a, &b, [None, None])
}

#[test]
fn bodies_are_numbered_along_the_peeled_sequence_and_cover_it() {
    let s = lectin();
    let pe = s.input(s.peeled);
    assert!(s.bodies.len() >= 2);
    for (k, b) in s.bodies.iter().enumerate() {
        assert_eq!(b.number, k + 1);
    }
    assert_eq!(s.bodies[0].s, 0);
    assert_eq!(s.bodies.last().unwrap().e, pe.length - 1);
    for w in s.bodies.windows(2) {
        assert_eq!(w[0].e + 1, w[1].s, "bodies are contiguous");
    }
    let mut order = s.body_order.clone();
    order.sort_unstable();
    assert_eq!(order, (1..=s.bodies.len()).collect::<Vec<_>>());
}

#[test]
fn lectin_bodies_are_permuted_along_the_rigid_structure() {
    let s = lectin();
    assert_eq!(s.peeled, 2, "d2bqpa_ is cut into bodies");
    assert_eq!(s.body_order, vec![2, 1]);
}

#[test]
fn columns_hold_every_residue_once() {
    let s = lectin();
    for label in [1, 2] {
        let idx: Vec<usize> = s.columns.iter().filter_map(|c| s.idx(c, label)).collect();
        let mut sorted = idx.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            (0..s.input(label).length).collect::<Vec<_>>(),
            "structure {label}"
        );
        if label == s.rigid {
            assert_eq!(idx, sorted, "the rigid structure keeps its order");
        }
    }
    let row1 = s.row(1);
    assert_eq!(row1.len(), s.columns.len());
    assert_eq!(row1.replace('-', ""), s.inputs[0].sequence);
}

#[test]
fn scores_match_the_tsv_record() {
    let (r, a, b) = aligned(load("d1nls__.pdb"), load("d2bqpa_.pdb"));
    let s = summary::build(&r, &a, &b, [None, None]);
    let f = output::legacy_fields(&r, &a, &b);
    assert_eq!(format!("{:.4}", s.scores.tm_flex), f[4]);
    assert_eq!(format!("{:.4}", s.scores.tm_rigid_max), f[8]);
    assert_eq!(format!("{:.4}", s.scores.tm_conn), f[9]);
    assert_eq!(s.scores.n_aligned.to_string(), f[12]);
    let shares: f64 = s.bodies.iter().map(|b| b.tm_share).sum();
    assert!(
        (shares - s.scores.tm_flex).abs() < 1e-9,
        "{shares} vs {}",
        s.scores.tm_flex
    );
}

/// A summary built with the significance computed beforehand, or without the
/// probability of homology, is the summary `build` gives, but for the
/// probability left out.
#[test]
fn summaries_built_with_their_significance_or_without_the_probability_agree() {
    let (r, a, b) = aligned(load("d1nls__.pdb"), load("d2bqpa_.pdb"));
    let full = summary::build(&r, &a, &b, [None, None]);
    let g = output::significance(&r, &a, &b);
    assert_eq!(full.scores.significance, g);
    let with = summary::build_with(&r, &a, &b, [None, None], Some(g), true);
    let json = |s: &Summary| serde_json::to_value(s).unwrap();
    assert_eq!(json(&with), json(&full));
    assert!(full.scores.prob.is_some());
    let mut none = json(&summary::build_no_prob(&r, &a, &b, [None, None]));
    for key in ["prob", "prob_logodds", "prob_gate"] {
        assert!(none["scores"][key].is_null(), "{key}");
        none["scores"][key] = json(&full)["scores"][key].clone();
    }
    assert_eq!(none, json(&full));
}

#[test]
fn gaps_find_the_lectin_insertion() {
    let s = lectin();
    assert!(
        s.gaps
            .iter()
            .any(|g| g.structure == 1 && g.kind == GapKind::Internal && g.length >= 5),
        "{:?}",
        s.gaps
    );
}

#[test]
fn self_alignment_has_one_body_and_no_gap() {
    let (r, a, b) = aligned(load("d1nls__.pdb"), load("d1nls__.pdb"));
    let s = summary::build(&r, &a, &b, [None, None]);
    assert_eq!(s.bodies.len(), 1);
    assert_eq!(s.body_order, vec![1]);
    assert!(s.gaps.is_empty(), "{:?}", s.gaps);
}
use icarus::summary::{classify_order, Finding, Topology};

#[test]
fn order_classification() {
    assert_eq!(classify_order(&[]), Topology::Sequential);
    assert_eq!(classify_order(&[1]), Topology::Sequential);
    assert_eq!(classify_order(&[1, 2, 3]), Topology::Sequential);
    assert_eq!(classify_order(&[2, 5, 9]), Topology::Sequential);
    assert_eq!(classify_order(&[2, 1]), Topology::CircularPermutation);
    assert_eq!(classify_order(&[2, 3, 1]), Topology::CircularPermutation);
    assert_eq!(classify_order(&[3, 1, 2]), Topology::CircularPermutation);
    assert_eq!(classify_order(&[5, 9, 2]), Topology::CircularPermutation);
    assert_eq!(classify_order(&[1, 3, 2]), Topology::NonSequential);
    assert_eq!(classify_order(&[3, 2, 1]), Topology::NonSequential);
}

#[test]
fn lectin_is_a_supported_circular_permutation() {
    let s = lectin();
    assert_eq!(s.topology, Topology::CircularPermutation);
    match &s.findings[0] {
        Finding::CircularPermutation {
            order,
            supported,
            peeled_termini_meet,
            rigid_termini_at,
            ..
        } => {
            assert_eq!(order, &vec![2, 1]);
            assert!(supported, "junction B1|B2 should be chain-connected");
            assert!(peeled_termini_meet.is_some());
            assert!(rigid_termini_at.is_some());
        }
        f => panic!("first finding {f:?}"),
    }
    assert!(s.codes().starts_with("CP+"), "{}", s.codes());
    assert!(s.n_indels() >= 1);
    assert_eq!(s.junctions.len(), s.bodies.len() - 1);
    assert!(!s.junctions[0].colinear);
}

#[test]
fn hinge_motion_is_reported_with_its_angle() {
    let a = load("d1nls__.pdb");
    let b = hinged(&a);
    let (r, pa, pb) = aligned(a, b);
    let s = summary::build(&r, &pa, &pb, [None, None]);
    assert_eq!(s.topology, Topology::Sequential);
    let angles: Vec<f64> = s
        .findings
        .iter()
        .filter_map(|f| match f {
            Finding::Hinge { junction } => Some(junction.angle),
            _ => None,
        })
        .collect();
    assert!(
        angles.iter().any(|a| (35.0..=65.0).contains(a)),
        "{angles:?}"
    );
    assert!(s.codes().contains("hinge:"), "{}", s.codes());
    assert!(s.max_angle() >= 35.0);
}

#[test]
fn self_alignment_has_no_finding_code() {
    let (r, a, b) = aligned(load("d1nls__.pdb"), load("d1nls__.pdb"));
    let s = summary::build(&r, &a, &b, [None, None]);
    assert_eq!(s.codes(), "-");
    assert!(matches!(
        s.findings.last(),
        Some(Finding::FlexibilityGain {
            bodies: 1,
            clear: false,
            ..
        })
    ));
}

#[test]
fn a_circularly_permuted_copy_is_found() {
    let a = load("d1nls__.pdb");
    let k = 100;
    let mut b = a.clone();
    b.ca.rotate_left(k);
    b.seq.rotate_left(k);
    b.resn.rotate_left(k);
    b.resid.rotate_left(k);
    b.bfac.rotate_left(k);
    b.backbone.rotate_left(k);
    let (r, pa, pb) = aligned(a, b);
    let s = summary::build(&r, &pa, &pb, [None, None]);
    assert_eq!(s.topology, Topology::CircularPermutation);
    // the rotation joins the old termini (12.6 Å apart) as sequence
    // neighbours: a broken chain, so the permutation is not supported
    assert!(s.codes().starts_with("CP-"), "{}", s.codes());
}

use icarus::align::{align_pair, junction_ok, AlignParams, PairResult};
use icarus::dp::DpWork;
use icarus::prep::Prepared;

/// ConA with residues 86-115 masked (low pLDDT) and the part after the loop
/// rotated by 40°, aligned onto the whole ConA with the masked copy peeled:
/// two bodies flank the masked loop, whose neighbours 85 and 116 are 18.8 Å
/// apart. `via_db`: the masked copy goes through a database first.
fn masked_loop(via_db: bool) -> (PairResult, Prepared, Prepared) {
    let t = load("d1nls__.pdb");
    let mut q = t.clone();
    for i in 0..q.len() {
        q.bfac[i] = if (86..=115).contains(&q.resid[i].num) {
            30.0
        } else {
            90.0
        };
    }
    q.mask_low_confidence(70.0);
    assert_eq!(q.len(), 207);
    let h = q.resid.iter().position(|r| r.num == 116).unwrap();
    let hinge = rotation_about(q.ca[h], [0.0, 0.0, 1.0], 40.0);
    transform_residues(&mut q, h, &hinge);
    let mut pq = prep(q);
    if via_db {
        let d = tempfile::tempdir().unwrap();
        let db = d.path().join("q.icdb");
        icarus::db::write_db(&db, &[pq], Some(70.0)).unwrap();
        pq = icarus::db::read_db(&db).unwrap().remove(0);
    }
    let pt = prep(t);
    let p = AlignParams {
        both_directions: false,
        ..AlignParams::default()
    };
    let r = align_pair(&pq, &pt, &p, &mut DpWork::default());
    (r, pq, pt)
}

#[test]
fn bodies_flanking_a_masked_loop_are_connected() {
    for via_db in [false, true] {
        let (r, q, t) = masked_loop(via_db);
        let s = summary::build(&r, &q, &t, [None, None]);
        assert_eq!(s.peeled, 1);
        let spans: Vec<(&str, &str)> = s
            .bodies
            .iter()
            .map(|b| (b.start.resid.as_str(), b.end.resid.as_str()))
            .collect();
        assert_eq!(spans, [("1", "85"), ("116", "237")], "via_db {via_db}");
        let j = &s.junctions[0];
        let pa = j.peeled_anchors.as_ref().unwrap();
        assert_eq!((pa[0].resid.as_str(), pa[1].resid.as_str()), ("85", "116"));
        // adjacent in the masked chain, 31 steps apart in the sequence
        assert_eq!((pa[0].pos, pa[1].pos), (85, 86));
        assert_eq!(j.sequence_separation, Some(31));
        assert_eq!(j.distance_limit, Some(25.0));
        let d = j.distance.unwrap();
        assert!((d - 18.8).abs() < 0.1, "{d}");
        // the rule on array indices (separation 1: 6 Å) would break the chain
        assert!(!junction_ok(d, 1));
        assert!(j.connected, "via_db {via_db}");
        assert!(s.codes().contains("hinge:1"), "{}", s.codes());
        // both bodies form the connected run: every residue within tm_conn
        assert_eq!(s.scores.n_conn, 2);
        let all = 207.0 / 237.0;
        assert!(
            (s.scores.tm_conn - all).abs() < 0.01,
            "{}",
            s.scores.tm_conn
        );
        assert_eq!(
            output::conn_solution(&r, &q, &t).bodies,
            "1-85:1-85,116-237:116-237"
        );
    }
}

#[test]
fn rigid_groups_screw_motion_and_per_body_scores() {
    let a = load("d1nls__.pdb");
    let b = hinged(&a);
    let (r, pa, pb) = aligned(a, b);
    let s = summary::build(&r, &pa, &pb, [None, None]);
    assert_eq!(s.superpositions, 2);
    assert_eq!(s.rigid_groups.len(), 2);
    assert!(s.rigid_groups[0].motion_against_group1.is_none());
    let mot = s.rigid_groups[1]
        .motion_against_group1
        .expect("second group screw motion");
    assert!((35.0..=65.0).contains(&mot.turn_deg), "{mot:?}");
    assert!(s.max_group_turn() >= 35.0);
    assert!(s.rigid_transform.is_some());
    assert!(s.scores.rigid_n_core > 0);
    assert!(s.scores.rigid_rmsd_core >= 0.0);
    assert!(s.scores.tm_flex_max >= s.scores.tm_rigid_max);
    for body in &s.bodies {
        assert!(
            body.tm_body >= 0.5,
            "body {} tm_body {}",
            body.number,
            body.tm_body
        );
        assert!(body.group == 1 || body.group == 2);
    }
}

#[test]
fn local_deviations_detect_displaced_loop_inside_rigid_body() {
    let a = load("d1nls__.pdb");
    let mut b = a.clone();
    // Displace an internal 10-residue loop by 16 Å while leaving the rest identical.
    for p in &mut b.ca[60..70] {
        p[0] += 16.0;
    }
    let (r, pa, pb) = aligned(a, b);
    let s = summary::build(&r, &pa, &pb, [None, None]);
    assert_eq!(s.bodies.len(), 1);
    assert!(s.scores.n_distant >= 5, "n_distant={}", s.scores.n_distant);
    assert!(s.scores.max_dist >= 12.0, "max_dist={}", s.scores.max_dist);
    assert!(
        s.local_deviations
            .iter()
            .any(|d| d.length >= 5 && d.max_dist >= 12.0),
        "{:?}",
        s.local_deviations
    );
}

#[test]
fn reference_pinning_holds_the_requested_structure_fixed() {
    let pa = prep(load("d1nls__.pdb"));
    let pb = prep(load("d2bqpa_.pdb"));
    let mut wk = DpWork::default();
    let p1 = AlignParams {
        reference: icarus::align::Reference::First,
        ..AlignParams::default()
    };
    let r1 = align_pair(&pa, &pb, &p1, &mut wk);
    let s1 = summary::build(&r1, &pa, &pb, [None, None]);
    assert_eq!((s1.rigid, s1.peeled), (1, 2));
    assert!(s1.other_direction.is_none());

    let p2 = AlignParams {
        reference: icarus::align::Reference::Second,
        ..AlignParams::default()
    };
    let r2 = align_pair(&pa, &pb, &p2, &mut wk);
    let s2 = summary::build(&r2, &pa, &pb, [None, None]);
    assert_eq!((s2.rigid, s2.peeled), (2, 1));
    assert!(s2.other_direction.is_none());

    let ra = align_pair(&pa, &pb, &AlignParams::default(), &mut wk);
    let sa = summary::build(&ra, &pa, &pb, [None, None]);
    assert!(sa.other_direction.is_some());
}

#[test]
fn gaps_split_across_plddt_masked_chain_breaks() {
    let t = load("d1nls__.pdb");
    let mut q = t.clone();
    // Mask residues 100..=140 and displace 95..=99 and 141..=145 so they stay unaligned.
    for i in 0..q.len() {
        let num = q.resid[i].num;
        q.bfac[i] = if (100..=140).contains(&num) {
            20.0
        } else {
            95.0
        };
        if (95..=99).contains(&num) || (141..=145).contains(&num) {
            q.ca[i][0] += 80.0;
        }
    }
    q.mask_low_confidence(70.0);
    let (r, pq, pt) = aligned(q, t);
    let s = summary::build(&r, &pq, &pt, [None, None]);
    // No gap of structure 1 may jump across the removed 100..=140 residues.
    for g in s.gaps.iter().filter(|g| g.structure == 1) {
        let span = g.end.resid.parse::<i32>().unwrap() - g.start.resid.parse::<i32>().unwrap() + 1;
        assert!(
            span <= g.length as i32 + 2,
            "gap {:?} spans masked residues (resid span {span} vs length {})",
            g,
            g.length
        );
    }
}
