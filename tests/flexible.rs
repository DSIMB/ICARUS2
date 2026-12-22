//! End-to-end checks of the flexible alignment on cases with a known answer.

mod common;

use common::*;
use icarus::align::{align_pair, align_pair_with, AlignParams, Target, RIGID_EXIT};
use icarus::dp::DpWork;

#[test]
fn self_alignment_is_perfect() {
    let r = run(load("d1nls__.pdb"), load("d1nls__.pdb"));
    assert!(r.tm_flex() > 0.99, "flexible TM {}", r.tm_flex());
    assert!(r.tm_rigid() > 0.99, "rigid TM {}", r.tm_rigid());
}

#[test]
fn hinge_motion_is_recovered() {
    let a = load("d1nls__.pdb");
    let b = hinged(&a);
    let r = run(a, b);
    assert!(
        r.tm_rigid() < 0.8,
        "rigid TM should drop, got {}",
        r.tm_rigid()
    );
    assert!(
        r.tm_flex() > 0.9,
        "flexible TM {} (rigid {})",
        r.tm_flex(),
        r.tm_rigid()
    );
    assert!(r.flex.segs.len() >= 2);
}

#[test]
fn circular_permutation_is_recovered() {
    let a = load("d1nls__.pdb");
    let k = 100;
    let mut b = a.clone();
    let rot = |v: &mut Vec<_>| v.rotate_left(k);
    rot(&mut b.ca);
    b.seq.rotate_left(k);
    b.resn.rotate_left(k);
    b.resid.rotate_left(k);
    b.bfac.rotate_left(k);
    b.backbone.rotate_left(k);
    let r = run(a, b);
    assert!(
        r.tm_flex() > 0.9,
        "flexible TM {} (rigid {})",
        r.tm_flex(),
        r.tm_rigid()
    );
}

#[test]
fn lectin_circular_permutation_pair() {
    // concanavalin A vs pea lectin (RIPC): related by a circular permutation
    let r = run(load("d1nls__.pdb"), load("d2bqpa_.pdb"));
    assert!(r.tm_rigid() < 0.6, "rigid TM {}", r.tm_rigid());
    assert!(r.tm_flex() > 0.85, "flexible TM {}", r.tm_flex());
}

#[test]
fn zero_budgets_do_not_panic() {
    let p = AlignParams {
        per_node: 0,
        max_seeds: 0,
        ..AlignParams::default()
    };
    let mut w = DpWork::default();
    let r = align_pair(
        &prep(load("d1nls__.pdb")),
        &prep(load("d2bqpa_.pdb")),
        &p,
        &mut w,
    );
    assert!(
        r.tm_flex() >= 0.0 && r.tm_flex() <= 1.0,
        "flexible TM {}",
        r.tm_flex()
    );
}

#[test]
fn automatic_body_count() {
    let p = AlignParams::default();
    let mut w = DpWork::default();
    let a = load("d1nls__.pdb");
    // identical structures: one rigid body
    let r = align_pair(&prep(a.clone()), &prep(a.clone()), &p, &mut w);
    assert_eq!(r.flex.segs.len(), 1, "self alignment bodies");
    assert!(r.tm_flex() > 0.99, "self flexible TM {}", r.tm_flex());
    // one hinge: two bodies (three at most if the PU cut is off the hinge)
    let r = align_pair(&prep(a.clone()), &prep(hinged(&a)), &p, &mut w);
    let n = r.flex.segs.len();
    assert!((2..=3).contains(&n), "hinge bodies {n}");
    assert!(r.tm_flex() > 0.9, "hinge flexible TM {}", r.tm_flex());
}

#[test]
fn shared_transform_keeps_a_small_permuted_segment() {
    // the last 18 residues of ConA moved to the N-terminus, coordinates
    // unchanged: every residue can be aligned with one superposition, but the
    // moved segment needs a body of its own to break the sequence order
    let a = load("d1nls__.pdb");
    let (n, k) = (a.len(), 219);
    let mut b = a.clone();
    b.ca.rotate_left(k);
    b.seq.rotate_left(k);
    b.resn.rotate_left(k);
    b.resid.rotate_left(k);
    b.bfac.rotate_left(k);
    b.backbone.rotate_left(k);
    let exact = |shared: f64| {
        let p = AlignParams {
            shared_bodies: shared,
            ..AlignParams::default()
        };
        let r = align_pair(
            &prep(a.clone()),
            &prep(b.clone()),
            &p,
            &mut DpWork::default(),
        );
        let pairs = r
            .flex
            .pairs
            .iter()
            .map(|&(i, j)| if r.reversed { (j, i) } else { (i, j) });
        pairs
            .filter(|&(i, j)| j as usize == (i as usize + n - k) % n)
            .count()
    };
    let (off, on) = (exact(0.0), exact(3.0));
    assert!(
        on >= n - 7,
        "shared transforms: {on} of {n} residues on their copy"
    );
    assert!(on > off, "shared {on} vs independent bodies {off}");
}

#[test]
fn shared_transforms_give_a_rigid_group_one_superposition() {
    // concanavalin A vs pea lectin: the circular permutation moves together
    // in 3D, so its two halves form one rigid group; the group pays one
    // chance score, so it gets one superposition instead of pieces with
    // slightly different ones
    let p = AlignParams {
        shared_bodies: 3.0,
        ..AlignParams::default()
    };
    let r = align_pair(
        &prep(load("d1nls__.pdb")),
        &prep(load("d2bqpa_.pdb")),
        &p,
        &mut DpWork::default(),
    );
    assert!(r.tm_flex() > 0.85, "flexible TM {}", r.tm_flex());
    assert_eq!(r.flex.segs.len(), 2, "bodies");
    let (x, y) = (&r.flex.segs[0].tr, &r.flex.segs[1].tr);
    assert!(x.r == y.r && x.t == y.t, "one superposition");
}

#[test]
fn thorough_rigid_search_only_raises_the_rigid_score() {
    let cona = load("d1nls__.pdb");
    let mut w = DpWork::default();
    for other in [hinged(&cona), load("d2bqpa_.pdb")] {
        let (a, b) = (prep(cona.clone()), prep(other));
        let base = align_pair(&a, &b, &AlignParams::default(), &mut w);
        let p = AlignParams {
            rigid_search: 16,
            ..AlignParams::default()
        };
        let more = align_pair(&a, &b, &p, &mut w);
        // one body over the whole chain that was peeled, scoring no less
        assert_eq!(more.rigid.segs.len(), 1);
        let len = if more.rigid_reversed {
            b.len()
        } else {
            a.len()
        };
        assert_eq!((more.rigid.segs[0].qs, more.rigid.segs[0].qe), (0, len - 1));
        assert!(
            more.rigid.raw >= base.rigid.raw - 1e-9,
            "{} < {}",
            more.rigid.raw,
            base.rigid.raw
        );
    }
}

#[test]
fn early_exit_returns_rigid_solutions_and_still_finds_a_hinge() {
    let p = AlignParams {
        rigid_exit: RIGID_EXIT,
        ..AlignParams::default()
    };
    let mut w = DpWork::default();
    let a = load("d1nls__.pdb");
    // identical structures: the rigid solution is returned as it is found,
    // and the other structure is not peeled
    let r = align_pair(&prep(a.clone()), &prep(a.clone()), &p, &mut w);
    assert_eq!(r.flex.segs.len(), 1, "self alignment bodies");
    assert!(r.tm_flex() > 0.99, "self flexible TM {}", r.tm_flex());
    assert!(!r.reversed && !r.rigid_reversed);
    // a hinge: the half that needs a superposition of its own is seen
    let r = align_pair(&prep(a.clone()), &prep(hinged(&a)), &p, &mut w);
    assert!(r.flex.segs.len() >= 2, "hinge bodies {}", r.flex.segs.len());
    assert!(r.tm_flex() > 0.9, "hinge flexible TM {}", r.tm_flex());
    // a circular permutation: the rigid solution is poor, nothing exits
    let q = AlignParams::default();
    let (x, y) = (prep(a), prep(load("d2bqpa_.pdb")));
    let (with, without) = (
        align_pair(&x, &y, &p, &mut w),
        align_pair(&x, &y, &q, &mut w),
    );
    assert_eq!(with.flex.pairs, without.flex.pairs);
}

#[test]
fn a_target_built_beforehand_changes_nothing() {
    let (a, b) = (prep(load("d1nls__.pdb")), prep(load("d2bqpa_.pdb")));
    let p = AlignParams::default();
    let mut w = DpWork::default();
    let r1 = align_pair(&a, &b, &p, &mut w);
    let (ta, tb) = (Target::new(&a), Target::new(&b));
    let r2 = align_pair_with(&a, &b, Some(&ta), Some(&tb), &p, &mut w);
    assert_eq!(r1.flex.pairs, r2.flex.pairs);
    assert_eq!(r1.rigid.pairs, r2.rigid.pairs);
    assert_eq!((r1.reversed, r1.flex.raw), (r2.reversed, r2.flex.raw));
}

#[test]
fn principal_frames_make_the_alignment_independent_of_the_input_frame() {
    let p = AlignParams {
        canonical: true,
        ..AlignParams::default()
    };
    let mut w = DpWork::default();
    let (a, b) = (load("d1nls__.pdb"), load("d2bqpa_.pdb"));
    let base = align_pair(&prep(a.clone()), &prep(b.clone()), &p, &mut w);
    // each structure moved by a rigid motion of its own
    let (mut a2, mut b2) = (a.clone(), b.clone());
    let u = [0.6, 0.0, 0.8];
    transform_residues(&mut a2, 0, &rotation_about([3.0, -7.0, 11.0], u, 77.0));
    transform_residues(
        &mut b2,
        0,
        &rotation_about([-20.0, 5.0, 1.0], [0.0, 1.0, 0.0], 203.0),
    );
    let (pa, pb) = (prep(a2), prep(b2));
    let moved = align_pair(&pa, &pb, &p, &mut w);
    assert_eq!(base.flex.pairs, moved.flex.pairs);
    assert_eq!(base.rigid.pairs, moved.rigid.pairs);
    assert_eq!(base.reversed, moved.reversed);
    assert!((base.flex.raw - moved.flex.raw).abs() < 1e-6);
    // the transforms are those of the moved coordinates
    let (mv, fx) = if moved.reversed {
        (&pb, &pa)
    } else {
        (&pa, &pb)
    };
    let st = icarus::output::stats(&moved.flex, mv, fx, moved.lnorm);
    assert!(st.tm_min > 0.5, "flexible TM {}", st.tm_min);
}
