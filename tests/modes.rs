//! Alignment modes: which chains are aligned end to end (global, local,
//! gloloc, locglo), on cases with a known answer.

mod common;

use common::*;
use icarus::align::{align_pair, AlignParams, Mode, PairResult};
use icarus::dp::DpWork;
use icarus::prep::Prepared;
use icarus::structure::Structure;
use icarus::summary::{self, Finding, Summary};

/// Residues `keep` of `s` (C-alpha and backbone only).
fn slice(s: &Structure, keep: impl Fn(usize) -> bool) -> Structure {
    let idx: Vec<usize> = (0..s.len()).filter(|&i| keep(i)).collect();
    Structure {
        name: format!("{}_part", s.name),
        chain: s.chain.clone(),
        seq: idx.iter().map(|&i| s.seq[i]).collect(),
        resn: idx.iter().map(|&i| s.resn[i]).collect(),
        ca: idx.iter().map(|&i| s.ca[i]).collect(),
        resid: idx.iter().map(|&i| s.resid[i]).collect(),
        bfac: idx.iter().map(|&i| s.bfac[i]).collect(),
        backbone: idx.iter().map(|&i| s.backbone[i]).collect(),
        atoms: Vec::new(),
        ..Default::default()
    }
}

/// Pea lectin residues 1-103: the half that matches concanavalin A 123-232.
fn pea_half() -> Structure {
    let pea = load("d2bqpa_.pdb");
    slice(&pea, |i| pea.resid[i].num <= 103)
}

/// `s` followed by an ideal 30-residue helix, 80 Å away: a flank related to
/// nothing in the (all-beta) lectins.
fn with_far_helix(s: &Structure) -> Structure {
    let mut out = s.clone();
    let last = s.resid.last().unwrap().num;
    for k in 0..30 {
        let a = (100.0f64 * k as f64).to_radians();
        out.ca
            .push([80.0 + 2.3 * a.cos(), 2.3 * a.sin(), 1.5 * k as f64]);
        out.seq.push(b'A');
        out.resn.push(*b"ALA");
        out.resid.push(icarus::structure::ResId {
            num: last + 1 + k,
            icode: b' ',
        });
        out.bfac.push(0.0);
        out.backbone.push(Default::default());
    }
    out
}

fn align(a: Structure, b: Structure, mode: Mode) -> (PairResult, Prepared, Prepared) {
    let (pa, pb) = (prep(a), prep(b));
    let p = AlignParams {
        mode,
        ..AlignParams::default()
    };
    let r = align_pair(&pa, &pb, &p, &mut DpWork::default());
    (r, pa, pb)
}

fn summarise(a: Structure, b: Structure, mode: Mode) -> Summary {
    let (r, pa, pb) = align(a, b, mode);
    summary::build(&r, &pa, &pb, [None, None])
}

/// Author numbers of the structure-2 residues aligned within 5 Å.
fn core_partners(s: &Summary) -> Vec<i32> {
    s.columns
        .iter()
        .filter(|c| c.dist.is_some_and(|d| d <= 5.0))
        .filter_map(|c| s.idx(c, 2))
        .map(|j| s.input(2).resid[j].num)
        .collect()
}

#[test]
fn gloloc_finds_a_domain_inside_a_longer_chain() {
    let s = summarise(pea_half(), load("d1nls__.pdb"), Mode::Gloloc);
    assert_eq!(s.mode, Mode::Gloloc);
    // normalised by the half, the query aligned end to end
    assert_eq!(s.scores.lnorm, s.input(1).length);
    assert!(s.scores.tm_flex > 0.8, "tm_flex {}", s.scores.tm_flex);
    let partners = core_partners(&s);
    let inside = partners.iter().filter(|&&n| n >= 115).count();
    assert!(
        inside * 10 >= partners.len() * 9,
        "{inside} of {} core partners in ConA 115-237",
        partners.len()
    );
}

#[test]
fn locglo_mirrors_gloloc() {
    let g = summarise(pea_half(), load("d1nls__.pdb"), Mode::Gloloc);
    let l = summarise(load("d1nls__.pdb"), pea_half(), Mode::Locglo);
    assert_eq!(l.scores.lnorm, l.input(2).length);
    assert!(
        (g.scores.tm_flex - l.scores.tm_flex).abs() < 1e-9,
        "gloloc {} vs locglo {}",
        g.scores.tm_flex,
        l.scores.tm_flex
    );
    assert_eq!(g.bodies.len(), l.bodies.len());
}

#[test]
fn flanks_of_a_local_chain_are_outside_the_hit() {
    let terminal_ext_of_2 = |s: &Summary| {
        s.findings
            .iter()
            .any(|f| matches!(f, Finding::TerminalExtension { gap } if gap.structure == 2))
    };
    // ConA 1-122 has no partner in the half
    let global = summarise(pea_half(), load("d1nls__.pdb"), Mode::Global);
    assert!(terminal_ext_of_2(&global));
    assert!(global.gaps.iter().all(|g| !g.outside_hit));
    let gloloc = summarise(pea_half(), load("d1nls__.pdb"), Mode::Gloloc);
    assert!(!terminal_ext_of_2(&gloloc));
    assert!(gloloc
        .gaps
        .iter()
        .any(|g| g.structure == 2 && g.outside_hit && g.length > 50));
}

#[test]
fn local_leaves_an_unrelated_flank_out() {
    let query = with_far_helix(&pea_half());
    let n = query.len();
    let helix = n - 30..n;
    let s = summarise(query.clone(), load("d1nls__.pdb"), Mode::Local);
    for i in helix.clone() {
        assert!(
            s.gaps
                .iter()
                .any(|g| g.structure == 1 && g.outside_hit && g.s <= i && i <= g.e),
            "helix residue {i} should be outside the hit: {:?}",
            s.gaps
        );
    }
    // the domain itself is still found
    let partners = core_partners(&s);
    assert!(partners.len() >= 60, "{} core pairs", partners.len());
    // in global mode the helix is part of the alignment's scope
    let g = summarise(query, load("d1nls__.pdb"), Mode::Global);
    assert!(g.gaps.iter().all(|x| !x.outside_hit));
}

#[test]
fn local_scores_are_normalised_by_the_hit() {
    let (r, pa, pb) = align(pea_half(), load("d1nls__.pdb"), Mode::Local);
    assert_eq!(r.lnorm, icarus::align::LOCAL_D0_LEN);
    let s = summary::build(&r, &pa, &pb, [None, None]);
    assert!(s.scores.lnorm <= pa.len().min(pb.len()));
    assert!((s.scores.tm_flex - s.scores.alntmscore).abs() < 1e-12);
    assert!(s.scores.tm_flex > 0.8, "tm_flex {}", s.scores.tm_flex);
}

#[test]
fn gloloc_with_the_shorter_query_aligns_like_global() {
    // same search, same normalisation (the shorter chain): only the report of
    // the local structure's flanks differs
    let (g, _, _) = align(pea_half(), load("d1nls__.pdb"), Mode::Global);
    let (l, _, _) = align(pea_half(), load("d1nls__.pdb"), Mode::Gloloc);
    assert_eq!(g.flex.pairs, l.flex.pairs);
    assert_eq!(g.flex.raw, l.flex.raw);
    assert_eq!(g.rigid.raw, l.rigid.raw);
}

#[test]
fn global_is_the_default_mode() {
    assert_eq!(AlignParams::default().mode, Mode::Global);
    let (a, b) = (load("d1nls__.pdb"), load("d2bqpa_.pdb"));
    let (r, _, _) = align(a.clone(), b.clone(), Mode::Global);
    let d = run(a, b);
    assert_eq!(r.flex.raw, d.flex.raw);
    assert_eq!(r.rigid.raw, d.rigid.raw);
}
