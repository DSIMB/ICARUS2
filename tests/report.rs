//! The terminal report of `icarus align`.

mod common;

use common::*;
use icarus::render::terminal::{render, RenderOpts};
use icarus::summary::{self, Summary};

fn lectin() -> Summary {
    let (r, a, b) = aligned(load("d1nls__.pdb"), load("d2bqpa_.pdb"));
    summary::build(
        &r,
        &a,
        &b,
        [
            Some(data("d1nls__.pdb").as_path()),
            Some(data("d2bqpa_.pdb").as_path()),
        ],
    )
}

fn plain(s: &Summary) -> String {
    render(s, &RenderOpts::default())
}

/// Sequence of `name` in the alignment blocks, the lines being laid out as
/// "  <name padded to wn> <number padded to wnum> <sequence> <number>".
fn aligned_row(s: &Summary, txt: &str, name: &str) -> String {
    let wn = s.inputs.iter().map(|i| i.name.len()).max().unwrap().max(4);
    let wnum = s
        .inputs
        .iter()
        .flat_map(|i| i.resid.iter())
        .map(|r| r.to_string().len())
        .max()
        .unwrap();
    let head = format!("  {name:<wn$} ");
    let aln = &txt[txt.find("ALIGNMENT").unwrap()..];
    aln.lines()
        .filter(|l| l.starts_with(&head))
        .map(|l| {
            l[2 + wn + 1 + wnum + 1..]
                .split(' ')
                .next()
                .unwrap()
                .to_string()
        })
        .collect()
}

#[test]
fn plain_report_has_every_section_and_no_colour() {
    let s = lectin();
    let txt = plain(&s);
    for h in [
        "STRUCTURES",
        "FINDINGS",
        "SCORES",
        "PROTEIN UNITS",
        "RIGID BODIES",
        "TOPOLOGY",
        "ALIGNMENT",
    ] {
        assert!(txt.contains(h), "missing {h}");
    }
    assert!(!txt.contains('\x1b'));
    assert!(txt.contains("circular permutation"));
    assert!(txt.contains("B1") && txt.contains("B2") && txt.contains("PU1"));
    assert!(txt.contains("d1nls__.pdb"));
    assert!(txt.contains("tm_rigid_max"));
}

#[test]
fn coloured_report_uses_ansi_codes() {
    let s = lectin();
    let txt = render(
        &s,
        &RenderOpts {
            color: true,
            ..Default::default()
        },
    );
    assert!(txt.contains("\x1b["));
}

#[test]
fn alignment_rows_reassemble_the_sequences() {
    let s = lectin();
    let txt = plain(&s);
    for label in [1, 2] {
        let row = aligned_row(&s, &txt, &s.input(label).name);
        assert_eq!(row, s.row(label), "structure {label}");
    }
}

#[test]
fn a_narrow_terminal_narrows_the_alignment() {
    let s = lectin();
    let txt = render(
        &s,
        &RenderOpts {
            term_width: Some(64),
            ..Default::default()
        },
    );
    let rigid = &s.input(s.rigid).name;
    let aln = &txt[txt.find("ALIGNMENT").unwrap()..];
    for l in aln.lines().filter(|l| l.starts_with(&format!("  {rigid}"))) {
        assert!(l.chars().count() <= 64, "{l}");
    }
    assert_eq!(aligned_row(&s, &txt, rigid), s.row(s.rigid));
}

#[test]
fn files_and_timing_are_listed() {
    let s = lectin();
    let txt = render(
        &s,
        &RenderOpts {
            files: vec![("out/x.pdb".into(), "both structures".into())],
            timing: Some((20.0, 150.0)),
            ..Default::default()
        },
    );
    assert!(txt.contains("FILES"));
    assert!(txt.contains("out/x.pdb"));
    assert!(txt.contains("done in 0.17 s"));
}

#[test]
fn topology_labels_survive_a_very_short_body_without_colour() {
    let mut s = lectin();
    s.bodies[0].e = 0;
    s.bodies[1].s = 1;
    let txt = plain(&s);
    let topology = txt
        .split("TOPOLOGY")
        .nth(1)
        .unwrap()
        .split("ALIGNMENT")
        .next()
        .unwrap();
    let row = topology
        .lines()
        .find(|l| l.contains(&s.input(s.peeled).name))
        .unwrap();
    assert!(row.contains("B1") && row.contains("B2"), "{row}");
}

#[test]
fn findings_describe_fits_without_claiming_evolutionary_insertions_or_real_hinges() {
    let s = lectin();
    let txt = plain(&s);
    assert!(!txt.contains("no counterpart"), "{txt}");
    assert!(
        !txt.contains("the termini of"),
        "body-span endpoints must not be described as physical termini: {txt}"
    );
    assert!(!txt.contains("keeps the chain connected"), "{txt}");
    assert!(
        txt.contains("unmatched") && txt.contains("heuristic"),
        "{txt}"
    );
}

#[test]
fn gain_below_threshold_is_not_rounded_to_threshold() {
    let mut s = lectin();
    s.findings = vec![summary::Finding::FlexibilityGain {
        bodies: 2,
        rigid: 0.392,
        flexible: 0.624,
        conn_gain: 0.09797789,
        clear: false,
    }];
    let txt = plain(&s);
    assert!(txt.contains("+0.0980") && txt.contains("below"), "{txt}");
}
