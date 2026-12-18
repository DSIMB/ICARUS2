//! The report printed by `icarus align`: coloured on a terminal, plain in
//! `.report.txt`.

use std::fmt::Write as _;

use console::Style;

use crate::align::Mode;
use crate::evalue;
use crate::summary::{track_char, Column, Finding, Gap, GapKind, Input, Link, Summary, INDEL_MIN};

/// xterm-256 colours of the bodies B1…B6 (nearest to `BODY_HEX`).
const BODY_256: [u8; 6] = [25, 214, 36, 175, 74, 166];
/// Colour-blind-safe colours of the bodies B1…B6 (Okabe–Ito); the PyMOL and
/// ChimeraX scripts use the same.
pub const BODY_HEX: [&str; 6] = [
    "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00",
];
const GREY: u8 = 244;
const RED: u8 = 203;
const BLUE: u8 = 75;
const GOLD: u8 = 178;
const GREEN: u8 = 71;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ReportDetail {
    Brief,
    #[default]
    Full,
}

/// What to render besides the summary.
#[derive(Debug, Clone, Default)]
pub struct RenderOpts {
    pub detail: ReportDetail,
    pub color: bool,
    /// Terminal width in columns (None: 60 residues per alignment line).
    pub term_width: Option<usize>,
    /// Files written, with a description.
    pub files: Vec<(String, String)>,
    /// Preprocessing and alignment times (ms).
    pub timing: Option<(f64, f64)>,
}

struct Painter {
    color: bool,
}

impl Painter {
    fn paint(&self, s: &str, st: Style) -> String {
        if self.color {
            st.force_styling(true).apply_to(s).to_string()
        } else {
            s.to_string()
        }
    }

    fn code(&self, c: u8, s: &str) -> String {
        self.paint(s, Style::new().color256(c))
    }

    fn bold(&self, s: &str) -> String {
        self.paint(s, Style::new().bold())
    }

    fn dim(&self, s: &str) -> String {
        self.code(GREY, s)
    }

    fn body(&self, n: usize, s: &str) -> String {
        self.code(body_256(n), s)
    }

    fn label(&self, n: usize) -> String {
        self.body(n, &format!("B{n}"))
    }
}

fn body_256(n: usize) -> u8 {
    BODY_256[(n.max(1) - 1) % BODY_256.len()]
}

/// The full report.
pub fn render(s: &Summary, o: &RenderOpts) -> String {
    let p = Painter { color: o.color };
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} {}",
        p.bold(&format!("ICARUS {}", env!("CARGO_PKG_VERSION"))),
        p.dim("· flexible structural alignment")
    );
    let _ = writeln!(out, "{}", p.dim(&"─".repeat(78)));
    structures(&mut out, s, &p);
    if o.detail == ReportDetail::Brief {
        brief_findings(&mut out, s, &p);
        topology(&mut out, s, &p);
        let _ = writeln!(out, "\n  Use --report full for scores, residue ranges, junction tests and alignment columns.");
    } else {
        findings(&mut out, s, &p);
        scores(&mut out, s, &p);
        units_and_bodies(&mut out, s, &p);
        topology(&mut out, s, &p);
        alignment(&mut out, s, &p, o.term_width);
    }
    if !o.files.is_empty() {
        section(&mut out, &p, "FILES");
        let w = o.files.iter().map(|(f, _)| f.len()).max().unwrap_or(0);
        for (f, d) in &o.files {
            let _ = writeln!(out, "  {f:<w$}  {}", p.dim(d));
        }
    }
    if let Some((prep, aln)) = o.timing {
        let _ = writeln!(
            out,
            "\n{}",
            p.dim(&format!(
                "done in {:.2} s (preprocessing {prep:.1} ms, alignment {aln:.1} ms)",
                (prep + aln) / 1e3
            ))
        );
    }
    out
}

fn section(out: &mut String, p: &Painter, title: &str) {
    let _ = writeln!(out, "\n{}", p.bold(title));
}

fn chain_label(c: &str) -> &str {
    if c.is_empty() {
        "-"
    } else {
        c
    }
}

fn structures(out: &mut String, s: &Summary, p: &Painter) {
    section(out, p, "STRUCTURES");
    if s.mode != Mode::Global {
        let whole: Vec<String> = s
            .inputs
            .iter()
            .filter(|i| s.mode.end_to_end()[i.label - 1])
            .map(|i| format!("[{}]", i.label))
            .collect();
        let _ = writeln!(
            out,
            "  {}",
            p.dim(&format!(
                "mode {}: {}; unmatched parts of a local structure are outside the hit",
                s.mode.name(),
                if whole.is_empty() {
                    "both structures local".to_string()
                } else {
                    format!("{} aligned end to end, the other local", whole.join(""))
                }
            ))
        );
    }
    let wn = s.inputs.iter().map(|i| i.name.len()).max().unwrap_or(0);
    for inp in &s.inputs {
        let role = if inp.label == s.peeled {
            let n = s.bodies.len();
            format!(
                "split into {n} fitted bod{} ({})",
                if n == 1 { "y" } else { "ies" },
                s.movement()
            )
        } else {
            "reference (held fixed)".to_string()
        };
        let model_tag = if inp.models_total > 1 {
            format!(", model {} of {}", inp.model, inp.models_total)
        } else {
            String::new()
        };
        let src = match &inp.path {
            Some(path) => format!("{path}, chain {}{model_tag}", chain_label(&inp.chain)),
            None => format!("chain {}{model_tag}", chain_label(&inp.chain)),
        };
        let _ = writeln!(
            out,
            "  [{}] {:<wn$}  {:>5} res   {}   {}",
            inp.label,
            inp.name,
            inp.length,
            src,
            p.dim(&role)
        );
        for w in &inp.warnings {
            let _ = writeln!(out, "      {}  {w}", p.code(RED, "! warning"));
        }
    }
    if let Some(od) = &s.other_direction {
        let pe = s.input(s.peeled);
        let oth = s.input(od.peeled);
        // two local hits have their own lengths: only their objectives compare
        let score = |tm: f64, obj: f64, n: usize| {
            let bodies = format!("{n} bod{}", if n == 1 { "y" } else { "ies" });
            if s.mode == Mode::Local {
                format!("obj {obj:.1} ({bodies})")
            } else {
                format!("TM {tm:.3} (obj {obj:.1}, {bodies})")
            }
        };
        let _ = writeln!(
            out,
            "  {}",
            p.dim(&format!(
                "both directions tried: splitting [{}] {} scored {} vs [{}] {} {}; use --reference 1|2 to pin",
                pe.label,
                pe.name,
                score(s.scores.tm_flex, od.chosen_objective, s.bodies.len()),
                oth.label,
                oth.name,
                score(od.tm_flex, od.objective, od.n_bodies),
            ))
        );
    }
}

fn findings(out: &mut String, s: &Summary, p: &Painter) {
    section(out, p, "FINDINGS");
    let _ = writeln!(out, "  These describe this computed alignment. Bodies are fitted pieces, not established biological domains.");
    let _ = writeln!(out, "  Reordering, relative rotations and unmatched stretches do not establish evolutionary events or physical motion.");
    let group_motion_shown = s.rigid_groups.len() > 1;
    // Put the evidence limit before interpretation, including in the full view.
    for f in s
        .findings
        .iter()
        .filter(|f| matches!(f, Finding::HomologyHint { .. }))
        .chain(
            s.findings
                .iter()
                .filter(|f| !matches!(f, Finding::HomologyHint { .. })),
        )
    {
        if group_motion_shown && matches!(f, Finding::Hinge { .. }) {
            continue;
        }
        for line in finding_lines(s, f, p) {
            let _ = writeln!(out, "  {line}");
        }
    }
    if group_motion_shown {
        let g1 = &s.rigid_groups[0];
        let g_labels = |bodies: &[usize]| {
            bodies
                .iter()
                .map(|&n| p.label(n))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let pe_name = &s.input(s.peeled).name;
        for g in &s.rigid_groups[1..] {
            if let Some(m) = g.motion_against_group1 {
                let spans: Vec<String> = g
                    .bodies
                    .iter()
                    .map(|&n| {
                        let b = s.body(n);
                        format!("{}-{}", b.start.resid, b.end.resid)
                    })
                    .collect();
                let cross = if g.crossing_junctions.is_empty() {
                    String::new()
                } else {
                    let cs: Vec<String> = g
                        .crossing_junctions
                        .iter()
                        .map(|(a, b)| format!("B{a}|B{b}"))
                        .collect();
                    format!("; across {}", cs.join(", "))
                };
                let _ = writeln!(
                    out,
                    "  {}  G{} ({}, {pe_name} {}) rotates {:.0}° relative to G1 ({}) (centre shift {:.1} Å, slide {:.1} Å{cross})",
                    p.code(BLUE, "↻ relative group motion"),
                    g.number,
                    g_labels(&g.bodies),
                    spans.join(", "),
                    m.turn_deg,
                    g_labels(&g1.bodies),
                    m.centre_shift,
                    m.along_axis,
                );
            }
        }
    }
    for dev in &s.local_deviations {
        let _ = writeln!(
            out,
            "  {}  {} aligned pairs > 5 Å in {} {}-{} / {} {}-{} (up to {:.1} Å at {} / {}, mean {:.1} Å)",
            p.code(GOLD, "↔ local deviation"),
            dev.length,
            s.inputs[0].name,
            dev.start1.resid,
            dev.end1.resid,
            s.inputs[1].name,
            dev.start2.resid,
            dev.end2.resid,
            dev.max_dist,
            dev.max_at1.resid,
            dev.max_at2.resid,
            dev.mean_dist
        );
    }
}

fn between(g: &Gap) -> String {
    match (g.left_body, g.right_body) {
        (Some(a), Some(b)) if a != b => format!(" (between B{a} and B{b})"),
        (Some(a), Some(_)) => format!(" (inside B{a})"),
        _ => String::new(),
    }
}

fn support(supported: bool, broken: &[Link]) -> String {
    if supported {
        "passes the junction compatibility heuristic for all tested body links".to_string()
    } else {
        let v: Vec<String> = broken
            .iter()
            .map(|l| {
                format!(
                    "B{}|B{} fails{}",
                    l.a,
                    l.b,
                    l.distance.map_or(String::new(), |d| format!(" ({d:.1} Å)"))
                )
            })
            .collect();
        format!(
            "fails the junction compatibility heuristic: {}",
            v.join(", ")
        )
    }
}

fn finding_lines(s: &Summary, f: &Finding, p: &Painter) -> Vec<String> {
    let (pe, ri) = (&s.input(s.peeled).name, &s.input(s.rigid).name);
    let labels = |order: &[usize]| {
        order
            .iter()
            .map(|&n| p.label(n))
            .collect::<Vec<_>>()
            .join(", ")
    };
    match f {
        Finding::CircularPermutation {
            order,
            supported,
            broken,
            peeled_termini_meet,
            rigid_termini_at,
        } => {
            let mut v = vec![format!(
                "{}  bodies of {pe} appear in the order {} along {ri}",
                p.code(RED, "⟲ circular permutation-like order"),
                labels(order)
            )];
            let mut seq = order.clone();
            seq.sort_unstable();
            v.push(format!(
                "    {}",
                seq.iter()
                    .map(|&n| {
                        let b = s.body(n);
                        format!("{} = {pe} {}-{}", p.label(n), b.start.resid, b.end.resid)
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
            if let Some((x, y)) = peeled_termini_meet {
                v.push(format!(
                    "    the last/first topology body spans end/start at {ri} {} / {} (not a bond-distance measurement)",
                    x.resid, y.resid
                ));
            }
            if let Some((x, y)) = rigid_termini_at {
                v.push(format!(
                    "    the reference body order wraps across the {pe} body boundary {}|{}",
                    x.resid, y.resid
                ));
            }
            v.push(format!("    {}", support(*supported, broken)));
            v
        }
        Finding::NonSequential {
            order,
            supported,
            broken,
        } => vec![
            format!(
                "{}  bodies of {pe} appear in the order {} along {ri}",
                p.code(RED, "⤨ non-sequential alignment"),
                labels(order)
            ),
            format!("    {}", support(*supported, broken)),
        ],
        Finding::Hinge { junction: j } => vec![format!(
            "{}  between {} and {} (after {pe} {}), rotation {:.0}°",
            p.code(BLUE, "↻ relative body rotation"),
            p.label(j.a),
            p.label(j.b),
            j.at.resid,
            j.angle
        )],
        Finding::Insertion { gap: g } => {
            let (x, y) = (&s.input(g.structure).name, &s.input(3 - g.structure).name);
            vec![format!(
                "{}  {} residues in {x} {}-{}{}, unmatched to {y} in this alignment",
                p.code(GOLD, "▲ unmatched internal stretch"),
                g.length,
                g.start.resid,
                g.end.resid,
                between(g)
            )]
        }
        Finding::TerminalExtension { gap: g } => {
            let (x, y) = (&s.input(g.structure).name, &s.input(3 - g.structure).name);
            let end = if g.kind == GapKind::NTerminal {
                "N"
            } else {
                "C"
            };
            vec![format!(
                "{}  {} residues of {x} ({}-{}) are unmatched to {y} in this alignment",
                p.code(GOLD, &format!("▲ unmatched {end}-terminal stretch")),
                g.length,
                g.start.resid,
                g.end.resid
            )]
        }
        Finding::UnalignedBody { body } => {
            let b = s.body(*body);
            vec![format!(
                "{}  {} ({pe} {}-{}) has no aligned pair within 5 Å in {ri}",
                p.dim("○ unaligned body"),
                p.label(*body),
                b.start.resid,
                b.end.resid
            )]
        }
        Finding::FlexibilityGain {
            bodies,
            rigid,
            flexible,
            conn_gain,
            clear,
        } => {
            if *bodies == 1 {
                let extra = if s.scores.n_distant > 0 {
                    format!(
                        "; {} aligned pair{} lie > 5 Å apart (max {:.1} Å)",
                        s.scores.n_distant,
                        if s.scores.n_distant == 1 { "" } else { "s" },
                        s.scores.max_dist
                    )
                } else {
                    String::new()
                };
                vec![format!(
                    "{}  the selected fit uses one rigid body (TM-score {flexible:.3}{extra})",
                    p.code(GREEN, "= rigid")
                )]
            } else {
                let mut v = vec![format!(
                    "{}  TM-score {rigid:.3} rigid → {flexible:.3} flexible; tm_conn − tm_rigid_max = {conn_gain:+.4}{}",
                    p.code(GREEN, "↑ improvement from flexible fitting"),
                    if *clear { " (meets the 0.1000 gain criterion)" } else { " (below the 0.1000 gain criterion)" }
                )];
                let flex_gain_max = s.scores.tm_flex_max - s.scores.tm_rigid_max;
                if !*clear && s.rigid_groups.len() > 1 && flex_gain_max >= 0.1 {
                    v.push(format!(
                        "    note: tm_flex_max − tm_rigid_max = {flex_gain_max:+.4} (same longer-chain normalisation); tm_conn excludes bodies across junctions failing the link heuristic"
                    ));
                }
                v
            }
        }
        Finding::HomologyHint { tm_rigid_max } => {
            let mut v = vec![format!(
                "{}  tm_rigid_max {tm_rigid_max:.3} < 0.5: whole-chain rigid similarity is below 0.5; flexible scores of unrelated proteins can be high",
                p.dim("! note")
            )];
            let sc = &s.scores;
            let short = if s.inputs[0].length <= s.inputs[1].length {
                1
            } else {
                2
            };
            let short_tm = if short == 1 {
                sc.tm_rigid_1
            } else {
                sc.tm_rigid_2
            };
            if short_tm >= 0.5 && s.inputs[0].length != s.inputs[1].length {
                let sinp = s.input(short);
                let cov = 100.0 * sc.rigid_n_core as f64 / sinp.length.max(1) as f64;
                v.push(format!(
                    "    by the shorter chain ({} {}, rigid TM {:.3}, {:.0} % within 5 Å), this matches as a domain inside a longer chain",
                    sinp.name, sinp.length, short_tm, cov
                ));
            } else if s.bodies.len() > 1 {
                let good_bodies = s
                    .bodies
                    .iter()
                    .filter(|b| b.n_core >= 20 && b.tm_body >= 0.5)
                    .count();
                if sc.tm_conn >= 0.5 || good_bodies > 0 {
                    v.push(format!(
                        "    however, {} of {} fitted bodies individually reach TM_body ≥ 0.5 (tm_conn {:.3}, core seq. id {:.1} %)",
                        good_bodies,
                        s.bodies.len(),
                        sc.tm_conn,
                        100.0 * sc.seq_id
                    ));
                }
            }
            v
        }
    }
}

fn scores(out: &mut String, s: &Summary, p: &Painter) {
    section(out, p, "SCORES");
    let sc = &s.scores;
    let longer = if s.inputs[0].length >= s.inputs[1].length {
        1
    } else {
        2
    };
    let _ = writeln!(out, "  {:<50} {:>8} {:>8}", "", "flexible", "rigid");
    let headline = match s.mode {
        Mode::Global => format!("TM-score, normalised by the shorter chain ({})", sc.lnorm),
        Mode::Gloloc | Mode::Locglo => format!(
            "TM-score, normalised by {} ({})",
            s.input(if s.mode == Mode::Gloloc { 1 } else { 2 }).name,
            sc.lnorm
        ),
        Mode::Local => "TM-score of the hit, normalised by its length".to_string(),
    };
    let _ = writeln!(
        out,
        "  {:<50} {} {:>8.4}",
        headline,
        p.bold(&format!("{:>8.4}", sc.tm_flex)),
        sc.tm_rigid
    );
    for label in [1, 2] {
        let inp = s.input(label);
        let (flex, rig) = if label == 1 {
            (sc.tm_flex_1, sc.tm_rigid_1)
        } else {
            (sc.tm_flex_2, sc.tm_rigid_2)
        };
        let line = if label == longer {
            format!(
                "  {:<50} {:>8.4} {:>8.4}  {}",
                format!("TM-score, normalised by {} ({})", inp.name, inp.length),
                flex,
                sc.tm_rigid_max,
                p.dim("← tm_rigid_max (fold-similarity screen)")
            )
        } else {
            format!(
                "  {:<50} {:>8.4} {:>8.4}",
                format!("TM-score, normalised by {} ({})", inp.name, inp.length),
                flex,
                rig
            )
        };
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(
        out,
        "  {:<50} {:>8.4}           {}",
        if s.mode == Mode::Global {
            "connected flexible TM-score (tm_conn, longer chain)"
        } else {
            "connected flexible TM-score (tm_conn, as above)"
        },
        sc.tm_conn,
        p.dim(&format!(
            "{} bod{} in the run passing the junction heuristic",
            sc.n_conn,
            if sc.n_conn == 1 { "y" } else { "ies" }
        ))
    );
    let dist_note = if sc.n_distant > 0 {
        format!(" · {} > 5 Å (max {:.1} Å)", sc.n_distant, sc.max_dist)
    } else {
        String::new()
    };
    if s.bodies.len() > 1 {
        let _ = writeln!(
            out,
            "  flexible fit: aligned {} · within 5 Å {} · RMSD {:.2} Å · seq. id {:.1} % (within 5 Å) · {:.1} % (all aligned){dist_note}",
            sc.n_aligned,
            sc.n_core,
            sc.rmsd_core,
            100.0 * sc.seq_id,
            100.0 * sc.fident
        );
        let _ = writeln!(
            out,
            "  rigid fit:    aligned {} · within 5 Å {} · RMSD {:.2} Å · seq. id {:.1} % (within 5 Å)",
            sc.rigid_n_aligned,
            sc.rigid_n_core,
            sc.rigid_rmsd_core,
            100.0 * sc.rigid_seq_id
        );
    } else {
        let _ = writeln!(
            out,
            "  rigid fit: aligned {} · within 5 Å {} · RMSD {:.2} Å · seq. id {:.1} % (within 5 Å) · {:.1} % (all aligned){dist_note}",
            sc.n_aligned,
            sc.n_core,
            sc.rmsd_core,
            100.0 * sc.seq_id,
            100.0 * sc.fident
        );
    }
    let _ = writeln!(out, "  {}", evalue_line(s, p));
    let _ = writeln!(out, "  {}", prob_line(s, p));
}

/// Where the contact gate opened (`homology::gate`): what share of the probability the sequence decided.
fn gate_note(s: &Summary) -> String {
    match s.scores.prob_gate {
        Some(g) if g >= 1.0 => {
            "; read from the sequence identity: the alignment keeps no 3D contact".to_string()
        }
        Some(g) if g >= 0.005 => format!(
            "; the sequence identity weighs {:.0} % of its log-odds: the alignment keeps few 3D contacts",
            100.0 * g
        ),
        Some(g) if g > 0.0 => {
            "; the sequence identity weighs under 1 % of its log-odds: the alignment keeps few 3D contacts"
                .to_string()
        }
        _ => String::new(),
    }
}

/// "homology score …" (`homology`), or why it is not given.
fn prob_line(s: &Summary, p: &Painter) -> String {
    match s.scores.prob {
        Some(v) => format!(
            "homology score {}  {}",
            p.bold(&format!("{v:.4}")),
            p.dim(&format!(
                "(prob: ranks hits; not a calibrated probability{})",
                gate_note(s)
            ))
        ),
        None => format!(
            "homology score NA  {}",
            p.dim("(learned in global mode with the default settings only)")
        ),
    }
}

/// "E-value … · bits (rigid) · connected score … · N", and under it the
/// upper limit of the E-value and what it rests on (`evalue::Basis`).
fn evalue_line(s: &Summary, p: &Painter) -> String {
    let sc = &s.scores;
    let conn_note = if sc.significance.basis_conn != sc.significance.basis {
        format!("; connected: {}", sc.significance.basis_conn.words())
    } else {
        String::new()
    };
    format!(
        "E-value {} · {:.1} bits (rigid) · connected score E-value {}  {}\n  {}",
        p.bold(&evalue::format_ln(sc.ln_evalue())),
        sc.bits,
        evalue::format_ln(sc.ln_evalue_conn()),
        p.dim(&format!(
            "{} structure{} searched",
            sc.db_size,
            if sc.db_size == 1 { "" } else { "s" }
        )),
        p.dim(&format!(
            "upper limit of the E-value {} · {}{conn_note}",
            evalue::format_ln(sc.significance.ln_evalue_upper(sc.db_size)),
            sc.significance.basis.words()
        ))
    )
}

fn pu_list(pus: &[usize]) -> String {
    match pus {
        [] => "-".to_string(),
        [a] => format!("PU{a}"),
        _ if pus.windows(2).all(|w| w[1] == w[0] + 1) => {
            format!("PU{}-PU{}", pus[0], pus[pus.len() - 1])
        }
        _ => pus
            .iter()
            .map(|u| format!("PU{u}"))
            .collect::<Vec<_>>()
            .join(","),
    }
}

fn wrap_items(out: &mut String, items: &[String], width: usize, indent: &str) {
    let mut line = String::from(indent);
    for it in items {
        if line.len() > indent.len() && line.len() + 3 + it.len() > width {
            let _ = writeln!(out, "{line}");
            line = String::from(indent);
        }
        if line.len() > indent.len() {
            line.push_str("   ");
        }
        line.push_str(it);
    }
    if line.len() > indent.len() {
        let _ = writeln!(out, "{line}");
    }
}

fn units_and_bodies(out: &mut String, s: &Summary, p: &Painter) {
    let (pe, ri) = (s.input(s.peeled), s.input(s.rigid));
    section(
        out,
        p,
        &format!(
            "PROTEIN UNITS of {} (Protein Peeling, finest level)",
            pe.name
        ),
    );
    let _ = writeln!(out, "  PUs are initial compact units; refined body boundaries can split a PU. A table PU has more than half its residues in that body.");
    let items: Vec<String> = s
        .pus
        .iter()
        .map(|u| format!("PU{} {}-{}", u.number, u.start.resid, u.end.resid))
        .collect();
    wrap_items(out, &items, 78, "  ");

    section(
        out,
        p,
        &format!("RIGID BODIES (numbered along {})", pe.name),
    );
    let ranges: Vec<String> = s
        .bodies
        .iter()
        .map(|b| format!("{}-{}", b.start.resid, b.end.resid))
        .collect();
    let targets: Vec<String> = s
        .bodies
        .iter()
        .map(|b| {
            b.target.as_ref().map_or("-".to_string(), |t| {
                format!("{}-{}", t.start.resid, t.end.resid)
            })
        })
        .collect();
    let pus: Vec<String> = s.bodies.iter().map(|b| pu_list(&b.pus)).collect();
    let wp = ranges
        .iter()
        .map(|x| x.len())
        .max()
        .unwrap_or(0)
        .max(pe.name.len());
    let wr = targets
        .iter()
        .map(|x| x.len())
        .max()
        .unwrap_or(0)
        .max(ri.name.len());
    let wu = pus.iter().map(|x| x.len()).max().unwrap_or(0).max(3);
    let _ = writeln!(
        out,
        "  {}",
        p.dim(&format!(
            "  {:<4} {:<3} {:<wp$} {:<wu$}   {:<wr$} {:>7} {:>5} {:>6} {:>7} {:>8} {:>7}",
            "body",
            "grp",
            pe.name,
            "PUs",
            ri.name,
            "aligned",
            "≤5 Å",
            "RMSD",
            "seq.id",
            "TM share",
            "TM body"
        ))
    );
    for (k, b) in s.bodies.iter().enumerate() {
        let _ = writeln!(
            out,
            "  {} {} {:<3} {:<wp$} {:<wu$} → {:<wr$} {:>7} {:>5} {:>6.2} {:>5.0} % {:>8.3} {:>7.3}",
            p.body(b.number, "■"),
            p.body(b.number, &format!("{:<4}", format!("B{}", b.number))),
            format!("G{}", b.group),
            ranges[k],
            pus[k],
            targets[k],
            b.n_aligned,
            b.n_core,
            b.rmsd_core,
            100.0 * b.seq_id,
            b.tm_share,
            b.tm_body
        );
    }
    for j in &s.junctions {
        let state = match (j.distance, j.distance_limit) {
            (Some(d), Some(limit)) => format!(
                "{} junction heuristic (core-anchor distance {d:.1} Å, limit {limit:.1} Å)",
                if j.connected { "passes" } else { "fails" }
            ),
            _ => "not assessed: no core pair on one side".to_string(),
        };
        let order = if j.colinear {
            "same order"
        } else {
            "order changed"
        };
        let _ = writeln!(
            out,
            "    junction {}|{} after {} {}: {state}, {order}, rotation {:.0}°",
            p.label(j.a),
            p.label(j.b),
            pe.name,
            j.at.resid,
            j.angle
        );
        if let (Some(pa), Some(ra), Some(sep)) =
            (&j.peeled_anchors, &j.rigid_anchors, j.sequence_separation)
        {
            let _ = writeln!(out,
                "      anchors: {} {} → {} ({} sequence steps), {} {} → {}; distance is in the fixed structure, not between moved boundary atoms",
                pe.name, pa[0].resid, pa[1].resid, sep, ri.name, ra[0].resid, ra[1].resid);
        }
    }
}

fn topology(out: &mut String, s: &Summary, p: &Painter) {
    section(out, p, "TOPOLOGY");
    let pe = s.input(s.peeled);
    let ri = s.input(s.rigid);
    let order = |numbers: Vec<usize>| {
        numbers
            .into_iter()
            .map(|n| p.label(n))
            .collect::<Vec<_>>()
            .join(" — ")
    };
    let _ = writeln!(
        out,
        "  [{}] {}  N — {} — C",
        pe.label,
        pe.name,
        order(s.bodies.iter().map(|b| b.number).collect())
    );
    let _ = writeln!(
        out,
        "  [{}] {}  N — {} — C",
        ri.label,
        ri.name,
        order(
            s.body_order
                .iter()
                .copied()
                .filter(|&n| s.body(n).n_aligned > 0)
                .collect()
        )
    );
    let _ = writeln!(out, "  Order of fitted pieces; spacing is schematic, not proportional to length. Every mapped body is labelled.");
    for inp in &s.inputs {
        let count = |outside: bool| -> usize {
            s.gaps
                .iter()
                .filter(|g| g.structure == inp.label && g.outside_hit == outside)
                .map(|g| g.length)
                .sum()
        };
        let (unmatched, outside) = (count(false), count(true));
        if unmatched > 0 {
            let _ = writeln!(
                out,
                "  ▲ [{}] {}: {} unmatched residues; these do not create extra bodies.",
                inp.label, inp.name, unmatched
            );
        }
        if outside > 0 {
            let _ = writeln!(
                out,
                "  ▲ [{}] {}: {} residues outside the hit (local alignment).",
                inp.label, inp.name, outside
            );
        }
    }
    if s.bodies.iter().any(|b| b.n_aligned == 0) {
        let _ = writeln!(
            out,
            "  Bodies with no aligned residues have no position on the reference row."
        );
    }
}

fn brief_findings(out: &mut String, s: &Summary, p: &Painter) {
    section(out, p, "FINDINGS");
    let sc = &s.scores;
    let _ = writeln!(out, "  This is a computed fit using {} piece(s), {}; pieces are not established biological domains.", s.bodies.len(), s.movement());
    if sc.tm_rigid_max < crate::summary::HOMOLOGY_HINT_BELOW {
        let _ = writeln!(out, "  Fold-level similarity is not established by the rigid score (tm_rigid_max {:.4} < 0.5).", sc.tm_rigid_max);
        let _ = writeln!(
            out,
            "  A high flexible score alone is not evidence of shared ancestry."
        );
    } else {
        let _ = writeln!(out, "  The rigid fit passes the 0.5 fold-similarity screen (tm_rigid_max {:.4}); this alone does not establish shared ancestry.", sc.tm_rigid_max);
    }
    let _ = writeln!(
        out,
        "  E-value {} ({:.1} bits; connected score {}): unrelated structures {} expected to score as high among {} searched.",
        evalue::format_ln(sc.ln_evalue()),
        sc.bits,
        evalue::format_ln(sc.ln_evalue_conn()),
        evalue::conditioned_on(),
        sc.db_size
    );
    match sc.prob {
        Some(v) => {
            let _ = writeln!(
                out,
                "  Homology score (prob): {v:.4} (ranks hits; not a calibrated probability{}).",
                gate_note(s)
            );
        }
        None => {
            let _ = writeln!(out, "  Homology score (prob): not given (learned in global mode with the default settings only).");
        }
    }
    if s.bodies.len() > 1 {
        let _ = writeln!(out, "  After flexible fitting: {} residue pairs aligned; {} lie within 5 Å (RMSD {:.2} Å, sequence identity {:.1}%).",
            sc.n_aligned, sc.n_core, sc.rmsd_core, sc.seq_id * 100.0);
        let _ = writeln!(
            out,
            "  Single rigid fit: {} residue pairs aligned; {} lie within 5 Å (RMSD {:.2} Å).",
            sc.rigid_n_aligned, sc.rigid_n_core, sc.rigid_rmsd_core
        );
    } else {
        let _ = writeln!(out, "  Single rigid fit: {} residue pairs aligned; {} lie within 5 Å (RMSD {:.2} Å, sequence identity {:.1}%).",
            sc.n_aligned, sc.n_core, sc.rmsd_core, sc.seq_id * 100.0);
    }
    for dev in &s.local_deviations {
        let _ = writeln!(
            out,
            "  Local deviation: {} aligned pairs > 5 Å in {} {}-{} / {} {}-{} (up to {:.1} Å at {} / {}).",
            dev.length,
            s.inputs[0].name,
            dev.start1.resid,
            dev.end1.resid,
            s.inputs[1].name,
            dev.start2.resid,
            dev.end2.resid,
            dev.max_dist,
            dev.max_at1.resid,
            dev.max_at2.resid
        );
    }
    let _ = writeln!(
        out,
        "  Within 5 Å: {:.1}% of [1] and {:.1}% of [2]. The other aligned pairs are farther apart.",
        100.0 * sc.n_core as f64 / s.inputs[0].length as f64,
        100.0 * sc.n_core as f64 / s.inputs[1].length as f64
    );
    let _ = writeln!(
        out,
        "  TM-score (shorter-chain normalisation): {:.4} rigid → {:.4} flexible.",
        sc.tm_rigid, sc.tm_flex
    );
    for f in &s.findings {
        if matches!(
            f,
            Finding::CircularPermutation { .. }
                | Finding::NonSequential { .. }
                | Finding::FlexibilityGain { .. }
        ) {
            for line in finding_lines(s, f, p) {
                let _ = writeln!(out, "  {line}");
            }
        }
    }
    let rotations = s
        .findings
        .iter()
        .filter(|f| matches!(f, Finding::Hinge { .. }))
        .count();
    let _ = writeln!(out, "  {} relative body rotation(s) pass the reporting criteria; {} internal unmatched stretch(es) have at least {} residues.", rotations, s.n_indels(), INDEL_MIN);
    let _ = writeln!(out, "  These observations do not establish physical hinges, insertions/deletions or evolutionary rearrangements.");
}

/// First and last residue ids of a structure within a block of columns.
fn ends(chunk: &[Column], f: impl Fn(&Column) -> Option<usize>, inp: &Input) -> (String, String) {
    let first = chunk.iter().find_map(&f);
    let last = chunk.iter().rev().find_map(&f);
    (
        first.map_or(String::new(), |i| inp.resid[i].to_string()),
        last.map_or(String::new(), |i| inp.resid[i].to_string()),
    )
}

/// Characters with a colour each, painting runs of one colour at once.
fn runs(p: &Painter, items: impl Iterator<Item = (char, Option<u8>)>) -> String {
    let mut out = String::new();
    let mut buf = String::new();
    let mut cur: Option<u8> = None;
    let flush = |out: &mut String, buf: &mut String, cur: Option<u8>| {
        if !buf.is_empty() {
            match cur {
                Some(c) => out.push_str(&p.code(c, buf)),
                None => out.push_str(buf),
            }
            buf.clear();
        }
    };
    for (ch, c) in items {
        if c != cur {
            flush(&mut out, &mut buf, cur);
            cur = c;
        }
        buf.push(ch);
    }
    flush(&mut out, &mut buf, cur);
    out
}

fn alignment(out: &mut String, s: &Summary, p: &Painter, term_width: Option<usize>) {
    let (pe, ri) = (s.input(s.peeled), s.input(s.rigid));
    let wn = pe.name.len().max(ri.name.len()).max(4);
    let wnum = s
        .inputs
        .iter()
        .flat_map(|i| i.resid.iter())
        .map(|r| r.to_string().len())
        .max()
        .unwrap_or(1);
    let prefix = 2 + wn + 1 + wnum + 1;
    let width = match term_width {
        Some(w) => (w.saturating_sub(prefix + wnum + 1) / 10 * 10).clamp(40, 60),
        None => 60,
    };
    section(out, p, "ALIGNMENT");
    let _ = writeln!(
        out,
        "  {}",
        p.dim(&format!(
            "columns follow {} (rigid) · residues coloured by body · | ≤1 Å  : ≤2 Å  . ≤4 Å · PU10+ shown as a, b…",
            ri.name
        ))
    );
    let mut ins_r = vec![false; ri.length];
    for g in &s.gaps {
        if g.structure == s.rigid && g.kind == GapKind::Internal && g.length >= INDEL_MIN {
            for x in ins_r.iter_mut().take(g.e + 1).skip(g.s) {
                *x = true;
            }
        }
    }
    // (body, peeled index) of the last peeled residue seen
    let mut prev: Option<(usize, usize)> = None;
    for (bi, chunk) in s.columns.chunks(width).enumerate() {
        let c0 = bi * width;
        out.push('\n');
        let mut ruler = String::new();
        let mut k = 0;
        while k < chunk.len() {
            if (c0 + k) % 10 == 0 {
                let lab = (c0 + k + 1).to_string();
                if k + lab.len() <= chunk.len() {
                    ruler.push_str(&lab);
                    k += lab.len();
                    continue;
                }
            }
            ruler.push(' ');
            k += 1;
        }
        let _ = writeln!(out, "{}{}", " ".repeat(prefix), p.dim(ruler.trim_end()));
        let pu_track: String = chunk.iter().map(|c| c.pu.map_or(' ', track_char)).collect();
        let _ = writeln!(out, "  {:<wn$} {:>wnum$} {}", "PU", "", pu_track.trim_end());
        let body_track = runs(
            p,
            chunk
                .iter()
                .map(|c| (c.body.map_or(' ', track_char), c.body.map(body_256))),
        );
        let _ = writeln!(out, "  {:<wn$} {:>wnum$} {}", "body", "", body_track);
        let pseq = runs(
            p,
            chunk.iter().map(|c| match c.p {
                Some(i) => (pe.aa(i), c.body.map(body_256)),
                None => ('-', None),
            }),
        );
        let (pf, pl) = ends(chunk, |c| c.p, pe);
        let _ = writeln!(out, "  {:<wn$} {:>wnum$} {} {}", pe.name, pf, pseq, pl);
        let classes = runs(
            p,
            chunk.iter().map(|c| match c.dist {
                Some(d) if d <= 1.0 => ('|', Some(GREEN)),
                Some(d) if d <= 2.0 => (':', Some(GREEN)),
                Some(d) if d <= 4.0 => ('.', Some(GOLD)),
                _ => (' ', None),
            }),
        );
        let _ = writeln!(out, "  {:<wn$} {:>wnum$} {}", "", "", classes);
        let rseq = runs(
            p,
            chunk.iter().map(|c| match c.r {
                Some(i) => (ri.aa(i), ins_r[i].then_some(GOLD)),
                None => ('-', None),
            }),
        );
        let (rf, rl) = ends(chunk, |c| c.r, ri);
        let _ = writeln!(out, "  {:<wn$} {:>wnum$} {} {}", ri.name, rf, rseq, rl);
        // body switches inside this block
        let mut marks = String::new();
        let mut notes = Vec::new();
        for (k, c) in chunk.iter().enumerate() {
            let (Some(i), Some(b)) = (c.p, c.body) else {
                continue;
            };
            if let Some((pb, pi)) = prev {
                if pb != b {
                    while marks.chars().count() < k {
                        marks.push(' ');
                    }
                    marks.push('↑');
                    notes.push(if b == pb + 1 && i == pi + 1 {
                        format!("B{pb}→B{b}")
                    } else {
                        format!(
                            "⟲ B{pb}→B{b}: {} jumps {} → {}",
                            pe.name, pe.resid[pi], pe.resid[i]
                        )
                    });
                }
            }
            prev = Some((b, i));
        }
        if !notes.is_empty() {
            let _ = writeln!(
                out,
                "{}{}  {}",
                " ".repeat(prefix),
                p.code(RED, &marks),
                p.code(RED, &notes.join(", "))
            );
        }
    }
}
