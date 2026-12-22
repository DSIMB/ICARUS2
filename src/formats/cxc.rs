//! ChimeraX command script: the same colours and named selections as the
//! PyMOL script.

use std::io::{self, Write};

use super::{
    chimerax_resi, lighten, residues_where, rgb, script_comment, script_file_name, CHAINS,
};
use crate::render::terminal::BODY_HEX;
use crate::summary::{GapKind, Summary, INDEL_MIN};

fn hex((r, g, b): (u8, u8, u8)) -> String {
    format!("#{r:02X}{g:02X}{b:02X}")
}

fn spec(chain: char, resi: String) -> Option<String> {
    (!resi.is_empty()).then(|| format!("/{chain}:{resi}"))
}

pub fn write(s: &Summary, pdb_file: &str, w: &mut dyn Write) -> io::Result<()> {
    script_file_name(pdb_file)?;
    let (pe, ri) = (s.input(s.peeled), s.input(s.rigid));
    let (pc, rc) = (CHAINS[s.peeled - 1], CHAINS[s.rigid - 1]);
    writeln!(
        w,
        "# ICARUS {}: {} [1] (chain A) vs {} [2] (chain B), open with: chimerax <this file>",
        env!("CARGO_PKG_VERSION"),
        script_comment(&s.inputs[0].name),
        script_comment(&s.inputs[1].name)
    )?;
    writeln!(w, "open {pdb_file}")?;
    writeln!(w, "hide atoms")?;
    writeln!(w, "cartoon")?;
    writeln!(w, "color /A,B #B3B3B3")?;
    writeln!(w, "show ligand | ions")?;
    writeln!(w, "style ligand stick")?;
    writeln!(w, "style ions sphere")?;
    writeln!(w, "color (ligand | ions) byhetero")?;
    for b in &s.bodies {
        let n = b.number;
        let c = rgb(BODY_HEX[(n - 1) % BODY_HEX.len()]);
        if let Some(x) = spec(pc, chimerax_resi(&pe.resid, (b.s..=b.e).collect())) {
            writeln!(w, "color {x} {}", hex(c))?;
            writeln!(w, "name B{n} {x}")?;
        }
        let partner = residues_where(s, s.rigid, |c| c.aligned() && c.body == Some(n));
        if let Some(x) = spec(rc, chimerax_resi(&ri.resid, partner)) {
            writeln!(w, "color {x} {}", hex(lighten(c)))?;
            writeln!(w, "name B{n}_partner {x}")?;
        }
    }
    if s.bodies.len() > 1 {
        for g in &s.rigid_groups {
            let expr = g
                .bodies
                .iter()
                .map(|n| format!("B{n}"))
                .collect::<Vec<_>>()
                .join(" | ");
            writeln!(w, "name G{} {expr}", g.number)?;
        }
        for g in &s.rigid_groups[1..] {
            if let Some(m) = g.motion_against_group1 {
                if m.turn_deg >= 5.0 {
                    let p1 = [
                        m.axis_point[0] - 20.0 * m.axis[0],
                        m.axis_point[1] - 20.0 * m.axis[1],
                        m.axis_point[2] - 20.0 * m.axis[2],
                    ];
                    let p2 = [
                        m.axis_point[0] + 20.0 * m.axis[0],
                        m.axis_point[1] + 20.0 * m.axis[1],
                        m.axis_point[2] + 20.0 * m.axis[2],
                    ];
                    let first_b = g.bodies.first().copied().unwrap_or(g.number);
                    let col = rgb(BODY_HEX[(first_b - 1) % BODY_HEX.len()]);
                    writeln!(
                        w,
                        "# Rotation axis G1 -> G{} ({:.1} deg)",
                        g.number, m.turn_deg
                    )?;
                    writeln!(
                        w,
                        "shape cylinder fromPoint {:.3},{:.3},{:.3} toPoint {:.3},{:.3},{:.3} radius 0.35 color {} name axis_G1_G{}",
                        p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], hex(col), g.number
                    )?;
                }
            }
        }
    }
    for u in &s.pus {
        if let Some(x) = spec(pc, chimerax_resi(&pe.resid, (u.s..=u.e).collect())) {
            writeln!(w, "name PU{} {x}", u.number)?;
        }
    }
    let aligned: Vec<String> = [
        spec(
            pc,
            chimerax_resi(&pe.resid, residues_where(s, s.peeled, |c| c.aligned())),
        ),
        spec(
            rc,
            chimerax_resi(&ri.resid, residues_where(s, s.rigid, |c| c.aligned())),
        ),
    ]
    .into_iter()
    .flatten()
    .collect();
    if !aligned.is_empty() {
        writeln!(w, "name aligned {}", aligned.join(" | "))?;
    }
    let core: Vec<String> = [1, 2]
        .into_iter()
        .filter_map(|label| {
            spec(
                CHAINS[label - 1],
                chimerax_resi(
                    &s.input(label).resid,
                    residues_where(s, label, |c| c.dist.is_some_and(|d| d <= 5.0)),
                ),
            )
        })
        .collect();
    if !core.is_empty() {
        writeln!(w, "name core_5A {}", core.join(" | "))?;
    }
    if !s.local_deviations.is_empty() {
        let dev: Vec<String> = [1, 2]
            .into_iter()
            .filter_map(|label| {
                spec(
                    CHAINS[label - 1],
                    chimerax_resi(
                        &s.input(label).resid,
                        residues_where(s, label, |c| c.dist.is_some_and(|d| d > 5.0)),
                    ),
                )
            })
            .collect();
        if !dev.is_empty() {
            writeln!(w, "name local_dev {}", dev.join(" | "))?;
        }
    }
    let indels: Vec<String> = s
        .gaps
        .iter()
        .filter(|g| g.kind == GapKind::Internal && g.length >= INDEL_MIN)
        .filter_map(|g| {
            let (ch, inp) = if g.structure == s.peeled {
                (pc, pe)
            } else {
                (rc, ri)
            };
            spec(ch, chimerax_resi(&inp.resid, (g.s..=g.e).collect()))
        })
        .collect();
    if !indels.is_empty() {
        writeln!(w, "name indels {}", indels.join(" | "))?;
    }
    writeln!(w, "view")
}
