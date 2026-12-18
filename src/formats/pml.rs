//! PyMOL script opening the superposed PDB with the report's colours and
//! named selections: B1…, B1_partner… (rigid residues aligned to each body),
//! PU1…, aligned, core_5A (pairs within 5 Å) and indels.

use std::io::{self, Write};

use super::{
    lighten, object_names, pymol_resi, residues_where, rgb, script_comment, script_file_name,
    CHAINS,
};
use crate::render::terminal::BODY_HEX;
use crate::summary::{Column, GapKind, Summary, INDEL_MIN};

fn sel(obj: &str, resi: String) -> String {
    if resi.is_empty() {
        "none".to_string()
    } else {
        format!("({obj} and resi {resi})")
    }
}

fn set_color(w: &mut dyn Write, name: &str, (r, g, b): (u8, u8, u8)) -> io::Result<()> {
    writeln!(
        w,
        "set_color {name}, [{:.3}, {:.3}, {:.3}]",
        r as f64 / 255.0,
        g as f64 / 255.0,
        b as f64 / 255.0
    )
}

pub fn write(s: &Summary, pdb_file: &str, w: &mut dyn Write) -> io::Result<()> {
    script_file_name(pdb_file)?;
    let objs = object_names(s);
    let (po, ro) = (&objs[s.peeled - 1], &objs[s.rigid - 1]);
    let (pe, ri) = (s.input(s.peeled), s.input(s.rigid));
    writeln!(
        w,
        "# ICARUS {}: {} [1] vs {} [2], open with: pymol <this file> (from its directory)",
        env!("CARGO_PKG_VERSION"),
        script_comment(&s.inputs[0].name),
        script_comment(&s.inputs[1].name)
    )?;
    writeln!(w, "# {po} = peeled (moved, one colour per body), {ro} = rigid (lighter colour of the body aligned to it)")?;
    writeln!(w, "load {pdb_file}, icarus_superposition")?;
    for label in [1, 2] {
        writeln!(
            w,
            "create {}, icarus_superposition and chain {}",
            objs[label - 1],
            CHAINS[label - 1]
        )?;
    }
    writeln!(w, "delete icarus_superposition")?;
    writeln!(w, "hide everything")?;
    writeln!(w, "show cartoon")?;
    writeln!(w, "show sticks, hetatm and not solvent")?;
    writeln!(w, "show spheres, hetatm and inorganic")?;
    writeln!(w, "color grey70, {po} or {ro}")?;
    writeln!(w, "util.cbac hetatm")?;
    for b in &s.bodies {
        let n = b.number;
        let c = rgb(BODY_HEX[(n - 1) % BODY_HEX.len()]);
        set_color(w, &format!("icarus_B{n}"), c)?;
        set_color(w, &format!("icarus_B{n}_light"), lighten(c))?;
        writeln!(
            w,
            "select B{n}, {}",
            sel(po, pymol_resi(&pe.resid, (b.s..=b.e).collect()))
        )?;
        writeln!(w, "color icarus_B{n}, B{n}")?;
        let partner = residues_where(s, s.rigid, |c| c.aligned() && c.body == Some(n));
        if !partner.is_empty() {
            writeln!(
                w,
                "select B{n}_partner, {}",
                sel(ro, pymol_resi(&ri.resid, partner))
            )?;
            writeln!(w, "color icarus_B{n}_light, B{n}_partner")?;
        }
    }
    // Rigid groups (sets of bodies moving under one shared superposition)
    if s.bodies.len() > 1 {
        for g in &s.rigid_groups {
            let expr = g
                .bodies
                .iter()
                .map(|n| format!("B{n}"))
                .collect::<Vec<_>>()
                .join(" or ");
            writeln!(w, "select G{}, {expr}", g.number)?;
        }
    }
    // Intact single-rigid-body superposition of the peeled structure onto the reference
    if s.bodies.len() > 1 {
        if let Some(rigid_tr) = s.rigid_tr {
            let robj = format!("{po}_rigid");
            writeln!(
                w,
                "# {robj} = single-rigid-body superposition of {po} onto {ro} (toggle on to compare)"
            )?;
            writeln!(w, "create {robj}, {po}")?;
            for b in &s.bodies {
                let d = b.tr.inverse().then(&rigid_tr);
                writeln!(
                    w,
                    "transform_selection ({robj} and segi B{}), [{:.6}, {:.6}, {:.6}, {:.4}, {:.6}, {:.6}, {:.6}, {:.4}, {:.6}, {:.6}, {:.6}, {:.4}, 0.0, 0.0, 0.0, 1.0], homogenous=1",
                    b.number,
                    d.r[0][0], d.r[0][1], d.r[0][2], d.t[0],
                    d.r[1][0], d.r[1][1], d.r[1][2], d.t[1],
                    d.r[2][0], d.r[2][1], d.r[2][2], d.t[2],
                )?;
            }
            writeln!(w, "alter {robj}, segi=\"\"")?;
            writeln!(w, "rebuild {robj}")?;
            writeln!(w, "color grey85, {robj} and polymer")?;
            writeln!(w, "disable {robj}")?;
        }
    }
    // Screw rotation axes for relative group motions (>= 5 deg)
    let axes: Vec<(usize, [f64; 3], [f64; 3], (u8, u8, u8), f64)> = s
        .rigid_groups
        .iter()
        .skip(1)
        .filter_map(|g| {
            let m = g.motion_against_group1?;
            if m.turn_deg < 5.0 {
                return None;
            }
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
            Some((g.number, p1, p2, col, m.turn_deg))
        })
        .collect();
    if !axes.is_empty() {
        writeln!(w, "python")?;
        writeln!(w, "from pymol.cgo import CYLINDER")?;
        for (gn, p1, p2, (r, g, b), deg) in &axes {
            writeln!(w, "# Rotation axis G1 -> G{gn} ({deg:.1} deg)")?;
            writeln!(
                w,
                "cmd.load_cgo([CYLINDER, {:.3}, {:.3}, {:.3}, {:.3}, {:.3}, {:.3}, 0.35, {:.3}, {:.3}, {:.3}, {:.3}, {:.3}, {:.3}], \"axis_G1_G{gn}\")",
                p1[0], p1[1], p1[2],
                p2[0], p2[1], p2[2],
                *r as f64 / 255.0, *g as f64 / 255.0, *b as f64 / 255.0,
                *r as f64 / 255.0, *g as f64 / 255.0, *b as f64 / 255.0,
            )?;
        }
        writeln!(w, "python end")?;
    }
    for u in &s.pus {
        writeln!(
            w,
            "select PU{}, {}",
            u.number,
            sel(po, pymol_resi(&pe.resid, (u.s..=u.e).collect()))
        )?;
    }
    let both = |keep: &dyn Fn(&Column) -> bool| -> String {
        format!(
            "{} or {}",
            sel(po, pymol_resi(&pe.resid, residues_where(s, s.peeled, keep))),
            sel(ro, pymol_resi(&ri.resid, residues_where(s, s.rigid, keep)))
        )
    };
    writeln!(w, "select aligned, {}", both(&|c: &Column| c.aligned()))?;
    writeln!(
        w,
        "select core_5A, {}",
        both(&|c: &Column| c.dist.is_some_and(|d| d <= 5.0))
    )?;
    if !s.local_deviations.is_empty() {
        writeln!(
            w,
            "select local_dev, {}",
            both(&|c: &Column| c.dist.is_some_and(|d| d > 5.0))
        )?;
    }
    let indels: Vec<String> = s
        .gaps
        .iter()
        .filter(|g| g.kind == GapKind::Internal && g.length >= INDEL_MIN)
        .map(|g| {
            let (obj, inp) = if g.structure == s.peeled {
                (po, pe)
            } else {
                (ro, ri)
            };
            sel(obj, pymol_resi(&inp.resid, (g.s..=g.e).collect()))
        })
        .collect();
    if !indels.is_empty() {
        writeln!(w, "select indels, {}", indels.join(" or "))?;
    }
    writeln!(w, "deselect")?;
    writeln!(w, "orient {po} or {ro}")
}
