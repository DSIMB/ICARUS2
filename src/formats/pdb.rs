//! Both structures in one PDB file after flexible superposition: chain A =
//! structure 1, chain B = structure 2. The peeled structure is moved body by
//! body and each body gets its own segment id (B1, B2, …), so that viewers
//! do not draw bonds across hinges; the rigid structure keeps its input
//! coordinates. B-factors (pLDDT for AlphaFold models) are kept.

use std::io::{self, Write};

use super::CHAINS;
use crate::structure::Structure;
use crate::summary::Summary;

/// PDB atom-name field (columns 13-16): one-letter elements start in column 14.
pub fn pdb_atom_name(name: &[u8; 4], element: &[u8; 2]) -> String {
    let n = String::from_utf8_lossy(name).trim().to_string();
    let el = String::from_utf8_lossy(element).trim().to_string();
    if n.len() >= 4 {
        n[..4].to_string()
    } else if el.len() == 2 {
        format!("{n:<4}")
    } else {
        format!(" {n:<3}")
    }
}

fn remark(w: &mut dyn Write, t: &str) -> io::Result<()> {
    writeln!(w, "REMARK {t}")
}

/// First atom and atom count of every residue (usize::MAX: CA only).
pub(crate) fn atom_ranges(s: &Structure) -> (Vec<usize>, Vec<usize>) {
    let mut first = vec![usize::MAX; s.len()];
    let mut count = vec![0usize; s.len()];
    for (k, a) in s.atoms.iter().enumerate() {
        let r = a.res as usize;
        if first[r] == usize::MAX {
            first[r] = k;
        }
        count[r] += 1;
    }
    (first, count)
}

/// `st`: structures 1 and 2 as summarised in `s`, read with all atoms.
pub fn write(s: &Summary, st: [&Structure; 2], w: &mut dyn Write) -> io::Result<()> {
    for x in st {
        validate(x)?;
    }
    if s.bodies.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cannot write superposed PDB: alignment has no aligned bodies",
        ));
    }
    let (pe, ri) = (s.input(s.peeled), s.input(s.rigid));
    writeln!(w, "HEADER    ICARUS FLEXIBLE SUPERPOSITION")?;
    remark(
        w,
        &format!(
            "ICARUS {} flexible structural alignment",
            env!("CARGO_PKG_VERSION")
        ),
    )?;
    for label in [1, 2] {
        let inp = s.input(label);
        let role = if label == s.peeled {
            format!(
                "peeled, moved body by body ({} bodies, segment ids B1..B{})",
                s.bodies.len(),
                s.bodies.len()
            )
        } else {
            "rigid, input coordinates".to_string()
        };
        let src = inp
            .path
            .as_deref()
            .map_or(String::new(), |p| format!("{p}, "));
        let chain = if inp.chain.is_empty() {
            "-"
        } else {
            &inp.chain
        };
        remark(
            w,
            &format!(
                "chain {} = [{label}] {} ({src}chain {chain}), {role}",
                CHAINS[label - 1],
                inp.name
            ),
        )?;
    }
    let sc = &s.scores;
    remark(
        w,
        &format!(
            "tm_flex {:.4} (normalised by {}), tm_rigid {:.4}, tm_rigid_max {:.4}, tm_conn {:.4}",
            sc.tm_flex, sc.lnorm, sc.tm_rigid, sc.tm_rigid_max, sc.tm_conn
        ),
    )?;
    remark(
        w,
        &format!("topology {}; findings {}", s.topology.name(), s.codes()),
    )?;
    for b in &s.bodies {
        let t = b.target.as_ref().map_or("-".to_string(), |x| {
            format!("{}-{}", x.start.resid, x.end.resid)
        });
        remark(
            w,
            &format!(
                "body B{} {} {}-{} -> {} {} ({} aligned, {} within 5 A, RMSD {:.2})",
                b.number,
                pe.name,
                b.start.resid,
                b.end.resid,
                ri.name,
                t,
                b.n_aligned,
                b.n_core,
                b.rmsd_core
            ),
        )?;
        let m = &b.transform;
        remark(
            w,
            &format!(
                "body B{} (group G{}) x' = R x + t: R = [{:.5} {:.5} {:.5}; {:.5} {:.5} {:.5}; {:.5} {:.5} {:.5}] t = [{:.3} {:.3} {:.3}]",
                b.number, b.group, m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2], m[0][3], m[1][3], m[2][3]
            ),
        )?;
    }
    if let Some(m) = &s.rigid_transform {
        remark(
            w,
            &format!(
                "rigid superposition ({} -> {}) x' = R x + t: R = [{:.5} {:.5} {:.5}; {:.5} {:.5} {:.5}; {:.5} {:.5} {:.5}] t = [{:.3} {:.3} {:.3}]",
                pe.name, ri.name, m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2], m[0][3], m[1][3], m[2][3]
            ),
        )?;
    }
    for g in &s.rigid_groups {
        if let Some(mot) = g.motion_against_group1 {
            let bs: Vec<String> = g.bodies.iter().map(|n| format!("B{n}")).collect();
            remark(
                w,
                &format!(
                    "group G{} ({}) vs G1: turn {:.1} deg, shift {:.2} A, slide {:.2} A, axis [{:.4} {:.4} {:.4}], point [{:.2} {:.2} {:.2}]",
                    g.number,
                    bs.join(","),
                    mot.turn_deg,
                    mot.centre_shift,
                    mot.along_axis,
                    mot.axis[0],
                    mot.axis[1],
                    mot.axis[2],
                    mot.axis_point[0],
                    mot.axis_point[1],
                    mot.axis_point[2],
                ),
            )?;
        }
    }
    let mut body_of = vec![1usize; pe.length];
    for b in &s.bodies {
        for x in body_of.iter_mut().take(b.e + 1).skip(b.s) {
            *x = b.number;
        }
    }
    let mut serial = 1usize;
    for label in [1, 2] {
        let x = st[label - 1];
        let chain = CHAINS[label - 1];
        let (first, count) = atom_ranges(x);
        for r in 0..x.len() {
            let (tr, seg) = if label == s.peeled {
                let b = s.body(body_of[r]);
                (Some(&b.tr), format!("B{}", b.number))
            } else {
                (None, String::new())
            };
            let num = x.resid[r].num;
            let resn = String::from_utf8_lossy(&x.resn[r]).into_owned();
            let atoms: Vec<(String, [f64; 3], f32, String)> = if first[r] == usize::MAX {
                vec![(" CA ".to_string(), x.ca[r], x.bfac[r], " C".to_string())]
            } else {
                x.atoms[first[r]..first[r] + count[r]]
                    .iter()
                    .map(|a| {
                        (
                            pdb_atom_name(&a.name, &a.element),
                            a.xyz,
                            a.bfactor,
                            String::from_utf8_lossy(&a.element).into_owned(),
                        )
                    })
                    .collect()
            };
            for (name, xyz, bf, el) in atoms {
                let p = tr.map_or(xyz, |t| t.apply(&xyz));
                validate_coord(&x.name, &p)?;
                writeln!(
                    w,
                    "ATOM  {:>5} {:<4} {:>3} {}{:>4}{}   {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}      {:<4}{:>2}",
                    serial % 100_000,
                    name,
                    resn,
                    chain,
                    num,
                    x.resid[r].icode as char,
                    p[0],
                    p[1],
                    p[2],
                    1.0,
                    bf,
                    seg,
                    el.trim()
                )?;
                serial += 1;
            }
        }
        // TER record: serial, then the chain's last residue
        let last = x.len() - 1;
        let num = x.resid[last].num;
        writeln!(
            w,
            "TER   {:>5}      {:>3} {}{:>4}{}",
            serial % 100_000,
            String::from_utf8_lossy(&x.resn[last]),
            chain,
            num,
            x.resid[last].icode as char
        )?;
        serial += 1;
        // Bound non-water ligands / cofactors, moved with their nearest body
        for h in &x.hetatms {
            let (tr, seg) = if label == s.peeled {
                let r = (h.nearest_res as usize).min(pe.length.saturating_sub(1));
                let b = s.body(body_of[r]);
                (Some(&b.tr), format!("B{}", b.number))
            } else {
                (None, String::new())
            };
            let p = tr.map_or(h.xyz, |t| t.apply(&h.xyz));
            validate_coord(&x.name, &p)?;
            let hnum = if (-999..=9999).contains(&h.resid.num) {
                h.resid.num
            } else {
                h.resid.num.rem_euclid(10_000)
            };
            let name = pdb_atom_name(&h.name, &h.element);
            let resn = String::from_utf8_lossy(&h.resn);
            let el = String::from_utf8_lossy(&h.element);
            writeln!(
                w,
                "HETATM{:>5} {:<4} {:>3} {}{:>4}{}   {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}      {:<4}{:>2}",
                serial % 100_000,
                name,
                resn,
                chain,
                hnum,
                h.resid.icode as char,
                p[0],
                p[1],
                p[2],
                1.0,
                h.bfactor,
                seg,
                el.trim()
            )?;
            serial += 1;
        }
    }
    writeln!(w, "END   ")
}

/// Minimum and maximum coordinate values representable in PDB fixed-width `%8.3f` columns.
pub const PDB_COORD_MIN: f64 = -999.999;
pub const PDB_COORD_MAX: f64 = 9999.999;

/// Verify one 3D coordinate fits in PDB `%8.3f` columns without overflowing.
pub fn validate_coord(name: &str, p: &[f64; 3]) -> io::Result<()> {
    if p.iter()
        .any(|&v| !v.is_finite() || !(PDB_COORD_MIN..=PDB_COORD_MAX).contains(&v))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{name} coordinates ({:.3}, {:.3}, {:.3}) cannot be represented in PDB ({PDB_COORD_MIN}..{PDB_COORD_MAX}); choose mmCIF/alignment/JSON formats",
                p[0], p[1], p[2]
            ),
        ));
    }
    Ok(())
}

/// Preserve author identifiers and coordinates exactly or fail, rather than wrap into collisions.
pub fn validate(s: &Structure) -> io::Result<()> {
    if s.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("cannot write PDB for empty structure {}", s.name),
        ));
    }
    if let Some(r) = s.resid.iter().find(|r| !(-999..=9999).contains(&r.num)) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            format!("{} residue {r} cannot be represented in PDB (-999..9999); choose alignment/JSON formats or explicitly renumber the input", s.name)));
    }
    for p in &s.ca {
        validate_coord(&s.name, p)?;
    }
    for a in &s.atoms {
        validate_coord(&s.name, &a.xyz)?;
    }
    Ok(())
}
