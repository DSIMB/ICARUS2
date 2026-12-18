//! Residue-level correspondence: one row per alignment column, both
//! structures (1-based position, author residue id, one-letter code), the body
//! and PU of the peeled residue, and the distance after superposition.

use std::io::{self, Write};

use crate::summary::Summary;

pub fn write(s: &Summary, w: &mut dyn Write) -> io::Result<()> {
    writeln!(
        w,
        "col\tbody\tpu\tpos1\tresid1\taa1\tpos2\tresid2\taa2\tdist"
    )?;
    for (k, c) in s.columns.iter().enumerate() {
        let mut f = vec![
            (k + 1).to_string(),
            c.body.map_or("-".into(), |b| format!("B{b}")),
            c.pu.map_or("-".into(), |u| format!("PU{u}")),
        ];
        for label in [1, 2] {
            match s.idx(c, label) {
                Some(i) => {
                    let inp = s.input(label);
                    f.push((i + 1).to_string());
                    f.push(inp.resid[i].to_string());
                    f.push(inp.aa(i).to_string());
                }
                None => f.extend(["-".to_string(), "-".to_string(), "-".to_string()]),
            }
        }
        f.push(c.dist.map_or("-".into(), |d| format!("{d:.2}")));
        writeln!(w, "{}", f.join("\t"))?;
    }
    Ok(())
}
