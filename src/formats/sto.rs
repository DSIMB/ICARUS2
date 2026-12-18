//! Pairwise alignment in Stockholm 1.0, with per-column tracks: body and PU
//! of the peeled residue, distance class after superposition.

use std::io::{self, Write};

use crate::summary::{track_char, Summary};

pub fn write(s: &Summary, w: &mut dyn Write) -> io::Result<()> {
    let names = s.seq_names();
    let sc = &s.scores;
    let body: String = s
        .columns
        .iter()
        .map(|c| c.body.map_or('.', track_char))
        .collect();
    let pu: String = s
        .columns
        .iter()
        .map(|c| c.pu.map_or('.', track_char))
        .collect();
    let dist: String = s
        .columns
        .iter()
        .map(|c| match c.dist {
            None => '.',
            Some(d) if d <= 1.0 => '|',
            Some(d) if d <= 2.0 => ':',
            Some(d) if d <= 4.0 => '+',
            Some(_) => '-',
        })
        .collect();
    let wn = names.iter().map(|n| n.len()).max().unwrap_or(0).max(9) + 2;
    writeln!(w, "# STOCKHOLM 1.0")?;
    writeln!(w, "#=GF ID   {}_vs_{}", names[0], names[1])?;
    writeln!(
        w,
        "#=GF DE   ICARUS {} flexible structural alignment; columns follow {} (rigid)",
        env!("CARGO_PKG_VERSION"),
        s.input(s.rigid).name
    )?;
    writeln!(
        w,
        "#=GF CC   tm_flex={:.4} tm_rigid={:.4} tm_rigid_max={:.4} tm_conn={:.4} bodies={} topology={} findings={}",
        sc.tm_flex,
        sc.tm_rigid,
        sc.tm_rigid_max,
        sc.tm_conn,
        s.bodies.len(),
        s.topology.name(),
        s.codes()
    )?;
    writeln!(
        w,
        "#=GF CC   tracks: body and PU of the peeled residue; dist: | <=1 A, : <=2 A, + <=4 A, - >4 A, . gap"
    )?;
    for label in [1, 2] {
        writeln!(w, "#=GS {} DE {}", names[label - 1], s.describe(label))?;
    }
    writeln!(w)?;
    for label in [1, 2] {
        writeln!(w, "{:<wn$}{}", names[label - 1], s.row(label))?;
    }
    writeln!(w, "{:<wn$}{}", "#=GC body", body)?;
    writeln!(w, "{:<wn$}{}", "#=GC PU", pu)?;
    writeln!(w, "{:<wn$}{}", "#=GC dist", dist)?;
    writeln!(w, "//")
}
