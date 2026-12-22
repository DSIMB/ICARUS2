//! Pairwise alignment in FASTA (columns follow the rigid structure).

use std::io::{self, Write};

use crate::summary::Summary;

pub fn write(s: &Summary, w: &mut dyn Write) -> io::Result<()> {
    let names = s.seq_names();
    for label in [1, 2] {
        writeln!(w, ">{} {}", names[label - 1], s.describe(label))?;
        for part in s.row(label).as_bytes().chunks(60) {
            w.write_all(part)?;
            writeln!(w)?;
        }
    }
    Ok(())
}
