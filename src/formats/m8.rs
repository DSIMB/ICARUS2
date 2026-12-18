//! BLAST-tabular lines, one per rigid body (like several HSPs of one pair):
//! query target fident alnlen mismatch gapopen qstart qend tstart tend evalue
//! bits body tm_body rmsd. evalue and bits are those of the pair
//! (`Scores::evalue`), repeated on each body's line. Positions are
//! 1-based sequence positions.

use std::io::{self, Write};

use crate::evalue;
use crate::summary::Summary;

pub fn lines(s: &Summary) -> Vec<String> {
    let (e, bits) = (
        evalue::format_ln(s.scores.ln_evalue()),
        format!("{:.1}", s.scores.bits),
    );
    s.bodies
        .iter()
        .filter_map(|b| {
            let cols = s.body_columns(b.number);
            if cols.is_empty() {
                return None;
            }
            let st = s.aln_stats(cols);
            Some(format!(
                "{}\t{}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{e}\t{bits}\tB{}\t{:.4}\t{:.2}",
                s.inputs[0].name,
                s.inputs[1].name,
                st.fident,
                st.alnlen,
                st.mismatch,
                st.gapopen,
                st.start[0],
                st.end[0],
                st.start[1],
                st.end[1],
                b.number,
                b.tm_share,
                b.rmsd_core
            ))
        })
        .collect()
}

pub fn write(s: &Summary, w: &mut dyn Write) -> io::Result<()> {
    for l in lines(s) {
        writeln!(w, "{l}")?;
    }
    Ok(())
}
