//! Pairwise alignment in Clustal W format, with the standard conservation
//! line (`*` identical, `:` strongly similar, `.` weakly similar).

use std::io::{self, Write};

use crate::summary::Summary;

const STRONG: [&str; 9] = [
    "STA", "NEQK", "NHQK", "NDEQ", "QHRK", "MILV", "MILF", "HY", "FYW",
];
const WEAK: [&str; 11] = [
    "CSA", "ATV", "SAG", "STNK", "STPA", "SGND", "SNDEQK", "NDEQHK", "NEQHRK", "FVLIM", "HFY",
];

fn in_group(groups: &[&str], a: u8, b: u8) -> bool {
    groups
        .iter()
        .any(|g| g.as_bytes().contains(&a) && g.as_bytes().contains(&b))
}

fn conservation(a: u8, b: u8) -> char {
    if a == b'-' || b == b'-' {
        ' '
    } else if a == b {
        '*'
    } else if in_group(&STRONG, a, b) {
        ':'
    } else if in_group(&WEAK, a, b) {
        '.'
    } else {
        ' '
    }
}

pub fn write(s: &Summary, w: &mut dyn Write) -> io::Result<()> {
    let names = s.seq_names();
    let rows = [s.row(1), s.row(2)];
    writeln!(
        w,
        "CLUSTAL W (ICARUS {} flexible structural alignment; columns follow {})\n",
        env!("CARGO_PKG_VERSION"),
        s.input(s.rigid).name
    )?;
    let wn = names.iter().map(|n| n.len()).max().unwrap_or(0).max(10) + 4;
    let cons: String = rows[0]
        .bytes()
        .zip(rows[1].bytes())
        .map(|(a, b)| conservation(a, b))
        .collect();
    let len = rows[0].len();
    let mut counts = [0usize; 2];
    for start in (0..len).step_by(60) {
        let end = (start + 60).min(len);
        for k in 0..2 {
            let part = &rows[k][start..end];
            counts[k] += part.bytes().filter(|&c| c != b'-').count();
            writeln!(w, "{:<wn$}{} {}", names[k], part, counts[k])?;
        }
        writeln!(w, "{:<wn$}{}", "", &cons[start..end])?;
        writeln!(w)?;
    }
    Ok(())
}
