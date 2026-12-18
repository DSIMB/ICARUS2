//! `icarus score` and `icarus peel`.

use anyhow::Result;

use crate::cli::{Global, InputOpts, PeelArgs, ScoreArgs};
use crate::commands::common::{ensure_alignable, load};
use crate::fetch;
use crate::human;
use crate::output;
use crate::prep::{prepare, PrepParams};

/// The columns of `icarus score`, the measure each needs, and what it is.
const SCORE_COLUMNS: [(&str, &str); 11] = [
    (
        "tm",
        "TM-score normalised by the shorter structure (or --len)",
    ),
    (
        "tm_search",
        "the score the residues are paired by (search d0), by the shorter structure",
    ),
    ("aligned", "number of aligned residue pairs"),
    (
        "tm_by_1",
        "TM-score normalised by the length of structure 1",
    ),
    (
        "tm_by_2",
        "TM-score normalised by the length of structure 2",
    ),
    ("gdt_ts", "GDT_TS (1, 2, 4, 8 A), in %, normalised like tm"),
    (
        "gdt_ha",
        "GDT_HA (0.5, 1, 2, 4 A), in %, normalised like tm",
    ),
    ("close", "aligned pairs within 5 A"),
    ("rmsd_close", "RMSD of the pairs within 5 A (NA when none)"),
    (
        "identity",
        "identical residues among the aligned pairs, in % (X matches nothing)",
    ),
    (
        "identity_close",
        "identical residues among the pairs within 5 A, in %",
    ),
];

pub fn score(a: ScoreArgs, g: &Global) -> Result<()> {
    if a.columns.trim() == "help" {
        println!("Columns of icarus score (--columns, comma-separated, or all):");
        for (c, what) in SCORE_COLUMNS {
            println!("  {c:<15}{what}");
        }
        return Ok(());
    }
    let (structure1, structure2) = match (&a.structure1, &a.structure2) {
        (Some(s1), Some(s2)) => (s1, s2),
        (None, None) => crate::cli::missing_required("score", &["<STRUCTURE1>", "<STRUCTURE2>"]),
        (None, Some(_)) => crate::cli::missing_required("score", &["<STRUCTURE1>"]),
        (Some(_), None) => crate::cli::missing_required("score", &["<STRUCTURE2>"]),
    };
    let cols: Vec<&str> = if a.columns.trim() == "all" {
        SCORE_COLUMNS.iter().map(|c| c.0).collect()
    } else {
        a.columns
            .split(',')
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .collect()
    };
    anyhow::ensure!(
        !cols.is_empty(),
        "--columns is empty (\"help\" lists the columns)"
    );
    let mut m = output::Measures::default();
    for &c in &cols {
        match c {
            "tm" | "tm_search" | "aligned" => {}
            "tm_by_1" | "tm_by_2" => m.by_chain = true,
            "gdt_ts" | "gdt_ha" => m.gdt = true,
            "close" | "rmsd_close" => m.close = true,
            "identity" => m.identity = true,
            "identity_close" => (m.identity, m.close) = (true, true),
            _ => anyhow::bail!("unknown column {c:?} (\"help\" lists the columns)"),
        }
    }
    let (p1, p2) = (
        fetch::local(structure1, "icarus score", g.quiet)?,
        fetch::local(structure2, "icarus score", g.quiet)?,
    );
    let x = load(
        &p1,
        a.chain1.as_deref(),
        false,
        &InputOpts {
            min_plddt: None,
            model: a.model1.or(a.model),
        },
    )?;
    let y = load(
        &p2,
        a.chain2.as_deref(),
        false,
        &InputOpts {
            min_plddt: None,
            model: a.model2.or(a.model),
        },
    )?;
    for w in x.warnings.iter().chain(&y.warnings) {
        human::warn(g.quiet, w);
    }
    ensure_alignable(&x)?;
    ensure_alignable(&y)?;
    let r = output::score_superposed(&x.ca, &y.ca, &x.seq, &y.seq, a.len, m);
    let na = |v: Option<f64>, p: usize| v.map_or("NA".to_string(), |v| format!("{v:.p$}"));
    let row: Vec<String> = cols
        .iter()
        .map(|&c| match c {
            "tm" => format!("{:.4}", r.tm),
            "tm_search" => format!("{:.4}", r.tm_search),
            "aligned" => r.n_aligned.to_string(),
            "tm_by_1" => format!("{:.4}", r.tm_by[0]),
            "tm_by_2" => format!("{:.4}", r.tm_by[1]),
            "gdt_ts" => format!("{:.2}", r.gdt_ts),
            "gdt_ha" => format!("{:.2}", r.gdt_ha),
            "close" => r.n_close.to_string(),
            "rmsd_close" => na(r.rmsd_close, 3),
            "identity" => na(r.identity, 2),
            _ => na(r.identity_close, 2),
        })
        .collect();
    println!("# {}", cols.join("\t"));
    println!("{}", row.join("\t"));
    if a.pairs {
        for (i, j, d) in r.pairs {
            println!("{}\t{}\t{:.3}", x.resid[i as usize], y.resid[j as usize], d);
        }
    }
    Ok(())
}

pub fn peel(a: PeelArgs, g: &Global) -> Result<()> {
    let path = fetch::local(&a.structure, "icarus peel", g.quiet)?;
    let s = load(
        &path,
        a.chain.as_deref(),
        false,
        &InputOpts {
            min_plddt: None,
            model: a.model,
        },
    )?;
    for w in &s.warnings {
        human::warn(g.quiet, w);
    }
    ensure_alignable(&s)?;
    let p = prepare(s, &PrepParams::default());
    println!("{} residues; secondary structure:", p.len());
    println!(
        "{}",
        p.ss.iter()
            .map(|&c| if c == ' ' { '-' } else { c })
            .collect::<String>()
    );
    for (lvl, nodes) in p.tree.levels.iter().enumerate() {
        let spans: Vec<String> = nodes
            .iter()
            .map(|&n| {
                format!(
                    "{}-{}",
                    p.s.resid[p.tree.nodes[n].start], p.s.resid[p.tree.nodes[n].end]
                )
            })
            .collect();
        println!("level {lvl}: {} PUs  {}", nodes.len(), spans.join(" "));
    }
    Ok(())
}
