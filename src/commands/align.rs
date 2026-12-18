//! `icarus align`: one pair; the report on the terminal and, with `-o`, the
//! output files (each written atomically, existing ones refused unless
//! `--force`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;

use crate::align::align_pair;
use crate::cli::{self, AlignArgs, Global};
use crate::columns::{self, FormatMode, OutputSpec};
use crate::commands::common::{load_model, strip_name};
use crate::dp::DpWork;
use crate::formats::{self, json, Format};
use crate::human;
use crate::outfiles;
use crate::output;
use crate::prep::{prepare, PrepParams};
use crate::render::terminal::{render, RenderOpts};
use crate::summary;

const WHAT: &str = "icarus align";

pub fn run(mut a: AlignArgs, g: &Global) -> Result<()> {
    a.structure1 = crate::fetch::local(&a.structure1, WHAT, g.quiet)?;
    a.structure2 = crate::fetch::local(&a.structure2, WHAT, g.quiet)?;
    let formats = formats::select(a.out_dir.is_some(), a.formats.as_deref())?;
    let name = |p: &Path| strip_name(&p.file_name().unwrap_or_default().to_string_lossy());
    let prefix = a.prefix.clone().unwrap_or_else(|| {
        format!(
            "{}_vs_{}",
            formats::file_stem(&name(&a.structure1)),
            formats::file_stem(&name(&a.structure2))
        )
    });
    let plan: Vec<(Format, PathBuf)> = match &a.out_dir {
        Some(d) => formats
            .iter()
            .map(|&f| (f, d.join(format!("{prefix}.{}", f.suffix()))))
            .collect(),
        None => Vec::new(),
    };
    // outputs are checked before any work
    if plan
        .iter()
        .any(|(f, _)| matches!(f, Format::Pml | Format::Cxc))
    {
        formats::check_script_file_name(&prefix)?;
    }
    let mut outs: Vec<PathBuf> = plan.iter().map(|(_, p)| p.clone()).collect();
    outs.extend(a.out_pdb.iter().cloned());
    outfiles::check_distinct(&outs, &[a.structure1.as_path(), a.structure2.as_path()])?;
    for d in outfiles::check_outputs(&outs, a.force)? {
        human::status(g.quiet, WHAT, &format!("created directory {}", d.display()));
    }

    let keep = a.out_pdb.is_some() || formats.contains(&Format::Pdb);
    let (pp, mut ap) = (PrepParams::default(), a.opts.params());
    ap.reference = a.reference;
    let t0 = Instant::now();
    let m1 = a.model1.or(a.input.model);
    let m2 = a.model2.or(a.input.model);
    let x = prepare(
        load_model(&a.structure1, a.chain1.as_deref(), m1, keep, &a.input)?,
        &pp,
    );
    let y = prepare(
        load_model(&a.structure2, a.chain2.as_deref(), m2, keep, &a.input)?,
        &pp,
    );
    for (p, st) in [(&a.structure1, &x.s), (&a.structure2, &y.s)] {
        for w in &st.warnings {
            human::warn(g.quiet, &format!("{}: {w}", p.display()));
        }
    }
    if keep {
        formats::pdb::validate(&x.s)?;
        formats::pdb::validate(&y.s)?;
    }
    let t1 = Instant::now();
    let r = align_pair(&x, &y, &ap, &mut DpWork::default());
    let t2 = Instant::now();
    let timing = ((t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3);
    let db_size = a.db_size.unwrap_or(1);
    // (the probability of homology only with the settings it was learned with)
    let s = summary::build_with(
        &r,
        &x,
        &y,
        [Some(a.structure1.as_path()), Some(a.structure2.as_path())],
        None,
        ap.learned_for_prob(),
    )
    .with_db_size(db_size);

    let files: Vec<(String, String)> = plan
        .iter()
        .map(|(f, p)| (p.display().to_string(), f.describe(&s)))
        .collect();
    let pdb_name = plan
        .iter()
        .find(|(f, _)| *f == Format::Pdb)
        .and_then(|(_, p)| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    for (f, path) in &plan {
        match f {
            Format::Report => {
                let txt = render(
                    &s,
                    &RenderOpts {
                        detail: a.report,
                        color: false,
                        term_width: None,
                        files: files.clone(),
                        timing: Some(timing),
                    },
                );
                outfiles::write_file_force(path, a.force, |w| w.write_all(txt.as_bytes()))?
            }
            Format::Pdb => outfiles::write_file_force(path, a.force, |w| {
                formats::pdb::write(&s, [&x.s, &y.s], w)
            })?,
            Format::Pml => outfiles::write_file_force(path, a.force, |w| {
                formats::pml::write(&s, &pdb_name, w)
            })?,
            Format::Cxc => outfiles::write_file_force(path, a.force, |w| {
                formats::cxc::write(&s, &pdb_name, w)
            })?,
            Format::Fasta => {
                outfiles::write_file_force(path, a.force, |w| formats::fasta::write(&s, w))?
            }
            Format::Clustal => {
                outfiles::write_file_force(path, a.force, |w| formats::clustal::write(&s, w))?
            }
            Format::Sto => {
                outfiles::write_file_force(path, a.force, |w| formats::sto::write(&s, w))?
            }
            Format::M8 => outfiles::write_file_force(path, a.force, |w| formats::m8::write(&s, w))?,
            Format::Pairs => {
                outfiles::write_file_force(path, a.force, |w| formats::pairs::write(&s, w))?
            }
            Format::Tsv => {
                let spec = OutputSpec::new(FormatMode::Tsv, None)?
                    .with_evalue(db_size, None)?
                    .with_prob_learned(ap.learned_for_prob());
                let row = spec.row(&r, &x, &y, timing.1).unwrap_or_default();
                let header = spec.header().unwrap_or_default();
                outfiles::write_file_force(path, a.force, |w| writeln!(w, "{header}\n{row}"))?
            }
            Format::Json => {
                let doc = json::AlignDoc::new(
                    &s,
                    json::Parameters {
                        min_plddt: a.input.min_plddt,
                        mode: a.opts.mode,
                        reference: a.reference,
                        db_size,
                    },
                    Some(json::Timing {
                        preprocessing_ms: timing.0,
                        alignment_ms: timing.1,
                    }),
                    plan.iter().map(|(_, p)| p.display().to_string()).collect(),
                );
                outfiles::write_file_force(path, a.force, |w| json::write_align(&doc, w))?
            }
        }
    }
    if let Some(p) = &a.out_pdb {
        let mv = if r.reversed { &y } else { &x };
        outfiles::write_file_force(p, a.force, |w| output::write_moved_pdb(w, &r.flex, mv))?;
    }

    if a.tsv {
        // the 2.0 record, then the E-values and the probability of homology
        let cols: Vec<&str> = columns::LEGACY
            .into_iter()
            .chain(columns::EVALUE)
            .chain(columns::PROB)
            .collect();
        let spec = OutputSpec::new(FormatMode::Tsv, Some(&cols.join(",")))?
            .with_evalue(db_size, None)?
            .with_prob_learned(ap.learned_for_prob());
        println!("{}", spec.header().unwrap_or_default());
        println!("{}", spec.row(&r, &x, &y, 0.0).unwrap_or_default());
    } else if !g.quiet {
        let opts = RenderOpts {
            detail: a.report,
            color: g.stdout_color(),
            term_width: cli::terminal_width(),
            files,
            timing: Some(timing),
        };
        print!("{}", render(&s, &opts));
    }
    Ok(())
}
