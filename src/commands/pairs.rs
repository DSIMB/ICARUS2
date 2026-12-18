//! `icarus pairs`: align a list of pairs of structure files. Structures are
//! read and preprocessed once; pairs are aligned in parallel.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use rayon::prelude::*;

use crate::align::align_pair;
use crate::cli::{Global, PairsArgs};
use crate::columns::{self, OutputSpec};
use crate::commands::common::{load, read_pairs};
use crate::dp::DpWork;
use crate::human;
use crate::interrupt::{self, Interrupted};
use crate::outfiles;
use crate::prep::{prepare, PrepParams, Prepared};
use crate::progress::{JobContext, Progress};

const WHAT: &str = "icarus pairs";

pub fn run(a: PairsArgs, g: &Global) -> Result<()> {
    if a.format_output.as_deref() == Some("help") {
        print!("{}", columns::help());
        return Ok(());
    }
    let Some(pairs_path) = a.pairs.as_deref() else {
        crate::cli::missing_required("pairs", &["<PAIRS>"]);
    };
    let (pp, mut ap) = (PrepParams::default(), a.opts.params());
    ap.reference = a.reference;
    let spec = OutputSpec::new(a.format_mode, a.format_output.as_deref())?
        .with_evalue(a.db_size.unwrap_or(1), a.max_evalue)?
        .with_prob_learned(ap.learned_for_prob());
    if a.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(a.threads)
            .build_global()
            .ok();
    }
    let list = read_pairs(pairs_path)?;

    // duplicate rows retain the 2.0 table semantics
    let mut seen = HashSet::new();
    let mut duplicates = 0;
    let mut self_pairs = 0;
    let mut reverse = 0;
    for (x, y) in &list {
        self_pairs += usize::from(x == y);
        reverse += usize::from(x != y && seen.contains(&(y, x)));
        if !seen.insert((x, y)) {
            duplicates += 1;
        }
    }
    if duplicates + self_pairs + reverse > 0 {
        human::status(
            g.quiet,
            WHAT,
            &format!(
                "{duplicates} duplicates, {self_pairs} self-pairs, {reverse} reverse-orientation rows; all retained in the table"
            ),
        );
    }
    // the output is known before any work: check it (`-` means stdout)
    let output = a.output.as_ref().filter(|p| p.as_os_str() != "-");
    let outs: Vec<PathBuf> = output.into_iter().cloned().collect();
    let mut ids: Vec<&String> = list.iter().flat_map(|(x, y)| [x, y]).collect();
    ids.sort();
    ids.dedup();
    let input_paths: Vec<PathBuf> = ids
        .iter()
        .map(|id| a.dir.join(format!("{id}{}", a.ext)))
        .collect();
    let mut inputs: Vec<_> = input_paths.iter().map(|p| p.as_path()).collect();
    inputs.push(pairs_path);
    outfiles::check_distinct(&outs, &inputs)?;
    for d in outfiles::check_outputs(&outs, a.force)? {
        human::status(g.quiet, WHAT, &format!("created directory {}", d.display()));
    }

    // structures, read and preprocessed once
    let t0 = Instant::now();
    let prog = Progress::start(
        WHAT,
        "structures",
        ids.len() as u64,
        0,
        &JobContext::default(),
        g.quiet,
    );
    let loaded: Vec<(String, std::result::Result<Prepared, String>)> = ids
        .par_iter()
        .map(|id| {
            let path = a.dir.join(format!("{id}{}", a.ext));
            let r = load(&path, None, false, &a.input)
                .map(|s| prepare(s, &pp))
                .map_err(|e| format!("{e:#}"));
            prog.inc(1);
            ((*id).clone(), r)
        })
        .collect();
    prog.finish();
    let mut prepared: HashMap<String, Prepared> = HashMap::new();
    let mut failed: Vec<(String, String)> = Vec::new();
    for (id, r) in loaded {
        match r {
            Ok(p) => {
                prepared.insert(id, p);
            }
            Err(e) => failed.push((id, e)),
        }
    }
    if let Some((id, e)) = failed.first() {
        let skipped = list
            .iter()
            .filter(|(x, y)| !prepared.contains_key(x) || !prepared.contains_key(y))
            .count();
        human::warn(
            g.quiet,
            &format!(
                "{} structure{} could not be read and {} pair{} skipped (first: {id}: {e})",
                failed.len(),
                human::plural(failed.len()),
                skipped,
                human::plural(skipped)
            ),
        );
    }
    let t1 = Instant::now();

    // alignments
    interrupt::install("stopping: no result table will be written");
    let prog = Progress::start(
        WHAT,
        "pairs",
        list.len() as u64,
        0,
        &JobContext::default(),
        g.quiet,
    );
    let rows: Vec<Option<String>> = list
        .par_iter()
        .map_init(DpWork::default, |work, (ia, ib)| {
            if interrupt::requested() {
                return None;
            }
            let row = match (prepared.get(ia), prepared.get(ib)) {
                (Some(x), Some(y)) => {
                    let t = Instant::now();
                    let r = align_pair(x, y, &ap, work);
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    spec.row(&r, x, y, ms)
                }
                _ => None,
            };
            prog.inc(1);
            row
        })
        .collect();
    prog.finish();
    if interrupt::requested() {
        return Err(Interrupted::new(
            "interrupted: no result table written; run the command again",
        )
        .into());
    }
    let t2 = Instant::now();

    // the result table
    let n = rows.iter().flatten().count();
    let write_rows = |w: &mut dyn Write| -> std::io::Result<()> {
        if let Some(h) = spec.header() {
            writeln!(w, "{h}")?;
        }
        for r in rows.iter().flatten() {
            writeln!(w, "{r}")?;
        }
        Ok(())
    };
    match output {
        Some(p) => outfiles::write_file_force(p, a.force, write_rows)?,
        None => {
            let out = std::io::stdout();
            let mut l = std::io::BufWriter::new(out.lock());
            write_rows(&mut l)?;
            l.flush()?;
        }
    }
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "{} structures prepared in {}, {} pairs aligned in {} ({} pairs/s){}",
            prepared.len(),
            human::duration((t1 - t0).as_secs_f64()),
            n,
            human::duration((t2 - t1).as_secs_f64()),
            human::rate(n as f64 / (t2 - t1).as_secs_f64().max(1e-9)),
            output.map_or(String::new(), |p| format!(" -> {}", p.display()))
        ),
    );
    Ok(())
}
