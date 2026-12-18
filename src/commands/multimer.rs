//! `icarus multimer`: align two complexes. The report on the terminal, or a
//! TSV record (`--tsv`), and the alignment as a JSON file (`--json`); with
//! `--pairs`, a list of pairs of complexes, one TSV row a pair.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::cli::{Global, MultimerArgs};
use crate::commands::common::read_pairs;
use crate::geom::{dist2, Transform, V3};
use crate::human;
use crate::multimer::{align_complexes, Complex, ComplexResult, MultimerParams, Solution};
use crate::outfiles;
use crate::prep::PrepParams;
use crate::structure::read_complex;

const WHAT: &str = "icarus multimer";

/// Search: the rigid alignment of two chains is taken as it is when it reaches this TM-score
/// (`search_params`).
const SEARCH_CHAIN_EXIT: f64 = 0.5;
/// Search, many queries: candidates of one query aligned at a time.
const QUERY_BATCH: usize = 8;
/// Search: structures of the database the prefilter returns for each distinct chain of a query,
/// for one candidate complex asked (a complex may be found through several of its chains).
const CHAIN_HITS: usize = 4;

/// Columns of the TSV record.
pub const TSV_HEADER: &str = "query\ttarget\tchains1\tchains2\tlen1\tlen2\tpaired\ttm1\ttm2\ttm1_perm\ttm2_perm\tperm_pairs\ttm_chains\ttm_rigid\ttm_flex\tgroups\tgroup1\tfine_rigid\tfine_flex\taligned\tcore\trmsd\tchain_map\tgroup_map\tgroup_moves\twhole_moves\talignments\tms\tchains_similar\tmin_chain_tm\tmax_chain_rmsd\tchain_evidence";

/// A chain pair counts as moved by a group when the group holds this many of
/// its residue pairs (as a body counts in the report of a pair of chains).
const MIN_GROUP_PAIRS: usize = crate::summary::TOPO_MIN_CORE;

fn load(path: &Path, a: &MultimerArgs) -> Result<Complex> {
    load_with(path, a, false)
}

/// `keep_atoms`: every atom is kept, to write the complex moved.
fn load_with(path: &Path, a: &MultimerArgs, keep_atoms: bool) -> Result<Complex> {
    let chains = read_complex(path, a.all_models, keep_atoms)?;
    let name = chains[0].name.clone();
    Ok(Complex::new(name, chains, &PrepParams::default(), true))
}

fn params(a: &MultimerArgs) -> MultimerParams {
    let mut p = MultimerParams::default();
    if a.rigid {
        p.max_groups = 1;
    }
    p
}

pub fn run(a: MultimerArgs, g: &Global) -> Result<()> {
    if a.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(a.threads)
            .build_global()
            .ok();
    }
    if a.pairs.is_some() {
        return run_pairs(&a, g);
    }
    let (p1, p2) = (
        a.structure1.as_deref().context("complex 1 is missing")?,
        a.structure2.as_deref().context("complex 2 is missing")?,
    );
    if p2.is_dir() || crate::db::is_db(p2) {
        return run_search(&a, p1, p2, g);
    }
    let outs: Vec<PathBuf> = a
        .json
        .iter()
        .chain(&a.out_pdb)
        .chain(&a.out_rigid_pdb)
        .cloned()
        .collect();
    outfiles::check_distinct(&outs, &[p1, p2])?;
    for d in outfiles::check_outputs(&outs, a.force)? {
        human::status(g.quiet, WHAT, &format!("created directory {}", d.display()));
    }
    let t0 = Instant::now();
    let keep_atoms = a.out_pdb.is_some() || a.out_rigid_pdb.is_some();
    let (q, t) = (load_with(p1, &a, keep_atoms)?, load(p2, &a)?);
    let t1 = Instant::now();
    let r = align_complexes(&q, &t, &params(&a));
    let ms = t1.elapsed().as_secs_f64() * 1e3;
    if let Some(path) = &a.out_pdb {
        // (with --rigid: the one superposition of the complex)
        let moved = if a.rigid { &r.rigid } else { &r.flex };
        outfiles::write_file_force(path, a.force, |w| write_moved(w, moved, &q, &t))?;
    }
    if let Some(path) = &a.out_rigid_pdb {
        outfiles::write_file_force(path, a.force, |w| write_moved(w, &r.rigid, &q, &t))?;
    }
    if let Some(path) = &a.json {
        let doc = json(&r, &q, &t);
        outfiles::write_file_force(path, a.force, |w| {
            serde_json::to_writer(&mut *w, &doc).map_err(std::io::Error::other)?;
            writeln!(w)
        })?;
    }
    if a.tsv {
        println!("{TSV_HEADER}");
        println!("{}", tsv_row(&r, &q, &t, ms));
    } else if !g.quiet {
        print!(
            "{}",
            report(&r, &q, &t, a.rigid, ((t1 - t0).as_secs_f64() * 1e3, ms))
        );
    }
    Ok(())
}

/// The settings of a search: one rigid body for each hit, from a quick alignment of the chains
/// (the quick pass of `icarus search`, one direction, the rigid alignment of two chains taken as
/// soon as it reaches a TM-score of 0.5). The complex is then superposed and its chains aligned
/// again under that superposition, as for a pair: on development pairs the TM-score matches
/// that of the full chain alignment. With `--groups`, uses the full pair settings.
fn search_params(a: &MultimerArgs) -> MultimerParams {
    let mut p = MultimerParams {
        min_tm: a.min_tm,
        ..Default::default()
    };
    if !a.groups {
        p.max_groups = 1;
        p.align = p.align.quick_pass();
        p.align.both_directions = false;
        p.align.rigid_exit = SEARCH_CHAIN_EXIT;
        p.align.exit_sure = SEARCH_CHAIN_EXIT;
    }
    p
}

/// Search: `QUERY DATABASE`. Every query complex is aligned with the complexes of the database
/// that the prefilter finds most like it (`complexdb::candidates`), or with all of them
/// (`--exhaustive`); one row a hit, each query's hits together, the best first.
fn run_search(a: &MultimerArgs, query: &Path, target: &Path, g: &Global) -> Result<()> {
    use crate::complexdb::{self, Table};
    use crate::prefilter::QueryIn;
    for (given, name) in [
        (a.json.is_some(), "--json"),
        (a.out_pdb.is_some(), "--out-pdb"),
        (a.out_rigid_pdb.is_some(), "--out-rigid-pdb"),
        (a.tsv, "--tsv"),
        (a.rigid, "--rigid"),
    ] {
        anyhow::ensure!(
            !given,
            "{name} is for a pair of complexes; {} is a database or a folder (a search: one row a hit; \
             its hits are aligned as one rigid body unless --groups is given)",
            target.display()
        );
    }
    anyhow::ensure!(a.candidates > 0, "--candidates must be at least 1");
    anyhow::ensure!(a.min_chains > 0, "--min-chains must be at least 1");
    let output = a.output.as_ref().filter(|p| p.as_os_str() != "-");
    let outs: Vec<PathBuf> = output.into_iter().cloned().collect();
    outfiles::check_distinct(&outs, &[query, target])?;
    for d in outfiles::check_outputs(&outs, a.force)? {
        human::status(g.quiet, WHAT, &format!("created directory {}", d.display()));
    }
    let db = if target.is_dir() {
        crate::commands::createdb::cached_complex_db(target, a.all_models, a.threads, g)?
    } else {
        target.to_path_buf()
    };
    let table = Table::read(&db)?;
    let ix = crate::commands::prefilter::ensure_index(&db, WHAT, g.quiet, false)?;
    let complex_of = table.complex_of();
    // the queries: one complex, or every complex of a database of complexes
    let queries: Vec<Complex> = if crate::db::is_db(query) {
        let qt = Table::read(query)?;
        let recs = crate::db::index_db(query)?;
        qt.complexes
            .par_iter()
            .map(|e| {
                let items = (e.first as usize..e.first as usize + e.chains())
                    .map(|k| crate::db::read_record(query, &recs[k]))
                    .collect::<Result<Vec<_>>>()?;
                Ok(Complex::from_prepared(e.name.clone(), items))
            })
            .collect::<Result<_>>()?
    } else {
        vec![load(query, a)?]
    };
    let p = search_params(a);
    // the chains a hit of each query pairs at least (--min-chains, or all the query's chains long
    // enough to be paired when it has fewer); the complexes of the database with fewer chains are
    // no candidates of it
    let need: Vec<usize> = queries
        .iter()
        .map(|q| a.min_chains.min(q.pairable_chains()).max(1))
        .collect();
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "{} quer{} against {} complexes ({} chains) of {}: {}",
            human::count(queries.len() as u64),
            if queries.len() == 1 { "y" } else { "ies" },
            human::count(table.complexes.len() as u64),
            human::count(table.db.count),
            db.display(),
            if a.exhaustive {
                "every complex is aligned".to_string()
            } else {
                format!(
                    "the {} complexes the prefilter finds most like each query are aligned",
                    human::count(a.candidates as u64)
                )
            }
        ),
    );
    // the prefilter, once for the distinct chains of every query: the complexes of the database
    // that score most for each query, with their score (without a prefilter: every complex, 0)
    let t0 = Instant::now();
    // (without a prefilter every query has the same list: kept once)
    let every: Vec<(u32, f64)> = if a.exhaustive {
        (0..table.complexes.len() as u32)
            .map(|x| (x, 0.0))
            .collect()
    } else {
        Vec::new()
    };
    let found: Vec<Vec<(u32, f64)>> = if a.exhaustive {
        Vec::new()
    } else {
        // (the chains of query k are `first[k]..first[k + 1]` of `qin`)
        let mut qin: Vec<QueryIn> = Vec::new();
        let mut weight: Vec<f64> = Vec::new();
        let mut allow: Vec<Option<std::sync::Arc<[bool]>>> = Vec::new();
        let mut first = vec![0usize];
        // the structures of the database whose complex holds at least n chains, for each n asked
        let mut masks: HashMap<usize, std::sync::Arc<[bool]>> = HashMap::new();
        for (q, &n) in queries.iter().zip(&need) {
            let mask = (n > 1).then(|| {
                masks
                    .entry(n)
                    .or_insert_with(|| {
                        complex_of
                            .iter()
                            .map(|&x| table.complexes[x as usize].chains() >= n)
                            .collect()
                    })
                    .clone()
            });
            for (k, p) in q.distinct_chains() {
                qin.push(QueryIn::from_prepared(p));
                weight.push(q.rep.iter().filter(|&&r| r == k).count() as f64);
                allow.push(mask.clone());
            }
            first.push(qin.len());
        }
        let k = (CHAIN_HITS * a.candidates).min(ix.models() as usize);
        let f = crate::prefilter::search_allowing(&ix, &qin, k, &allow, &|_| ())?;
        (0..queries.len())
            .map(|k| {
                let r = first[k]..first[k + 1];
                complexdb::candidates(&f.hits[r.clone()], &weight[r], &complex_of, a.candidates)
            })
            .collect()
    };
    let t_prefilter = t0.elapsed().as_secs_f64();
    // progress: the candidates of every query (a query that ends early counts as if it had taken them all)
    let each = if a.exhaustive {
        table.complexes.len()
    } else {
        a.candidates.min(table.complexes.len())
    };
    let prog = crate::progress::Progress::start(
        WHAT,
        "candidates",
        (queries.len() * each) as u64,
        0,
        &crate::progress::JobContext::default(),
        g.quiet,
    );
    // --exhaustive aligns every complex: no end of a query (the list is in the order of the
    // database, not best first)
    let end_after = if a.exhaustive { 0 } else { a.end_after };
    // One query: its candidates best first, `batch` at a time (the batches only bound the work
    // done past the end; the rows do not depend on them, nor does an error met past the end). A
    // candidate stopped at its chains has no row; a hit pairs at least `n` chains
    // (`ComplexResult::paired`). The query ends at the first candidate that closes a run of
    // `--end-after` candidates without a hit: what follows is not aligned, and what a batch had
    // aligned beyond it is dropped. Returns its rows, the best first, and the candidates aligned.
    let one = |q: &Complex,
               found: &[(u32, f64)],
               n: usize,
               batch: usize|
     -> Result<(Vec<String>, usize)> {
        // (the prefilter found none with fewer chains; without it, every complex comes here)
        let found: Vec<(u32, f64)> = found
            .iter()
            .copied()
            .filter(|&(x, _)| table.complexes[x as usize].chains() >= n)
            .collect();
        let mut done: Vec<Option<(f64, String)>> = Vec::with_capacity(found.len());
        let (mut misses, mut computed) = (0usize, 0usize);
        'candidates: for (b, part) in found.chunks(batch.max(1)).enumerate() {
            let part_done: Vec<Result<Option<(f64, String)>>> = part
                .par_iter()
                .enumerate()
                .map(|(k, &(x, score))| {
                    let e = &table.complexes[x as usize];
                    let t = complexdb::load(&db, &ix, e)?;
                    let t0 = Instant::now();
                    let r = align_complexes(q, &t, &p);
                    prog.inc(1);
                    let hit = !r.stopped && r.tm1.max(r.tm2) >= a.min_tm && r.paired(q, &t) >= n;
                    Ok(hit.then(|| {
                        let row = tsv_row(&r, q, &t, t0.elapsed().as_secs_f64() * 1e3);
                        (r.tm1, format!("{row}\t{}\t{score:.1}", b * batch + k + 1))
                    }))
                })
                .collect();
            computed += part_done.len();
            for r in part_done {
                let r = r?;
                misses = if r.is_some() { 0 } else { misses + 1 };
                done.push(r);
                if end_after > 0 && misses >= end_after {
                    break 'candidates;
                }
            }
        }
        prog.inc(each.saturating_sub(computed) as u64);
        // the best first; ties in the order of the names (the row starts with the two names)
        let mut rows: Vec<(f64, String)> = done.into_iter().flatten().collect();
        rows.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
        Ok((rows.into_iter().map(|r| r.1).collect(), computed))
    };
    let t1 = Instant::now();
    let threads = rayon::current_num_threads();
    // many queries: the queries in parallel, each taking its candidates a few at a time (little is
    // aligned past the end of a query, and the threads that have no query left help with the
    // last ones); few: one query after the other, its candidates in parallel
    let per_query: Vec<(Vec<String>, usize)> = if queries.len() >= threads {
        queries
            .par_iter()
            .enumerate()
            .map(|(k, q)| one(q, found.get(k).unwrap_or(&every), need[k], QUERY_BATCH))
            .collect::<Result<_>>()?
    } else {
        let batch = if end_after > 0 {
            threads.max(8)
        } else {
            each.max(1)
        };
        queries
            .iter()
            .enumerate()
            .map(|(k, q)| one(q, found.get(k).unwrap_or(&every), need[k], batch))
            .collect::<Result<_>>()?
    };
    prog.finish();
    let t_align = t1.elapsed().as_secs_f64();
    let aligned: u64 = per_query.iter().map(|x| x.1 as u64).sum();
    let out: Vec<String> = per_query.into_iter().flat_map(|x| x.0).collect();
    let write = |w: &mut dyn Write| -> std::io::Result<()> {
        // (two more columns than for a pair: where the prefilter ranked the complex, and its score there)
        writeln!(w, "{TSV_HEADER}\tcandidate\tprefilter")?;
        for r in &out {
            writeln!(w, "{r}")?;
        }
        Ok(())
    };
    match output {
        Some(path) => outfiles::write_file_force(path, a.force, |w| write(w))?,
        None => write(&mut std::io::stdout().lock())?,
    }
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "{} candidates, {} hits reported; prefilter {}, alignments {} (wall clock)",
            human::count(aligned),
            human::count(out.len() as u64),
            human::duration(t_prefilter),
            human::duration(t_align)
        ),
    );
    Ok(())
}

fn run_pairs(a: &MultimerArgs, g: &Global) -> Result<()> {
    let list_path = a.pairs.as_deref().context("the list of pairs is missing")?;
    let list = read_pairs(list_path)?;
    let mut ids: Vec<&String> = list.iter().flat_map(|(x, y)| [x, y]).collect();
    ids.sort();
    ids.dedup();
    let output = a.output.as_ref().filter(|p| p.as_os_str() != "-");
    let outs: Vec<PathBuf> = output.into_iter().chain(&a.alignments).cloned().collect();
    outfiles::check_distinct(&outs, &[list_path])?;
    for d in outfiles::check_outputs(&outs, a.force)? {
        human::status(g.quiet, WHAT, &format!("created directory {}", d.display()));
    }
    let loaded: Vec<(String, std::result::Result<Complex, String>)> = ids
        .par_iter()
        .map(|id| {
            let path = a.dir.join(format!("{id}{}", a.ext));
            ((*id).clone(), load(&path, a).map_err(|e| format!("{e:#}")))
        })
        .collect();
    let mut complexes: HashMap<String, Complex> = HashMap::new();
    let mut failed: Vec<(String, String)> = Vec::new();
    for (id, r) in loaded {
        match r {
            Ok(c) => {
                complexes.insert(id, c);
            }
            Err(e) => failed.push((id, e)),
        }
    }
    if let Some((id, e)) = failed.first() {
        human::warn(
            g.quiet,
            &format!(
                "{} complex{} could not be read; their pairs are skipped (first: {id}: {e})",
                failed.len(),
                if failed.len() == 1 { "" } else { "es" }
            ),
        );
    }
    let p = params(a);
    // (the row of a pair, and its alignment when alignments are asked for)
    let rows: Vec<Option<(String, String)>> = list
        .par_iter()
        .map(|(x, y)| {
            let (q, t) = (complexes.get(x)?, complexes.get(y)?);
            let t0 = Instant::now();
            let r = align_complexes(q, t, &p);
            let row = tsv_row(&r, q, t, t0.elapsed().as_secs_f64() * 1e3);
            let doc = if a.alignments.is_some() {
                json(&r, q, t).to_string()
            } else {
                String::new()
            };
            Some((row, doc))
        })
        .collect();
    let write = |w: &mut dyn Write| -> std::io::Result<()> {
        writeln!(w, "{TSV_HEADER}")?;
        for (r, _) in rows.iter().flatten() {
            writeln!(w, "{r}")?;
        }
        Ok(())
    };
    match output {
        Some(path) => outfiles::write_file_force(path, a.force, |w| write(w))?,
        None => write(&mut std::io::stdout().lock())?,
    }
    if let Some(path) = &a.alignments {
        outfiles::write_file_force(path, a.force, |w| {
            for (_, doc) in rows.iter().flatten() {
                writeln!(w, "{doc}")?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// What the report counts of a solution.
struct Counts {
    aligned: usize,
    core: usize,
    rmsd: f64,
}

/// Residue pairs of a solution, those within 5 Å under the superposition of
/// their group, and the RMSD of these.
fn counts(s: &Solution, q: &Complex, t: &Complex) -> Counts {
    let (mut aligned, mut core, mut sum) = (0, 0, 0.0);
    for c in &s.matches {
        for (&(i, j), &g) in c.pairs.iter().zip(&c.pair_group) {
            let d2 = dist2(
                &s.groups[g as usize].apply(&q.ca[i as usize]),
                &t.ca[j as usize],
            );
            aligned += 1;
            if d2 <= 25.0 {
                core += 1;
                sum += d2;
            }
        }
    }
    Counts {
        aligned,
        core,
        rmsd: if core > 0 {
            (sum / core as f64).sqrt()
        } else {
            0.0
        },
    }
}

/// `A:B,C:D`: each query chain with its target chain.
fn chain_map(s: &Solution, q: &Complex, t: &Complex) -> String {
    let m: Vec<String> = s
        .matches
        .iter()
        .map(|c| format!("{}:{}", q.chains[c.q].chain, t.chains[c.t].chain))
        .collect();
    if m.is_empty() {
        "-".to_string()
    } else {
        m.join(",")
    }
}

/// The groups that hold at least `MIN_GROUP_PAIRS` pairs of a chain pair (the
/// one that holds most when none does), with their number of pairs.
fn groups_of(c: &crate::multimer::ChainMatch, groups: usize) -> Vec<(usize, usize)> {
    let mut n = vec![0usize; groups];
    for &g in &c.pair_group {
        n[g as usize] += 1;
    }
    let most = (0..groups).max_by_key(|&g| (n[g], std::cmp::Reverse(g)));
    (0..groups)
        .filter(|&g| n[g] >= MIN_GROUP_PAIRS || (Some(g) == most && n[g] > 0))
        .map(|g| (g, n[g]))
        .collect()
}

/// `A:B/1,C:D/2`: each chain pair with the rigid groups (numbered from 1)
/// that move it; `A:B/1+2` when its pieces are in two groups.
fn group_map(s: &Solution, q: &Complex, t: &Complex) -> String {
    let m: Vec<String> = s
        .matches
        .iter()
        .map(|c| {
            let gs: Vec<String> = groups_of(c, s.groups.len())
                .iter()
                .map(|&(g, _)| (g + 1).to_string())
                .collect();
            format!(
                "{}:{}/{}",
                q.chains[c.q].chain,
                t.chains[c.t].chain,
                gs.join("+")
            )
        })
        .collect();
    if m.is_empty() {
        "-".to_string()
    } else {
        m.join(",")
    }
}

fn chain_evidence_summary(
    r: &ComplexResult,
    q: &Complex,
    t: &Complex,
) -> (usize, f64, f64, String) {
    let mut similar = 0usize;
    let mut min_tm = f64::INFINITY;
    let mut max_rmsd = 0.0f64;
    let mut parts = Vec::new();
    for c in &r.rigid.matches {
        if !r.is_paired_chain(c, q, t) {
            continue;
        }
        let m = r.chain_metrics(&r.rigid, c, q, t);
        if m.similar {
            similar += 1;
        }
        min_tm = min_tm.min(c.chain_tm_rigid_max);
        max_rmsd = max_rmsd.max(m.rmsd);
        parts.push(format!(
            "{}:{}={:.2}/{:.2}/{:.1}A",
            q.chains[c.q].chain,
            t.chains[c.t].chain,
            c.chain_tm_rigid_max,
            c.chain_tm_rigid,
            m.rmsd
        ));
    }
    if parts.is_empty() {
        (0, 0.0, 0.0, "-".to_string())
    } else {
        (similar, min_tm, max_rmsd, parts.join(","))
    }
}

fn tsv_row(r: &ComplexResult, q: &Complex, t: &Complex, ms: f64) -> String {
    let n = counts(&r.rigid, q, t);
    let fine = r.fine();
    let (similar, min_chain_tm, max_chain_rmsd, ev) = chain_evidence_summary(r, q, t);
    // share of the residue pairs that the first group holds
    let (first, all) = r
        .flex
        .matches
        .iter()
        .flat_map(|c| &c.pair_group)
        .fold((0usize, 0usize), |(a, b), &g| {
            (a + usize::from(g == 0), b + 1)
        });
    format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.3}\t{:.4}\t{:.4}\t{}\t{}\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{}\t{:.4}\t{:.2}\t{}",
        q.name,
        t.name,
        q.chains.len(),
        t.chains.len(),
        r.len1,
        r.len2,
        r.paired(q, t),
        r.tm1,
        r.tm2,
        r.tm1_permuted,
        r.tm2_permuted,
        out_of_order(r),
        r.tm_chains,
        r.tm_rigid(),
        r.tm_flex(),
        r.flex.groups.len(),
        first as f64 / all.max(1) as f64,
        fine.0,
        fine.1,
        n.aligned,
        n.core,
        n.rmsd,
        chain_map(&r.rigid, q, t),
        group_map(&r.flex, q, t),
        group_moves(
            &r.flex,
            q,
            &r.flex.groups.first().copied().unwrap_or_default(),
            1
        ),
        group_moves(&r.flex, q, &whole_of(r), 0),
        r.aligned,
        ms,
        similar,
        min_chain_tm,
        max_chain_rmsd,
        ev
    )
}

/// Residue pairs that the alignment with pieces in any order holds beyond
/// the alignment in sequence order (0: no chain pair has pieces out of order).
fn out_of_order(r: &ComplexResult) -> usize {
    let pairs = |s: &Solution| s.matches.iter().map(|c| c.pairs.len()).sum::<usize>();
    if r.tm1_permuted > r.tm1 || r.tm2_permuted > r.tm2 {
        pairs(&r.permuted).saturating_sub(pairs(&r.rigid))
    } else {
        0
    }
}

/// `13.0/0.9/3.3,…`: the turn (degrees) of each group, its slide along the
/// axis of the turn and the shift of its centre (Å), against `against`: the
/// groups after the first against the first (`from` 1), or every group
/// against the complex as one rigid body (`from` 0). `-` with one group.
fn group_moves(s: &Solution, q: &Complex, against: &Transform, from: usize) -> String {
    if s.groups.len() < 2 {
        return "-".to_string();
    }
    (from..s.groups.len())
        .map(|g| {
            let m = s.motion(q, g, against);
            format!("{:.1}/{:.1}/{:.1}", m.turn, m.along, m.shift)
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// The superposition of the complex as one rigid body (identity when no
/// chain is paired).
fn whole_of(r: &ComplexResult) -> Transform {
    r.rigid.groups.first().copied().unwrap_or_default()
}

/// The report of two complexes (`rigid`: the groups were not looked for).
fn report(r: &ComplexResult, q: &Complex, t: &Complex, rigid: bool, timing: (f64, f64)) -> String {
    use std::fmt::Write as _;
    let mut o = String::new();
    let _ = writeln!(
        o,
        "ICARUS {} multimer\n\n  1  {}: {} chains ({} distinct sequences), {} residues\n  2  {}: {} chains ({} distinct sequences), {} residues\n",
        env!("CARGO_PKG_VERSION"),
        q.name,
        q.chains.len(),
        q.distinct_sequences(),
        r.len1,
        t.name,
        t.chains.len(),
        t.distinct_sequences(),
        r.len2
    );
    let n = counts(&r.rigid, q, t);
    let paired = r.paired(q, t);
    let similar = r.similar_paired(q, t);
    let sim_note = if similar < paired {
        format!("; {similar} of {paired} independently share a fold (chain TM >= 0.5)")
    } else {
        String::new()
    };
    let _ = writeln!(
        o,
        "One rigid body (residue pairs in sequence order)\n  chains paired   {} of {} and {} (10 residue pairs or more each{}); chain pairs aligned: {}\n  TM-score        {:.4} by complex 1, {:.4} by complex 2\n  chains alone    {:.4} by the smaller complex: every chain superposed on its partner alone,\n                  whatever the arrangement of the chains\n  residue pairs   {}, of which {} within 5 A (RMSD {:.2} A)\n",
        paired,
        q.chains.len(),
        t.chains.len(),
        sim_note,
        chain_map(&r.rigid, q, t),
        r.tm1,
        r.tm2,
        r.tm_chains,
        n.aligned,
        n.core,
        n.rmsd
    );
    let extra = out_of_order(r);
    if extra > 0 {
        let _ = writeln!(
            o,
            "With permuted pieces\n  a chain is a circular permutation of its partner: {} more residue pairs are aligned\n  when its pieces need not follow the sequence order of both chains\n  TM-score        {:.4} by complex 1, {:.4} by complex 2 (same superposition)\n",
            extra, r.tm1_permuted, r.tm2_permuted
        );
    }
    let k = r.flex.groups.len();
    if rigid {
        let _ = writeln!(o, "Rigid groups\n  not looked for (--rigid)\n");
    } else if k <= 1 {
        let _ = writeln!(
            o,
            "Rigid groups\n  one: no group of chains scores enough on its own to pay for a superposition of its own\n"
        );
    } else {
        let f = counts(&r.flex, q, t);
        let (one, groups) = r.fine();
        let _ = writeln!(
            o,
            "Rigid groups\n  {} groups, each with its own superposition\n  TM-score        {:.4} (one rigid body: {:.4}), both by the smaller complex\n  at 3.65 A       {:.4} (one rigid body: {:.4}): the scale the groups are chosen at\n  residue pairs   {}, of which {} within 5 A (RMSD {:.2} A)",
            k,
            r.tm_flex(),
            r.tm_rigid(),
            groups,
            one,
            f.aligned,
            f.core,
            f.rmsd
        );
        for g in 0..k {
            let mut held: Vec<String> = Vec::new();
            for c in &r.flex.matches {
                let gs = groups_of(c, k);
                if let Some(&(_, np)) = gs.iter().find(|x| x.0 == g) {
                    let name = format!("{}:{}", q.chains[c.q].chain, t.chains[c.t].chain);
                    held.push(if gs.len() > 1 {
                        format!("{name} ({np} pairs)")
                    } else {
                        name
                    });
                }
            }
            let said = |m: crate::multimer::Motion| {
                format!(
                    "turned {:.1} deg, moved {:.1} A along the axis of the turn (its centre by {:.1} A)",
                    m.turn, m.along, m.shift
                )
            };
            let gm = r.group_metrics(&r.flex, g, q, t);
            let _ = writeln!(
                o,
                "  group {}  {} residues · RMSD {:.2} A ({} of {} within 5 A, core RMSD {:.2} A)\n           {}",
                g + 1,
                r.flex.sizes[g],
                gm.rmsd,
                gm.n_core,
                gm.n_aligned,
                gm.rmsd_core,
                if held.is_empty() {
                    "-".to_string()
                } else {
                    held.join("  ")
                }
            );
            if g > 0 {
                let _ = writeln!(
                    o,
                    "           against group 1          {}",
                    said(r.flex.motion(q, g, &r.flex.groups[0]))
                );
            }
            let _ = writeln!(
                o,
                "           against one rigid body   {}",
                said(r.flex.motion(q, g, &whole_of(r)))
            );
        }
        o.push('\n');
    }
    let _ = writeln!(
        o,
        "{} pairwise alignments of chains; read and prepared in {:.0} ms, aligned in {:.0} ms",
        r.aligned, timing.0, timing.1
    );
    o
}

fn json(r: &ComplexResult, q: &Complex, t: &Complex) -> serde_json::Value {
    use serde_json::json;
    let chains = |c: &Complex| -> Vec<serde_json::Value> {
        c.chains
            .iter()
            .enumerate()
            .map(|(k, s)| {
                json!({
                    "chain": s.chain,
                    "residues": s.len(),
                    "copy_of": c.chains[c.rep[k]].chain,
                    "same_sequence_as": c.chains[c.seq_rep[k]].chain,
                })
            })
            .collect()
    };
    let res = |c: &Complex, i: u32| -> serde_json::Value {
        let k = c.chain_of(i as usize);
        let s = &c.chains[k];
        json!([s.chain, s.resid[i as usize - c.offset[k]].to_string()])
    };
    let whole = whole_of(r);
    let moved = |m: crate::multimer::Motion| -> serde_json::Value {
        json!({"turn_deg": m.turn, "along_axis": m.along, "centre_shift": m.shift,
            "axis": m.axis, "axis_point": m.point})
    };
    let solution = |s: &Solution, with_group_turns: bool| -> serde_json::Value {
        json!({
            "raw": s.raw,
            "chance": s.chance,
            "groups": s.groups.iter().zip(&s.sizes).enumerate().map(|(g, (tr, size))| {
                let gm = r.group_metrics(s, g, q, t);
                let mut o = json!({
                    "residues": size,
                    "rotation": tr.r,
                    "translation": tr.t,
                    "n_aligned": gm.n_aligned,
                    "n_core": gm.n_core,
                    "rmsd": gm.rmsd,
                    "rmsd_core": gm.rmsd_core,
                });
                if s.groups.len() > 1 {
                    if g > 0 {
                        o["against_group1"] = moved(s.motion(q, g, &s.groups[0]));
                    }
                    o["against_one_rigid_body"] = moved(s.motion(q, g, &whole));
                }
                o
            }).collect::<Vec<_>>(),
            "chain_pairs": s.matches.iter().map(|c| {
                let cm = r.chain_metrics(s, c, q, t);
                let mut o = json!({
                    "chain1": q.chains[c.q].chain,
                    "chain2": t.chains[c.t].chain,
                    "raw": c.raw,
                    "chain_tm_rigid": c.chain_tm_rigid,
                    "chain_tm_rigid_max": c.chain_tm_rigid_max,
                    "in_place_tm1": cm.in_place_tm1,
                    "in_place_tm2": cm.in_place_tm2,
                    "rmsd": cm.rmsd,
                    "n_core": cm.n_core,
                    "rmsd_core": cm.rmsd_core,
                    "similar": cm.similar,
                    "pairs": c.pairs.iter().zip(&c.pair_group).map(|(&(i, j), &g)| json!([res(q, i), res(t, j), g + 1])).collect::<Vec<_>>(),
                });
                if with_group_turns && !s.groups.is_empty() {
                    let gs = groups_of(c, s.groups.len());
                    if let Some(&(g, _)) = gs.first() {
                        if let Some((turn, rmsd_own)) = r.chain_turn_from_group(s, c, g, q, t) {
                            o["turn_from_group_deg"] = json!(turn);
                            o["rmsd_own"] = json!(rmsd_own);
                        }
                    }
                }
                o
            }).collect::<Vec<_>>(),
        })
    };
    let (similar_paired, min_chain_tm, max_chain_rmsd, _) = chain_evidence_summary(r, q, t);
    json!({
        "icarus": env!("CARGO_PKG_VERSION"),
        "complex1": {"name": q.name, "residues": r.len1, "distinct_sequences": q.distinct_sequences(), "chains": chains(q)},
        "complex2": {"name": t.name, "residues": r.len2, "distinct_sequences": t.distinct_sequences(), "chains": chains(t)},
        "lnorm": r.lnorm,
        "paired": r.paired(q, t),
        "chains_similar": similar_paired,
        "min_chain_tm": min_chain_tm,
        "max_chain_rmsd": max_chain_rmsd,
        "tm1": r.tm1,
        "tm2": r.tm2,
        "tm1_permuted": r.tm1_permuted,
        "tm2_permuted": r.tm2_permuted,
        "tm_chains": r.tm_chains,
        "tm_rigid": r.tm_rigid(),
        "tm_flex": r.tm_flex(),
        "groups_scale": {"d0": crate::tm::d0(crate::align::LOCAL_D0_LEN), "one_group_raw": r.one_raw,
            "one_group_chance": r.one_chance, "groups_raw": r.flex.raw, "groups_chance": r.flex.chance},
        "pairwise_alignments": r.aligned,
        "rigid": solution(&r.rigid, false),
        "permuted": solution(&r.permuted, false),
        "flex": solution(&r.flex, true),
    })
}

/// Chain identifiers given when those of the complex are not one character each.
const CHAIN_IDS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

/// Complex 1 moved onto complex 2, as a PDB file: every residue by the
/// superposition of its rigid group, which is that of the nearest paired
/// residue of its chain (the first group for a chain without pairs). The
/// segment ids G1, G2, … name the groups; B-factors are kept. Chains keep
/// their identifiers when these are one character each and all different;
/// otherwise they get A, B, … in order, and remarks give the names.
fn write_moved(w: &mut dyn Write, s: &Solution, q: &Complex, t: &Complex) -> std::io::Result<()> {
    let mut group: Vec<Option<u16>> = vec![None; q.len()];
    for c in &s.matches {
        for (&(i, _), &g) in c.pairs.iter().zip(&c.pair_group) {
            group[i as usize] = Some(g);
        }
    }
    for k in 0..q.chains.len() {
        let (lo, hi) = (q.offset[k], q.offset[k + 1]);
        let paired: Vec<(usize, u16)> = (lo..hi).filter_map(|i| Some((i, group[i]?))).collect();
        for (i, g) in group.iter_mut().enumerate().take(hi).skip(lo) {
            if g.is_none() {
                let near = paired.iter().min_by_key(|(j, _)| j.abs_diff(i));
                *g = Some(near.map_or(0, |x| x.1));
            }
        }
    }
    let mut ids: Vec<u8> = q
        .chains
        .iter()
        .map(|c| *c.chain.as_bytes().first().unwrap_or(&b' '))
        .collect();
    let own = q.chains.iter().all(|c| c.chain.len() == 1)
        && ids.iter().collect::<std::collections::HashSet<_>>().len() == ids.len();
    if !own {
        if q.chains.len() > CHAIN_IDS.len() {
            return Err(std::io::Error::other(format!(
                "{} chains: more than a PDB file can name ({})",
                q.chains.len(),
                CHAIN_IDS.len()
            )));
        }
        ids = CHAIN_IDS[..q.chains.len()].to_vec();
    }
    writeln!(w, "HEADER    ICARUS MULTIMER SUPERPOSITION")?;
    writeln!(
        w,
        "REMARK ICARUS {}: {} moved onto {}, {} rigid group{}",
        env!("CARGO_PKG_VERSION"),
        q.name,
        t.name,
        s.groups.len().max(1),
        if s.groups.len() > 1 { "s" } else { "" }
    )?;
    for (k, c) in q.chains.iter().enumerate() {
        writeln!(
            w,
            "REMARK chain {} = chain {} of {}",
            ids[k] as char, c.chain, q.name
        )?;
    }
    let mut serial = 0usize;
    for (k, c) in q.chains.iter().enumerate() {
        let (first, count) = crate::formats::pdb::atom_ranges(c);
        for r in 0..c.len() {
            let g = group[q.offset[k] + r].unwrap_or(0) as usize;
            let Some(tr) = s.groups.get(g) else { continue };
            let seg = format!("G{}", g + 1);
            let mut line = |name: &str, el: &[u8; 2], xyz: &V3, b: f32| -> std::io::Result<()> {
                serial += 1;
                let x = tr.apply(xyz);
                writeln!(
                    w,
                    "ATOM  {:>5} {:<4} {:>3} {}{:>4}{}   {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}      {:<4}{}",
                    serial % 100000,
                    name,
                    String::from_utf8_lossy(&c.resn[r]),
                    ids[k] as char,
                    c.resid[r].num,
                    c.resid[r].icode as char,
                    x[0],
                    x[1],
                    x[2],
                    1.0,
                    b,
                    seg,
                    String::from_utf8_lossy(el)
                )
            };
            if first[r] == usize::MAX {
                line(" CA ", b" C", &c.ca[r], c.bfac[r])?;
            } else {
                for a in &c.atoms[first[r]..first[r] + count[r]] {
                    line(
                        &String::from_utf8_lossy(&a.name),
                        &a.element,
                        &a.xyz,
                        a.bfactor,
                    )?;
                }
            }
        }
        writeln!(w, "TER")?;
        for h in &c.hetatms {
            let r = (h.nearest_res as usize).min(c.len().saturating_sub(1));
            let g = group[q.offset[k] + r].unwrap_or(0) as usize;
            let Some(tr) = s.groups.get(g) else { continue };
            let seg = format!("G{}", g + 1);
            let x = tr.apply(&h.xyz);
            let hnum = if (-999..=9999).contains(&h.resid.num) {
                h.resid.num
            } else {
                h.resid.num.rem_euclid(10_000)
            };
            serial += 1;
            writeln!(
                w,
                "HETATM{:>5} {:<4} {:>3} {}{:>4}{}   {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}      {:<4}{}",
                serial % 100000,
                crate::formats::pdb::pdb_atom_name(&h.name, &h.element),
                String::from_utf8_lossy(&h.resn),
                ids[k] as char,
                hnum,
                h.resid.icode as char,
                x[0],
                x[1],
                x[2],
                1.0,
                h.bfactor,
                seg,
                String::from_utf8_lossy(&h.element)
            )?;
        }
    }
    writeln!(w, "END")
}
