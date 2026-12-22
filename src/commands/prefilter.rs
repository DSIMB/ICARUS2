//! `icarus index` and `icarus prefilter`: ICARUS's own prefilter (constellation hashing, `prefilter.rs`). `index`
//! builds the index of a database next to it; `prefilter` lists the best candidates of each query (the list
//! `icarus search --pairs` reads; `icarus search --fast` does both steps at once).

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

use crate::cli::{Global, IndexArgs, InputOpts, PrefilterArgs};
use crate::commands::common::load;
use crate::constellation::Params;
use crate::db;
use crate::fetch;
use crate::human;
use crate::interrupt;
use crate::outfiles::TempPath;
use crate::prefilter::{self, AnyIndex, Index, QueryIn};
use crate::prep::{prepare, PrepParams};
use crate::progress::{JobContext, Progress};

fn threads(n: usize) {
    if n > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .ok();
    }
}

/// The index of `db`, built (and saved next to it) if missing or if `rebuild`.
pub fn ensure_index(db: &Path, what: &str, quiet: bool, rebuild: bool) -> Result<Index> {
    use crate::commands::search_parts::{self as parts, Taken};
    let p = prefilter::index_path(db);
    if !rebuild && p.exists() {
        return Index::open_for(db);
    }
    if rebuild {
        return build_index(db, &p, None, what, quiet);
    }
    // missing: built by one process (the claim `X.icx.build/index`), the others wait for it. Several processes of
    // a search or prefilter split with --parts (or of a cluster) that each built it and renamed it over the
    // others' could leave a process with a handle to a replaced file (NFS: `Stale file handle`).
    let mut claim_dir = p.as_os_str().to_owned();
    claim_dir.push(".build");
    let claim_dir = PathBuf::from(claim_dir);
    interrupt::install("stopping; no index is written");
    parts::make_parts_dir(&claim_dir)?;
    let mut said = false;
    loop {
        let _ = std::fs::File::open(
            p.parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or(Path::new(".")),
        );
        if p.exists() {
            return Index::open_for(db);
        }
        anyhow::ensure!(
            !interrupt::requested(),
            "interrupted while waiting for the prefilter index {}",
            p.display()
        );
        // (the claim folder again: the builder removes it once the index is there)
        parts::make_parts_dir(&claim_dir)?;
        let names = parts::listing(&claim_dir)?.unwrap_or_default();
        let got = match parts::try_claim(&claim_dir, "index", &names) {
            Ok(t) => t,
            // (the builder removed the claim folder: the index is there, and it is this database's)
            Err(e) if parts::gone_error(&e) && p.exists() => return Index::open_for(db),
            Err(e) => return Err(e),
        };
        match got {
            Taken::Mine(c) => {
                if let Some(l) = parts::takeover_line(&c, &format!("the build of {}", p.display()))
                {
                    human::status(quiet, what, &l);
                }
                // (what a builder that died left: this process holds the only claim to build it)
                parts::remove_dead_temporaries(&p, true);
                // (built meanwhile by the process whose claim this one replaces, or just before)
                let ix = if p.exists() {
                    Index::open_for(db)
                } else {
                    build_index(db, &p, None, what, quiet)
                };
                let lost = c.lost();
                drop(c);
                if !lost {
                    let _ = std::fs::remove_dir_all(&claim_dir);
                }
                return ix;
            }
            Taken::Held(h, pid) => {
                if !said {
                    human::status(
                        quiet,
                        what,
                        &format!(
                            "process {pid} on {h} builds the prefilter index {}: waiting for it",
                            p.display()
                        ),
                    );
                    said = true;
                }
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
        }
    }
}

fn build_index(
    db: &Path,
    p: &Path,
    hub_cap: Option<u64>,
    what: &str,
    quiet: bool,
) -> Result<Index> {
    let n = db::peek_count(db)?;
    // (the records against the hash in the header, before the index is written: the index records that hash)
    crate::dbcheck::verified(db, what, quiet)?;
    human::status(
        quiet,
        what,
        &format!(
            "building the prefilter index of {} ({} structures{}) into {}",
            db.display(),
            human::count(u64::from(n)),
            hub_cap.map_or_else(String::new, |c| format!(", hub cap {}", human::count(c))),
            p.display()
        ),
    );
    interrupt::install("stopping after the current batch; no index is written");
    let tmp = TempPath::new(p)?;
    let prog = Progress::start(
        what,
        "structures",
        2 * u64::from(n),
        0,
        &JobContext::default(),
        quiet,
    );
    let built = prefilter::build_with_hub_cap(db, tmp.path(), &Params::default(), hub_cap, &|k| {
        prog.inc(k)
    });
    prog.finish();
    let built = built?;
    prefilter::remove_shards(p)?;
    tmp.persist(p, true)?;
    let h = &built.head;
    human::status(
        quiet,
        what,
        &format!(
            "index: {} hashes, {} kept ({:.0} a structure; keys held more than {} times dropped{}), {} keys \
             (of {} met; memory {} after counting them), {} slice{}, {} on disk, built in {}",
            human::count(h.hashes),
            human::count(h.postings),
            h.postings as f64 / h.models.max(1) as f64,
            human::count(h.max_postings),
            h.hub_cap
                .map_or_else(String::new, |c| format!(", hub cap {}", human::count(c))),
            human::count(h.keys),
            human::count(built.keys_met),
            human::bytes(built.pass1_peak),
            h.slices.len(),
            human::plural(h.slices.len()),
            human::bytes(built.bytes),
            human::duration(h.build_seconds)
        ),
    );
    Index::open_for(db)
}

/// `icarus index DB --shard-size N`: the head (pass 1, the keys of the whole database) unless a head of this shard
/// size is there, then every shard still missing, each written under a temporary name and renamed when complete.
fn build_sharded(
    db: &Path,
    size: u64,
    hub_cap: Option<u64>,
    force: bool,
    quiet: bool,
) -> Result<()> {
    const WHAT: &str = "icarus index";
    let p = prefilter::index_path(db);
    let n = u64::from(db::peek_count(db)?);
    let params = Params::default();
    // (what an index build of this machine that died left: its head or shards half written)
    for f in crate::commands::search_parts::remove_dead_temporaries(&p, false) {
        human::status(
            quiet,
            WHAT,
            &format!("removed {}, left by an index build that ended", f.display()),
        );
    }
    interrupt::install("stopping after the current batch; the shards written are kept");
    // (the records against the hash in the header, once at the start, before any shard is reused)
    crate::dbcheck::verified(db, WHAT, quiet)?;
    let t0 = std::time::Instant::now();
    // a head of this database and this shard size: the shards still missing are built
    let resume = if p.exists() && !force {
        let ix = Index::open(&p)?;
        let ok = ix.is_head()
            && ix.check_db(db).is_ok()
            && ix.head.hub_cap == hub_cap
            && ix.head.shards.len() as u64 == n.div_ceil(size)
            && ix.head.shards[0].models == size.min(n);
        anyhow::ensure!(
            ok,
            "{} exists and is not the head of an index of {} in shards of {}{}: --force rebuilds it",
            p.display(),
            db.display(),
            size,
            hub_cap.map_or_else(String::new, |c| format!(" (hub cap {c})"))
        );
        Some(ix)
    } else {
        None
    };
    let (counted, shards) = match resume {
        Some(ix) => {
            human::status(
                quiet,
                WHAT,
                &format!(
                    "{}: the head of the index in {} shards is there; building the shards still missing",
                    p.display(),
                    ix.head.shards.len()
                ),
            );
            (prefilter::Counted::of_head(&ix), ix.head.shards.clone())
        }
        None => {
            human::status(
                quiet,
                WHAT,
                &format!(
                    "building the prefilter index of {} ({} structures) in shards of {}: first the keys of the \
                     whole database",
                    db.display(),
                    human::count(n),
                    human::count(size.min(n))
                ),
            );
            let prog = Progress::start(WHAT, "structures", n, 0, &JobContext::default(), quiet);
            let c = prefilter::count_keys(db, &params, size, &|k| prog.inc(k));
            prog.finish();
            let mut c = c?;
            c.hub_cap = hub_cap;
            let shards = prefilter::shard_metas(&p, n, size, &c.starts);
            prefilter::remove_shards(&p)?;
            let tmp = TempPath::new(&p)?;
            prefilter::write_part(
                db,
                tmp.path(),
                &params,
                &c,
                prefilter::Part::Head,
                shards.clone(),
                t0,
                &|_| (),
            )?;
            tmp.persist(&p, true)?;
            human::status(
                quiet,
                WHAT,
                &format!(
                    "head {}: {} keys stored of {} met (keys held more than {} times dropped{}); memory {} after \
                     counting them",
                    p.display(),
                    human::count(c.skeys.len() as u64),
                    human::count(c.keys_met),
                    human::count(c.max_postings),
                    c.hub_cap
                        .map_or_else(String::new, |cap| format!(", hub cap {}", human::count(cap))),
                    human::bytes(c.peak)
                ),
            );
            (c, shards)
        }
    };
    anyhow::ensure!(
        counted.starts.first() == Some(&db::header(db)?.start),
        "{}: the head does not start at the first record of {}: rebuild it with --force",
        p.display(),
        db.display()
    );
    // (the names checked: never a path read from the file)
    let paths = prefilter::shard_paths(
        &p,
        &prefilter::Header {
            models: n,
            shards: shards.clone(),
            ..Index::open(&p)?.head
        },
        counted.dbid.size,
    )?;
    let todo: Vec<usize> = (0..shards.len())
        .filter(|&k| {
            let f = &paths[k];
            !(f.exists()
                && Index::open(f).is_ok_and(|ix| {
                    ix.head.shard.as_ref()
                        == Some(&prefilter::ShardMeta {
                            file: String::new(),
                            ..shards[k].clone()
                        })
                        && ix.head.db == counted.dbid
                        && ix.head.hub_cap == counted.hub_cap
                }))
        })
        .collect();
    let left: u64 = todo.iter().map(|&k| shards[k].models).sum();
    let prog = Progress::start(
        WHAT,
        "structures",
        left,
        n - left,
        &JobContext::default(),
        quiet,
    );
    for &k in &todo {
        let f = &paths[k];
        let tmp = TempPath::new(f)?;
        let built = prefilter::write_part(
            db,
            tmp.path(),
            &params,
            &counted,
            prefilter::Part::Shard { k, size },
            Vec::new(),
            std::time::Instant::now(),
            &|m| prog.inc(m),
        )?;
        tmp.persist(f, true)?;
        human::status(
            quiet,
            WHAT,
            &format!(
                "shard {} of {}: {} structures, {} postings, {} on disk ({})",
                k + 1,
                shards.len(),
                human::count(built.head.models),
                human::count(built.head.postings),
                human::bytes(built.bytes),
                f.display()
            ),
        );
    }
    prog.finish();
    human::status(
        quiet,
        WHAT,
        &format!(
            "index of {} in {} shards ({} built now) in {}",
            db.display(),
            shards.len(),
            todo.len(),
            human::duration(t0.elapsed().as_secs_f64())
        ),
    );
    Ok(())
}

/// A warning naming the queries that got no candidate (a structure without a pair of contact landmarks, such as a
/// short peptide or a single helix, has no hash).
pub fn warn_empty(qs: &[QueryIn], hits: &[Vec<crate::constellation::Cand>], quiet: bool) {
    let empty: Vec<&str> = qs
        .iter()
        .zip(hits)
        .filter(|(_, h)| h.is_empty())
        .map(|(q, _)| q.name.as_str())
        .collect();
    if let Some(first) = empty.first() {
        human::warn(
            quiet,
            &format!(
                "{} quer{} got no candidate: no hash in common with the database (e.g. a very short peptide); \
                 first: {first}",
                human::count(empty.len() as u64),
                if empty.len() == 1 { "y" } else { "ies" }
            ),
        );
    }
}

pub fn run_index(a: IndexArgs, g: &Global) -> Result<()> {
    const WHAT: &str = "icarus index";
    threads(a.threads);
    if !db::is_db(&a.db) {
        return Err(db::not_a_db(&a.db, "target"));
    }
    if let Some(size) = a.shard_size {
        return build_sharded(&a.db, size, a.hub_cap, a.force, g.quiet);
    }
    let p = prefilter::index_path(&a.db);
    if p.exists() && !a.force {
        match Index::open_for(&a.db) {
            Ok(ix) if ix.head.hub_cap == a.hub_cap => {
                human::status(
                    g.quiet,
                    WHAT,
                    &format!(
                        "{} is already the current index of {} (built {}); --force rebuilds it",
                        p.display(),
                        a.db.display(),
                        ix.head.built
                    ),
                );
                return Ok(());
            }
            Ok(ix) => {
                bail!(
                    "{} exists with hub_cap {:?}, requested {:?}: --force rebuilds it",
                    p.display(),
                    ix.head.hub_cap,
                    a.hub_cap
                );
            }
            Err(e) => bail!("{e:#}"),
        }
    }
    build_index(&a.db, &p, a.hub_cap, WHAT, g.quiet)?;
    Ok(())
}

/// The queries: every structure of a query database, or one structure (file or identifier) prepared as
/// `createdb` does, masked like the target database where it is an AlphaFold model.
pub fn queries(
    query: &str,
    chain: Option<&str>,
    input: &InputOpts,
    target: &Path,
    what: &str,
    quiet: bool,
) -> Result<Vec<QueryIn>> {
    let qp = PathBuf::from(query);
    if db::is_db(&qp) {
        anyhow::ensure!(
            chain.is_none() && input.min_plddt.is_none() && input.model.is_none(),
            "--chain, --model and --min-plddt apply to a single query structure, not a database"
        );
        let mut out = Vec::new();
        db::scan_light(&qp, 8192, |b| {
            out.extend(b.into_iter().map(|l| QueryIn {
                name: l.name,
                seq: l.seq,
                ca: l.ca,
                ss: l.ss,
            }));
            Ok(())
        })?;
        return Ok(out);
    }
    if qp.is_dir() {
        return Err(db::not_a_db(&qp, "query"));
    }
    let q = fetch::resolve(query)?;
    human::status(quiet, what, &format!("query: {}", q.what));
    let tmask = db::header(target)?.masking;
    let min_plddt = crate::commands::search::query_min_plddt(
        input.min_plddt,
        &q.path,
        tmask,
        target,
        what,
        quiet,
    );
    let s = load(
        &q.path,
        chain,
        false,
        &InputOpts {
            min_plddt,
            model: input.model,
        },
    )?;
    for w in &s.warnings {
        human::warn(quiet, w);
    }
    crate::commands::common::ensure_alignable(&s)?;
    let p = prepare(s, &PrepParams::default());
    Ok(vec![QueryIn::from_prepared(&p)])
}

/// What makes the candidates `prefilter` writes to a file: the query database (or structure) and the target
/// database, and the number of candidates a query (the only setting that changes them).
pub fn made_of(a: &PrefilterArgs) -> Result<crate::made::Made> {
    let qp = PathBuf::from(&a.query);
    let mut inputs: Vec<(&str, &Path)> = vec![("target", a.target_db.as_path())];
    if db::is_db(&qp) {
        inputs.insert(0, ("query", qp.as_path()));
    }
    let mut settings = format!("-n {}", a.hits);
    if !db::is_db(&qp) {
        settings += &format!(" query {}", a.query);
        if let Some(c) = &a.chain {
            settings += &format!(" --chain {c}");
        }
        if let Some(m) = a.input.model {
            settings += &format!(" --model {m}");
        }
        if let Some(v) = a.input.min_plddt {
            settings += &format!(" --min-plddt {v}");
        }
    }
    crate::made::Made::new("icarus prefilter", &inputs, &settings)
}

/// What to do about an output of another run.
const PREFILTER_HINT: &str = "remove it (and its .made record) or choose another -o";

pub fn run(a: PrefilterArgs, g: &Global) -> Result<()> {
    const WHAT: &str = "icarus prefilter";
    threads(a.threads);
    if !db::is_db(&a.target_db) {
        return Err(db::not_a_db(&a.target_db, "target"));
    }
    // candidates kept in a file (reused later): the databases they are made from verified first (once for their
    // state, `dbcheck::verified`); printed candidates trust the header, as a search does
    if a.output.as_ref().is_some_and(|o| o.as_os_str() != "-") {
        crate::dbcheck::verified(&a.target_db, WHAT, g.quiet)?;
        let qp = PathBuf::from(&a.query);
        if db::is_db(&qp) && qp != a.target_db {
            crate::dbcheck::verified(&qp, WHAT, g.quiet)?;
        }
    }
    // an index in shards is read as it is; an index in one piece is built first if missing
    let ix = match prefilter::index_path(&a.target_db).exists() {
        true => AnyIndex::open_for(&a.target_db)?,
        false => AnyIndex::One(ensure_index(&a.target_db, WHAT, g.quiet, false)?),
    };
    if let Some(n) = a.parts {
        let out = match &a.output {
            Some(o) if o.as_os_str() != "-" => o.clone(),
            _ => bail!("--parts writes its parts and the joined candidates to files: give -o OUT"),
        };
        return run_parts(&a, g, &ix, &out, n as usize);
    }
    let qp = PathBuf::from(&a.query);
    let query_db = db::is_db(&qp);
    let nq = if query_db {
        anyhow::ensure!(
            a.chain.is_none() && a.input.min_plddt.is_none(),
            "--chain and --min-plddt apply to a single query structure, not a database"
        );
        u64::from(db::peek_count(&qp)?)
    } else {
        1
    };
    let h = ix.head();
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "{} quer{} against {} structures ({}){}",
            human::count(nq),
            if nq == 1 { "y" } else { "ies" },
            human::count(h.models),
            match &ix {
                AnyIndex::One(x) => format!(
                    "{} slice{} of the index",
                    x.head.slices.len(),
                    human::plural(x.head.slices.len())
                ),
                AnyIndex::Sharded(s) =>
                    format!("an index in {} shards, read one at a time", s.files.len()),
            },
            if nq > a.queries_at_once {
                format!(", {} queries at a time", human::count(a.queries_at_once))
            } else {
                String::new()
            }
        ),
    );
    // a file: its candidates complete already (made by this very work), or written under a name of this process,
    // recorded, then renamed
    let to_file = a.output.as_ref().filter(|o| o.as_os_str() != "-");
    let made = match to_file {
        Some(o) => {
            let m = made_of(&a)?;
            if crate::made::reusable(o, &m, PREFILTER_HINT)? {
                // (the end of a split run of it finished too, if a joiner stopped after publishing)
                let dir = crate::commands::search_parts::parts_dir(o);
                if dir.exists() {
                    crate::commands::search_parts::leave(&dir);
                }
                human::status(g.quiet, WHAT, &format!("{} is complete", o.display()));
                return Ok(());
            }
            Some((o.clone(), m))
        }
        None => None,
    };
    let tmp_out = made.as_ref().map(|(o, _)| {
        crate::commands::search_parts::remove_dead_temporaries_of(o);
        let mut s = o.as_os_str().to_owned();
        s.push(format!(".tmp.{}", crate::commands::search_parts::tag()));
        PathBuf::from(s)
    });
    let out: Box<dyn Write> = match &tmp_out {
        Some(t) => Box::new(
            std::fs::File::create(t).with_context(|| format!("cannot write {}", t.display()))?,
        ),
        None => Box::new(std::io::stdout().lock()),
    };
    let mut w = BufWriter::new(out);
    writeln!(w, "query\ttarget\tscore\trank")?;
    let (mut n, mut read, mut seconds) = (0u64, 0u64, 0f64);
    let (mut empty, mut first_empty) = (0u64, None::<String>);
    // the queries, a batch at a time: searched, then written
    let mut batch = |qs: Vec<QueryIn>| -> Result<()> {
        let (found, names) = ix.search_named(&qs, a.hits, &|_| ())?;
        for (q, (hits, nm)) in qs.iter().zip(found.hits.iter().zip(&names)) {
            if hits.is_empty() {
                empty += 1;
                first_empty.get_or_insert_with(|| q.name.clone());
            }
            for (r, (c, t)) in hits.iter().zip(nm).enumerate() {
                writeln!(w, "{}\t{}\t{}\t{}", q.name, t, c.score, r + 1)?;
                n += 1;
            }
        }
        read += found.postings_read;
        seconds += found.seconds;
        Ok(())
    };
    if query_db {
        db::scan_light(&qp, a.queries_at_once as usize, |b| {
            batch(
                b.into_iter()
                    .map(|l| QueryIn {
                        name: l.name,
                        seq: l.seq,
                        ca: l.ca,
                        ss: l.ss,
                    })
                    .collect(),
            )
        })?;
    } else {
        batch(queries(
            &a.query,
            a.chain.as_deref(),
            &a.input,
            &a.target_db,
            WHAT,
            g.quiet,
        )?)?;
    }
    w.flush()?;
    drop(w);
    if let (Some((o, m)), Some(t)) = (&made, &tmp_out) {
        // (once: another process making the same file, e.g. the processes of a tree build split with --parts, may have
        // published it first: the same candidates)
        crate::made::publish(t, o, m, true)?;
    }
    if let Some(first) = first_empty {
        human::warn(
            g.quiet,
            &format!(
                "{} quer{} got no candidate: no hash in common with the database (e.g. a very short peptide); \
                 first: {first}",
                human::count(empty),
                if empty == 1 { "y" } else { "ies" }
            ),
        );
    }
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "{} candidates in {} ({} postings read, {:.0} a query)",
            human::count(n),
            human::duration(seconds),
            human::count(read),
            read as f64 / nq.max(1) as f64
        ),
    );
    Ok(())
}

/// The candidates of queries `first..first + count` of the query database `qp` (its records start at byte
/// `start`), `batch` at a time, written to `w` with the header.
#[allow(clippy::too_many_arguments)]
fn candidates_of(
    ix: &AnyIndex,
    qp: &Path,
    start: u64,
    count: u64,
    batch: usize,
    hits: usize,
    w: &mut impl Write,
) -> Result<(u64, u64, f64)> {
    writeln!(w, "query\ttarget\tscore\trank")?;
    let (mut n, mut read, mut seconds) = (0u64, 0u64, 0f64);
    if count == 0 {
        return Ok((0, 0, 0.0));
    }
    db::scan_light_from(qp, start, count, batch, |b| {
        let qs: Vec<QueryIn> = b
            .into_iter()
            .map(|l| QueryIn {
                name: l.name,
                seq: l.seq,
                ca: l.ca,
                ss: l.ss,
            })
            .collect();
        let (found, names) = ix.search_named(&qs, hits, &|_| ())?;
        for (q, (hs, nm)) in qs.iter().zip(found.hits.iter().zip(&names)) {
            for (r, (c, t)) in hs.iter().zip(nm).enumerate() {
                writeln!(w, "{}\t{}\t{}\t{}", q.name, t, c.score, r + 1)?;
                n += 1;
            }
        }
        read += found.postings_read;
        seconds += found.seconds;
        Ok(())
    })?;
    Ok((n, read, seconds))
}

/// `icarus prefilter QDB TARGET --parts N -o OUT`: the queries cut into N parts of consecutive queries
/// (`OUT.parts/K-of-N.tsv`), each claimed by one process (`search_parts`), written under a temporary name and
/// renamed when complete; the process that sees every part complete writes OUT from them, in order (the rows one
/// process writes), then removes OUT.parts.
fn run_parts(a: &PrefilterArgs, g: &Global, ix: &AnyIndex, out: &Path, n: usize) -> Result<()> {
    use crate::commands::search_parts::{self as parts, Taken};
    const WHAT: &str = "icarus prefilter";
    let qp = PathBuf::from(&a.query);
    anyhow::ensure!(
        db::is_db(&qp),
        "--parts shares the queries of a query database"
    );
    let nq = u64::from(db::peek_count(&qp)?);
    let dir = parts::parts_dir(out);
    // OUT is written only by the join (renamed into place), its record before it: there, the candidates are complete
    // if the record says they are this work's
    let made = made_of(a)?;
    if crate::made::reusable(out, &made, PREFILTER_HINT)? {
        // (the end of the work finished too: what a joiner stopped after publishing left of the parts' folder)
        if dir.exists() {
            parts::leave(&dir);
        }
        human::status(g.quiet, WHAT, &format!("{} is complete", out.display()));
        return Ok(());
    }
    parts::make_parts_dir(&dir)?;
    // (OUT published, looked at directly by the file and its record: the parts are joined; published while this
    // process made the folder again: it removes its own files, and the folder if it is empty)
    // (the file opened first: an NFS client checks its attributes again at an open, not at a look-up)
    let published = || {
        // (the folder opened first, then the file: an NFS client checks a folder again at an open, and then forgets
        // what it had noted of names missing in it; a look-up alone may be answered from that note)
        if let Some(d) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
            let _ = std::fs::File::open(d);
        }
        let _ = std::fs::File::open(out);
        crate::made::reusable(out, &made, PREFILTER_HINT).unwrap_or(false) || parts::outer_ended()
    };
    if published() {
        parts::leave(&dir);
        human::status(g.quiet, WHAT, &format!("{} is complete", out.display()));
        return Ok(());
    }
    // the parts' folder is this work's: its record, written by the first process, checked by every other
    let dir_made = dir.join("run.made");
    if !dir_made.exists() {
        // (parts there without the record: what made them is not known, they are never taken)
        let names = parts::listing(&dir)?.unwrap_or_default();
        if let Some(p) = names.iter().find(|x| x.ends_with(".done")) {
            bail!(
                "{} holds parts ({p}) but not the record of the run that made them ({}): they are not taken as \
                 done work, and not replaced; remove {} to start over",
                dir.display(),
                dir_made.display(),
                dir.display()
            );
        }
        let tmp = dir.join(format!("run.made.tmp.{}", parts::tag()));
        let text = serde_json::to_string_pretty(&made)?;
        crate::retry::io(&format!("writing {}", tmp.display()), || {
            std::fs::write(&tmp, &text)
        })
        .with_context(|| format!("cannot write {}", tmp.display()))?;
        crate::outfiles::publish_once(&tmp, &dir_made)
            .with_context(|| format!("cannot write {}", dir_made.display()))?;
    }
    let theirs: crate::made::Made = serde_json::from_str(
        &std::fs::read_to_string(&dir_made)
            .with_context(|| format!("cannot read {}", dir_made.display()))?,
    )
    .with_context(|| format!("{} is not a record of a run", dir_made.display()))?;
    let d = theirs.differences(&made);
    anyhow::ensure!(
        d.is_empty(),
        "{} holds the parts of another run ({}): remove it, or choose another -o",
        dir.display(),
        d.join("; ")
    );
    if let Some(m) = parts::split_of(&dir)?.filter(|&m| m != n) {
        bail!(
            "{} holds a split in {m} parts: run it with --parts {m}, or remove {} to start over",
            out.display(),
            dir.display()
        );
    }
    // where the queries of part k start: from the index when the queries are the target database (same internal
    // database identity and header start, so record offsets match even across symlinks or copies), else from the
    // query database's record index
    let same = prefilter::DbId::of(&qp).ok() == prefilter::DbId::of(&a.target_db).ok()
        && db::header(&qp).ok().map(|h| h.start) == db::header(&a.target_db).ok().map(|h| h.start);
    let recs = if same { None } else { Some(db::index_db(&qp)?) };
    let first = |k: usize| nq * (k as u64 - 1) / n as u64;
    let start = |m: u64| -> Result<u64> {
        if m >= nq {
            return Ok(0);
        }
        match &recs {
            Some(r) => Ok(r[m as usize].span().0),
            None => Ok(ix.span(m as u32)?.0),
        }
    };
    let mine: Vec<usize> = match a.part {
        Some(k) => {
            anyhow::ensure!(
                (1..=n as u64).contains(&k),
                "--part {k}: the parts are numbered 1 to {n}"
            );
            vec![k as usize]
        }
        None => (1..=n).collect(),
    };
    let mut done_here = 0usize;
    // the join this process holds: its claim, its file, the parts appended so far
    let mut joining: Option<(parts::Claim, PathBuf, BufWriter<std::fs::File>, usize)> = None;
    interrupt::install("stopping after the current part");
    // (an error is dropped only when the end of the work explains it: `end_explains`)
    let (mut saw_joined, mut again) = (false, 0usize);
    let ended = |e: &anyhow::Error| parts::end_explains(e, &dir, &published);
    let gone = || parts::work_ended(&dir, &published);
    loop {
        if published() {
            break;
        }
        anyhow::ensure!(
            !interrupt::requested(),
            "interrupted; run the same command to go on with the parts of {}",
            out.display()
        );
        let listed = match parts::listing(&dir) {
            Ok(l) => l,
            Err(e) if ended(&e) => break,
            Err(e) => return Err(e),
        };
        let Some(names) = listed else {
            if gone() {
                break;
            }
            bail!(
                "{} was removed before {} was written",
                dir.display(),
                out.display()
            );
        };
        // (the joiner's mark: OUT published, the parts being removed; no part is taken again)
        if names.contains(parts::JOINED) {
            // (a mark without OUT and without a live holder is stale: removed, and the work goes on)
            if parts::settle_mark(&dir, out, &published, g.quiet)? {
                saw_joined = true;
                break;
            }
            continue;
        }
        // part k complete: its folder published (`search_parts::publish_part`)
        let has = |k: usize| {
            parts::done_dir(out, k, n)
                .file_name()
                .is_some_and(|f| names.contains(&*f.to_string_lossy()))
        };
        let mut took = false;
        for &k in &mine {
            if has(k) {
                continue;
            }
            // (the published output looked at directly before any claim: a listing may be stale)
            if published() {
                break;
            }
            let claim = match parts::try_claim(&dir, &parts::part_stem(k, n), &names) {
                Ok(Taken::Mine(c)) => c,
                Ok(Taken::Held(..)) => continue,
                // (the parts' folder removed by the join: OUT is written, every part is done)
                Err(e) if ended(&e) => break,
                Err(e) => return Err(e),
            };
            if let Some(l) =
                parts::takeover_line(&claim, &format!("part {k}/{n} of {}", out.display()))
            {
                human::status(g.quiet, WHAT, &l);
            }
            // a part missing because the join removed the parts: OUT is written, nothing to do
            if published() {
                drop(claim);
                break;
            }
            let (f0, f1) = (first(k), first(k + 1));
            // written in this process's own folder, published as the part when complete
            let (att, tmp) = parts::attempt_path(out, k, n, claim.generation());
            let wrote = (|| -> Result<()> {
                // (never the parts' folder again: gone, the parts are joined)
                parts::create_dir(&att)?;
                let mut w = BufWriter::new(parts::create_file(&tmp)?);
                let (rows, _, secs) = candidates_of(
                    ix,
                    &qp,
                    start(f0)?,
                    f1 - f0,
                    a.queries_at_once as usize,
                    a.hits,
                    &mut w,
                )?;
                w.flush()?;
                human::status(
                    g.quiet,
                    WHAT,
                    &format!(
                        "part {k}/{n}: queries {}..{}, {} candidates in {}",
                        f0 + 1,
                        f1,
                        human::count(rows),
                        human::duration(secs)
                    ),
                );
                Ok(())
            })();
            // (the last check of ownership, just before publishing; then the publication itself)
            let wrote = wrote
                .and_then(|()| {
                    anyhow::ensure!(
                        !claim.lost(),
                        "the claim of part {k}/{n} is no longer this process's; its candidates were not published"
                    );
                    Ok(())
                })
                .and_then(|()| parts::publish_part(&att, &parts::done_dir(out, k, n)));
            match wrote {
                Ok(true) => done_here += 1,
                // (published by another meanwhile: this one's work made again)
                Ok(false) => again += 1,
                // (the work ended while this part was made: made again)
                Err(e) if ended(&e) => {
                    again += 1;
                    break;
                }
                // taken over while this process could not show it was alive: the part is the taker's now
                Err(e) if claim.lost() || parts::done_dir(out, k, n).exists() => {
                    human::status(
                        g.quiet,
                        WHAT,
                        &if claim.lost() {
                            format!(
                                "part {k}/{n}: {}; this process leaves it and goes on",
                                claim.lost_reason()
                            )
                        } else {
                            format!("part {k}/{n} was completed by another process: this process goes on ({e:#})")
                        },
                    );
                    let _ = std::fs::remove_dir_all(&att);
                }
                Err(e) => return Err(e),
            }
            drop(claim);
            took = true;
            break;
        }
        // the join, as the parts complete: the process that holds the join appends each complete part in turn (from
        // the first) to OUT's file between its own parts, and renames it to OUT when the last is in; a process given
        // --part joins only once every part is complete
        let all: Vec<PathBuf> = (1..=n).map(|k| parts::part_path(out, k, n)).collect();
        let every = (1..=n).all(has);
        if joining.is_none() && (every || (a.part.is_none() && has(1))) && !published() {
            let joiner = match parts::try_claim_join(&dir) {
                Ok(j) => j,
                Err(e) if ended(&e) => None,
                Err(e) => return Err(e),
            };
            if let Some(claim) = joiner {
                if let Some(l) =
                    parts::takeover_line(&claim, &format!("the join of {}", out.display()))
                {
                    human::status(g.quiet, WHAT, &l);
                }
                parts::remove_dead_joins(out);
                let tmp = {
                    let mut s = out.as_os_str().to_owned();
                    s.push(format!(".join-{}", parts::tag()));
                    PathBuf::from(s)
                };
                let f = BufWriter::new(parts::create_file(&tmp)?);
                joining = Some((claim, tmp, f, 0usize));
            }
        }
        if joining.as_ref().is_some_and(|(c, _, _, _)| c.lost()) {
            // (this process could not show it was alive: the join is the taker's now)
            let (claim, tmp, _, _) = joining.take().expect("checked above");
            human::status(
                g.quiet,
                WHAT,
                &format!(
                    "the join of {}: {}; this process leaves it and goes on",
                    out.display(),
                    claim.lost_reason()
                ),
            );
            let _ = std::fs::remove_file(&tmp);
        }
        if let Some((_, _, f, next)) = joining.as_mut() {
            let mut stop = false;
            while *next < n && has(*next + 1) {
                match parts::concatenate_from(&all[*next], *next > 0, f) {
                    Ok(_) => *next += 1,
                    // (a part gone during the join: the output published by another, the work has ended)
                    Err(e) if ended(&e) => {
                        stop = true;
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
            if stop {
                break;
            }
            if *next == n {
                let (claim, tmp, f, _) = joining.take().expect("checked above");
                f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
                // (the last check of ownership, just before publishing OUT)
                if claim.lost() {
                    let _ = std::fs::remove_file(&tmp);
                    continue;
                }
                // (its record first; published once: a joiner that was replaced never writes OUT over the taker's)
                crate::made::publish(&tmp, out, &made, true)?;
                drop(claim);
                // (the mark of the end first: a late process's listing shows it; then the parts)
                parts::mark_joined(&dir);
                parts::remove_parts_dir(&dir);
                human::status(
                    g.quiet,
                    WHAT,
                    &format!("joined the {n} parts -> {}", out.display()),
                );
                break;
            }
        }
        if took {
            continue;
        }
        if a.part.is_some() || published() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
    // (a join this process did not finish: its own file goes; the work ended: its own files in the parts' folder)
    if let Some((_, tmp, _, _)) = joining.take() {
        let _ = std::fs::remove_file(&tmp);
    }
    if saw_joined || published() {
        parts::leave(&dir);
    }
    human::status(
        g.quiet,
        WHAT,
        &format!("{done_here} part(s) done by this process; parts made again: {again}"),
    );
    Ok(())
}
