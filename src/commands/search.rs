//! `icarus search`: flexible alignment of database structures, all-vs-all, over
//! a list of candidate pairs, or over the candidates of ICARUS's prefilter. Written to a file (`-o`),
//! a run is resumable: rows go to `OUT.partial`, and `OUT.meta.json` records,
//! after every block of pairs, how far the run went (see `runrec`). The same
//! command resumes an interrupted run, reports a finished one, and refuses
//! to mix settings.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::IsTerminal;
use std::io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::align::{align_pair_async, AlignParams, PairResult, Target};
use crate::cli::{Global, InputOpts, SearchArgs};
use crate::columns::{self, OutputSpec};
use crate::commands::common::{load, strip_name};
use crate::commands::search_parts::{self as parts, Taken};
use crate::db::{self, read_db, Masking};
use crate::dp::DpWork;
use crate::fetch;
use crate::formats::json::command_line;
use crate::human;
use crate::interrupt::{self, Interrupted};
use crate::outfiles;
use crate::output;
use crate::prefilter;
use crate::prep::{prepare, PrepParams, Prepared};
use crate::progress::{JobContext, Progress};
use crate::resources;
use crate::runrec::{self, RunRecord, Settings, Status};
use crate::structure::is_alphafold_model;

const WHAT: &str = "icarus search";

/// How a run with an output file starts.
enum Start {
    Fresh,
    Resume(RunRecord),
    Complete(RunRecord),
}

/// Default of `--realign-logodds`: a probability of homology of 0.7 %.
const REALIGN_LOGODDS: f64 = -5.0;

/// Target structures whose `Target` (distance grid) is kept at once while a block is aligned.
const TILE: usize = 1024;
/// Target structures whose `Target` is kept at once when a block has more than `TILE` of them, each
/// met by several queries: up to `TILE_KEPT` targets and `TILE_CPU_RESIDUES` total residues per
/// tile (at least 64 targets), cutting tile barriers in half on domain databases while keeping peak
/// memory on large AlphaFold models near that of a 256-target tile.
const TILE_KEPT: usize = 512;
const TILE_CPU_RESIDUES: usize = 125_000;
/// Target tile ceiling when running asynchronous GPU pair tasks: up to `TILE_GPU` targets and
/// `TILE_GPU_RESIDUES` total residues per tile (at least 64 targets), so small-domain databases
/// keep each tile large enough to avoid drain bubbles while large AlphaFold/cryo-EM structures stay
/// memory-bounded, and every target's distance grid, homology inputs, and GPU upload happen once.
const TILE_GPU: usize = 1024;
const TILE_GPU_RESIDUES: usize = 250_000;
/// `--block-size` when it is not given (`cli::SearchArgs`).
const DEFAULT_BLOCK: usize = 20_000;
/// Times the rows of a block (and its checkpoint) are written again after a write failed, after the waits of
/// `retry::WAITS` (5 s, then twice as long each time up to a minute: about 3 min in all), before the process stops.
const WRITE_TRIES: u32 = crate::retry::WAITS.len() as u32;
/// Lenders of a search in rounds whose own candidates are asked of the prefilter at once (their structures and
/// the prefilter's work for them held meanwhile).
const LENDERS_AT_ONCE: usize = 20_000;

/// Score-adaptive `--fast` search (when `--candidates` is not given): keep each query's top
/// `fast_floor` candidates (`550..=1,100`, growing with the database at `800` per `100,000`
/// structures), plus any further Stage-2 candidate scoring at least `FAST_MIN_SCORE` up to
/// `FAST_MAX_CANDS`.
const FAST_FLOOR_MIN: u64 = 550;
const FAST_FLOOR_AT_100K: u64 = 800;
const FAST_FLOOR_MAX: usize = 1_100;
const FAST_MIN_SCORE: f32 = 0.62;
const FAST_MAX_CANDS: usize = 1_800;

/// Score-adaptive Round-0 candidate selection for the default search in rounds (when
/// `--candidates` is not given): keep each query's top `round0_floor` candidates (`260..`,
/// growing at `800` per `100,000` structures up to `100,000` and `sqrt` above), plus any further
/// Stage-2 candidate scoring at least `ROUND0_MIN_SCORE` up to `round0_max` (`360..`, `1,500` at
/// `100,000`, `sqrt` above).
const ROUND0_FLOOR_MIN: u64 = 260;
const ROUND0_FLOOR_AT_100K: u64 = 800;
const ROUND0_MAX_MIN: u64 = 360;
const ROUND0_MAX_AT_100K: u64 = 1_500;
const ROUND0_MIN_SCORE: f32 = 0.58;
const ROUND0_LIGHT_BELOW: f32 = 0.50;

/// Defaults of the rounds: lenders a round for each query (`40` floor, `85` at `100,000`, `sqrt` above) and the
/// cap on the candidates a round adds to a query (`300` floor, `750` at `100,000`, `sqrt` above in round 1;
/// 65 % of it in the later rounds). A lent candidate is aligned in full at once when at least
/// `BRIDGE_SURE_VOTES` lenders lend it or its votes reach `BRIDGE_SURE_WEIGHT` (`rank_lent`).
const LENDERS_FLOOR: u64 = 40;
const LENDERS_AT_100K: u64 = 85;
const ROUND_CAP_FLOOR: u64 = 300;
const ROUND_CAP_AT_100K: u64 = 750;
const BRIDGE_SURE_VOTES: u16 = 3;
const BRIDGE_SURE_WEIGHT: f32 = 0.22;

/// What a thread keeps from one pair to the next: the work space of the alignments, and the `Target` of the query
/// of its last pair.
#[derive(Default)]
struct QueryWork {
    work: DpWork,
    target: Option<(u32, Target)>,
}

/// A `DpWork` borrowed from a single-threaded task pool (GPU task mode) and returned on drop so
/// each worker thread allocates at most `inflight` workspaces across an entire block instead of
/// one per pair.
struct PooledWork {
    work: Option<DpWork>,
    pool: std::rc::Rc<std::cell::RefCell<Vec<DpWork>>>,
}

impl PooledWork {
    fn take(pool: &std::rc::Rc<std::cell::RefCell<Vec<DpWork>>>) -> Self {
        let work = pool.borrow_mut().pop().unwrap_or_default();
        Self {
            work: Some(work),
            pool: pool.clone(),
        }
    }

    fn get_mut(&mut self) -> &mut DpWork {
        self.work.as_mut().expect("borrowed work")
    }
}

impl Drop for PooledWork {
    fn drop(&mut self) {
        if let Some(work) = self.work.take() {
            self.pool.borrow_mut().push(work);
        }
    }
}

/// One pair of a search: with `light`, the quick first pass (its summary kept for the row), then
/// the full alignment (`ap`) again where the pair may be homologous (log-odds of homology at least
/// `realign`, or none); without, the full alignment. `tq`, `tt`: the `Target` of the query and of
/// the target structure, where built beforehand. A task (`tasks`) that waits only for the GPU
/// (feature `gpu`).
#[allow(clippy::too_many_arguments)]
async fn align_search_pair(
    x: &Prepared,
    y: &Prepared,
    tq: Option<&Target>,
    tt: Option<&Target>,
    ap: &AlignParams,
    light: Option<&AlignParams>,
    realign: f64,
    work: &mut DpWork,
) -> (PairResult, Option<crate::summary::Summary>) {
    match light {
        Some(lp) => {
            let st = crate::prof::stage(crate::prof::PAIR_LIGHT);
            let rl = align_pair_async(x, y, tq, tt, lp, work).await;
            drop(st);
            let st = crate::prof::stage(crate::prof::SUMMARY);
            // (the contacts and neighbours of each structure: kept on its Target where there is one)
            let given = [tq.map(|t| t.inputs(&x.s.ca)), tt.map(|t| t.inputs(&y.s.ca))];
            let s = crate::summary::build_with_inputs(&rl, x, y, [None, None], None, true, given);
            drop(st);
            if s.scores.prob_logodds.is_none_or(|v| v >= realign) {
                let _st = crate::prof::stage(crate::prof::PAIR_FULL);
                (align_pair_async(x, y, tq, tt, ap, work).await, None)
            } else {
                (rl, Some(s))
            }
        }
        None => {
            let _st = crate::prof::stage(crate::prof::PAIR_FULL);
            (align_pair_async(x, y, tq, tt, ap, work).await, None)
        }
    }
}

/// What is done to a complete output: the column tree, the rows of each query best first, the record brought up
/// to date, the best hits shown, and the rows printed when they were asked on stdout.
struct Post {
    /// The tree of the target database, if the rows get the column tree.
    tree: Option<PathBuf>,
    /// The target database (whose tree it must be).
    db: PathBuf,
    /// A search of a database against itself (each pair once).
    same: bool,
    mode: crate::columns::FormatMode,
    /// The settings the probability of homology was learned with.
    learned: bool,
    /// `--sort best`.
    sort: bool,
    /// `--top`.
    top: usize,
    /// The output is a temporary file whose rows go to stdout.
    to_stdout: bool,
    quiet: bool,
    /// `--wait-before-post` (tests): a file created before the post step, which waits until it is removed.
    wait: Option<PathBuf>,
}

impl Post {
    /// The column tree and the ranking, applied to the rows of `file` (in place); `db` the target database whose
    /// tree it is. Nothing else is written: the caller records it and publishes.
    fn apply(&self, file: &Path) -> Result<crate::rank::Ranked> {
        if let Some(w) = &self.wait {
            std::fs::write(w, b"").with_context(|| format!("cannot write {}", w.display()))?;
            while w.exists() {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        if let Some(tp) = &self.tree {
            crate::commands::cluster::add_tree_column(file, tp, &self.db, self.same, self.quiet)?;
        }
        crate::rank::rank(file, self.mode, self.learned, self.sort, self.top)
    }

    /// What a complete, post-processed output shows: how its rows are ranked, its best hits, and its rows when they
    /// were asked on stdout.
    fn show(&self, out: &Path, r: Option<&crate::rank::Ranked>) -> Result<()> {
        if let (true, Some(r)) = (self.sort, r) {
            if r.by.is_empty() {
                human::warn(
                    self.quiet,
                    &format!(
                        "the rows are in the order aligned: the output has none of the columns they are ranked on \
                         ({}) with query and target",
                        crate::rank::KEYS.map(|k| k.0).join(", ")
                    ),
                );
            } else {
                human::status(
                    self.quiet,
                    WHAT,
                    &format!(
                        "each query's rows best first, by the column {}{}",
                        r.by[0],
                        if r.by.len() > 1 {
                            format!(" (ties: {})", r.by[1..].join(", "))
                        } else {
                            String::new()
                        }
                    ),
                );
            }
            let on_terminal = self.to_stdout && std::io::stdout().is_terminal();
            if !self.quiet && self.top > 0 && !on_terminal {
                eprint!("{}", crate::rank::table(r));
            }
        }
        if self.to_stdout {
            let mut f =
                File::open(out).with_context(|| format!("cannot open {}", out.display()))?;
            let stdout = std::io::stdout();
            let mut w = stdout.lock();
            // (a reader that stops early, e.g. `| head`, is not an error)
            match std::io::copy(&mut f, &mut w).and_then(|_| w.flush()) {
                Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => return Err(e.into()),
                _ => {}
            }
        }
        Ok(())
    }
}

/// The folder of the temporary output of a search whose rows go to stdout (the rows, their record, the rounds of a
/// search in rounds): a new folder of this process alone, readable by its user only, removed with all it holds
/// when the search ends, however it ends. Nothing in it is ever taken from an earlier run.
struct TmpOut(PathBuf);

impl TmpOut {
    fn create() -> Result<Self> {
        use std::os::unix::fs::DirBuilderExt;
        let base = std::env::temp_dir();
        // a name no other process can foresee; `create` fails on a name that exists (a file, a folder or a link),
        // so the folder is never one somebody else prepared
        for attempt in 0..16u32 {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let mut seed = [0u8; 8];
            let random = File::open("/dev/urandom")
                .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut seed))
                .map_or(nanos as u64, |_| u64::from_le_bytes(seed));
            let dir = base.join(format!(
                "icarus-search-{}-{:016x}{:08x}",
                std::process::id(),
                random,
                (nanos as u32) ^ attempt
            ));
            match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
                Ok(()) => {
                    interrupt::remove_on_exit(&dir);
                    return Ok(Self(dir));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!(
                            "cannot create a temporary folder in {} for rows written to stdout (set TMPDIR, or \
                             give -o FILE)",
                            base.display()
                        )
                    })
                }
            }
        }
        bail!(
            "cannot create a temporary folder in {} for rows written to stdout (set TMPDIR, or give -o FILE)",
            base.display()
        )
    }
}

impl Drop for TmpOut {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Pairs dropped while reading the list.
#[derive(Default)]
struct Dropped {
    unknown: usize,
    repeated: usize,
    examples: Vec<String>,
}

/// Rows go to stdout, or to `OUT.partial` (with durable checkpoints).
struct Sink {
    w: BufWriter<Box<dyn Write>>,
    file: Option<File>,
    bytes: u64,
}

impl Sink {
    fn stdout() -> Self {
        Self {
            w: BufWriter::new(Box::new(std::io::stdout())),
            file: None,
            bytes: 0,
        }
    }

    fn file_at(mut f: File, at: u64) -> Result<Self> {
        f.seek(SeekFrom::Start(at))?;
        let sync = f.try_clone()?;
        Ok(Self {
            w: BufWriter::new(Box::new(f)),
            file: Some(sync),
            bytes: at,
        })
    }

    fn write_line(&mut self, l: &str) -> Result<()> {
        self.w.write_all(l.as_bytes())?;
        self.w.write_all(b"\n")?;
        self.bytes += l.len() as u64 + 1;
        Ok(())
    }

    /// Make every row written so far durable, then record it.
    fn checkpoint(&mut self, rec: &mut RunRecord, pairs_done: usize, meta: &Path) -> Result<()> {
        self.w.flush()?;
        if let Some(f) = &self.file {
            f.sync_data()?;
            rec.pairs_done = pairs_done as u64;
            rec.bytes_written = self.bytes;
            rec.updated = human::datetime_now();
            // (once: the rows' writer tries the block and its checkpoint again itself)
            rec.save_once(meta)?;
        }
        Ok(())
    }
}

pub fn run(a: SearchArgs, g: &Global) -> Result<()> {
    let r = run_search(a, g);
    #[cfg(feature = "gpu")]
    crate::gpu::report();
    r
}

fn run_search(mut a: SearchArgs, g: &Global) -> Result<()> {
    #[cfg(feature = "gpu")]
    crate::gpu::allow();
    #[cfg(not(feature = "gpu"))]
    human::no_gpu_build(g.quiet);
    if a.format_output.as_deref() == Some("help") {
        print!("{}", columns::help());
        return Ok(());
    }
    let (query_arg, mut target_db) = match (a.query.clone(), a.target_db.clone()) {
        (Some(q), Some(t)) => (q, t),
        (None, None) => crate::cli::missing_required("search", &["<QUERY>", "<TARGET>"]),
        (None, Some(_)) => crate::cli::missing_required("search", &["<QUERY>"]),
        (Some(_), None) => crate::cli::missing_required("search", &["<TARGET>"]),
    };
    if a.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(a.threads)
            .build_global()
            .ok();
    }
    // a folder of structures as the target: its database, built on first use and kept in the cache
    let target_given = target_db.clone();
    if target_db.is_dir() {
        target_db = crate::commands::createdb::cached_db(&target_db, a.threads, g)?;
        a.target_db = Some(target_db.clone());
    }
    let mut ap = a.opts.params();
    ap.reference = a.reference;
    // the database's tree (X.ict, `icarus cluster`): the rows get the column tree, computed once the search is
    // complete, from the rows themselves (it reads query, target, and prob_logodds)
    // (not in a mode other than global: the tree reads the log-odds of homology, which are NA there)
    let tree_usable = a.format_mode == crate::columns::FormatMode::Tsv && ap.learned_for_prob();
    let tree_path = (!a.no_tree && tree_usable)
        .then(|| crate::tree::index_path(&target_db))
        .filter(|p| p.exists());
    if let Some(p) = &tree_path {
        // only the column tree reads it: say how to search without it
        crate::tree::TreeFile::load(p)?
            .check_db(p, &target_db)
            .map_err(|e| anyhow::anyhow!("{e}; or leave the column tree out with --no-tree"))?;
    }
    let format_output = match a.format_mode {
        crate::columns::FormatMode::Tsv => Some(search_columns(
            a.format_output.as_deref(),
            tree_path.is_some(),
        )),
        _ => a.format_output.clone(),
    };
    let spec = OutputSpec::new(a.format_mode, format_output.as_deref())?;
    // The level: every structure (--exhaustive), a list (--pairs), or each query's best prefilter candidates
    // (--candidates) and `rounds` rounds of the candidates of the relatives found. --fast: score-adaptive
    // prefilter candidates, no round. A value given wins.
    let use_prefilter = !a.exhaustive && a.pairs.is_none();

    // sizes that grow with the database: a floor for small databases, then linear up to 100,000 structures
    // (800..1,500 candidates and 85 lenders at 100,000), and proportional to sqrt(N / 100,000) above
    // for the default search in rounds; 550..=1,100 guaranteed candidates plus Stage-2 hits >= 0.62 up to
    // 1,800 for --fast
    // (a target that is not a database is reported below; its size here is taken as 0)
    let n_target = db::peek_count(&target_db).map_or(0, u64::from);
    let scaled =
        |at_100k: u64, floor: u64| floor.max((at_100k * n_target + 50_000) / 100_000) as usize;
    let scaled_rounds = |at_100k: u64, floor: u64| -> usize {
        if n_target <= 100_000 {
            scaled(at_100k, floor)
        } else {
            ((at_100k as f64) * ((n_target as f64) / 100_000.0).sqrt()).round() as usize
        }
    };
    let adaptive_fast = a.fast && a.candidates.is_none();
    let fast_floor =
        scaled(FAST_FLOOR_AT_100K, FAST_FLOOR_MIN).min(FAST_FLOOR_MAX.min(FAST_MAX_CANDS));
    let rounds = a.rounds.unwrap_or(if a.fast { 0 } else { 2 });
    let expand = use_prefilter && rounds > 0;
    let adaptive_round0 = expand && a.candidates.is_none();
    let round0_floor = scaled_rounds(ROUND0_FLOOR_AT_100K, ROUND0_FLOOR_MIN);
    let pf_hits = a.candidates.unwrap_or(if a.fast {
        FAST_MAX_CANDS
    } else if expand {
        scaled_rounds(ROUND0_MAX_AT_100K, ROUND0_MAX_MIN)
    } else {
        scaled_rounds(1000, 350)
    });
    let expand_seeds = a
        .lenders
        .unwrap_or(scaled_rounds(LENDERS_AT_100K, LENDERS_FLOOR));
    let round_cap = (expand && a.lenders.is_none() && a.lender_candidates.is_none())
        .then(|| scaled_rounds(ROUND_CAP_AT_100K, ROUND_CAP_FLOOR));
    anyhow::ensure!(
        expand || (a.lenders.is_none() && a.lender_tm.is_none() && a.lender_candidates.is_none()),
        "--lenders, --lender-tm and --lender-candidates go with a search in rounds (--rounds 1 or more; \
         --fast has none)"
    );
    let lender_tm = a.lender_tm.unwrap_or(0.4);
    let lender_candidates = a.lender_candidates.unwrap_or(100);
    if use_prefilter {
        anyhow::ensure!(pf_hits > 0, "--candidates must be at least 1");
        let guaranteed = if adaptive_fast {
            fast_floor
        } else if adaptive_round0 {
            round0_floor
        } else {
            pf_hits
        };
        if n_target > 0 && n_target <= guaranteed as u64 {
            human::status(
                g.quiet,
                WHAT,
                &format!(
                    "the database has {} structures, no more than the {} candidates of this level: the prefilter \
                     still drops those that share nothing with a query; --exhaustive aligns them all",
                    human::count(n_target),
                    human::count(guaranteed as u64)
                ),
            );
        }
    }
    if expand {
        anyhow::ensure!(
            lender_tm.is_finite() && (0.0..1.0).contains(&lender_tm),
            "--lender-tm must lie between 0 and 1"
        );
        anyhow::ensure!(
            expand_seeds > 0 && lender_candidates > 0,
            "--lenders and --lender-candidates must be at least 1"
        );
        anyhow::ensure!(
            a.parts.is_none(),
            "--parts cannot share a search in rounds between processes yet (the default level, --rounds 1 or \
             more): use --fast, --exhaustive or --pairs"
        );
    }
    // two passes, a quick one and the full alignment again for pairs that may be homologous: on every pair of
    // --exhaustive, and on low-Stage-2 / speculative bridge candidates in a search in rounds,
    // when aligned with the default settings (those the probability of homology was learned with).
    let whole = a.exhaustive;
    let exp_light =
        (!a.single_pass && expand && n_target > 64 && ap == crate::align::AlignParams::default())
            .then(|| ap.quick_pass());
    let light = (!a.single_pass && whole && ap == crate::align::AlignParams::default())
        .then(|| ap.quick_pass());
    let realign = a.realign_logodds.unwrap_or(REALIGN_LOGODDS);
    if (a.realign_logodds.is_some() || a.single_pass) && light.is_none() && exp_light.is_none() {
        let why = if a.single_pass && a.realign_logodds.is_some() {
            "--single-pass aligns every pair once"
        } else if !whole && !expand {
            "only --exhaustive and the default level use two passes; --fast and --pairs align every pair once"
        } else {
            "with settings other than the defaults every pair is aligned once"
        };
        if !(a.single_pass && (whole || expand) && a.realign_logodds.is_none()) {
            let what = if a.realign_logodds.is_some() {
                "--realign-logodds"
            } else {
                "--single-pass"
            };
            human::warn(g.quiet, &format!("{what} has no effect: {why}"));
        }
    }
    // what a mode other than global leaves out, said once
    if ap.mode != crate::align::Mode::Global {
        human::warn(
            g.quiet,
            &format!(
                "--mode {}: the homology score was learned on global alignments; the columns prob and \
                 prob_logodds are NA, the column tree is not added, and the rows are ranked by E-value",
                ap.mode.name()
            ),
        );
    }
    // the query's distance grid serves the second direction (or --reference 1)
    let query_grid = ap.both_directions || ap.reference == crate::align::Reference::First;

    // the query: a database, or one structure (file or downloaded identifier)
    let query_path = PathBuf::from(&query_arg);
    if !db::is_db(&target_db) {
        return Err(db::not_a_db(&target_db, "target"));
    }
    // E-values count the whole target database, also when a prefilter or a
    // pair list aligns only part of it
    let db_size = match a.db_size {
        Some(n) => n,
        None => u64::from(db::peek_count(&target_db)?),
    };
    // the probability of homology was learned with the default settings
    let spec = spec
        .with_evalue(db_size, a.max_evalue)?
        .with_prob_learned(ap.learned_for_prob());
    let single = !db::is_db(&query_path);
    if single && query_path.is_dir() {
        return Err(db::not_a_db(&query_path, "query"));
    }
    let query_path = if single {
        anyhow::ensure!(
            a.pairs.is_none(),
            "--pairs needs a query database, not a single structure"
        );
        let q = fetch::resolve(&query_arg)?;
        human::status(g.quiet, WHAT, &format!("query: {}", q.what));
        q.path
    } else {
        anyhow::ensure!(
            a.chain.is_none() && a.input.min_plddt.is_none(),
            "--chain and --min-plddt apply to a single query structure, not a database"
        );
        query_path
    };
    let same = !single
        && (query_path == target_db
            || prefilter::DbId::of(&query_path)
                .ok()
                .zip(prefilter::DbId::of(&target_db).ok())
                .is_some_and(|(a, b)| a == b));

    // pLDDT masking of the query: as asked; else, for an AlphaFold model, as
    // the target database was built. Differences are reported.
    let tmask = db::header(&target_db)?.masking;
    let min_plddt = if single {
        query_min_plddt(
            a.input.min_plddt,
            &query_path,
            tmask,
            &target_db,
            WHAT,
            g.quiet,
        )
    } else {
        if !same {
            compare_masking(&query_path, &target_db, tmask, g.quiet)?;
        }
        None
    };
    let input = InputOpts {
        min_plddt,
        model: a.input.model,
    };

    // rows go to a file unless stdout is redirected (or "-o -")
    let output: Option<PathBuf> = match &a.output {
        Some(o) if o.as_os_str() == "-" => None,
        Some(o) => Some(o.clone()),
        None if std::io::stdout().is_terminal() => {
            let base = |p: &Path| strip_name(&p.file_name().unwrap_or_default().to_string_lossy());
            let stem = |p: &Path| {
                let n = base(p);
                n.strip_suffix(".icdb").map_or(n.clone(), str::to_string)
            };
            let dbname = if target_given.is_dir() {
                std::fs::canonicalize(&target_given)
                    .ok()
                    .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                    .unwrap_or_else(|| "folder".to_string())
            } else if base(&target_db) == "structures.icdb" {
                std::fs::canonicalize(&target_db)
                    .ok()
                    .and_then(|p| {
                        p.parent()
                            .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()))
                    })
                    .unwrap_or_else(|| stem(&target_db))
            } else {
                stem(&target_db)
            };
            let ext = match a.format_mode {
                crate::columns::FormatMode::Tsv => "tsv",
                crate::columns::FormatMode::Jsonl => "jsonl",
                crate::columns::FormatMode::M8 => "m8",
            };
            let o = PathBuf::from(format!("{}_vs_{dbname}.{ext}", stem(&query_path)));
            human::status(
                g.quiet,
                WHAT,
                &format!(
                    "stdout is a terminal: results go to {} (\"-o -\" prints them here)",
                    o.display()
                ),
            );
            Some(o)
        }
        None => None,
    };

    // Rows for stdout that must be complete before they are written (ranked, in rounds, or with the column
    // tree) go through a temporary file, removed at the end.
    let ranked = a.sort == crate::cli::SortRows::Best;
    let via_tmp = output.is_none() && (ranked || expand || tree_path.is_some());
    let (output, _tmp_out) = if via_tmp {
        let guard = TmpOut::create()?;
        (
            Some(guard.0.join(format!("rows.{}", spec.mode_name()))),
            Some(guard),
        )
    } else {
        (output, None)
    };
    let post = Post {
        tree: (!a.no_tree).then(|| tree_path.clone()).flatten(),
        db: target_db.clone(),
        same,
        mode: a.format_mode,
        learned: ap.learned_for_prob(),
        sort: ranked,
        top: a.top,
        to_stdout: via_tmp,
        quiet: g.quiet,
        wait: a.wait_before_post.clone(),
    };
    if let Some(p) = post.tree.as_ref() {
        human::status(
            g.quiet,
            WHAT,
            &format!(
                "the database's tree {}: the rows get the column tree at the end",
                p.display()
            ),
        );
    }

    // what this command is, from cheap fingerprints (database headers, pair list)
    let qprint = if single {
        runrec::structure_print(&query_path)?
    } else {
        runrec::db_print(&query_path)?
    };
    let tprint = if same {
        qprint.clone()
    } else {
        runrec::db_print(&target_db)?
    };
    // the pair list: hashed whole (a process reads it whole anyway), but for a list by number read part by part,
    // which is recognised by its size here and by its identity recorded once for the search (`ListIdentity`)
    let streamed_list = a.pairs_by_number
        && a.sort == crate::cli::SortRows::List
        && a.parts.is_some()
        && output.is_some();
    let pprint = a
        .pairs
        .as_deref()
        .map(|p| {
            if streamed_list {
                runrec::file_print_by_parts(p)
            } else {
                runrec::file_print_whole(p)
            }
        })
        .transpose()?;
    let settings = Settings {
        shared_bodies: a.opts.shared_bodies,
        min_rigid: a.min_rigid,
        columns: spec.cols.join(","),
        mode: spec.mode_name().to_string(),
        alignment_mode: a.opts.mode.name().to_string(),
        chain: a.chain.clone(),
        min_plddt: input.min_plddt,
        db_size: spec.db_size,
        max_evalue: spec.max_evalue,
        prefilter: use_prefilter.then(|| {
            let mut d = if adaptive_fast {
                format!(
                    "icarus prefilter, {fast_floor}..{FAST_MAX_CANDS} candidates a query (score >= {FAST_MIN_SCORE:.2})"
                )
            } else if adaptive_round0 {
                format!(
                    "icarus prefilter, {round0_floor}..{pf_hits} candidates a query (score >= {ROUND0_MIN_SCORE:.2})"
                )
            } else {
                format!("icarus prefilter, {pf_hits} candidates a query")
            };
            if expand {
                d += &format!(
                    ", fast-expanded: {} rounds, lenders above tm_rigid_max {}, at most {} a round, {} candidates each{}",
                    rounds,
                    lender_tm,
                    expand_seeds,
                    lender_candidates,
                    round_cap.map_or(String::new(), |c| format!(", round cap {c}"))
                );
            }
            d
        }),
        light_pass: light
            .as_ref()
            .map(|_| format!("realign from log-odds {realign}"))
            .or_else(|| {
                exp_light
                    .as_ref()
                    .map(|_| format!("twilight realign from log-odds {realign}"))
            }),
        part: None,
        tree: (!a.no_tree).then(|| tree_path.as_ref().map(|p| p.display().to_string())).flatten(),
        sort: match a.sort {
            crate::cli::SortRows::Best => "best",
            crate::cli::SortRows::Database => "database",
            crate::cli::SortRows::List => "list",
        }
        .to_string(),
        reference: match ap.reference {
            crate::align::Reference::Auto => "auto",
            crate::align::Reference::First => "1",
            crate::align::Reference::Second => "2",
        }
        .to_string(),
        // (a query read from a file: the model it was read from; a database query holds its records)
        model: single.then_some(input.model).flatten(),
    };
    let mut rec = RunRecord::new(command_line(), settings, qprint, tprint, pprint);

    // --parts: checked before anything is loaded
    if let Some(n) = a.parts {
        anyhow::ensure!(n >= 1, "--parts needs at least 1 part");
        anyhow::ensure!(
            output.is_some(),
            "--parts writes its parts and the joined result to files: give -o OUT"
        );
        if let Some(k) = a.part {
            anyhow::ensure!(
                (1..=n).contains(&k),
                "--part {k}: the parts are numbered 1 to {n}"
            );
        }
    }

    // output state, decided before loading the databases
    let lock = match &output {
        Some(o) if a.parts.is_some() => {
            let mut inputs: Vec<&Path> = vec![query_path.as_path(), target_db.as_path()];
            if let Some(p) = &a.pairs {
                inputs.push(p.as_path());
            }
            outfiles::check_distinct(
                &[o.clone(), runrec::meta_path(o), parts::parts_dir(o)],
                &inputs,
            )?;
            if let Some(d) = o
                .parent()
                .filter(|d| !d.as_os_str().is_empty() && !d.exists())
            {
                std::fs::create_dir_all(d)
                    .with_context(|| format!("cannot create directory {}", d.display()))?;
            }
            if a.discard_parts {
                let d = parts::parts_dir(o);
                if parts::discard_parts_dir(&d, g.quiet, &o.display().to_string())? {
                    human::status(
                        g.quiet,
                        WHAT,
                        &format!("--discard-parts: {} removed", d.display()),
                    );
                }
            }
            parts::make_parts_dir(&parts::parts_dir(o))?;
            None
        }
        Some(o) => {
            let mut inputs: Vec<&Path> = vec![query_path.as_path(), target_db.as_path()];
            if let Some(p) = &a.pairs {
                inputs.push(p.as_path());
            }
            outfiles::check_distinct(
                &[
                    o.clone(),
                    runrec::meta_path(o),
                    runrec::partial_path(o),
                    runrec::lock_path(o),
                ],
                &inputs,
            )?;
            if let Some(d) = o
                .parent()
                .filter(|d| !d.as_os_str().is_empty() && !d.exists())
            {
                std::fs::create_dir_all(d)
                    .with_context(|| format!("cannot create directory {}", d.display()))?;
                human::status(g.quiet, WHAT, &format!("created directory {}", d.display()));
            }
            Some(runrec::lock(o)?)
        }
        None => None,
    };
    let start = match &output {
        Some(o) => decide(o, &rec, a.force, a.parts.is_some(), g.quiet)?,
        None => Start::Fresh,
    };
    if let (Some(o), Some(n), Start::Resume(_)) = (&output, a.parts, &start) {
        bail!(
            "{} is an interrupted search of one process: resume it without --parts {n}, or remove it and its .meta.json and .partial files",
            o.display()
        );
    }
    let start = match start {
        Start::Complete(mut old) => {
            let o = output.as_ref().expect("a complete run has an output");
            if old.status != Status::Complete {
                old.status = Status::Complete;
                old.finished.get_or_insert_with(human::datetime_now);
                old.save(&runrec::meta_path(o))?;
            }
            // the empty OUT.parts this process made at its start (a late process of a split search)
            if a.parts.is_some() {
                let _ = std::fs::remove_dir(parts::parts_dir(o));
            }
            human::status(
                g.quiet,
                WHAT,
                &format!(
                    "{} is already complete ({} pairs, {} rows, finished {}); nothing to do",
                    o.display(),
                    human::count(old.pairs_total),
                    human::count(old.rows_written),
                    old.finished.as_deref().unwrap_or("?")
                ),
            );
            // (the end of the work finished too: what a joiner stopped after publishing left of the parts' folder,
            // under the usual rule: the work's files, this process's, those of processes known to be gone)
            let dir = parts::parts_dir(o);
            if dir.exists() {
                parts::leave(&dir);
            }
            // (a published OUT is complete: its rows on stdout, if asked)
            post.show(o, None)?;
            return Ok(());
        }
        s => s,
    };

    // resources, then the prefilter
    let threads = if a.threads > 0 {
        a.threads
    } else {
        rayon::current_num_threads()
    };
    let check = !a.no_resource_check;
    let hint = "the default level and --fast align only each query's best candidates";
    // the single query, prepared once (the prefilter reads it too)
    let single_q = if single {
        let st = load(&query_path, a.chain.as_deref(), false, &input)?;
        for w in &st.warnings {
            human::warn(g.quiet, &format!("{}: {w}", query_path.display()));
        }
        Some(prepare(st, &PrepParams::default()))
    } else {
        None
    };
    // the levels with candidates: the candidate models of each query (model numbers of the target database, best first)
    let mut prefiltered: Option<(
        prefilter::AnyIndex,
        Vec<prefilter::QueryIn>,
        Vec<Vec<u32>>,
        Vec<Vec<f32>>,
    )> = None;
    if use_prefilter {
        // (an index in shards is read as it is, a shard at a time: the same candidates; one missing is built in
        // one piece)
        let ix = if prefilter::index_path(&target_db).exists() {
            prefilter::AnyIndex::open_for(&target_db)?
        } else {
            prefilter::AnyIndex::One(crate::commands::prefilter::ensure_index(
                &target_db, WHAT, g.quiet, false,
            )?)
        };
        let qin: Vec<prefilter::QueryIn> = match &single_q {
            Some(q) => vec![prefilter::QueryIn::from_prepared(q)],
            None => crate::commands::prefilter::queries(
                &query_path.to_string_lossy(),
                None,
                &InputOpts::default(),
                &target_db,
                WHAT,
                g.quiet,
            )?,
        };
        let pf_ask = pf_hits + usize::from((adaptive_fast || adaptive_round0) && same);
        let found = ix.search(&qin, pf_ask)?;
        crate::commands::prefilter::warn_empty(&qin, &found.hits, g.quiet);
        let floor_fast = fast_floor + usize::from(same);
        let floor_r0 = round0_floor + usize::from(same);
        let mut cand: Vec<Vec<u32>> = Vec::with_capacity(found.hits.len());
        let mut cand_scores: Vec<Vec<f32>> = Vec::with_capacity(found.hits.len());
        for h in &found.hits {
            let mut cm = Vec::with_capacity(h.len());
            let mut cs = Vec::with_capacity(h.len());
            for (rank, c) in h.iter().enumerate() {
                let keep = if adaptive_fast {
                    rank < floor_fast || c.score >= FAST_MIN_SCORE
                } else if adaptive_round0 {
                    rank < floor_r0 || c.score >= ROUND0_MIN_SCORE
                } else {
                    true
                };
                if keep {
                    cm.push(c.model);
                    cs.push(c.score);
                }
            }
            cand.push(cm);
            cand_scores.push(cs);
        }
        if !expand {
            let capped = cand
                .iter()
                .filter(|c| c.len() >= pf_ask && (pf_ask as u64) < n_target)
                .count() as u64;
            rec.candidate_cap = Some(pf_hits as u64);
            rec.queries_capped = Some(capped);
            rec.cap_reached = capped > 0;
            if capped > 0 {
                human::warn(
                    g.quiet,
                    &format!(
                        "candidate cap ({}) reached for {} of {} quer{}: more homologous hits may exist in the database; use the default search in rounds or raise --candidates",
                        human::count(pf_hits as u64),
                        human::count(capped),
                        human::count(qin.len() as u64),
                        if qin.len() == 1 { "y" } else { "ies" }
                    ),
                );
            }
        }
        human::status(
            g.quiet,
            WHAT,
            &format!(
                "prefilter: {} candidates for {} quer{} in {} ({} postings read)",
                human::count(cand.iter().map(|c| c.len() as u64).sum()),
                human::count(qin.len() as u64),
                if qin.len() == 1 { "y" } else { "ies" },
                human::duration(found.seconds),
                human::count(found.postings_read)
            ),
        );
        prefiltered = Some((ix, qin, cand, cand_scores));
    }
    // the targets the candidates hold (sorted model numbers), when only they are loaded
    let cand_models: Option<Vec<u32>> = match (&prefiltered, same) {
        (Some((_, _, cand, _)), false) => {
            let mut m: Vec<u32> = cand.iter().flatten().copied().collect();
            m.sort_unstable();
            m.dedup();
            Some(m)
        }
        _ => None,
    };
    // `--pairs` of databases: only the structures the list names are read (for the whole list, or for each part of
    // `--parts` as it is aligned), in the order of their database
    let named = a.pairs.is_some() && prefiltered.is_none() && single_q.is_none();
    let in_list_order = a.sort == crate::cli::SortRows::List;
    anyhow::ensure!(
        !in_list_order || named,
        "--sort list keeps the order of a pair list: it needs --pairs and a query database"
    );
    if check && !named {
        let file = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
        let per = resources::BYTES_PER_STRUCTURE;
        let (nq, nt) = (
            rec.query_db.structures as u64,
            rec.target_db.structures as u64,
        );
        // a whole database is read into memory before its structures are made; prefilter candidates are read a
        // block of pairs at a time (at most --block-size of them)
        let (tfile, nt) = match &cand_models {
            Some(c) => (0, (c.len() as u64).min(a.block_size.max(1) as u64)),
            None => (file(&target_db), nt),
        };
        let need = if single {
            tfile + (nq + nt) * per
        } else if same {
            file(&query_path) + nq * per
        } else {
            file(&query_path).max(tfile) + (nq + nt) * per
        };
        resources::require_memory("loading the databases", need, hint)?;
        if let Some(w) = resources::tight_memory(need) {
            human::warn(g.quiet, &w);
        }
    }

    // databases and the pair list
    let t0 = Instant::now();
    let mut lazy: Option<Named> = None;
    // `--pairs-by-number --sort list --parts`: the list, read part by part
    let mut stream: Option<PathBuf> = None;
    let (qs, ts, list, dropped) = if named {
        human::status(
            g.quiet,
            WHAT,
            &format!(
                "reading the list {} and the record index of {}",
                a.pairs.as_deref().unwrap_or(Path::new("")).display(),
                query_path.display()
            ),
        );
        let by_number = a.pairs_by_number;
        let nm = Named {
            query: query_path.clone(),
            target: target_db.clone(),
            qrec: Recs::of(&query_path, by_number)?,
            trec: if same {
                None
            } else {
                Some(Recs::of(&target_db, by_number)?)
            },
            same,
        };
        let path = a.pairs.as_deref().expect("--pairs");
        // a list by number, in its order, in parts: each part reads its own lines (`run_parts`)
        let streamed = by_number && in_list_order && a.parts.is_some() && output.is_some();
        let (glist, dropped) = if streamed {
            (Vec::new(), Dropped::default())
        } else if by_number {
            let r = BufReader::new(
                File::open(path).with_context(|| format!("cannot open {}", path.display()))?,
            );
            let (v, d) = numbered_pairs(r, path, (nm.qrec.count(), nm.trec().count()), same)?;
            if in_list_order {
                (v, d)
            } else {
                sorted_once(v, d)
            }
        } else {
            pair_list_named(
                path,
                nm.qrec.records(),
                nm.trec().records(),
                same,
                in_list_order,
            )?
        };
        if streamed {
            stream = Some(path.to_path_buf());
        }
        if a.parts.is_some() && output.is_some() {
            // each part reads its own structures (`run_parts`)
            lazy = Some(nm);
            (Vec::new(), Vec::new(), glist, dropped)
        } else {
            let touched = nm.touched(&glist);
            if check {
                let need = touched * resources::BYTES_PER_STRUCTURE;
                resources::require_memory("loading the structures of the pair list", need, hint)?;
                if let Some(w) = resources::tight_memory(need) {
                    human::warn(g.quiet, &w);
                }
            }
            human::status(
                g.quiet,
                WHAT,
                &format!(
                    "loading the {} structures the {} pairs name",
                    human::count(touched),
                    human::count(glist.len() as u64)
                ),
            );
            let (qs, ts, local) = nm.load(&glist)?;
            (qs, ts, local, dropped)
        }
    } else {
        human::status(
            g.quiet,
            WHAT,
            &format!(
                "loading {} ({} structures)",
                query_path.display(),
                human::count(rec.query_db.structures as u64)
            ),
        );
        let qs = match single_q {
            Some(q) => vec![q],
            None => read_db(&query_path)?,
        };
        // (the prefilter's candidates are read block by block as they are aligned: `Targets::Read`)
        let ts = if same || cand_models.is_some() {
            Vec::new()
        } else {
            human::status(
                g.quiet,
                WHAT,
                &format!(
                    "loading {} ({} structures)",
                    target_db.display(),
                    human::count(rec.target_db.structures as u64),
                ),
            );
            read_db(&target_db)?
        };
        let (list, dropped) = match &prefiltered {
            Some((_, _, cand, _)) => (
                prefilter_pairs(cand, cand_models.as_deref(), same),
                Dropped::default(),
            ),
            None => pair_list(a.pairs.as_deref(), &qs, if same { &qs } else { &ts }, same)?,
        };
        (qs, ts, list, dropped)
    };
    let tset = match (&cand_models, &prefiltered) {
        _ if same => Targets::Held(&qs),
        (Some(c), Some((ix, _, _, _))) => Targets::Read {
            db: &target_db,
            ix,
            models: c,
        },
        _ => Targets::Held(&ts),
    };
    if dropped.unknown > 0 {
        human::warn(
            g.quiet,
            &format!(
                "{} pair{} skipped: name not found in the database (e.g. {})",
                human::count(dropped.unknown as u64),
                human::plural(dropped.unknown),
                dropped.examples.join(", ")
            ),
        );
    }
    rec.pairs_total = list.len() as u64;
    // the pairs of a list read part by part: counted by the parts (each part's record, then the joined one); here an
    // estimate from the list's first MiB, for what is said and the free disk asked
    let (pairs_said, about) = match &stream {
        Some(p) => (estimated_lines(p)?, "about "),
        None => (rec.pairs_total, ""),
    };
    if check {
        if let Some(o) = &output {
            let dir = o
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let need = pairs_said * resources::BYTES_PER_ROW;
            if let Some(free) = resources::free_disk(dir) {
                if need > free {
                    let msg = format!(
                        "up to about {} of results for {about}{} pairs, but only {} is free in {}",
                        human::bytes(need),
                        human::count(pairs_said),
                        human::bytes(free),
                        dir.display()
                    );
                    if a.min_rigid > 0.0 || a.max_evalue.is_some() {
                        human::warn(
                            g.quiet,
                            &format!("{msg} (--min-rigid or --max-evalue keeps only some rows)"),
                        );
                    } else {
                        bail!(
                            "{msg}; free space, choose -o elsewhere, use --max-evalue or --min-rigid, a level that aligns fewer pairs (the default, --fast), or --no-resource-check"
                        );
                    }
                }
            }
        }
    }
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "loaded in {}; {about}{} pairs to align (roughly {} on {} threads){}",
            human::duration(t0.elapsed().as_secs_f64()),
            human::count(pairs_said),
            human::duration(resources::align_seconds(
                pairs_said,
                threads,
                light.is_some()
            )),
            threads,
            if dropped.repeated > 0 {
                format!(
                    " ({} duplicates and self-pairs removed)",
                    human::count(dropped.repeated as u64)
                )
            } else {
                String::new()
            }
        ),
    );

    if expand {
        let (ix, _, cand, cand_scores) = prefiltered
            .as_ref()
            .expect("a search in rounds runs with the prefilter");
        let o = output
            .as_deref()
            .expect("a search in rounds writes to a file (its own, or a temporary one)");
        // (an interrupted search in rounds has no record of its own: its rounds have theirs)
        anyhow::ensure!(
            matches!(start, Start::Fresh),
            "{} is not the output of a search in rounds: use --force to start over",
            o.display()
        );
        let x = Expand {
            a: &a,
            g,
            spec: &spec,
            ap: &ap,
            light: exp_light.as_ref(),
            realign,
            query_grid,
            ix,
            target_db: &target_db,
            same,
            seeds: expand_seeds,
            rounds,
            lender_tm,
            lender_candidates,
            round_cap,
            tmp: via_tmp,
            post: &post,
        };
        let r = run_expanded(
            &x,
            &qs,
            cand_models.clone().unwrap_or_default(),
            cand,
            cand_scores,
            o,
            &mut rec,
        );
        r?;
        drop(lock);
        return Ok(());
    }
    let job = Job {
        a: &a,
        g,
        spec: &spec,
        ap: &ap,
        light: light.as_ref(),
        light_mask: None,
        realign,
        query_grid,
        qs: &qs,
        tset,
        blocks: std::cell::Cell::new(0),
        post: Some(&post),
        tmp: via_tmp,
    };
    interrupt::install("stopping after the current block of pairs");
    if let (Some(n), Some(o)) = (a.parts, &output) {
        return run_parts(&job, &list, o, n, &rec, lazy.as_ref(), stream.as_deref());
    }
    let (aligned, secs) = job.align(
        &list,
        output.as_deref(),
        start,
        &mut rec,
        &a.progress.job(),
        None,
        None,
    )?;
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "done: {} pairs aligned in {} ({} pairs/s), {} rows{}",
            human::count(aligned as u64),
            human::duration(secs),
            human::rate(aligned as f64 / secs.max(1e-9)),
            human::count(rec.rows_written),
            output
                .as_ref()
                .filter(|_| !via_tmp)
                .map_or(String::new(), |o| format!(" -> {}", o.display()))
        ),
    );
    drop(lock);
    Ok(())
}

/// The columns of a search (TSV): those asked, or the default ones (the 2.0 columns, ms, the E-values, prob and
/// prob_logodds); with the database's tree, those the column tree reads are added when they are missing.
fn search_columns(asked: Option<&str>, tree: bool) -> String {
    let mut cols: Vec<String> = match asked {
        Some(l) => l
            .split(',')
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty())
            .collect(),
        None => columns::LEGACY
            .iter()
            .chain(["ms"].iter())
            .chain(columns::EVALUE.iter())
            .chain(columns::PROB.iter())
            // (the log-odds: what the rows are ranked on, with more digits than prob)
            .chain(["prob_logodds"].iter())
            .map(|c| c.to_string())
            .collect(),
    };
    if tree {
        for c in crate::commands::cluster::NEEDED_COLUMNS {
            if !cols.iter().any(|x| x == c) {
                cols.push(c.to_string());
            }
        }
    }
    cols.join(",")
}

/// What the lists of pairs of one search share: settings, structures, output format.
/// The target structures of a search, numbered as its pairs number them: held in memory, or read from the target
/// database for each block of pairs and freed after it (`Read`: target `j` is structure `models[j]` of `db`,
/// found through the database's prefilter index). Either way a pair is aligned on the same structure, decoded from
/// the same record by the same code (`db::read_at`): the rows are the same; a process holds the targets of one
/// block (at most a block's pairs) instead of every target of the search.
#[derive(Clone, Copy)]
enum Targets<'a> {
    Held(&'a [Prepared]),
    Read {
        db: &'a Path,
        ix: &'a prefilter::AnyIndex,
        models: &'a [u32],
    },
}

impl<'a> Targets<'a> {
    fn len(&self) -> usize {
        match self {
            Targets::Held(t) => t.len(),
            Targets::Read { models, .. } => models.len(),
        }
    }

    /// The residues of target `j` (from the index when it is not held).
    fn residues(&self, j: u32) -> usize {
        match self {
            Targets::Held(t) => t[j as usize].len(),
            Targets::Read { ix, models, .. } => ix.residues(models[j as usize]).unwrap_or(0),
        }
    }

    /// The targets `tids` (sorted, distinct) of one block.
    fn block(&self, tids: &[u32]) -> Result<TargetBlock<'a>> {
        Ok(match *self {
            Targets::Held(t) => TargetBlock {
                held: Some(t),
                tids: Vec::new(),
                read: Vec::new(),
            },
            Targets::Read { db, ix, models } => {
                let spans: Vec<(u64, u64)> = tids
                    .iter()
                    .map(|&j| ix.span(models[j as usize]))
                    .collect::<Result<_>>()?;
                TargetBlock {
                    held: None,
                    tids: tids.to_vec(),
                    read: db::read_at(db, &spans)?,
                }
            }
        })
    }
}

/// The target structures of one block of pairs (`Targets::block`).
struct TargetBlock<'a> {
    held: Option<&'a [Prepared]>,
    tids: Vec<u32>,
    read: Vec<Prepared>,
}

impl TargetBlock<'_> {
    fn get(&self, j: u32) -> &Prepared {
        match self.held {
            Some(t) => &t[j as usize],
            None => &self.read[self.tids.binary_search(&j).expect("a target of the block")],
        }
    }
}

/// Partition sorted unique target ids into residue-budgeted tiles (each at most `max_targets`
/// targets and `max_residues` total residues, at least 64 targets).
fn tile_ranges(
    tids: &[u32],
    blk: &TargetBlock<'_>,
    max_targets: usize,
    max_residues: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::new();
    let mut s = 0usize;
    while s < tids.len() {
        let mut cur = s;
        let mut res = 0usize;
        let lim = (s + max_targets).min(tids.len());
        while cur < lim {
            let len = blk.get(tids[cur]).len();
            if cur - s >= 64 && res + len > max_residues {
                break;
            }
            res += len;
            cur += 1;
        }
        ranges.push(s..cur);
        s = cur;
    }
    ranges
}

struct Job<'a> {
    a: &'a SearchArgs,
    g: &'a Global,
    spec: &'a OutputSpec,
    ap: &'a AlignParams,
    light: Option<&'a AlignParams>,
    /// Per-pair selector into `list` when only speculative candidates use `light` (`None`: every pair uses `light`).
    light_mask: Option<&'a [bool]>,
    realign: f64,
    query_grid: bool,
    qs: &'a [Prepared],
    tset: Targets<'a>,
    /// Blocks aligned by this process (`--stop-after-blocks`).
    blocks: std::cell::Cell<usize>,
    /// What is done to OUT once it is complete (the process that joins the parts of `--parts` does it).
    post: Option<&'a Post>,
    /// The rows go to stdout through a temporary folder: nothing of an interrupted search is kept.
    tmp: bool,
}

impl Job<'_> {
    /// Align `list` in order, block by block, and write its rows: to stdout (`out` None), or to
    /// `out` through `OUT.partial`, with a checkpoint after each block (`start`: fresh, or resumed
    /// from `rec`), published as `out` at the end. `claim`: the part this list is (`--parts`); its
    /// rows are not written once another process has taken it over. `gates`: receives, for every
    /// pair aligned, (i, j, tm_rigid_max as printed, 4 decimals) (a search in rounds). Returns the pairs
    /// aligned and the seconds taken.
    #[allow(clippy::too_many_arguments)]
    fn align(
        &self,
        list: &[(u32, u32)],
        out: Option<&Path>,
        start: Start,
        rec: &mut RunRecord,
        ctx: &JobContext,
        claim: Option<&parts::Claim>,
        gates: Option<&GateLog>,
    ) -> Result<(usize, f64)> {
        let (a, g, spec) = (self.a, self.g, self.spec);
        let (qs, tset, ap, realign, query_grid) =
            (self.qs, self.tset, self.ap, self.realign, self.query_grid);
        let light = self.light.cloned();
        // where rows go
        let meta = out.map(runrec::meta_path);
        let (mut sink, mut done) = match (out, start) {
            (None, _) => {
                let mut s = Sink::stdout();
                if let Some(h) = spec.header() {
                    s.write_line(&h)?;
                }
                (s, 0usize)
            }
            (Some(o), Start::Fresh) => {
                let partial = runrec::partial_path(o);
                let f = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&partial)
                    .with_context(|| format!("cannot create {}", partial.display()))?;
                let mut s = Sink::file_at(f, 0)?;
                if let Some(h) = spec.header() {
                    s.write_line(&h)?;
                }
                s.checkpoint(rec, 0, meta.as_deref().expect("output"))?;
                (s, 0)
            }
            (Some(o), Start::Resume(old)) => {
                if old.pairs_total != rec.pairs_total {
                    bail!(
                        "the pair list now gives {} pairs, the interrupted run had {}; use --force to start over",
                        rec.pairs_total,
                        old.pairs_total
                    );
                }
                let partial = runrec::partial_path(o);
                let f = OpenOptions::new()
                    .write(true)
                    .open(&partial)
                    .with_context(|| format!("cannot open {}", partial.display()))?;
                anyhow::ensure!(
                    f.metadata()?.len() >= old.bytes_written,
                    "{} is shorter than its checkpoint ({} bytes); restore the file or use --force to restart",
                    partial.display(),
                    old.bytes_written
                );
                f.set_len(old.bytes_written)?;
                let s = Sink::file_at(f, old.bytes_written)?;
                human::status(
                    g.quiet,
                    WHAT,
                    &format!(
                        "resuming {}: {}/{} pairs already done (checkpoint {})",
                        o.display(),
                        human::count(old.pairs_done),
                        human::count(old.pairs_total),
                        old.updated
                    ),
                );
                rec.started = old.started.clone();
                rec.rows_written = old.rows_written;
                rec.pairs_done = old.pairs_done;
                rec.bytes_written = old.bytes_written;
                (s, old.pairs_done as usize)
            }
            (Some(_), Start::Complete(_)) => unreachable!("handled above"),
        };

        // alignments, block by block, with a checkpoint after each block
        interrupt::install("stopping after the current block of pairs");
        let done0 = done;
        let prog = Progress::start(WHAT, "pairs", list.len() as u64, done as u64, ctx, g.quiet);
        let t1 = Instant::now();
        // A search of whole databases meets every target structure once per query. Its blocks then
        // hold several queries (8, and at most 100,000 pairs), so that what is built once per
        // target structure and tile of a block (its `Target`) serves them all. (Not for targets read a block at a
        // time, `Targets::Read`: a block's targets are then held, at most --block-size of them. The rows do not
        // depend on the block: a `Target` built beforehand is the one `align_pair_async` builds without it.)
        let held = matches!(tset, Targets::Held(_));
        let block = if held
            && a.block_size == DEFAULT_BLOCK
            && tset.len() > TILE
            && list.len() >= 2 * tset.len()
        {
            (8 * tset.len()).clamp(DEFAULT_BLOCK, 100_000)
        } else {
            a.block_size.max(1)
        };
        let stop = || {
            interrupt::requested() || a.stop_after_blocks.is_some_and(|n| self.blocks.get() >= n)
        };
        while done < list.len() {
            if stop() {
                prog.finish();
                let how = if out.is_some() && !self.tmp {
                    "run the same command to resume"
                } else {
                    "output to stdout cannot be resumed"
                };
                return Err(Interrupted::new(format!(
                    "interrupted after {}/{} pairs; {how}",
                    human::count(done as u64),
                    human::count(list.len() as u64)
                ))
                .into());
            }
            let end = (done + block).min(list.len());
            let part = &list[done..end];
            let part_light = self.light_mask.map(|m| &m[done..end]);
            // the Target of each query of the block, built once (the second direction peels the
            // target onto it), when the block has few queries;
            // otherwise each CPU thread keeps the one of its last query (`QueryWork`)
            let mut qids: Vec<u32> = if query_grid {
                part.iter().map(|&(i, _)| i).collect()
            } else {
                Vec::new()
            };
            qids.sort_unstable();
            qids.dedup();
            let qtargets: HashMap<u32, Target> = if qids.len() <= 256 {
                qids.par_iter()
                    .map(|&i| (i, Target::of(&qs[i as usize], ap)))
                    .collect()
            } else {
                HashMap::new()
            };
            // likewise the Target of each target structure of the block (the first direction peels
            // the query onto it), when the block has at most 1,024 of them
            let mut tids: Vec<u32> = part.iter().map(|&(_, j)| j).collect();
            tids.sort_unstable();
            tids.dedup();
            // the block's target structures (read now when they are not held)
            let blk = tset.block(&tids)?;
            let ttargets: HashMap<u32, Target> = if tids.len() <= TILE {
                tids.par_iter()
                    .map(|&j| (j, Target::of(blk.get(j), ap)))
                    .collect()
            } else {
                HashMap::new()
            };
            let row_of =
                |r: &PairResult, x, y, t: Instant, pre: Option<crate::summary::Summary>| {
                    prog.inc(1);
                    // the gate of the rounds: tm_rigid_max as the rows print it
                    let gval = if gates.is_some() {
                        (output::tm_rigid_max(r, x, y) * 1e4).round() / 1e4
                    } else {
                        0.0
                    };
                    if a.min_rigid > 0.0 && output::tm_rigid_max(r, x, y) < a.min_rigid {
                        return (None, gval);
                    }
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    let _st = crate::prof::stage(crate::prof::ROW_OUTPUT);
                    (spec.row_with(r, x, y, ms, pre), gval)
                };
            #[cfg(feature = "gpu")]
            let tasks = crate::gpu::mode() != 0;
            #[cfg(not(feature = "gpu"))]
            let tasks = false;
            let rows: Vec<(Option<String>, f64)> = if tasks {
                // the pairs as tasks, many in progress on each thread, so that the GPU gets the
                // requests of thousands of pairs at once (`tasks::run_tasks`). Each worker keeps a
                // small pool of `DpWork` buffers across the block instead of allocating per pair,
                // and blocks with > TILE targets are tiled just like the CPU path so every target's
                // distance grid, homology inputs, and GPU resident copy are built once per block.
                let nthreads = rayon::current_num_threads();
                let default_inflight = (384 / nthreads.max(1)).clamp(12, 32);
                let inflight: usize = std::env::var("ICARUS_GPU_INFLIGHT")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|&n| n >= 1)
                    .unwrap_or(default_inflight);
                // Pre-upload query targets in one batched transfer so feeders see 100 % hits.
                #[cfg(feature = "gpu")]
                if !qtargets.is_empty() {
                    crate::gpu::preload_targets(
                        qtargets
                            .iter()
                            .map(|(&i, t)| t.gpu_data_for(&qs[i as usize].s.ca)),
                    );
                }
                let pools: Vec<std::sync::Mutex<Vec<DpWork>>> = (0..nthreads)
                    .map(|_| std::sync::Mutex::new(Vec::with_capacity(inflight)))
                    .collect();
                let out = std::sync::Mutex::new(vec![(None, 0.0); part.len()]);
                let run_gpu_slice = |indices: Option<&[u32]>, built: &HashMap<u32, Target>| {
                    let total_n = indices.map_or(part.len(), <[u32]>::len);
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    rayon::broadcast(|bctx| {
                        let idx = bctx.index();
                        let init_pool = std::mem::take(&mut *pools[idx].lock().unwrap());
                        let pool = std::rc::Rc::new(std::cell::RefCell::new(init_pool));
                        let mut mine: Vec<(usize, (Option<String>, f64))> = Vec::new();
                        crate::tasks::run_tasks(
                            inflight,
                            || {
                                if claim.is_some_and(|c| c.given_up()) {
                                    return None;
                                }
                                let pos = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                (pos < total_n).then(|| indices.map_or(pos, |ix| ix[pos] as usize))
                            },
                            |k| {
                                let (i, j) = part[k];
                                let (x, y) = (&qs[i as usize], blk.get(j));
                                let pair_lp = if part_light.is_none_or(|m| m[k]) {
                                    light.as_ref()
                                } else {
                                    None
                                };
                                let row_of = &row_of;
                                let (tq, tt) = (qtargets.get(&i), built.get(&j));
                                let pool = pool.clone();
                                Box::pin(async move {
                                    let t = Instant::now();
                                    let mut work = PooledWork::take(&pool);
                                    let (r, pre) = align_search_pair(
                                        x,
                                        y,
                                        tq,
                                        tt,
                                        ap,
                                        pair_lp,
                                        realign,
                                        work.get_mut(),
                                    )
                                    .await;
                                    row_of(&r, x, y, t, pre)
                                })
                            },
                            |k, row| mine.push((k, row)),
                        );
                        {
                            let mut returned = pool.borrow_mut();
                            *pools[idx].lock().unwrap() = std::mem::take(&mut *returned);
                        }
                        let mut o = out.lock().unwrap();
                        for (k, row) in mine {
                            o[k] = row;
                        }
                    });
                };
                if tids.len() > TILE && part.len() >= 2 * tids.len() {
                    let forced_tile: Option<usize> = std::env::var("ICARUS_GPU_TILE")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .filter(|&n| n >= 1);
                    let ranges: Vec<std::ops::Range<usize>> = match forced_tile {
                        Some(cap) => (0..tids.len())
                            .step_by(cap)
                            .map(|s| s..(s + cap).min(tids.len()))
                            .collect(),
                        None => tile_ranges(&tids, &blk, TILE_GPU, TILE_GPU_RESIDUES),
                    };
                    let mut tile_of: HashMap<u32, usize> = HashMap::with_capacity(tids.len());
                    for (t_idx, r) in ranges.iter().enumerate() {
                        for &j in &tids[r.clone()] {
                            tile_of.insert(j, t_idx);
                        }
                    }
                    let mut by_tile: Vec<Vec<u32>> = vec![Vec::new(); ranges.len()];
                    for (k, &(_, j)) in part.iter().enumerate() {
                        by_tile[tile_of[&j]].push(k as u32);
                    }
                    for (r, pairs) in ranges.into_iter().zip(&by_tile) {
                        if claim.is_some_and(|c| c.given_up()) {
                            break;
                        }
                        let built: HashMap<u32, Target> = tids[r]
                            .par_iter()
                            .map(|&j| (j, Target::of(blk.get(j), ap)))
                            .collect();
                        #[cfg(feature = "gpu")]
                        crate::gpu::preload_targets(
                            built.iter().map(|(&j, t)| t.gpu_data_for(&blk.get(j).s.ca)),
                        );
                        run_gpu_slice(Some(pairs), &built);
                        built.into_par_iter().for_each(drop);
                    }
                } else {
                    #[cfg(feature = "gpu")]
                    if !ttargets.is_empty() {
                        crate::gpu::preload_targets(
                            ttargets
                                .iter()
                                .map(|(&j, t)| t.gpu_data_for(&blk.get(j).s.ca)),
                        );
                    }
                    run_gpu_slice(None, &ttargets);
                }
                out.into_inner().unwrap()
            } else {
                // one pair on a thread; `built`: the Targets of the target structures made beforehand
                // (a part's holder that gave its incarnation up meanwhile, e.g. stopped for longer than the
                // others wait: the pairs left of the block are not aligned; the block's end says why, once)
                let one =
                    |qw: &mut QueryWork, k: usize, i: u32, j: u32, built: &HashMap<u32, Target>| {
                        if claim.is_some_and(|c| c.given_up()) {
                            return (None, 0.0);
                        }
                        let (x, y) = (&qs[i as usize], blk.get(j));
                        let QueryWork { work, target } = qw;
                        // the query's Target: the block's, or built once for the run of its pairs a
                        // thread aligns (the pairs come sorted by query)
                        let tq = match qtargets.get(&i) {
                            Some(tq) => Some(tq),
                            None if query_grid => {
                                if target.as_ref().is_none_or(|(id, _)| *id != i) {
                                    let _st = crate::prof::stage(crate::prof::TARGET_BUILD);
                                    *target = Some((i, Target::of(x, ap)));
                                }
                                target.as_ref().map(|(_, t)| t)
                            }
                            None => None,
                        };
                        let tt = built.get(&j);
                        let pair_lp = if part_light.is_none_or(|m| m[k]) {
                            light.as_ref()
                        } else {
                            None
                        };
                        let t = Instant::now();
                        let (r, pre) = crate::tasks::block_on(align_search_pair(
                            x, y, tq, tt, ap, pair_lp, realign, work,
                        ));
                        row_of(&r, x, y, t, pre)
                    };
                if tids.len() > TILE && part.len() >= 2 * tids.len() {
                    // More target structures than Targets are kept at once, each met by several
                    // queries of the block: the targets a residue-budgeted tile at a time, their
                    // Targets built once for the tile; each Rayon thread reuses its `QueryWork`
                    // across tiles and takes pairs dynamically in longest-first order when query
                    // targets are already built, avoiding tile-barrier stragglers while keeping
                    // output rows in the exact order of `list`.
                    let ranges = tile_ranges(&tids, &blk, TILE_KEPT, TILE_CPU_RESIDUES);
                    let mut tile_of: HashMap<u32, usize> = HashMap::with_capacity(tids.len());
                    for (t_idx, r) in ranges.iter().enumerate() {
                        for &j in &tids[r.clone()] {
                            tile_of.insert(j, t_idx);
                        }
                    }
                    let mut by_tile: Vec<Vec<u32>> = vec![Vec::new(); ranges.len()];
                    for (k, &(_, j)) in part.iter().enumerate() {
                        by_tile[tile_of[&j]].push(k as u32);
                    }
                    let nthreads = rayon::current_num_threads();
                    let qworks: Vec<std::sync::Mutex<QueryWork>> = (0..nthreads)
                        .map(|_| std::sync::Mutex::new(QueryWork::default()))
                        .collect();
                    let rows = std::sync::Mutex::new(vec![(None, 0.0); part.len()]);
                    let lpt = !qtargets.is_empty() || !query_grid;
                    for (r, pairs) in ranges.into_iter().zip(&mut by_tile) {
                        if claim.is_some_and(|c| c.given_up()) {
                            break;
                        }
                        if lpt {
                            pairs.sort_unstable_by_key(|&k| {
                                let (i, j) = part[k as usize];
                                std::cmp::Reverse(qs[i as usize].len() * blk.get(j).len())
                            });
                        }
                        let built: HashMap<u32, Target> = tids[r]
                            .par_iter()
                            .map(|&j| (j, Target::of(blk.get(j), ap)))
                            .collect();
                        let next = std::sync::atomic::AtomicUsize::new(0);
                        rayon::broadcast(|bctx| {
                            let idx = bctx.index();
                            let mut qw = qworks[idx].lock().unwrap();
                            let mut mine: Vec<(usize, (Option<String>, f64))> = Vec::new();
                            loop {
                                let pos = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if pos >= pairs.len() {
                                    break;
                                }
                                let k = pairs[pos] as usize;
                                let (i, j) = part[k];
                                mine.push((k, one(&mut qw, k, i, j, &built)));
                            }
                            drop(qw);
                            let mut out = rows.lock().unwrap();
                            for (k, row) in mine {
                                out[k] = row;
                            }
                        });
                        built.into_par_iter().for_each(drop);
                    }
                    rows.into_inner().unwrap()
                } else {
                    part.par_iter()
                        .enumerate()
                        .map_init(QueryWork::default, |qw, (k, &(i, j))| {
                            one(qw, k, i, j, &ttargets)
                        })
                        .collect()
                }
            };
            if let Some(c) = claim.filter(|c| c.lost()) {
                bail!("{}; its rows were not written", c.lost_reason());
            }
            if let Some(gl) = gates {
                // (made durable before the checkpoint that counts these pairs as done)
                gl.add(part.iter().zip(&rows).map(|(&(i, j), (_, g))| (i, j, *g)))?;
            }
            // the block's rows and its checkpoint; a write that fails (a full disk for a moment, an NFS hiccup) is
            // tried again from the last checkpoint, `WRITE_TRIES` times, before the process stops
            let (bytes0, rows0) = (sink.bytes, rec.rows_written);
            let mut tries = 0;
            loop {
                let mut wrote: Result<()> = Ok(());
                for (r, _) in &rows {
                    if let Some(r) = r {
                        if let Err(e) = sink.write_line(r) {
                            wrote = Err(e);
                            break;
                        }
                        rec.rows_written += r.lines().count() as u64;
                    }
                }
                if wrote.is_ok() {
                    if let Some(m) = &meta {
                        wrote = sink.checkpoint(rec, end, m);
                    }
                }
                match wrote {
                    Ok(()) => break,
                    Err(e) if tries < WRITE_TRIES && out.is_some() && meta.is_some() => {
                        // the block written again from the last checkpoint: the file cut back to it and opened anew
                        // (once it can be: each try waits longer, 5 s to 1 min)
                        let partial = runrec::partial_path(out.expect("checked"));
                        let mut why = format!("{e:#}");
                        // (the rows still buffered are dropped, never written after the cut)
                        let _ = std::mem::replace(
                            &mut sink.w,
                            BufWriter::new(Box::new(std::io::sink()) as Box<dyn Write>),
                        )
                        .into_parts();
                        loop {
                            tries += 1;
                            let wait = crate::retry::WAITS[tries as usize - 1];
                            human::warn(
                                g.quiet,
                                &format!(
                                    "cannot write the rows of {} ({why}): trying again from its last checkpoint in \
                                     {wait} s ({tries}/{WRITE_TRIES})",
                                    partial.display()
                                ),
                            );
                            std::thread::sleep(std::time::Duration::from_secs(wait));
                            let again = OpenOptions::new()
                                .write(true)
                                .open(&partial)
                                .and_then(|f| f.set_len(bytes0).map(|_| f));
                            match again {
                                Ok(f) => {
                                    sink = Sink::file_at(f, bytes0)?;
                                    rec.rows_written = rows0;
                                    break;
                                }
                                Err(e2) if tries < WRITE_TRIES => why = format!("{e2}"),
                                Err(e2) => {
                                    return Err(e2).with_context(|| {
                                        format!("cannot open {}", partial.display())
                                    })
                                }
                            }
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
            done = end;
            self.blocks.set(self.blocks.get() + 1);
        }
        prog.finish();
        if stop() {
            return Err(Interrupted::new(format!(
                "interrupted after {done}/{} pairs; {}",
                list.len(),
                if out.is_some() && !self.tmp {
                    "run the same command to resume"
                } else {
                    "output to stdout cannot be resumed"
                }
            ))
            .into());
        }
        sink.w.flush()?;
        drop(sink);
        let secs = t1.elapsed().as_secs_f64();

        if let (Some(o), Some(m)) = (out, &meta) {
            let partial = runrec::partial_path(o);
            // the search's own OUT (not a part, not a round): the post step (column tree, ranking) on the
            // rows of the partial file, then the record, complete, then OUT; publication is the last act, a
            // published OUT is complete. A stop before it: the same command finds every pair aligned and does the
            // post step again on the partial file
            // (on `OUT.post`, a second name of the partial file: every post step writes a new file and renames it,
            // so the partial file keeps the rows, and a stop in the post step resumes from them)
            let (ranked, done) = match (self.post, claim) {
                (Some(p), None) => {
                    let pf = post_path(o);
                    let _ = std::fs::remove_file(&pf);
                    std::fs::hard_link(&partial, &pf)
                        .with_context(|| format!("cannot write {}", pf.display()))?;
                    (Some(p.apply(&pf)?), pf)
                }
                _ => (None, partial.clone()),
            };
            rec.bytes_written = std::fs::metadata(&done)?.len();
            let now = human::datetime_now();
            rec.status = Status::Complete;
            rec.finished = Some(now.clone());
            rec.updated = now;
            rec.save(m)?;
            outfiles::publish(&done, o, a.force)
                .with_context(|| format!("cannot rename {} to {}", done.display(), o.display()))?;
            if done != partial {
                let _ = std::fs::remove_file(&partial);
            }
            if let (Some(p), Some(r)) = (self.post, &ranked) {
                p.show(o, Some(r))?;
            }
        }
        Ok((list.len() - done0, secs))
    }
}

/// The file of the gates of a round (`OUT.roundK.gates`).
fn gates_path(round: &Path) -> PathBuf {
    let mut s = round.as_os_str().to_owned();
    s.push(".gates");
    PathBuf::from(s)
}

/// `OUT.post`: the rows of a search in one piece, complete, while the post step works on them before they become OUT.
fn post_path(out: &Path) -> PathBuf {
    let mut s = out.as_os_str().to_owned();
    s.push(".post");
    PathBuf::from(s)
}

/// The file the rounds are joined in before it becomes OUT.
fn joined_path(out: &Path) -> PathBuf {
    let mut s = out.as_os_str().to_owned();
    s.push(".rounds.partial");
    PathBuf::from(s)
}

/// The gates of a round of a search in rounds: for every pair aligned, in the order of the round's list, the two
/// structures (as the list numbers them) and tm_rigid_max as the rows print it. Kept in memory and in a file next
/// to the round's rows (16 bytes a pair), written before each checkpoint, so that an interrupted round resumes
/// with the gates of the pairs it had aligned.
struct GateLog {
    mem: std::sync::Mutex<Vec<(u32, u32, f64)>>,
    file: std::sync::Mutex<File>,
}

impl GateLog {
    const RECORD: u64 = 16;

    /// The log at `path`, keeping its first `keep` records (0: a new log).
    fn open(path: &Path, keep: u64) -> Result<Self> {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(keep == 0)
            .open(path)
            .with_context(|| format!("cannot open {}", path.display()))?;
        anyhow::ensure!(
            f.metadata()?.len() >= keep * Self::RECORD,
            "{} is shorter than its round's checkpoint; use --force to start over",
            path.display()
        );
        f.set_len(keep * Self::RECORD)?;
        let mut buf = Vec::new();
        f.seek(SeekFrom::Start(0))?;
        std::io::Read::read_to_end(&mut f, &mut buf)?;
        let mem = buf
            .as_chunks::<{ Self::RECORD as usize }>()
            .0
            .iter()
            .map(|c| {
                (
                    u32::from_le_bytes(c[0..4].try_into().unwrap()),
                    u32::from_le_bytes(c[4..8].try_into().unwrap()),
                    f64::from_le_bytes(c[8..16].try_into().unwrap()),
                )
            })
            .collect();
        Ok(Self {
            mem: std::sync::Mutex::new(mem),
            file: std::sync::Mutex::new(f),
        })
    }

    fn add(&self, recs: impl Iterator<Item = (u32, u32, f64)>) -> Result<()> {
        let mut mem = self.mem.lock().unwrap();
        let mut buf = Vec::new();
        for (i, j, g) in recs {
            buf.extend_from_slice(&i.to_le_bytes());
            buf.extend_from_slice(&j.to_le_bytes());
            buf.extend_from_slice(&g.to_le_bytes());
            mem.push((i, j, g));
        }
        let mut f = self.file.lock().unwrap();
        f.seek(SeekFrom::End(0))?;
        f.write_all(&buf)?;
        f.sync_data()?;
        Ok(())
    }

    fn into_gates(self) -> Vec<(u32, u32, f64)> {
        self.mem.into_inner().unwrap()
    }
}

/// What a search in rounds needs from the search `run_search` set up.
struct Expand<'a> {
    a: &'a SearchArgs,
    g: &'a Global,
    spec: &'a OutputSpec,
    ap: &'a AlignParams,
    light: Option<&'a AlignParams>,
    realign: f64,
    query_grid: bool,
    ix: &'a prefilter::AnyIndex,
    target_db: &'a Path,
    same: bool,
    /// Lenders a round for each query, at most.
    seeds: usize,
    /// Rounds after the first alignment of the candidates.
    rounds: usize,
    /// tm_rigid_max an alignment must exceed for its structure to lend.
    lender_tm: f64,
    /// Candidates each lender adds.
    lender_candidates: usize,
    /// Per-round expansion cap when `--lenders` and `--lender-candidates` are at their defaults.
    round_cap: Option<usize>,
    /// The rows go to stdout through a temporary folder: nothing of an interrupted search is kept.
    tmp: bool,
    /// The post step, done on the joined rows before OUT is published.
    post: &'a Post,
}

/// The file of round `k` of an expanded search writing `out` (`OUT.roundK`).
fn round_path(out: &Path, k: usize) -> PathBuf {
    let mut s = out.as_os_str().to_owned();
    s.push(format!(".round{k}"));
    PathBuf::from(s)
}

/// 4-hash MinHash sketch on 4-mers of packed amino-acid tokens (`tok & 31`), used to avoid
/// selecting redundant near-identical ortholog clones among a query's bridge lenders.
fn aa_minhash4(tok: &[u8]) -> [u32; 4] {
    if tok.len() < 16 {
        return [u32::MAX; 4];
    }
    const SALTS: [u32; 4] = [0x9e37_79b9, 0x85eb_ca6b, 0xc2b2_ae35, 0x27d4_eb2f];
    const M1: u32 = 0x7feb_352d;
    const M2: u32 = 0x846c_a68b;
    let mut mins = [u32::MAX; 4];
    for p in 0..tok.len() - 3 {
        let kmer = u32::from(tok[p] & 31)
            | (u32::from(tok[p + 1] & 31) << 5)
            | (u32::from(tok[p + 2] & 31) << 10)
            | (u32::from(tok[p + 3] & 31) << 15);
        for s in 0..4 {
            let mut x = (kmer ^ SALTS[s]).wrapping_mul(M1);
            x = (x ^ (x >> 15)).wrapping_mul(M2);
            x ^= x >> 16;
            if x < mins[s] {
                mins[s] = x;
            }
        }
    }
    mins
}

#[inline]
fn sketch_near_dup(a: &[u32; 4], b: &[u32; 4]) -> bool {
    a[0] != u32::MAX
        && a.iter()
            .zip(b.iter())
            .filter(|&(x, y)| *x != u32::MAX && x == y)
            .count()
            >= 2
}

/// The possible lenders of a query for one round, of the structures `elig` (tm_rigid_max with the query, model)
/// aligned above `lender_tm`: at most `seeds`. When there are more, they are taken in turn from four bands of
/// tm_rigid_max (band 0 the lowest; the turn is 1, 0, 1, 2, 0, 3: the lower bands come more often, the top band,
/// the query's closest relatives, last), within a band the best first, a lender much longer or shorter than the
/// query counting less, and a lender whose sequence is nearly that of one already taken (`aa_minhash4` of its whole
/// chain) passed over while others remain. When there are no more than `seeds`, all are taken in their order.
/// Each comes with the weight of its votes: 1 / (1 + the lenders taken before it that it nearly repeats).
fn select_bridge_lenders<'t>(
    elig: &[(f64, u32)],
    q_len: usize,
    tokens: &dyn Fn(u32) -> &'t [u8],
    lender_tm: f64,
    seeds: usize,
) -> Vec<(f64, u32, f32)> {
    if elig.is_empty() || seeds == 0 {
        return Vec::new();
    }
    let sketch_of = |el: &(f64, u32)| -> [u32; 4] { aa_minhash4(tokens(el.1)) };
    if elig.len() <= seeds {
        let mut chosen: Vec<(f64, u32, f32)> = Vec::with_capacity(elig.len());
        let mut sketches: Vec<[u32; 4]> = Vec::with_capacity(elig.len());
        for &el in elig {
            let sk = sketch_of(&el);
            let dups = sketches.iter().filter(|o| sketch_near_dup(&sk, o)).count();
            sketches.push(sk);
            chosen.push((el.0, el.1, 1.0 / (1 + dups) as f32));
        }
        return chosen;
    }
    let (t0, t1, t2) = if lender_tm <= 0.45 {
        (lender_tm + 0.10, lender_tm + 0.22, lender_tm + 0.38)
    } else {
        let sp = (1.0 - lender_tm).max(0.04);
        (
            lender_tm + 0.18 * sp,
            lender_tm + 0.40 * sp,
            lender_tm + 0.68 * sp,
        )
    };
    let mut bands: [Vec<(f64, usize, [u32; 4])>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (idx, el) in elig.iter().enumerate() {
        let mlen = tokens(el.1).len().max(1);
        let ratio = (mlen.max(q_len) as f64) / (mlen.min(q_len.max(1)) as f64);
        let pen = 0.06 * (ratio - 1.5).max(0.0);
        let sk = sketch_of(el);
        if el.0 <= t0 {
            bands[0].push((el.0 - pen, idx, sk));
        } else if el.0 <= t1 {
            bands[1].push((el.0 - pen, idx, sk));
        } else if el.0 <= t2 {
            bands[2].push((el.0 - pen, idx, sk));
        } else {
            bands[3].push(((1.0 - el.0) - pen, idx, sk));
        }
    }
    for b in &mut bands {
        b.sort_by(|x, y| y.0.total_cmp(&x.0).then(elig[x.1].1.cmp(&elig[y.1].1)));
    }
    const ORDER: [usize; 6] = [1, 0, 1, 2, 0, 3];
    let mut chosen: Vec<(f64, u32, f32)> = Vec::with_capacity(seeds);
    let mut sketches: Vec<[u32; 4]> = Vec::with_capacity(seeds);
    let mut taken = vec![false; elig.len()];
    for strict in [true, false] {
        let mut pos = [0usize; 4];
        while chosen.len() < seeds {
            let mut progressed = false;
            for &bi in &ORDER {
                while pos[bi] < bands[bi].len() {
                    let (_, ei, sk) = bands[bi][pos[bi]];
                    pos[bi] += 1;
                    if taken[ei] {
                        continue;
                    }
                    let dups = sketches.iter().filter(|o| sketch_near_dup(&sk, o)).count();
                    if strict && dups > 0 {
                        continue;
                    }
                    taken[ei] = true;
                    sketches.push(sk);
                    chosen.push((elig[ei].0, elig[ei].1, 1.0 / (1 + dups) as f32));
                    progressed = true;
                    break;
                }
                if chosen.len() >= seeds {
                    break;
                }
            }
            if !progressed {
                break;
            }
        }
        if chosen.len() >= seeds {
            break;
        }
    }
    chosen
}

/// The lenders of a query for one round, of its `pool` (tm_rigid_max with the query, model, weight of its votes): at most
/// `seeds`, each the one that brings the most candidates the query has not aligned (`inset`) and the lenders picked
/// before it did not bring, a lender closer to the query counting more (weight 0.45 + 0.55 x tm_rigid_max, the
/// latter at most 0.85, times the weight of its votes); ties go to the higher tm_rigid_max, then to the first of the pool. `lent[m]`: the
/// prefilter candidates of model `m`. Returns the lenders picked, in the order picked, and the models that cannot
/// lend to this query again: those picked, and those whose whole list the query has aligned.
fn pick_lenders(
    pool: &[(f64, u32, f32)],
    lent: &HashMap<u32, Vec<crate::constellation::Cand>>,
    inset: &HashSet<u32>,
    seeds: usize,
) -> (Vec<(f64, u32, f32)>, Vec<u32>) {
    let mut rem: Vec<Vec<u32>> = pool
        .iter()
        .map(|&(_, m, _)| {
            let mut v: Vec<u32> = lent[&m]
                .iter()
                .map(|c| c.model)
                .filter(|t| !inset.contains(t))
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        })
        .collect();
    let mut alive: Vec<bool> = rem.iter().map(|r| !r.is_empty()).collect();
    let mut spent: Vec<u32> = pool
        .iter()
        .zip(&alive)
        .filter(|(_, &al)| !al)
        .map(|(&(_, m, _), _)| m)
        .collect();
    let mut chosen = Vec::with_capacity(pool.len().min(seeds));
    for _ in 0..seeds {
        let mut best: Option<(usize, f64)> = None;
        for i in 0..pool.len() {
            if !alive[i] {
                continue;
            }
            if rem[i].is_empty() {
                alive[i] = false;
                continue;
            }
            let gv = pool[i].0;
            let val = (rem[i].len() as f64) * (0.45 + 0.55 * gv.min(0.85)) * f64::from(pool[i].2);
            if best.is_none_or(|(bi, bv)| val > bv || (val == bv && gv > pool[bi].0)) {
                best = Some((i, val));
            }
        }
        let Some((bi, _)) = best else {
            break;
        };
        alive[bi] = false;
        spent.push(pool[bi].1);
        chosen.push(pool[bi]);
        let covered = std::mem::take(&mut rem[bi]);
        for j in 0..pool.len() {
            if alive[j] {
                rem[j].retain(|x| covered.binary_search(x).is_err());
            }
        }
    }
    (chosen, spent)
}

/// The candidates the lenders `chosen` (tm_rigid_max with the query, model, weight of its votes) lend to a query, those it has aligned
/// (`inset`) left out, the best first: (model, sure). A candidate's rank is the sum of its lenders' votes; a vote is
/// the lender's weight x its tm_rigid_max with the query (above 0.75, only 0.3 of the excess counts) x (0.5 + the candidate's
/// prefilter score for the lender) / (8 + its rank in the lender's list). Ties go to the lower model number. `cap`:
/// the most candidates kept. `sure`: lent by at least `BRIDGE_SURE_VOTES` lenders or with votes of at least
/// `BRIDGE_SURE_WEIGHT`; the others are aligned first with the lighter settings (the quick pass).
fn rank_lent(
    chosen: &[(f64, u32, f32)],
    lent: &HashMap<u32, Vec<crate::constellation::Cand>>,
    inset: &HashSet<u32>,
    cap: Option<usize>,
) -> Vec<(u32, bool)> {
    // (model, sum of the votes, number of lenders)
    let mut props: Vec<(u32, f32, u16)> = Vec::new();
    let mut slot_of: HashMap<u32, usize> = HashMap::new();
    for &(gv, m, disc) in chosen {
        let bw = if gv <= 0.75 {
            gv as f32
        } else {
            0.75 + 0.30 * (gv as f32 - 0.75)
        } * disc;
        for (rk, c) in lent[&m].iter().enumerate() {
            if inset.contains(&c.model) {
                continue;
            }
            let w = bw * (0.5 + c.score.max(0.0)) / (8.0 + rk as f32);
            if let Some(&idx) = slot_of.get(&c.model) {
                props[idx].1 += w;
                props[idx].2 = props[idx].2.saturating_add(1);
            } else {
                slot_of.insert(c.model, props.len());
                props.push((c.model, w, 1));
            }
        }
    }
    props.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
    if let Some(cap) = cap {
        props.truncate(cap);
    }
    props
        .into_iter()
        .map(|(t, votes, n)| (t, n >= BRIDGE_SURE_VOTES || votes >= BRIDGE_SURE_WEIGHT))
        .collect()
}

/// A search in rounds (the default level). Round 0 aligns each query's prefilter candidates (`cand`, best first).
/// Each further round aligns candidates lent by the structures the round before aligned above `--lender-tm`: at
/// most `e.seeds` lenders a query (`pick_lenders`), their own prefilter candidates (`search_lenders`) ranked by
/// the lenders' votes and cut at the cap of the round when `--lenders` and `--lender-candidates` are at their
/// defaults (`rank_lent`). The candidates with a low prefilter score (round 0) or few votes are aligned first
/// with the lighter settings (the quick pass, `e.light`). Each round is a resumable run of its own (`OUT.roundK`,
/// its gates in `OUT.roundK.gates`).
#[allow(clippy::too_many_arguments)]
fn run_expanded(
    e: &Expand,
    qs: &[Prepared],
    mut tmodels: Vec<u32>,
    cand: &[Vec<u32>],
    cand_scores: &[Vec<f32>],
    out: &Path,
    rec: &mut RunRecord,
) -> Result<()> {
    let (a, g) = (e.a, e.g);
    let nq = qs.len();
    let mut tidx: HashMap<u32, u32> = tmodels
        .iter()
        .enumerate()
        .map(|(k, &m)| (m, k as u32))
        .collect();
    let mut inset: Vec<HashSet<u32>> = cand.iter().map(|c| c.iter().copied().collect()).collect();
    if e.same {
        for (q, s) in inset.iter_mut().enumerate() {
            s.insert(q as u32);
        }
    }
    // per query: (model, confident_for_single_pass)
    let mut frontier: Vec<Vec<(u32, bool)>> = cand
        .iter()
        .zip(cand_scores.iter())
        .map(|(cm, cs)| {
            cm.iter()
                .zip(cs.iter())
                .map(|(&m, &sc)| (m, sc >= ROUND0_LIGHT_BELOW))
                .collect()
        })
        .collect();
    let mut used: Vec<HashSet<u32>> = vec![HashSet::new(); nq];
    let mut gates: HashMap<(u32, u32), f64> = HashMap::new();
    let mut done_pairs: HashSet<(u32, u32)> = HashSet::new();
    // what each lender lends: its own candidates, asked of the prefilter once
    let mut lent: HashMap<u32, Vec<crate::constellation::Cand>> = HashMap::new();
    let mut prefilter_queries = 0u64;
    let seeds_a_round = e.seeds;
    // (the residue tokens of a structure, from the index: one piece, or the shard that holds it)
    let tokens = |m: u32| -> &[u8] {
        e.ix.tokens(m)
            .expect("the residue tokens of a structure of the index")
    };
    let mut files: Vec<PathBuf> = Vec::new();
    let (mut pairs_total, mut rows_total) = (0u64, 0u64);
    let mut round_capped = vec![false; nq];
    let mut total_round_cap = 0u64;
    let t0 = Instant::now();
    for round in 0..=e.rounds {
        let mut list: Vec<(u32, u32)> = Vec::new();
        let mut sure_pairs: HashSet<(u32, u32)> = HashSet::new();
        for (q, fr) in frontier.iter().enumerate() {
            let q = q as u32;
            for &(m, sure) in fr {
                if e.same {
                    if m != q {
                        let pr = (q.min(m), q.max(m));
                        if sure {
                            sure_pairs.insert(pr);
                        }
                        if done_pairs.insert(pr) {
                            list.push(pr);
                        }
                    }
                } else if let Some(&t) = tidx.get(&m) {
                    let pr = (q, t);
                    if sure {
                        sure_pairs.insert(pr);
                    }
                    list.push(pr);
                }
            }
        }
        list.sort_unstable();
        list.dedup();
        let light_flags: Vec<bool> = if e.light.is_some() {
            list.iter().map(|pr| !sure_pairs.contains(pr)).collect()
        } else {
            Vec::new()
        };
        let rp = round_path(out, round);
        let gp = gates_path(&rp);
        let mut rr = rec.clone();
        rr.pairs_total = list.len() as u64;
        // the round as an earlier run of this search left it: complete (its rows and gates are read), interrupted
        // (resumed from its checkpoint), or not begun
        let start = match decide(&rp, &rr, a.force, false, g.quiet)? {
            Start::Complete(old)
                if std::fs::metadata(&gp)
                    .is_ok_and(|m| m.len() == list.len() as u64 * GateLog::RECORD) =>
            {
                Start::Complete(old)
            }
            Start::Resume(old) if old.pairs_total == list.len() as u64 && gp.exists() => {
                Start::Resume(old)
            }
            _ => {
                for f in [
                    rp.clone(),
                    runrec::meta_path(&rp),
                    runrec::partial_path(&rp),
                    gp.clone(),
                ] {
                    let _ = std::fs::remove_file(f);
                }
                Start::Fresh
            }
        };
        let kept = match &start {
            Start::Fresh => 0,
            Start::Resume(old) => old.pairs_done,
            Start::Complete(_) => list.len() as u64,
        };
        human::status(
            g.quiet,
            WHAT,
            &format!(
                "round {round} of {}: {} pairs to align{}",
                e.rounds,
                human::count(list.len() as u64),
                match &start {
                    Start::Complete(_) => " (done by an earlier run of this search)",
                    _ => "",
                }
            ),
        );
        let col = GateLog::open(&gp, kept)?;
        if let Start::Complete(old) = &start {
            rr.rows_written = old.rows_written;
        } else {
            let job = Job {
                a,
                g,
                spec: e.spec,
                ap: e.ap,
                light: e.light,
                light_mask: e.light.map(|_| light_flags.as_slice()),
                realign: e.realign,
                query_grid: e.query_grid,
                qs,
                // (the targets read block by block from the database: `Targets::Read`)
                tset: if e.same {
                    Targets::Held(qs)
                } else {
                    Targets::Read {
                        db: e.target_db,
                        ix: e.ix,
                        models: &tmodels,
                    }
                },
                blocks: std::cell::Cell::new(0),
                // (the output is finished once every round is done, by run_search)
                post: None,
                tmp: e.tmp,
            };
            let ctx = JobContext {
                label: Some(format!("round {round}/{}", e.rounds)),
                ..a.progress.job()
            };
            job.align(&list, Some(&rp), start, &mut rr, &ctx, None, Some(&col))?;
        }
        files.push(rp);
        pairs_total += list.len() as u64;
        rows_total += rr.rows_written;
        for (i, j, gv) in col.into_gates() {
            if e.same {
                gates.insert((i, j), gv);
                gates.insert((j, i), gv);
            } else {
                gates.insert((i, tmodels[j as usize]), gv);
            }
        }
        if round == e.rounds {
            break;
        }
        // 1. each query's possible lenders: the structures of its last round above --lender-tm that have not
        //    lent to it yet, three times --lenders at most, chosen for their diversity (`select_bridge_lenders`).
        //    In a self-search (`e.same`), pair (i, j) is aligned once for both sides, so both endpoints see each
        //    other symmetrically as newly aligned partners and mark each other in `inset`.
        let mut sym_partners: Vec<Vec<u32>> = if e.same {
            let mut v = vec![Vec::new(); nq];
            for &(i, j) in &list {
                inset[i as usize].insert(j);
                inset[j as usize].insert(i);
                v[i as usize].push(j);
                v[j as usize].push(i);
            }
            v
        } else {
            Vec::new()
        };
        let mut pool_per_q: Vec<Vec<(f64, u32, f32)>> = Vec::with_capacity(nq);
        let mut need: Vec<u32> = Vec::new();
        let mut lenders = 0u64;
        for q in 0..nq {
            let mut elig: Vec<(f64, u32)> = Vec::new();
            let mut consider = |m: u32| -> Result<()> {
                let Some(&gv) = gates.get(&(q as u32, m)) else {
                    return Ok(());
                };
                if gv <= e.lender_tm || used[q].contains(&m) {
                    return Ok(());
                }
                let own = if e.same {
                    m == q as u32
                } else {
                    e.ix.name(m)? == qs[q].s.name
                };
                if !own {
                    elig.push((gv, m));
                }
                Ok(())
            };
            if e.same {
                for m in std::mem::take(&mut sym_partners[q]) {
                    consider(m)?;
                }
            } else {
                for &(m, _) in &frontier[q] {
                    consider(m)?;
                }
            }
            let pool = select_bridge_lenders(
                &elig,
                qs[q].len(),
                &tokens,
                e.lender_tm,
                seeds_a_round.saturating_mul(3),
            );
            need.extend(
                pool.iter()
                    .map(|&(_, m, _)| m)
                    .filter(|m| !lent.contains_key(m)),
            );
            pool_per_q.push(pool);
        }
        // 2. their own candidates, from the prefilter; then, of a query's pool, the --lenders structures that
        //    bring the most candidates it has not aligned yet (`pick_lenders`)
        need.sort_unstable();
        need.dedup();
        // (a lender's list depends on the lender alone, so the lenders are asked `LENDERS_AT_ONCE` at a time: the
        // lenders of the other database read from it for that, and freed after)
        for chunk in need.chunks(LENDERS_AT_ONCE) {
            let qin_l: Vec<prefilter::QueryIn> = if e.same {
                chunk
                    .iter()
                    .map(|&m| prefilter::QueryIn::from_prepared(&qs[m as usize]))
                    .collect()
            } else {
                let spans: Vec<(u64, u64)> =
                    chunk.iter().map(|&m| e.ix.span(m)).collect::<Result<_>>()?;
                db::read_at(e.target_db, &spans)?
                    .iter()
                    .map(prefilter::QueryIn::from_prepared)
                    .collect()
            };
            let found = e.ix.search_lenders(&qin_l, e.lender_candidates)?;
            prefilter_queries += chunk.len() as u64;
            for (&m, h) in chunk.iter().zip(found.hits) {
                lent.insert(m, h);
            }
        }
        let cap_this_round = e
            .round_cap
            .map(|c| if round == 0 { c } else { (c * 13).div_ceil(20) });
        if let Some(c) = cap_this_round {
            total_round_cap += c as u64;
        }
        let mut added = 0u64;
        for q in 0..nq {
            let pool = std::mem::take(&mut pool_per_q[q]);
            let (chosen, spent) = pick_lenders(&pool, &lent, &inset[q], seeds_a_round);
            used[q].extend(spent);
            lenders += chosen.len() as u64;
            // 3. the candidates they lend, ranked by their votes; the cap of the round keeps the best
            let new = rank_lent(&chosen, &lent, &inset[q], cap_this_round);
            if round + 1 == e.rounds && cap_this_round.is_some_and(|cap| new.len() >= cap) {
                round_capped[q] = true;
            }
            inset[q].extend(new.iter().map(|&(t, _)| t));
            added += new.len() as u64;
            frontier[q] = new;
        }
        human::status(
            g.quiet,
            WHAT,
            &format!(
                "round {}: {} lenders lent {} new candidates",
                round + 1,
                human::count(lenders),
                human::count(added)
            ),
        );
        // the new targets, numbered after those of the rounds before (read from the database as they are aligned)
        if !e.same {
            let mut fresh: Vec<u32> = frontier
                .iter()
                .flatten()
                .map(|&(m, _)| m)
                .filter(|m| !tidx.contains_key(m))
                .collect();
            fresh.sort_unstable();
            fresh.dedup();
            for m in fresh {
                tidx.insert(m, tmodels.len() as u32);
                tmodels.push(m);
            }
        }
    }
    let capped = round_capped.iter().filter(|&&x| x).count() as u64;
    let r0_cap = cand.iter().map(|c| c.len() as u64).max().unwrap_or(0);
    rec.candidate_cap = if total_round_cap > 0 {
        Some(r0_cap + total_round_cap)
    } else {
        None
    };
    rec.queries_capped = Some(capped);
    rec.cap_reached = capped > 0;
    if capped > 0 {
        human::warn(
            g.quiet,
            &format!(
                "round candidate cap reached for {} of {} quer{}: more homologous hits may exist in the database",
                human::count(capped),
                human::count(nq as u64),
                if nq == 1 { "y" } else { "ies" }
            ),
        );
    }
    let names: Vec<&str> = qs.iter().map(|q| q.s.name.as_str()).collect();
    join_rounds(e, &files, &names, out, rec, pairs_total, rows_total)?;
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "done: {} pairs aligned in {} rounds ({} lenders' lists read) in {}, {} rows{}",
            human::count(pairs_total),
            e.rounds + 1,
            human::count(prefilter_queries),
            human::duration(t0.elapsed().as_secs_f64()),
            human::count(rows_total),
            if e.tmp {
                String::new() // (the rows go to stdout)
            } else {
                format!(" -> {}", out.display())
            }
        ),
    );
    Ok(())
}

/// The end of a search in rounds: OUT holds the rows of the rounds' files, the header once, the rows of each query
/// together (the queries in their order `names`, a query's rows round after round; each round's file has its rows
/// in the order of the queries); the files are removed and the record completed.
fn join_rounds(
    e: &Expand,
    files: &[PathBuf],
    names: &[&str],
    out: &Path,
    rec: &mut RunRecord,
    pairs_total: u64,
    rows_total: u64,
) -> Result<()> {
    let joined = joined_path(out);
    let _ = std::fs::remove_file(&joined);
    {
        let mut w = BufWriter::with_capacity(
            1 << 20,
            File::create(&joined).with_context(|| format!("cannot create {}", joined.display()))?,
        );
        let mut rds = Vec::new();
        let mut header: Option<String> = None;
        for f in files {
            let mut r = BufReader::with_capacity(
                1 << 20,
                File::open(f).with_context(|| format!("cannot open {}", f.display()))?,
            )
            .lines();
            if e.spec.header().is_some() {
                if let Some(h) = r.next().transpose()? {
                    header.get_or_insert(h);
                }
            }
            let first = r.next().transpose()?;
            rds.push((r, first));
        }
        if let Some(h) = &header {
            writeln!(w, "{h}")?;
        }
        // where a row names its query
        let qcol = header
            .as_ref()
            .map(|h| h.split('\t').position(|c| c == "query"));
        let query_of = |line: &str| -> Option<String> {
            match (e.spec.mode_name(), qcol) {
                ("tsv", Some(Some(c))) => line.split('\t').nth(c).map(str::to_string),
                ("m8", _) => line.split('\t').next().map(str::to_string),
                ("jsonl", _) => serde_json::from_str::<serde_json::Value>(line)
                    .ok()
                    .map(|v| crate::rank::json_names(&v).0),
                _ => None,
            }
        };
        for name in names {
            for (r, next) in rds.iter_mut() {
                while next
                    .as_deref()
                    .is_some_and(|l| query_of(l).as_deref() == Some(*name))
                {
                    writeln!(w, "{}", next.take().expect("checked above"))?;
                    *next = r.next().transpose()?;
                }
            }
        }
        // (rows that name no query of the list, were there any: after the others, round after round)
        for (r, next) in rds.iter_mut() {
            while let Some(l) = next.take() {
                writeln!(w, "{l}")?;
                *next = r.next().transpose()?;
            }
        }
        w.flush()?;
        w.get_ref().sync_all()?;
    }
    // the post step (column tree, ranking) on the joined rows; then the record, complete; then OUT:
    // publication is the last act, a published OUT is complete (a stop before it: the same command joins again)
    let ranked = e.post.apply(&joined)?;
    rec.pairs_total = pairs_total;
    rec.pairs_done = pairs_total;
    rec.rows_written = rows_total;
    rec.bytes_written = std::fs::metadata(&joined)?.len();
    let now = human::datetime_now();
    rec.status = Status::Complete;
    rec.finished = Some(now.clone());
    rec.updated = now;
    let meta = runrec::meta_path(out);
    rec.save(&meta)?;
    outfiles::publish(&joined, out, e.a.force)
        .with_context(|| format!("cannot rename {} to {}", joined.display(), out.display()))?;
    e.post.show(out, Some(&ranked))?;
    for f in files {
        let _ = std::fs::remove_file(f);
        let _ = std::fs::remove_file(runrec::meta_path(f));
        let _ = std::fs::remove_file(gates_path(f));
    }
    Ok(())
}

/// How often a process with no part left to take looks again: for the end of the parts the
/// others align, for parts or a join to take over, and for OUT.
const POLL: std::time::Duration = std::time::Duration::from_millis(250);

/// `--parts N` (`search_parts`): the parts of `list` this process can take (all, or only
/// `--part K`), each aligned as a resumable run of its own in OUT.parts/; then, when every part
/// is complete, OUT written from them. Without `--part`, the process stays until OUT is written:
/// it takes over the parts (and the join) of processes that died; the process that completes
/// the last part joins at once.
fn run_parts(
    job: &Job,
    list: &[(u32, u32)],
    out: &Path,
    n: usize,
    rec: &RunRecord,
    named: Option<&Named>,
    stream: Option<&Path>,
) -> Result<()> {
    let (a, g) = (job.a, job.g);
    let dir = parts::parts_dir(out);
    if let Some(m) = parts::split_of(&dir)?.filter(|&m| m != n) {
        bail!(
            "{} holds a search split in {m} parts: run it with --parts {m}, or remove {} to start over",
            out.display(),
            dir.display()
        );
    }
    // the parts: ranges of the list, of about equal work; or, read part by part, ranges of the file's bytes, fixed
    // with the list's identity by the first process of the search (`ListIdentity`)
    let ident = match stream {
        Some(p) => Some(ListIdentity::of_search(out, p, n, g.quiet)?),
        None => None,
    };
    let ranges = match named {
        _ if stream.is_some() => Vec::new(),
        Some(nm) => parts::part_ranges(
            list,
            &|i| nm.qrec.residues(i),
            &|j| nm.trec().residues(j),
            n,
        ),
        None => parts::part_ranges(
            list,
            &|i| job.qs[i as usize].len(),
            &|j| job.tset.residues(j),
            n,
        ),
    };
    let header = job.spec.header().is_some();
    let mut joiner = Joiner::new(stream.is_none().then_some(list.len()));
    let t0 = Instant::now();
    let (mut aligned, mut done_here) = (0usize, 0usize);
    let mine: Vec<usize> = match a.part {
        Some(k) => vec![k],
        None => (1..=n).collect(),
    };
    // parts seen complete: they stay so until the join, which writes OUT before it removes them
    let mut complete = vec![false; n + 1];
    let mut waiting = false;
    // (an error is dropped only when the end of the work explains it: `end_explains`)
    let ended = |e: &anyhow::Error| parts::end_explains(e, &dir, &|| parts::joined(out));
    let gone = || parts::work_ended(&dir, &|| parts::joined(out));
    let (mut saw_joined, mut again) = (false, 0usize);
    'search: loop {
        // (OUT written: the parts are joined, whatever is left of their folder; or the work this search is a step of
        // has ended, its tree written)
        if parts::joined(out) || parts::outer_ended() {
            break;
        }
        if interrupt::requested() {
            return Err(Interrupted::new(format!(
                "interrupted; run the same command to go on with the parts of {}",
                out.display()
            ))
            .into());
        }
        // one listing a pass; the folder gone: removed by the join, once OUT was written
        let names = match parts::listing(&dir) {
            Ok(Some(names)) => names,
            Ok(None) if gone() => break,
            Err(e) if ended(&e) => break,
            Ok(None) => bail!(
                "{} was removed before {} was written",
                dir.display(),
                out.display()
            ),
            Err(e) => return Err(e),
        };
        // (the joiner's mark: OUT published, the parts being removed; no part is taken again; a mark without OUT and
        // without a live holder is stale: removed, and the work goes on)
        if names.contains(parts::JOINED) {
            if parts::settle_mark(&dir, out, &|| parts::joined(out), g.quiet)? {
                saw_joined = true;
                break;
            }
            continue;
        }
        let seen_complete = |k: usize| {
            let d = parts::done_dir(out, k, n);
            d.file_name()
                .is_some_and(|f| names.contains(&*f.to_string_lossy()))
                && parts::complete_record(&parts::part_path(out, k, n)).is_ok_and(|r| r.is_some())
        };
        let mut held: Option<(String, i32)> = None;
        let mut took = false;
        for &k in &mine {
            if complete[k] {
                continue;
            }
            if seen_complete(k) {
                // (a part of a list read part by part, asked by --part: its lines checked against the list's
                // identity; every part is checked by the join)
                if let (Some(_), Some(id), Some(p)) = (a.part, &ident, stream) {
                    id.check(p, k, "the part asked for")?;
                }
                complete[k] = true;
                continue;
            }
            // (a list read part by part: the part's lines checked against the list's identity before anything is
            // made for it)
            let lines = match (&ident, stream) {
                (Some(id), Some(p)) => Some(id.lines(p, k, "the part taken")?),
                _ => None,
            };
            // (the published output looked at directly before any claim: a listing may be stale)
            if parts::joined(out) || parts::outer_ended() {
                break 'search;
            }
            let claim = match parts::try_claim(&dir, &parts::part_stem(k, n), &names) {
                Ok(Taken::Mine(c)) => c,
                Ok(Taken::Held(h, pid)) => {
                    held = Some((h, pid));
                    continue;
                }
                Err(e) if ended(&e) => break 'search,
                Err(e) => return Err(e),
            };
            if let Some(l) =
                parts::takeover_line(&claim, &format!("part {k}/{n} of {}", out.display()))
            {
                human::status(g.quiet, WHAT, &l);
            }
            // a part missing because the join removed the parts: OUT is written, nothing to do
            if parts::joined(out) {
                drop(claim);
                break 'search;
            }
            match align_part(
                job,
                list,
                &ranges,
                lines.as_deref(),
                stream,
                named,
                &names,
                out,
                k,
                n,
                rec,
                &claim,
            ) {
                Ok(Some(p)) => {
                    aligned += p;
                    done_here += 1;
                    complete[k] = true;
                }
                // completed by another process meanwhile: its folder is the part (this one's work made again)
                Ok(None) => {
                    complete[k] = true;
                    again += 1;
                }
                // taken over while this process could not show it was alive (stalled, its heartbeat not written): the
                // part is the taker's now; this process leaves it and goes on
                // (the work ended while this part was aligned: made again)
                Err(e) if ended(&e) => {
                    again += 1;
                    break 'search;
                }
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
                    let (att, _) = parts::attempt_path(out, k, n, claim.generation());
                    let _ = std::fs::remove_dir_all(att);
                    // (the parts joined meanwhile: what is left of their folder)
                    if parts::joined(out) {
                        parts::remove_parts_dir(&dir);
                    }
                }
                Err(e) => return Err(e),
            }
            drop(claim);
            took = true;
            break;
        }
        // the join, as the parts complete: the process that holds the join appends each complete part in turn (from
        // the first) to OUT's file, between its own parts, and writes OUT when the last is in (`Joiner`); a process
        // given --part joins only once every part is complete
        for k in 1..=n {
            if !complete[k] && seen_complete(k) {
                complete[k] = true;
            }
        }
        let all = complete[1..].iter().all(|&c| c);
        if all || (a.part.is_none() && complete[1]) {
            match joiner.advance(job, &complete, out, n, rec, header, stream, ident.as_ref()) {
                Ok(true) => break,
                // another process is joining (or this one has more to append later): go on, wait for OUT (and take
                // the join over if its holder dies)
                Ok(false) => {}
                Err(e) if ended(&e) => break,
                Err(e) => return Err(e),
            }
        }
        // a part aligned: a new pass at once, with a new listing
        if took {
            waiting = false;
            continue;
        }
        // (--part: this process stays until its part is complete, by it or by another)
        if interrupt::requested() || a.part.is_some_and(|k| complete[k]) {
            break;
        }
        if !waiting {
            if let Some((h, pid)) = &held {
                human::status(
                    g.quiet,
                    WHAT,
                    &format!(
                        "waiting for the parts other processes align (e.g. process {pid} on {h})"
                    ),
                );
            }
            waiting = true;
        }
        std::thread::sleep(POLL);
        if parts::joined(out) {
            break;
        }
    }
    // (the work ended: this process's own files in what is left of the parts' folder, and the folder if empty)
    if saw_joined || parts::joined(out) || parts::outer_ended() {
        parts::leave(&dir);
    }
    let secs = t0.elapsed().as_secs_f64();
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "done: {} pairs of {} part{} aligned by this process in {} ({} pairs/s); parts made again: {again}{}",
            human::count(aligned as u64),
            done_here,
            human::plural(done_here),
            human::duration(secs),
            human::rate(aligned as f64 / secs.max(1e-9)),
            if parts::complete_record(out).is_ok_and(|r| r.is_some()) {
                format!(" -> {}", out.display())
            } else {
                String::new()
            }
        ),
    );
    Ok(())
}

/// Part `k` of `n` of a search split with --parts, by the holder of its claim `claim`: its pairs, aligned in this
/// process's own folder (`search_parts::attempt_path`; a checkpoint another process left there copied first, so
/// that the part resumes), then the folder published as the part (`publish_part`: a rename that fails when another
/// process completed the part first). The number of pairs aligned here when this folder became the part, None when
/// another process's did.
#[allow(clippy::too_many_arguments)]
fn align_part(
    job: &Job,
    list: &[(u32, u32)],
    ranges: &[std::ops::Range<usize>],
    lines: Option<&[u8]>,
    stream: Option<&Path>,
    named: Option<&Named>,
    names: &HashSet<String>,
    out: &Path,
    k: usize,
    n: usize,
    rec: &RunRecord,
    claim: &parts::Claim,
) -> Result<Option<usize>> {
    let g = job.g;
    let done = parts::done_dir(out, k, n);
    let (att, apo) = parts::attempt_path(out, k, n, claim.generation());
    // the pairs of the part: a range of the list, or the lines of its bytes of the file
    let own: Vec<(u32, u32)>;
    let pairs: &[(u32, u32)] = match (stream, named, lines) {
        // (its lines, as checked against the list's identity)
        (Some(p), Some(nm), Some(b)) => {
            own = nm.pairs_from(p, b)?.0;
            &own
        }
        _ => &list[ranges[k - 1].clone()],
    };
    let mut prec = rec.clone();
    prec.settings.part = Some(format!("{k}/{n}"));
    prec.pairs_total = pairs.len() as u64;
    // (never the parts' folder again: gone, the parts are joined)
    parts::create_dir(&att)?;
    match adopt_checkpoint(out, k, n, names, &apo, &prec, g.quiet)? {
        Adopted::Published => {
            let _ = std::fs::remove_dir_all(&att);
            return Ok(None);
        }
        Adopted::Copied | Adopted::Nothing => {}
    }
    let lock = runrec::lock(&apo)?;
    let mut aligned = 0;
    match decide(&apo, &prec, false, true, g.quiet)? {
        // written, its record not yet marked complete (a crash in between): marked now
        Start::Complete(mut old) => {
            if old.status != Status::Complete {
                old.status = Status::Complete;
                old.finished.get_or_insert_with(human::datetime_now);
                old.save(&runrec::meta_path(&apo))?;
            }
        }
        start => {
            let ctx = JobContext {
                offset: 0,
                total: None,
                label: Some(format!("part {k}/{n}")),
            };
            let (p, _) = match named {
                // the part's own structures, read now, its pairs renumbered among them
                Some(nm) => {
                    let t = Instant::now();
                    let (lq, lt, local) = nm.load(pairs)?;
                    human::status(
                        g.quiet,
                        WHAT,
                        &format!(
                            "part {k}/{n}: {} pairs, {} structures read in {}",
                            human::count(local.len() as u64),
                            human::count((lq.len() + lt.len()) as u64),
                            human::duration(t.elapsed().as_secs_f64())
                        ),
                    );
                    let lj = Job {
                        qs: &lq,
                        tset: Targets::Held(if nm.same { &lq } else { &lt }),
                        blocks: std::cell::Cell::new(job.blocks.get()),
                        ..*job
                    };
                    let got = lj.align(
                        &local,
                        Some(&apo),
                        start,
                        &mut prec,
                        &ctx,
                        Some(claim),
                        None,
                    );
                    job.blocks.set(lj.blocks.get());
                    got?
                }
                None => job.align(pairs, Some(&apo), start, &mut prec, &ctx, Some(claim), None)?,
            };
            aligned = p;
        }
    }
    drop(lock);
    // (the last check of ownership, just before publishing: nothing is published under a claim no longer this
    // process's)
    anyhow::ensure!(
        !claim.lost(),
        "the claim of part {k}/{n} is no longer this process's; its rows were not published"
    );
    Ok(parts::publish_part(&att, &done)?.then_some(aligned))
}

/// What `adopt_checkpoint` found in the folders of other processes that held part `k` before.
enum Adopted {
    /// A part complete there, published as the part.
    Published,
    /// The furthest checkpoint, copied into this process's folder (the part resumes from it).
    Copied,
    Nothing,
}

/// The work other processes left on part `k` (their folders, `other_attempts`): a complete part is published as it
/// is; otherwise the furthest checkpoint of this very part (the same record, but for paths) is copied into `apo`'s
/// folder: its rows up to the checkpoint and its record. A stalled process that may write there again is never
/// read past its checkpoint, and its folder is never moved.
fn adopt_checkpoint(
    out: &Path,
    k: usize,
    n: usize,
    names: &HashSet<String>,
    apo: &Path,
    prec: &RunRecord,
    quiet: bool,
) -> Result<Adopted> {
    let mut best: Option<(RunRecord, PathBuf)> = None;
    for (d, f) in parts::other_attempts(out, k, n, names) {
        let Ok(Some(r)) = RunRecord::load(&runrec::meta_path(&f)) else {
            continue;
        };
        if !r.differences_by_content(prec).is_empty() || r.pairs_total != prec.pairs_total {
            continue;
        }
        if parts::complete_record(&f).is_ok_and(|c| c.is_some()) {
            if parts::publish_part(&d, &parts::done_dir(out, k, n))? {
                human::status(
                    quiet,
                    WHAT,
                    &format!(
                        "part {k}/{n}: complete in {}, published as it is",
                        d.display()
                    ),
                );
            }
            return Ok(Adopted::Published);
        }
        let partial = runrec::partial_path(&f);
        let long = std::fs::metadata(&partial).is_ok_and(|m| m.len() >= r.bytes_written);
        if r.status == Status::Running
            && r.pairs_done > 0
            && long
            && best
                .as_ref()
                .is_none_or(|(b, _)| r.pairs_done > b.pairs_done)
        {
            best = Some((r, partial));
        }
    }
    let Some((r, partial)) = best else {
        return Ok(Adopted::Nothing);
    };
    // the rows up to the checkpoint, then the record (a copy: the other process's files stay as they are)
    {
        use std::io::Read;
        let mut src = File::open(&partial)
            .with_context(|| format!("cannot open {}", partial.display()))?
            .take(r.bytes_written);
        let dst_path = runrec::partial_path(apo);
        let mut dst = parts::create_file(&dst_path)?;
        let copied = std::io::copy(&mut src, &mut dst).with_context(|| {
            format!(
                "cannot copy {} to {}",
                partial.display(),
                dst_path.display()
            )
        })?;
        anyhow::ensure!(
            copied == r.bytes_written,
            "{}: {copied} bytes read, {} expected",
            partial.display(),
            r.bytes_written
        );
        dst.sync_all()?;
    }
    r.save(&runrec::meta_path(apo))?;
    human::status(
        quiet,
        WHAT,
        &format!(
            "part {k}/{n}: resumed from the checkpoint {} left ({}/{} pairs)",
            partial.display(),
            human::count(r.pairs_done),
            human::count(r.pairs_total)
        ),
    );
    Ok(Adopted::Copied)
}

/// The join of OUT from its N parts, in order (the rows one process writes, in the same order), with its run
/// record; then OUT.parts removed. Claimed, so that one process writes it; written under a name of its own and
/// renamed, so that even two joins give one whole file. The process that holds the claim appends each part as soon
/// as it and those before it are complete (`advance`, called at each of its passes), so that the copy of the rows is
/// spread over the search instead of done at its end; a joiner that dies is replaced by one that starts over.
struct Joiner {
    /// The pairs of the search, when known (a list read part by part: counted by the parts).
    total: Option<usize>,
    active: Option<Joining>,
}

impl Drop for Joiner {
    /// A join this process did not finish (it stood aside, or the work ended by another's join): its own file goes,
    /// whatever its size.
    fn drop(&mut self) {
        if let Some(j) = self.active.take() {
            drop(j.w);
            let _ = std::fs::remove_file(&j.tmp);
        }
    }
}

struct Joining {
    claim: parts::Claim,
    tmp: PathBuf,
    w: std::io::BufWriter<File>,
    /// The next part to append (1-based).
    next: usize,
    pairs: u64,
    rows: u64,
    bytes: u64,
    started: Option<String>,
}

impl Joiner {
    fn new(total: Option<usize>) -> Self {
        Joiner {
            total,
            active: None,
        }
    }

    /// Append the parts complete in order (`complete[k]`), taking the join first if no process holds it; write OUT
    /// once every part is in. True when OUT is written by this call; false when another process holds the join or
    /// parts remain.
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &mut self,
        job: &Job,
        complete: &[bool],
        out: &Path,
        n: usize,
        rec: &RunRecord,
        header: bool,
        stream: Option<&Path>,
        ident: Option<&ListIdentity>,
    ) -> Result<bool> {
        let dir = parts::parts_dir(out);
        if self.active.is_none() {
            // (the first part to append checked before the join is claimed: a list found changed changes nothing)
            if let (Some(p), Some(id)) = (stream, ident) {
                id.check(p, 1, "the join")?;
            }
            if parts::joined(out) || parts::outer_ended() {
                return Ok(true);
            }
            let Some(claim) = parts::try_claim_join(&dir)? else {
                return Ok(false);
            };
            if let Some(l) = parts::takeover_line(&claim, &format!("the join of {}", out.display()))
            {
                human::status(job.g.quiet, WHAT, &l);
            }
            parts::remove_dead_joins(out);
            human::status(
                job.g.quiet,
                WHAT,
                &format!("joining the {n} parts as they complete"),
            );
            // OUT written under a name of its own (never an existing file or link of that name)
            let tmp = {
                let mut s = out.as_os_str().to_owned();
                s.push(format!(".join-{}", parts::tag()));
                PathBuf::from(s)
            };
            let _ = std::fs::remove_file(&tmp);
            let w = std::io::BufWriter::with_capacity(
                1 << 20,
                crate::retry::io(&format!("creating {}", tmp.display()), || {
                    parts::create_new(&tmp, b"")
                })
                .with_context(|| format!("cannot create {}", tmp.display()))?,
            );
            self.active = Some(Joining {
                claim,
                tmp,
                w,
                next: 1,
                pairs: 0,
                rows: 0,
                bytes: 0,
                started: None,
            });
        }
        let j = self.active.as_mut().expect("taken above");
        if j.claim.lost() {
            // (this process could not show it was alive: the join is the taker's now)
            human::status(
                job.g.quiet,
                WHAT,
                &format!(
                    "the join of {}: {}; this process leaves it and goes on",
                    out.display(),
                    j.claim.lost_reason()
                ),
            );
            let j = self.active.take().expect("checked above");
            drop(j.w);
            let _ = std::fs::remove_file(&j.tmp);
            return Ok(false);
        }
        while j.next <= n && complete[j.next] {
            let k = j.next;
            // (a list read part by part: the part's lines checked against the list's identity)
            if let (Some(p), Some(id)) = (stream, ident) {
                if let Err(e) = id.check(p, k, "the join") {
                    // (its join file goes: nothing of the parts is changed)
                    let j = self.active.take().expect("joining");
                    drop(j.w);
                    let _ = std::fs::remove_file(&j.tmp);
                    return Err(e);
                }
            }
            let po = parts::part_path(out, k, n);
            // (a part, or the parts' folder, missing during the join: the published output looked at directly;
            // published by another, the work has ended: this process's join file goes, and it stands aside)
            let missing = |j: Joining| -> Result<bool> {
                if parts::joined(out) || parts::outer_ended() {
                    drop(j.w);
                    let _ = std::fs::remove_file(&j.tmp);
                    drop(j.claim);
                    return Ok(true);
                }
                let _ = std::fs::remove_file(&j.tmp);
                bail!("part {k}/{n} ({}) is not complete", po.display())
            };
            let r = match parts::complete_record(&po) {
                Ok(Some(r)) => r,
                Ok(None) => return missing(self.active.take().expect("joining")),
                Err(e) if parts::end_explains(&e, &dir, &|| parts::joined(out)) => {
                    return missing(self.active.take().expect("joining"))
                }
                Err(e) => return Err(e),
            };
            let mut want = rec.clone();
            want.settings.part = Some(format!("{k}/{n}"));
            // (a list read part by part: recognised by its identity, checked above and at the end)
            if stream.is_some() {
                want.pairs = r.pairs.clone();
            }
            let d = r.differences_by_content(&want);
            anyhow::ensure!(
                d.is_empty(),
                "part {k}/{n} ({}) belongs to another search:\n  {}",
                po.display(),
                d.join("\n  ")
            );
            j.pairs += r.pairs_total;
            j.rows += r.rows_written;
            if j.started.as_ref().is_none_or(|s| r.started < *s) {
                j.started = Some(r.started.clone());
            }
            match parts::concatenate_from(&po, header && k > 1, &mut j.w) {
                Ok(b) => j.bytes += b,
                Err(e) if parts::end_explains(&e, &dir, &|| parts::joined(out)) => {
                    return missing(self.active.take().expect("joining"))
                }
                Err(e) => return Err(e),
            }
            j.next += 1;
        }
        if j.next <= n {
            return Ok(false);
        }
        let j = self.active.take().expect("checked above");
        // (a list read part by part: its pairs are those of the parts, which cover its lines)
        let total = self.total.unwrap_or(j.pairs as usize);
        anyhow::ensure!(
            j.pairs == total as u64,
            "the parts hold {} pairs, the search {total}",
            j.pairs
        );
        j.w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        // a list read part by part: the whole list read once more, through, against its identity, so that OUT is
        // never made from a list that changed
        let whole = match (stream, ident) {
            (Some(p), Some(id)) => match id.check_all(p) {
                Ok(h) => Some(h),
                Err(e) => {
                    let _ = std::fs::remove_file(&j.tmp);
                    return Err(e);
                }
            },
            _ => None,
        };
        // (a joiner that was replaced, or OUT written meanwhile: OUT and its record are the other's)
        if j.claim.lost() || parts::complete_record(out).is_ok_and(|r| r.is_some()) {
            let _ = std::fs::remove_file(&j.tmp);
            return Ok(false);
        }
        // the post step (the column tree, the ranking) on the join file, before anything is published: a
        // published OUT is complete; an error here is this join's error, its file removed
        let ranked = match job.post.map(|p| p.apply(&j.tmp)).transpose() {
            Ok(r) => r,
            Err(e) => {
                let _ = std::fs::remove_file(&j.tmp);
                return Err(e);
            }
        };
        let mut fin = rec.clone();
        fin.pairs_total = total as u64;
        fin.pairs_done = total as u64;
        fin.rows_written = j.rows;
        fin.bytes_written = std::fs::metadata(&j.tmp)?.len();
        if let (Some(h), Some(pp)) = (whole, fin.pairs.as_mut()) {
            pp.fnv64 = format!("{h:016x}");
        }
        if let Some(s) = j.started {
            fin.started = s;
        }
        let now = human::datetime_now();
        fin.status = Status::Complete;
        fin.finished = Some(now.clone());
        fin.updated = now;
        // (the last check of ownership, then the record, then OUT: publication is the last act)
        if j.claim.lost() {
            let _ = std::fs::remove_file(&j.tmp);
            return Ok(false);
        }
        let meta = runrec::meta_path(out);
        fin.save(&meta)?;
        if !crate::outfiles::publish_once(&j.tmp, out)
            .with_context(|| format!("cannot rename {} to {}", j.tmp.display(), out.display()))?
        {
            return Ok(false);
        }
        drop(j.claim);
        // the parts are in OUT now: the mark of the end first (a late process's listing shows it), then the parts
        parts::mark_joined(&dir);
        parts::remove_parts_dir(&dir);
        human::status(
            job.g.quiet,
            WHAT,
            &format!(
                "joined the {n} parts: {} pairs, {} rows -> {}",
                human::count(total as u64),
                human::count(j.rows),
                out.display()
            ),
        );
        if let Some(post) = job.post {
            post.show(out, ranked.as_ref())?;
        }
        Ok(true)
    }
}

/// pLDDT threshold of a single query: `--min-plddt` when given; else, for an
/// AlphaFold model, the threshold the target database was built with, so
/// that both sides are masked alike. Differences are reported.
pub(crate) fn query_min_plddt(
    given: Option<f32>,
    query: &Path,
    tmask: Masking,
    target: &Path,
    what: &str,
    quiet: bool,
) -> Option<f32> {
    let db = target.display();
    let Some(q) = given else {
        let af = is_alphafold_model(query);
        match tmask {
            Masking::MinPlddt(t) if t > 0.0 && af => {
                human::status(
                    quiet,
                    what,
                    &format!(
                        "AlphaFold query masked like the target database: residues with \
                         pLDDT < {t} dropped (--min-plddt 0 keeps them)"
                    ),
                );
                return Some(t);
            }
            Masking::MinPlddt(t) if t > 0.0 => human::status(
                quiet,
                what,
                &format!(
                    "{db} was built with --min-plddt {t}; if the query is a predicted model, \
                     give it --min-plddt {t} too"
                ),
            ),
            Masking::Unknown if af => human::warn(
                quiet,
                &format!(
                    "{db} does not record whether createdb masked low-pLDDT residues (version 1 \
                     database) and the AlphaFold query is not masked: if the database was built \
                     with --min-plddt T, give the query --min-plddt T too, or the query's \
                     disordered regions lower the scores of its homologues"
                ),
            ),
            _ => {}
        }
        return None;
    };
    let qt = (q > 0.0).then_some(q);
    match tmask.threshold() {
        Some(t) if t == qt => {}
        Some(Some(t)) if qt.is_none() => human::status(
            quiet,
            what,
            &format!("query not masked (--min-plddt {q}); {db} was built with --min-plddt {t}"),
        ),
        Some(t) => human::warn(
            quiet,
            &format!(
                "the query is masked with --min-plddt {q} but {db} {}; scores are comparable \
                 only with the same pLDDT threshold",
                t.map_or("is not masked".to_string(), |t| format!(
                    "was built with --min-plddt {t}"
                ))
            ),
        ),
        None => {}
    }
    Some(q)
}

/// Warn when a query database and the target database record different
/// pLDDT masking.
fn compare_masking(query: &Path, target: &Path, tmask: Masking, quiet: bool) -> Result<()> {
    let qmask = db::header(query)?.masking;
    if let (Some(q), Some(t)) = (qmask.threshold(), tmask.threshold()) {
        if q != t {
            human::warn(
                quiet,
                &format!(
                    "the query database {} ({}) and the target database {} ({}) are not \
                     masked alike; scores are comparable only with the same pLDDT threshold",
                    query.display(),
                    qmask.describe(),
                    target.display(),
                    tmask.describe()
                ),
            );
        }
    }
    Ok(())
}

/// Decide from the output, its partial file and its run record whether this
/// command starts, resumes, or finds its work already done. `by_content`: the
/// databases and pair list are recognised by size and content, not by path
/// and modification time (the processes of a split search may read copies).
fn decide(
    out: &Path,
    cur: &RunRecord,
    force: bool,
    by_content: bool,
    quiet: bool,
) -> Result<Start> {
    let (meta, partial) = (runrec::meta_path(out), runrec::partial_path(out));
    if force {
        for p in [out, meta.as_path(), partial.as_path()] {
            if p.exists() {
                std::fs::remove_file(p)
                    .with_context(|| format!("cannot remove {}", p.display()))?;
            }
        }
        return Ok(Start::Fresh);
    }
    let Some(old) = RunRecord::load(&meta)? else {
        if out.exists() {
            bail!(
                "{} already exists and was not written by a resumable icarus search (no {}); use --force to overwrite it",
                out.display(),
                meta.display()
            );
        }
        anyhow::ensure!(
            !partial.exists(),
            "{} already exists without a run record; use --force to restart",
            partial.display()
        );
        return Ok(Start::Fresh);
    };
    anyhow::ensure!(
        old.schema == runrec::SCHEMA && old.pairs_done <= old.pairs_total,
        "invalid checkpoint in {}; use --force to restart",
        meta.display()
    );
    // complete, but OUT not there: the process stopped between the record and the publication (the record is
    // written first). Its file, complete (`OUT.post` of a search in one piece, the joined rounds), of the size the
    // record says: published now. Otherwise, a search in one piece whose partial file holds its rows: resumed (every
    // pair aligned: the post step again). A split search (`by_content`): its record is the joiner's, which is only
    // replaced by the next holder of the join (a record without its file is never removed here)
    let mut old = old;
    if old.status == Status::Complete && !out.exists() {
        if by_content {
            return Ok(Start::Fresh);
        }
        for f in [post_path(out), joined_path(out)] {
            if std::fs::metadata(&f).is_ok_and(|m| m.len() == old.bytes_written) {
                outfiles::publish(&f, out, false).with_context(|| {
                    format!("cannot rename {} to {}", f.display(), out.display())
                })?;
                let _ = std::fs::remove_file(&partial);
                human::status(
                    quiet,
                    WHAT,
                    &format!("{} published: its rows were complete", out.display()),
                );
                return Ok(Start::Complete(old));
            }
        }
        if partial.exists() {
            old.status = Status::Running;
        }
    }
    // finished: the output exists (a crash between the final rename and the
    // record update leaves the status at running, without a partial file)
    let published = {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            std::fs::metadata(out)
                .ok()
                .zip(std::fs::metadata(&partial).ok())
                .is_some_and(|(a, b)| a.dev() == b.dev() && a.ino() == b.ino())
        }
        #[cfg(not(unix))]
        {
            false
        }
    };
    let finished =
        out.exists() && (old.status == Status::Complete || !partial.exists() || published);
    let resumable = !finished && old.status == Status::Running && partial.exists();
    if !finished && !resumable && by_content {
        // (a split search: the record is the work's, replaced only by the holder of the join)
        return Ok(Start::Fresh);
    }
    if !finished && !resumable {
        human::status(
            quiet,
            WHAT,
            &format!(
                "{} describes a run whose output is gone; starting over",
                meta.display()
            ),
        );
        for p in [meta.as_path(), partial.as_path()] {
            if p.exists() {
                std::fs::remove_file(p)?;
            }
        }
        return Ok(Start::Fresh);
    }
    // a list read part by part is recorded by its size while the search runs, and by its whole hash once OUT is
    // complete: a run that finds OUT complete compares the list as it is now with that hash
    let hashed;
    let cur = match (&old.pairs, &cur.pairs) {
        (Some(o), Some(c))
            if finished && c.fnv64 == runrec::HASHED_BY_PART && o.fnv64 != c.fnv64 =>
        {
            let mut r = cur.clone();
            r.pairs = Some(runrec::file_print_whole(Path::new(&c.path))?);
            hashed = r;
            &hashed
        }
        _ => cur,
    };
    let diffs = if by_content {
        old.differences_by_content(cur)
    } else {
        old.differences(cur)
    };
    if !diffs.is_empty() {
        bail!(
            "{} belongs to a run with other settings:\n  {}\nre-run the original command to {} it:\n  {}\nor use --force to start over",
            out.display(),
            diffs.join("\n  "),
            if finished { "keep" } else { "resume" },
            old.command
        );
    }
    Ok(if finished {
        anyhow::ensure!(
            old.pairs_done == old.pairs_total && std::fs::metadata(out)?.len() == old.bytes_written,
            "{} does not match its complete checkpoint; restore the file or use --force to restart",
            out.display()
        );
        // A crash between hard-link publication and unlink can leave both names.
        anyhow::ensure!(
            !partial.exists() || published,
            "{} is not the partial file of this completed output; use --force to restart",
            partial.display()
        );
        if published {
            std::fs::remove_file(&partial)?;
        }
        Start::Complete(old)
    } else {
        Start::Resume(old)
    })
}

/// The pairs to align, as database indices: all-vs-all, or read from a list
/// (first two columns; names without structure extensions, a trailing
/// "_<suffix>" is tried too). Unknown names are counted; self-pairs of one
/// database and duplicates (either orientation) are removed.
/// The pairs of the prefilter's candidates (`cand[q]`: model numbers of the target database): query q and the
/// candidate's place among the targets read (`models`, sorted), or, when the query database is the target
/// database (`same`), the two structures once whatever their order, self-pairs left out.
fn prefilter_pairs(cand: &[Vec<u32>], models: Option<&[u32]>, same: bool) -> Vec<(u32, u32)> {
    let mut list: Vec<(u32, u32)> = Vec::new();
    for (q, c) in cand.iter().enumerate() {
        let q = q as u32;
        for &m in c {
            if same {
                if m != q {
                    list.push((q.min(m), q.max(m)));
                }
            } else if let Some(t) = models.and_then(|ms| ms.binary_search(&m).ok()) {
                list.push((q, t as u32));
            }
        }
    }
    list.sort_unstable();
    list.dedup();
    list
}

/// Where the records of a database lie: its record index read from the database (`db::index_db`: names too), or
/// its prefilter index (`--pairs-by-number`: offsets and residues mapped from the disk, no name).
enum Recs {
    Read(Vec<db::Record>),
    Index(Box<prefilter::AnyIndex>),
}

impl Recs {
    fn count(&self) -> usize {
        match self {
            Recs::Read(r) => r.len(),
            Recs::Index(ix) => ix.head().models as usize,
        }
    }

    fn span(&self, i: u32) -> Result<(u64, u64)> {
        match self {
            Recs::Read(r) => Ok(r[i as usize].span()),
            Recs::Index(ix) => ix.span(i),
        }
    }

    fn residues(&self, i: u32) -> usize {
        match self {
            Recs::Read(r) => r[i as usize].residues as usize,
            Recs::Index(ix) => ix.residues(i).unwrap_or(0),
        }
    }

    fn records(&self) -> &[db::Record] {
        match self {
            Recs::Read(r) => r,
            Recs::Index(_) => &[],
        }
    }

    /// The records of `db`: from its prefilter index when `by_number` and the index is there (and current),
    /// otherwise read from the database.
    fn of(db: &Path, by_number: bool) -> Result<Recs> {
        if by_number && prefilter::index_path(db).exists() {
            return Ok(Recs::Index(Box::new(prefilter::AnyIndex::open_for(db)?)));
        }
        Ok(Recs::Read(db::index_db(db)?))
    }
}

/// The databases of a search of `--pairs`: where their records lie (`Recs`), so that only the structures a list
/// names are read.
struct Named {
    query: PathBuf,
    target: PathBuf,
    qrec: Recs,
    trec: Option<Recs>,
    same: bool,
}

impl Named {
    fn trec(&self) -> &Recs {
        self.trec.as_ref().unwrap_or(&self.qrec)
    }

    /// The structures `list` names (numbers of the databases, sorted, once each): queries, targets (of one database
    /// against itself: all in the first, the second empty).
    fn named(&self, list: &[(u32, u32)]) -> (Vec<u32>, Vec<u32>) {
        let mut q: Vec<u32> = list.iter().map(|p| p.0).collect();
        let mut t: Vec<u32> = list.iter().map(|p| p.1).collect();
        if self.same {
            q.append(&mut t);
        }
        for v in [&mut q, &mut t] {
            v.sort_unstable();
            v.dedup();
        }
        (q, t)
    }

    /// How many structures `list` names (both sides).
    fn touched(&self, list: &[(u32, u32)]) -> u64 {
        let (q, t) = self.named(list);
        (q.len() + t.len()) as u64
    }

    /// The structures `list` names, read in the order of their database, and `list` renumbered among them: the
    /// numbers keep their order, so the pairs keep theirs, and each pair gets the same two structures.
    #[allow(clippy::type_complexity)]
    fn load(&self, list: &[(u32, u32)]) -> Result<(Vec<Prepared>, Vec<Prepared>, Vec<(u32, u32)>)> {
        let (q, t) = self.named(list);
        let read = |path: &Path, rec: &Recs, ids: &[u32]| -> Result<Vec<Prepared>> {
            let spans: Vec<(u64, u64)> = ids.iter().map(|&i| rec.span(i)).collect::<Result<_>>()?;
            db::read_at(path, &spans)
        };
        let qs = read(&self.query, &self.qrec, &q)?;
        let ts = if self.same {
            Vec::new()
        } else {
            read(&self.target, self.trec(), &t)?
        };
        let tids = if self.same { &q } else { &t };
        let at =
            |ids: &[u32], x: u32| ids.binary_search(&x).expect("a structure the list names") as u32;
        let local = list
            .iter()
            .map(|&(i, j)| (at(&q, i), at(tids, j)))
            .collect();
        Ok((qs, ts, local))
    }

    /// The pairs of the lines of a list by number that start in bytes `range` of the file (`--pairs-by-number`
    /// read part by part): each line as `pair_list_numbers` reads it, in the order of the file.
    fn pairs_from(&self, path: &Path, lines: &[u8]) -> Result<(Vec<(u32, u32)>, Dropped)> {
        numbered_pairs(
            std::io::Cursor::new(lines),
            path,
            (self.qrec.count(), self.trec().count()),
            self.same,
        )
    }
}

/// The identity of a pair list read part by part, fixed for the whole search by its first process and recorded
/// once in `OUT.parts/list.identity`: the list's size, its cut into the search's parts (`line_cuts`) and the hash of
/// each part's bytes. A list that no longer has it is an error wherever it is seen, and nothing is changed: a list
/// edited during or between the runs of a split search is not supported.
struct ListIdentity {
    size: u64,
    cuts: Vec<(u64, u64)>,
    hashes: Vec<u64>,
    path: PathBuf,
}

impl ListIdentity {
    fn path_of(out: &Path) -> PathBuf {
        parts::parts_dir(out).join("list.identity")
    }

    /// The identity of `list` for the search writing `out` in `n` parts: read if recorded; otherwise computed (the
    /// list read once, through) and recorded by the process that holds the claim `list`, the others waiting for it.
    /// The list as it is now must have it (its size here; each part's bytes where they are read).
    fn of_search(out: &Path, list: &Path, n: usize, quiet: bool) -> Result<ListIdentity> {
        use crate::commands::search_parts::Taken;
        let dir = parts::parts_dir(out);
        let path = Self::path_of(out);
        let mut said = false;
        let id = loop {
            if let Some(id) = Self::read(&path)? {
                break id;
            }
            anyhow::ensure!(
                !interrupt::requested(),
                "interrupted while waiting for the identity of {}",
                list.display()
            );
            let names = parts::listing(&dir)?.unwrap_or_default();
            match parts::try_claim(&dir, "list", &names)? {
                Taken::Mine(c) => {
                    if let Some(l) =
                        parts::takeover_line(&c, &format!("the identity of {}", list.display()))
                    {
                        human::status(quiet, WHAT, &l);
                    }
                    if Self::read(&path)?.is_none() {
                        // parts without an identity: the list they were aligned from is not known, so they cannot be
                        // trusted, and a new identity is never recorded over them
                        let names = parts::listing(&dir)?.unwrap_or_default();
                        if let Some(p) = names.iter().find(|x| x.ends_with(".done")) {
                            bail!(
                                "{} holds aligned parts ({p}) but not the identity of the list they were aligned \
                                 from ({}). Nothing was changed: put the identity back, or start this search again \
                                 with --discard-parts (which removes the parts aligned so far)",
                                dir.display(),
                                path.display()
                            );
                        }
                        let id = Self::compute(list, n, &path)?;
                        let tmp = path.with_extension(format!("identity.tmp.{}", parts::tag()));
                        crate::retry::io(&format!("writing {}", tmp.display()), || {
                            std::fs::write(&tmp, id.text())
                        })
                        .with_context(|| format!("cannot write {}", tmp.display()))?;
                        anyhow::ensure!(
                            !c.lost(),
                            "the claim {} was taken over",
                            dir.join("list").display()
                        );
                        crate::outfiles::publish_once(&tmp, &path)
                            .with_context(|| format!("cannot write {}", path.display()))?;
                    }
                    drop(c);
                }
                Taken::Held(h, pid) => {
                    if !said {
                        human::status(
                            quiet,
                            WHAT,
                            &format!(
                                "process {pid} on {h} records the identity of {}: waiting for it",
                                list.display()
                            ),
                        );
                        said = true;
                    }
                    std::thread::sleep(std::time::Duration::from_secs(1));
                }
            }
        };
        anyhow::ensure!(
            id.cuts.len() == n,
            "{} records {} parts, this command asks for {n}",
            path.display(),
            id.cuts.len()
        );
        let now = std::fs::metadata(list)
            .with_context(|| format!("cannot read {}", list.display()))?
            .len();
        if now != id.size {
            bail!(id.changed(
                list,
                &format!("its size is {now} bytes, it was {}", id.size)
            ));
        }
        Ok(id)
    }

    fn compute(list: &Path, n: usize, path: &Path) -> Result<ListIdentity> {
        let size = std::fs::metadata(list)
            .with_context(|| format!("cannot read {}", list.display()))?
            .len();
        let cuts = line_cuts(list, n)?;
        let hashes = cuts
            .iter()
            .map(|&c| Ok(runrec::fnv64(&read_range(list, c)?[..])?))
            .collect::<Result<_>>()?;
        Ok(ListIdentity {
            size,
            cuts,
            hashes,
            path: path.to_path_buf(),
        })
    }

    fn text(&self) -> String {
        let mut t = format!("size {}\nparts {}\n", self.size, self.cuts.len());
        for (k, (c, h)) in self.cuts.iter().zip(&self.hashes).enumerate() {
            t += &format!("{} {} {} {h:016x}\n", k + 1, c.0, c.1);
        }
        t
    }

    fn read(path: &Path) -> Result<Option<ListIdentity>> {
        let t = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e).with_context(|| format!("cannot read {}", path.display())),
        };
        let bad = || anyhow::anyhow!("{} is not the identity of a pair list", path.display());
        let mut l = t.lines();
        let num = |x: Option<&str>, key: &str| -> Result<u64> {
            x.and_then(|x| x.strip_prefix(key))
                .and_then(|v| v.trim().parse().ok())
                .ok_or_else(bad)
        };
        let size = num(l.next(), "size ")?;
        let n = num(l.next(), "parts ")? as usize;
        let (mut cuts, mut hashes) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for line in l {
            let f: Vec<&str> = line.split(' ').collect();
            anyhow::ensure!(f.len() == 4, bad());
            cuts.push((
                f[1].parse().map_err(|_| bad())?,
                f[2].parse().map_err(|_| bad())?,
            ));
            hashes.push(u64::from_str_radix(f[3], 16).map_err(|_| bad())?);
        }
        anyhow::ensure!(cuts.len() == n, bad());
        Ok(Some(ListIdentity {
            size,
            cuts,
            hashes,
            path: path.to_path_buf(),
        }))
    }

    /// The error for a list found changed: what to do, and that nothing was changed.
    fn changed(&self, list: &Path, what: &str) -> String {
        format!(
            "{} changed since this split search began ({what}; its identity: {}). Nothing was changed: put the \
             list back as it was, or start this search again with --discard-parts (which removes the parts aligned \
             so far)",
            list.display(),
            self.path.display()
        )
    }

    /// Part `k`'s lines of `list` now, after checking them against the identity (`what`: who checks).
    fn lines(&self, list: &Path, k: usize, what: &str) -> Result<Vec<u8>> {
        let b = read_range(list, self.cuts[k - 1])?;
        if runrec::fnv64(&b[..])? != self.hashes[k - 1] {
            bail!(self.changed(
                list,
                &format!(
                    "part {k}/{}'s lines differ, found by {what}",
                    self.cuts.len()
                )
            ));
        }
        Ok(b)
    }

    fn check(&self, list: &Path, k: usize, what: &str) -> Result<()> {
        self.lines(list, k, what).map(|_| ())
    }

    /// The whole list against the identity (read once, through): before OUT is published. Returns the hash of the
    /// whole list (the parts cover it, in order), which OUT's record keeps: a later run that finds OUT complete
    /// compares the list with it.
    fn check_all(&self, list: &Path) -> Result<u64> {
        let now = std::fs::metadata(list)
            .with_context(|| format!("cannot read {}", list.display()))?
            .len();
        if now != self.size {
            bail!(self.changed(
                list,
                &format!("its size is {now} bytes, it was {}", self.size)
            ));
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for k in 1..=self.cuts.len() {
            for &b in &self.lines(list, k, "the join's last reading")? {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        Ok(h)
    }
}

/// The bytes `a..z` of `path`.
fn read_range(path: &Path, (a, z): (u64, u64)) -> Result<Vec<u8>> {
    use std::os::unix::fs::FileExt;
    let f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut b = vec![0u8; (z - a) as usize];
    f.read_exact_at(&mut b, a)
        .with_context(|| format!("cannot read {} (bytes {a}..{z})", path.display()))?;
    Ok(b)
}

/// The lines of a file, estimated from its first MiB (exact for a file of at most a MiB).
fn estimated_lines(path: &Path) -> Result<u64> {
    use std::io::Read;
    let size = std::fs::metadata(path)
        .with_context(|| format!("cannot read {}", path.display()))?
        .len();
    let mut b = Vec::new();
    File::open(path)
        .with_context(|| format!("cannot open {}", path.display()))?
        .take(1 << 20)
        .read_to_end(&mut b)?;
    let lines = b.iter().filter(|&&c| c == b'\n').count() as u64;
    Ok(if b.is_empty() || size <= b.len() as u64 {
        lines
    } else {
        (lines as f64 * size as f64 / b.len() as f64).round() as u64
    })
}

/// The byte ranges of `parts` parts of about equal size of a file of lines: part k starts at the first line that
/// starts at or after byte k·size/parts (a line belongs to the part its first byte falls in).
fn line_cuts(path: &Path, parts: usize) -> Result<Vec<(u64, u64)>> {
    let size = std::fs::metadata(path)
        .with_context(|| format!("cannot read {}", path.display()))?
        .len();
    let mut f = BufReader::new(
        File::open(path).with_context(|| format!("cannot open {}", path.display()))?,
    );
    let mut starts = vec![0u64];
    for k in 1..parts {
        let at = size * k as u64 / parts as u64;
        // the first line start at or after `at`: just after the newline ending at or after at - 1
        let s = if at == 0 {
            0
        } else {
            f.seek(SeekFrom::Start(at - 1))?;
            let mut skip = Vec::new();
            let n = f.read_until(b'\n', &mut skip)?;
            at - 1 + n as u64
        };
        starts.push(s.max(*starts.last().expect("one")));
    }
    starts.push(size);
    Ok(starts.windows(2).map(|w| (w[0], w[1])).collect())
}

/// The pairs of a list by number (`--pairs-by-number`): two numbers a line (more columns ignored; empty lines,
/// comments and `icarus prefilter`'s header skipped); `counts`: the structures of the two databases (a number
/// outside is an error); a structure with itself (`same`) dropped; a pair of one database ordered (the smaller
/// number first), in the order of the lines.
fn numbered_pairs(
    r: impl BufRead,
    path: &Path,
    counts: (usize, usize),
    same: bool,
) -> Result<(Vec<(u32, u32)>, Dropped)> {
    let mut d = Dropped::default();
    let mut v = Vec::new();
    for line in r.lines() {
        let line = line?;
        let mut t = line.split_whitespace();
        let (Some(x), Some(y)) = (t.next(), t.next()) else {
            continue;
        };
        if x.starts_with('#') || (x == "query" && y == "target") {
            continue;
        }
        let num = |s: &str, n: usize| -> Result<u32> {
            let v: u32 = s.parse().with_context(|| {
                format!(
                    "{}: {s:?} is not a structure number (--pairs-by-number)",
                    path.display()
                )
            })?;
            anyhow::ensure!(
                (v as usize) < n,
                "{}: structure {v}, but the database has {n} (numbered from 0)",
                path.display()
            );
            Ok(v)
        };
        let (i, j) = (num(x, counts.0)?, num(y, counts.1)?);
        if same && i == j {
            d.repeated += 1;
        } else {
            v.push(if same { (i.min(j), i.max(j)) } else { (i, j) });
        }
    }
    Ok((v, d))
}

/// `pair_list` of a list file, numbered by the names of the databases' records (`Named`): the same pairs, in the
/// same order, as `pair_list` gives with the databases loaded whole.
fn pair_list_named(
    path: &Path,
    qrec: &[db::Record],
    trec: &[db::Record],
    same: bool,
    in_list_order: bool,
) -> Result<(Vec<(u32, u32)>, Dropped)> {
    let index = |set: &[db::Record]| -> HashMap<String, u32> {
        set.iter()
            .enumerate()
            .map(|(i, r)| (r.name.clone(), i as u32))
            .collect()
    };
    let qidx = index(qrec);
    let tidx_own = if same { None } else { Some(index(trec)) };
    let tidx = tidx_own.as_ref().unwrap_or(&qidx);
    pair_list_file(path, &qidx, tidx, same, in_list_order)
}

fn pair_list(
    pairs: Option<&Path>,
    qs: &[Prepared],
    ts: &[Prepared],
    same: bool,
) -> Result<(Vec<(u32, u32)>, Dropped)> {
    let index = |set: &[Prepared]| -> HashMap<String, u32> {
        set.iter()
            .enumerate()
            .map(|(i, p)| (p.s.name.clone(), i as u32))
            .collect()
    };
    let qidx = index(qs);
    let tidx_own = if same { None } else { Some(index(ts)) };
    let tidx = tidx_own.as_ref().unwrap_or(&qidx);
    match pairs {
        None if same => {
            let n = qs.len() as u32;
            Ok(sorted_once(
                (0..n)
                    .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
                    .collect(),
                Dropped::default(),
            ))
        }
        None => {
            let (n, m) = (qs.len() as u32, ts.len() as u32);
            Ok(sorted_once(
                (0..n).flat_map(|i| (0..m).map(move |j| (i, j))).collect(),
                Dropped::default(),
            ))
        }
        Some(path) => pair_list_file(path, &qidx, tidx, same, false),
    }
}

/// The pairs of a list file (two names a line; comments and `icarus prefilter`'s header skipped), numbered by the
/// names of `qidx` and `tidx` (a name as given, extensions dropped, else without its last `_…`); a structure with
/// itself (`same`) dropped; sorted, each pair once (`in_list_order`: every line, in the order of the file).
fn pair_list_file(
    path: &Path,
    qidx: &HashMap<String, u32>,
    tidx: &HashMap<String, u32>,
    same: bool,
    in_list_order: bool,
) -> Result<(Vec<(u32, u32)>, Dropped)> {
    let lookup = |m: &HashMap<String, u32>, n: &str| -> Option<u32> {
        let n = strip_name(n);
        m.get(n.as_str())
            .copied()
            .or_else(|| n.rsplit_once('_').and_then(|(x, _)| m.get(x).copied()))
    };
    let mut d = Dropped::default();
    let f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut v = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line?;
        let mut t = line.split_whitespace();
        let (Some(x), Some(y)) = (t.next(), t.next()) else {
            continue;
        };
        // comments, and the header of `icarus prefilter`'s list
        if x.starts_with('#') || (x == "query" && y == "target") {
            continue;
        }
        match (lookup(qidx, x), lookup(tidx, y)) {
            (Some(i), Some(j)) if same && i == j => d.repeated += 1,
            (Some(i), Some(j)) => v.push(if same { (i.min(j), i.max(j)) } else { (i, j) }),
            (qi, _) => {
                d.unknown += 1;
                if d.examples.len() < 3 {
                    d.examples
                        .push(if qi.is_none() { x } else { y }.to_string());
                }
            }
        }
    }
    Ok(if in_list_order {
        (v, d)
    } else {
        sorted_once(v, d)
    })
}

/// `list` sorted, each pair once (the copies counted as repeated).
fn sorted_once(mut list: Vec<(u32, u32)>, mut d: Dropped) -> (Vec<(u32, u32)>, Dropped) {
    let n = list.len();
    list.sort_unstable();
    list.dedup();
    d.repeated += n - list.len();
    (list, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rule of the records: a split search (`by_content`) never removes a record whose OUT is not there (it is the
    /// joiner's, replaced by the next holder of the join); a search in one piece whose record says complete while OUT
    /// is missing publishes its complete rows (`OUT.post` of the size recorded) instead of starting over.
    #[test]
    fn a_record_without_its_output_is_kept_or_finished() {
        let d = tempfile::tempdir().unwrap();
        let out = d.path().join("rows.tsv");
        let mut r = crate::runrec::tests::rec();
        r.status = Status::Complete;
        r.pairs_total = 2;
        r.pairs_done = 2;
        r.bytes_written = 6;
        r.save(&runrec::meta_path(&out)).unwrap();
        assert!(matches!(
            decide(&out, &r, false, true, true).unwrap(),
            Start::Fresh
        ));
        assert!(runrec::meta_path(&out).exists());
        std::fs::write(post_path(&out), b"a\nb\nc\n").unwrap();
        std::fs::write(runrec::partial_path(&out), b"a\nb\n").unwrap();
        assert!(matches!(
            decide(&out, &r, false, false, true).unwrap(),
            Start::Complete(_)
        ));
        assert_eq!(std::fs::read(&out).unwrap(), b"a\nb\nc\n");
        assert!(!runrec::partial_path(&out).exists() && !post_path(&out).exists());
    }

    /// F33: a joiner that stands aside (its claim taken over, or the work ended by another's join) removes its own
    /// join file, whatever its size.
    #[test]
    fn a_joiner_that_stands_aside_removes_its_join_file() {
        let d = tempfile::tempdir().unwrap();
        let out = d.path().join("out.tsv");
        let dir = parts::parts_dir(&out);
        parts::make_parts_dir(&dir).unwrap();
        let claim = parts::try_claim_join(&dir).unwrap().expect("the join");
        let tmp = d.path().join(format!("out.tsv.join-{}", parts::tag()));
        let mut w = std::io::BufWriter::new(File::create(&tmp).unwrap());
        w.write_all(&vec![b'x'; 300_000]).unwrap();
        let joiner = Joiner {
            total: None,
            active: Some(Joining {
                claim,
                tmp: tmp.clone(),
                w,
                next: 2,
                pairs: 0,
                rows: 0,
                bytes: 0,
                started: None,
            }),
        };
        assert!(tmp.exists());
        drop(joiner);
        assert!(!tmp.exists());
    }

    #[test]
    fn gate_log_persists_and_truncates() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("round0.gates");
        let g1 = GateLog::open(&p, 0).unwrap();
        g1.add([(3, 17, 0.6125), (3, 42, 0.4375)].into_iter())
            .unwrap();
        drop(g1);
        assert_eq!(std::fs::metadata(&p).unwrap().len(), 2 * GateLog::RECORD);
        // resuming with one pair done drops the record written after the checkpoint
        let g2 = GateLog::open(&p, 1).unwrap();
        assert_eq!(g2.into_gates(), vec![(3, 17, 0.6125)]);
        assert_eq!(std::fs::metadata(&p).unwrap().len(), GateLog::RECORD);
    }

    fn lists(l: &[(u32, &[(f32, u32)])]) -> HashMap<u32, Vec<crate::constellation::Cand>> {
        l.iter()
            .map(|&(m, c)| {
                (
                    m,
                    c.iter()
                        .map(|&(s, t)| crate::constellation::Cand::new(s, t))
                        .collect(),
                )
            })
            .collect()
    }

    /// A round's lenders: the one that brings the most new candidates first (a closer lender counting more), then
    /// the one that brings the most the first did not; a lender with nothing new is not picked and cannot lend again.
    #[test]
    fn lenders_are_picked_for_the_new_candidates_they_bring() {
        let lent = lists(&[
            (10, &[(0.9, 1), (0.8, 2), (0.7, 3), (0.6, 4)]),
            (11, &[(0.9, 1), (0.8, 2), (0.7, 3)]),
            (12, &[(0.9, 5), (0.8, 6)]),
            (13, &[(0.9, 7)]),
        ]);
        let inset: HashSet<u32> = [7].into_iter().collect();
        let pool = [
            (0.9, 11, 1.0),
            (0.6, 10, 1.0),
            (0.5, 12, 1.0),
            (0.45, 13, 1.0),
        ];
        // 10 brings four (4 x 0.78 = 3.12), 11 three (3 x 0.9175 = 2.75); once 10 is picked 11 brings nothing
        for seeds in [2, 3] {
            let (chosen, mut spent) = pick_lenders(&pool, &lent, &inset, seeds);
            assert_eq!(chosen, vec![(0.6, 10, 1.0), (0.5, 12, 1.0)], "{seeds}");
            spent.sort_unstable();
            assert_eq!(spent, vec![10, 12, 13], "{seeds}");
        }
        let (chosen, _) = pick_lenders(&pool, &lent, &inset, 1);
        assert_eq!(chosen, vec![(0.6, 10, 1.0)]);
        // a lender that nearly repeats another counts half: 10 (4 x 0.78 x 0.5 = 1.56) now comes after 11
        let half = [(0.9, 11, 1.0), (0.6, 10, 0.5)];
        assert_eq!(
            pick_lenders(&half, &lent, &inset, 1).0,
            vec![(0.9, 11, 1.0)]
        );
        // equal lenders: the first of the pool
        let lent = lists(&[(20, &[(0.5, 1)]), (21, &[(0.5, 2)])]);
        let (chosen, _) =
            pick_lenders(&[(0.5, 20, 1.0), (0.5, 21, 1.0)], &lent, &HashSet::new(), 1);
        assert_eq!(chosen, vec![(0.5, 20, 1.0)]);
        assert!(pick_lenders(&[], &lent, &HashSet::new(), 3).0.is_empty());
    }

    /// The candidates lent: ranked by the sum of their lenders' votes, those the query has aligned left out, the
    /// cap keeping the best; sure with three lenders or strong votes, else aligned first by the quick pass.
    #[test]
    fn lent_candidates_are_ranked_by_votes_and_capped() {
        let lent = lists(&[
            (10, &[(0.9, 1), (0.2, 2)]),
            (11, &[(0.5, 2), (0.5, 3)]),
            (12, &[(0.5, 2), (0.1, 4), (0.3, 7)]),
        ]);
        let inset: HashSet<u32> = [7].into_iter().collect();
        let chosen = [(0.8, 10, 1.0), (0.5, 11, 1.0), (0.5, 12, 1.0)];
        // votes: 2 = 0.0595 + 0.0625 + 0.0625 (three lenders), 1 = 0.1339, 3 = 0.0556, 4 = 0.0333
        let all = rank_lent(&chosen, &lent, &inset, None);
        assert_eq!(all, vec![(2, true), (1, false), (3, false), (4, false)]);
        assert_eq!(rank_lent(&chosen, &lent, &inset, Some(10)), all);
        assert_eq!(
            rank_lent(&chosen, &lent, &inset, Some(2)),
            all[..2].to_vec()
        );
        // two close lenders that both rank a candidate first: votes of 0.287, sure with two lenders
        let lent = lists(&[(10, &[(1.0, 5)]), (11, &[(1.0, 5), (1.0, 6)])]);
        let got = rank_lent(
            &[(0.8, 10, 1.0), (0.8, 11, 1.0)],
            &lent,
            &HashSet::new(),
            None,
        );
        assert_eq!(got, vec![(5, true), (6, false)]);
        // the second lender nearly repeats the first: its votes count half (0.215 in all), no longer sure
        let got = rank_lent(
            &[(0.8, 10, 1.0), (0.8, 11, 0.5)],
            &lent,
            &HashSet::new(),
            None,
        );
        assert_eq!(got, vec![(5, false), (6, false)]);
        // equal votes: the lower model number first
        let lent = lists(&[(10, &[(0.5, 9)]), (11, &[(0.5, 8)])]);
        let got = rank_lent(
            &[(0.5, 10, 1.0), (0.5, 11, 1.0)],
            &lent,
            &HashSet::new(),
            Some(1),
        );
        assert_eq!(got, vec![(8, false)]);
    }

    #[test]
    fn select_bridge_lenders_stratifies_bands_and_discounts_near_clones() {
        // Build 6 synthetic 80-residue token sequences: models 0, 1, 2 are identical clones in band 3,
        // while models 3, 4, 5 have distinct sequences across bands 0..2.
        let mut tok_all = Vec::new();
        let mut res_starts = vec![0u64];
        for m in 0..6u8 {
            for p in 0..80u8 {
                let aa = if m < 3 {
                    (p.wrapping_mul(7).wrapping_add(3)) & 19
                } else {
                    (p.wrapping_mul(11 + m).wrapping_add(5 * m)) & 19
                };
                tok_all.push(aa);
            }
            res_starts.push(tok_all.len() as u64);
        }
        let elig = vec![
            (0.92, 0),
            (0.91, 1),
            (0.90, 2),
            (0.46, 3),
            (0.58, 4),
            (0.70, 5),
        ];
        let tokens =
            |m: u32| &tok_all[res_starts[m as usize] as usize..res_starts[m as usize + 1] as usize];
        let sel = select_bridge_lenders(&elig, 80, &tokens, 0.4, 4);
        assert_eq!(sel.len(), 4);
        let picked_models: Vec<u32> = sel.iter().map(|&(_, m, _)| m).collect();
        // Distinct bridge bands (models 3, 4, 5) are all selected ahead of duplicate clones in band 3!
        assert!(picked_models.contains(&3));
        assert!(picked_models.contains(&4));
        assert!(picked_models.contains(&5));
        for &(_, _, mult) in &sel {
            assert!((mult - 1.0).abs() < 1e-6);
        }

        // When seeds >= elig.len(), duplicate clones get discounted vote multipliers (1, 1/2, 1/3).
        let all = select_bridge_lenders(&elig, 80, &tokens, 0.4, 10);
        assert_eq!(all.len(), 6);
        assert!((all[0].2 - 1.0).abs() < 1e-6);
        assert!((all[1].2 - 0.5).abs() < 1e-6);
        assert!((all[2].2 - (1.0 / 3.0)).abs() < 1e-6);
    }
}
