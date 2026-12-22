//! `icarus cluster`: the tree of a database (`X.icdb` -> `X.ict`), its families (`X.clusters.tsv`), and the column
//! `tree` that `icarus search` adds to its rows when the target database has a tree (see `crate::tree`).
//!
//! The build runs three steps, each resumable (files `X.ict.*`, removed at the end):
//! 1. each structure is aligned with its `CANDIDATES` best prefilter candidates (a pair once, when either structure
//!    proposes the other), and `RANDOM_PAIRS` random pairs are aligned for the floor;
//! 2. the families and their representatives; the representatives are a database of their own
//!    (`X.ict.reps.icdb`), whose prefilter gives each representative its best candidates among them;
//! 3. the pairs of representatives the tree needs and that step 1 did not align are aligned; the tree is joined.

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use clap::Parser;

use crate::cli::{Cli, ClusterArgs, Cmd, Global};
use crate::commands::search_parts::{self as parts, Taken};
use crate::families::{KeyFile, KeySorter};
use crate::tree::{self, Pair, Tree, TreeFile};
use crate::{db, human};

const WHAT: &str = "cluster";
/// The columns of the build's searches.
const COLUMNS: &str = "query,target,prob_logodds,tm_flex_q,tm_flex_t";
/// The columns the column `tree` is computed from.
pub const NEEDED_COLUMNS: [&str; 3] = ["query", "target", "prob_logodds"];
/// The seed of the random pairs of the floor.
const SEED: u64 = 20261112;

pub fn run(a: ClusterArgs, g: &Global) -> Result<()> {
    if a.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(a.threads)
            .build_global()
            .ok();
    }
    if a.from_scores.is_some() {
        return crate::commands::rerank::cluster_from_scores(a, g);
    }
    let db = db_path(&a);
    if !db::is_db(db) {
        return Err(db::not_a_db(db, "database"));
    }
    crate::interrupt::install("stopping after the current step; run the same command to go on");
    let out = tree::index_path(db);
    if a.remove_build_files {
        return remove_build_files(&out, db, g);
    }
    // the tree already there: the work is done when it is the tree of this database, built with these settings
    // (its record): said in one line, exit 0, for the leader and every helper (a late one included); --force
    // builds it again; any other tree there is an error naming why
    if out.exists() && !a.force {
        let want = made_step(db, "the tree")?;
        if crate::made::reusable(&out, &want, "--force builds it again")? && tree_done(&out, db) {
            human::status(
                g.quiet,
                WHAT,
                &format!(
                    "{} is the tree of {}, built with these settings: nothing to do",
                    out.display(),
                    db.display()
                ),
            );
            return Ok(());
        }
        anyhow::ensure!(
            !out.exists(),
            "{} is not the tree of {} as it is now (--force builds it again)",
            out.display(),
            db.display()
        );
    }
    if a.force {
        for ext in BUILD_FILES {
            let s = side(&out, ext);
            let _ = std::fs::remove_file(&s);
            let _ = std::fs::remove_file(crate::runrec::meta_path(&s));
            let _ = std::fs::remove_file(crate::runrec::partial_path(&s));
            let _ = std::fs::remove_file(side(&s, ".lock"));
            let _ = std::fs::remove_file(crate::made::path(&s));
            let _ = std::fs::remove_dir_all(side(&s, ".parts"));
        }
        let _ = std::fs::remove_dir_all(side(&out, ".families"));
        let _ = std::fs::remove_dir_all(side(&out, ".leader"));
        for ext in [".reps.icdb.verified", ".reps.icdb.verified.made"] {
            let _ = std::fs::remove_file(side(&out, ext));
        }
        let _ = std::fs::remove_dir_all(side(&out, ".reps.icdb.verify"));
        // (the tree is published once, never over another: the old one goes now, with its record)
        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_file(crate::made::path(&out));
    }
    if a.parts.is_some() {
        ensure!(
            crate::prefilter::index_path(db).exists(),
            "{} has no prefilter index: build it first (icarus index {}), not in every process",
            db.display(),
            db.display()
        );
    }
    // One process leads (the steps no part shares: the pair lists, the families, the tree), holding the claim
    // X.ict.leader/; with --parts the others take parts of the shared steps (both prefilters, both searches) and
    // wait for the leader's files in between; without, a second process waits for the first. A leader that dies (its
    // claim not renewed for `search_parts::STALE`, or its process gone on this machine) is replaced by a process that
    // waits (not one given --parts-only), which removes what the dead leader left (`remove_leftovers`) and runs the
    // leader's steps again from the files already written.
    // the records of the database against the hash its header holds, before anything of the build is reused or
    // written, by every process of the build (leader, helper or --parts-only): verified once for this state of the
    // database, by the first that claims it, the others reading its record (`dbcheck::verified`)
    crate::dbcheck::verified(db, WHAT, g.quiet)?;
    // the end of the build, for every step of it this process takes part in (its split searches and prefilters):
    // the tree written, complete and of this database; a step whose files are gone then has nothing left to do
    {
        let (t, d) = (out.clone(), db.to_path_buf());
        parts::set_outer_end(Box::new(move || tree_done(&t, &d)));
    }
    let dir = side(&out, ".leader");
    parts::make_parts_dir(&dir)?;
    if a.parts_only {
        human::status(
            g.quiet,
            WHAT,
            "--parts-only: this process takes parts of the shared steps and never leads",
        );
        return match follow(&a, g, &out, &dir, false)? {
            Follow::Done => Ok(()),
            Follow::Lead(_) => unreachable!("a process given --parts-only never claims the lead"),
        };
    }
    // the lead: claimed; held until the tree is written; or, when this process could not show it was alive and
    // another took its place, given up for the place of a helper (which may take the lead back if that one dies)
    let mut first = true;
    let mut taken: Option<parts::Claim> = None;
    loop {
        let names = parts::listing(&dir)?.unwrap_or_default();
        let got = match taken.take() {
            Some(c) => Taken::Mine(c),
            None => match parts::try_claim(&dir, "leader", &names) {
                Ok(t) => t,
                // (the leader removed its claim folder at the end: the tree is written)
                Err(e) if parts::gone_error(&e) && tree_done(&out, db) => return Ok(()),
                Err(e) => return Err(e),
            },
        };
        let claim = match got {
            Taken::Mine(c) => c,
            Taken::Held(h, pid) => {
                if first {
                    let what = if a.parts.is_some() {
                        "this process takes parts of the shared steps"
                    } else {
                        "this process waits for it (or takes its place if it dies)"
                    };
                    // (pid 0: the leader's claim is made, its owner line not written yet)
                    let who = if pid == 0 {
                        "another process".to_string()
                    } else {
                        format!("process {pid} on {h}")
                    };
                    human::status(
                        g.quiet,
                        WHAT,
                        &format!("{who} leads the build of {}: {what}", out.display()),
                    );
                }
                match help(&a, g, &out, &dir)? {
                    Follow::Done => return Ok(()),
                    Follow::Lead(c) => c,
                }
            }
        };
        first = false;
        if let Some(l) = parts::takeover_line(
            &claim,
            &format!("the lead of the build of {}", out.display()),
        ) {
            human::status(g.quiet, WHAT, &l);
        }
        remove_leftovers(&out, db)?;
        match lead(&a, g, &out, Some(&claim)) {
            Ok(()) => {
                if !claim.lost() {
                    drop(claim);
                    let _ = std::fs::remove_dir_all(&dir);
                } else {
                    // (a leader replaced while the tree was written by the other: its own half-written files)
                    remove_own_leftovers(&out, db)?;
                }
                return Ok(());
            }
            // replaced: whatever the error (a file the new leader removed), this process is a helper now
            // (or the tree written by another, complete, and the error one its end explains)
            Err(e) if claim.lost() || (parts::gone_error(&e) && tree_done(&out, db)) => {
                let line = if out.exists() {
                    format!(
                        "the tree {} was written by another process while this one could not show it was alive: \
                         nothing is left to do ({e:#})",
                        out.display()
                    )
                } else {
                    format!(
                        "the lead of the build of {}: {}; this process goes on as a helper ({e:#})",
                        out.display(),
                        claim.lost_reason()
                    )
                };
                human::status(g.quiet, WHAT, &line);
                drop(claim);
                // (its own files of a leader, left half written: removed by it, the owner, now that it is not one)
                remove_own_leftovers(&out, db)?;
                match help(&a, g, &out, &dir)? {
                    Follow::Done => return Ok(()),
                    // (taken back: the other leader died in turn)
                    Follow::Lead(c) => {
                        taken = Some(c);
                        continue;
                    }
                }
            }
            Err(e) => return Err(e),
        }
    }
}

fn db_path(a: &ClusterArgs) -> &Path {
    a.db.as_deref()
        .expect("database path required unless --from-scores")
}

/// A process that does not lead: with --parts, the parts of the shared steps (`follow`); without, a wait for the tree
/// (or for the leader's claim to go stale).
fn help(a: &ClusterArgs, g: &Global, out: &Path, dir: &Path) -> Result<Follow> {
    if a.parts.is_some() {
        return follow(a, g, out, dir, true);
    }
    Ok(match wait_for(out, out, dir, true)? {
        Wait::Ready | Wait::Ended => Follow::Done,
        Wait::Lead(c) => Follow::Lead(c),
    })
}

/// The tree written and complete: it loads, and it is the tree of `db` as it is now.
fn tree_done(out: &Path, db: &Path) -> bool {
    // (opened first: cheap when it is not there, and an NFS client checks its attributes again at an open)
    std::fs::File::open(out).is_ok()
        && TreeFile::load(out).is_ok_and(|t| t.check_db(out, db).is_ok())
}

/// What to do about a file of the build that another build (of another database, or of another state of it) left.
const BUILD_HINT: &str =
    "it belongs to another build: start this one over with `icarus cluster DB.icdb --force` (one \
     process, without --parts), or remove the X.ict.* files of that build";

/// What makes a file of the build that is not a search or a prefilter (`step`): the database, and the constants of
/// the method.
fn made_step(db: &Path, step: &str) -> Result<crate::made::Made> {
    crate::made::Made::new(
        &format!("icarus cluster: {step}"),
        &[("database", db)],
        &format!(
            "candidates {}, random pairs {}",
            tree::CANDIDATES,
            tree::RANDOM_PAIRS
        ),
    )
}

/// The files the build writes next to its tree `X.ict` (suffixes of `X.ict`), each with what a search or a prefilter
/// adds to it (its run record, partial file, lock, parts folder).
const BUILD_FILES: [&str; 12] = [
    ".candidates.tsv",
    ".pairs.tsv",
    ".aligned.tsv",
    ".reps.icdb",
    ".reps.icx",
    ".reps_candidates.tsv",
    ".rep_pairs.tsv",
    ".reps_aligned.tsv",
    ".measured",
    ".keys",
    ".all_keys",
    ".family_pairs",
];

/// The files and folders only the leader writes under a name of its own (`own_tmp`: `<name>.tmp.<process>…`, and
/// the representatives' index being built, `X.ict.reps.icx.tmp.…`), as the names they start with.
fn leader_tmp_prefixes(out: &Path, db: &Path) -> Vec<String> {
    let base = out
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let mut v: Vec<String> = [
        "",
        ".keys",
        ".all_keys",
        ".measured",
        ".family_pairs",
        ".families",
        ".neighbours",
        ".pairs.tsv",
        ".rep_pairs.tsv",
        ".reps.icdb",
        ".reps.icx",
    ]
    .iter()
    .map(|x| format!("{base}{x}.tmp."))
    .collect();
    v.push(format!(
        "{}.tmp.",
        clusters_path(db)
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
    ));
    v
}

/// The entries of `out`'s folder whose name starts with one of `prefixes`.
fn entries_starting(out: &Path, prefixes: &[String]) -> Result<Vec<PathBuf>> {
    let folder = out
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut v = Vec::new();
    for e in
        std::fs::read_dir(folder).with_context(|| format!("cannot read {}", folder.display()))?
    {
        let e = e.with_context(|| format!("cannot read {}", folder.display()))?;
        let n = e.file_name().to_string_lossy().into_owned();
        // (the prefix, then a process's name exactly: `x.ict.tmp.mine` is not a temporary of the build)
        if prefixes.iter().any(|p| {
            n.strip_prefix(p.as_str())
                .is_some_and(parts::names_a_process)
        }) {
            v.push(e.path());
        }
    }
    v.sort();
    Ok(v)
}

fn remove_entry(p: &Path) -> Result<u64> {
    let bytes = if p.is_dir() {
        dir_bytes(p)
    } else {
        std::fs::metadata(p).map_or(0, |m| m.len())
    };
    if p.is_dir() {
        std::fs::remove_dir_all(p).with_context(|| format!("cannot remove {}", p.display()))?;
    } else {
        std::fs::remove_file(p).with_context(|| format!("cannot remove {}", p.display()))?;
    }
    Ok(bytes)
}

/// What a dead (or replaced) leader left, removed by the process that takes the lead before anything else: the
/// files and folders only a leader writes under a name of its own (`leader_tmp_prefixes`). Nothing else: the files
/// of the shared steps are the claims' business (a part taken over is resumed, a dead joiner's file is removed by
/// the next joiner), and a run record being saved by another process is never matched.
/// The files only a leader writes (`leader_tmp_prefixes`) that are this process's own: removed by a leader that was
/// replaced (the new leader keeps them while their writer lives).
fn remove_own_leftovers(out: &Path, db: &Path) -> Result<()> {
    let prefixes = leader_tmp_prefixes(out, db);
    let mine = parts::tag();
    for p in entries_starting(out, &prefixes)? {
        let n = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        if prefixes.iter().any(|x| {
            n.strip_prefix(x.as_str())
                .is_some_and(|r| r.starts_with(&mine))
        }) {
            let _ = remove_entry(&p);
        }
    }
    Ok(())
}

fn remove_leftovers(out: &Path, db: &Path) -> Result<()> {
    let prefixes = leader_tmp_prefixes(out, db);
    for p in entries_starting(out, &prefixes)? {
        // (only the files of a process known to be gone: never those of the leader this one replaces, if it lives)
        let n = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        if prefixes
            .iter()
            .any(|x| n.strip_prefix(x.as_str()).is_some_and(parts::writer_gone))
        {
            let _ = remove_entry(&p);
        }
    }
    Ok(())
}

/// `--remove-build-files`: the files the build writes next to its tree (`BUILD_FILES`, with their run records,
/// partial files, locks, parts folders and the claim folder of the representatives' index; and the leader's files
/// of its own, `leader_tmp_prefixes`), removed once the tree is written; nothing else of the folder (a copy of the
/// tree, `X.ict.backup`, stays). Refused while the build's leader has not finished (its claim folder is there).
fn remove_build_files(out: &Path, db: &Path, g: &Global) -> Result<()> {
    ensure!(
        out.exists(),
        "{} is not written yet: the build's files are still needed (they let it resume)",
        out.display()
    );
    // (run once, after every process of the build has ended: a live process of the build (a claim in any of its
    // claims folders, judged as usual) and nothing is removed; the processes that ended leave files that go now)
    let folder = out
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let base = out
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let mut claims: Vec<PathBuf> = std::fs::read_dir(folder)
        .with_context(|| format!("cannot read {}", folder.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = p
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            p.is_dir()
                && n.starts_with(&format!("{base}."))
                && (n.ends_with(".parts")
                    || n.ends_with(".leader")
                    || n.ends_with(".build")
                    || n.ends_with(".verify"))
        })
        .collect();
    claims.sort();
    let live = parts::live_holders(&claims, &[], g.quiet, "--remove-build-files")?;
    ensure!(
        live.is_empty(),
        "--remove-build-files: live processes of the build of {} still work: {}. Nothing was removed: run it again \
         when they have ended",
        out.display(),
        live.join(", ")
    );
    let leader = side(out, ".leader");
    let mut known: Vec<PathBuf> = vec![leader];
    for ext in BUILD_FILES {
        let f = side(out, ext);
        known.push(f.clone());
        known.push(crate::runrec::meta_path(&f));
        known.push(crate::runrec::partial_path(&f));
        known.push(crate::runrec::lock_path(&f));
        known.push(crate::made::path(&f));
        known.push(side(&f, ".parts"));
    }
    known.push(side(&side(out, ".reps.icx"), ".build"));
    for ext in [
        ".reps.icdb.verified",
        ".reps.icdb.verified.made",
        ".reps.icdb.verify",
    ] {
        known.push(side(out, ext));
    }
    let mut prefixes = leader_tmp_prefixes(out, db);
    // (a joiner's file of the build's searches and prefilters, left by a process that died)
    for ext in BUILD_FILES {
        prefixes.push(format!(
            "{}.join-",
            side(out, ext)
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
        ));
    }
    known.extend(entries_starting(out, &prefixes)?);
    // (every file is tried, an error on one does not stop the others: what could not be removed is named at the end)
    let (mut n, mut bytes, mut failed) = (0u64, 0u64, Vec::new());
    for p in known {
        if std::fs::symlink_metadata(&p).is_ok() {
            match remove_entry(&p) {
                Ok(b) => {
                    bytes += b;
                    n += 1;
                }
                Err(e) => failed.push(format!("{e:#}")),
            }
        }
    }
    ensure!(
        failed.is_empty(),
        "--remove-build-files: removed {} files and folders of the build of {}, but not: {}",
        human::count(n),
        out.display(),
        failed.join("; ")
    );
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "removed {} files and folders of the build of {} ({})",
            human::count(n),
            out.display(),
            human::bytes(bytes)
        ),
    );
    Ok(())
}

fn dir_bytes(d: &Path) -> u64 {
    std::fs::read_dir(d).map_or(0, |rd| {
        rd.flatten()
            .map(|e| {
                let p = e.path();
                if p.is_dir() {
                    dir_bytes(&p)
                } else {
                    e.metadata().map_or(0, |m| m.len())
                }
            })
            .sum()
    })
}

/// What a process that does not lead a build split with --parts ends with.
enum Follow {
    /// The tree is written.
    Done,
    /// The leader is gone: this process holds its claim now.
    Lead(parts::Claim),
}

/// A process of `cluster --parts` that does not lead: the parts of both prefilters and both searches, the leader's
/// files awaited in between (`wait_for`). Holds what a part holds, nothing of the whole build.
fn follow(a: &ClusterArgs, g: &Global, out: &Path, dir: &Path, can_lead: bool) -> Result<Follow> {
    let db = db_path(a);
    // (the build ended: nothing to do, and no file of the build made again)
    if parts::outer_ended() {
        return Ok(Follow::Done);
    }
    // a shared step that fails once the tree is written (its files removed by --remove-build-files, or by the
    // process that finished): nothing is left to do
    // (dropped only when the end explains it: a file of the build gone, and the tree written and complete, the tree
    // of this database)
    let tree_done = || tree_done(out, db);
    let ended = |r: Result<Step>| -> Result<bool> {
        match r {
            Ok(Step::Output) => Ok(false),
            Ok(Step::Ended) => {
                human::status(
                    g.quiet,
                    WHAT,
                    &format!(
                        "the tree {} is written: nothing is left to do",
                        out.display()
                    ),
                );
                Ok(true)
            }
            Err(e) if parts::gone_error(&e) && tree_done() => {
                human::status(
                    g.quiet,
                    WHAT,
                    &format!(
                        "the tree {} is written: nothing is left to do ({e:#})",
                        out.display()
                    ),
                );
                Ok(true)
            }
            Err(e) => Err(e),
        }
    };
    let cand = side(out, ".candidates.tsv");
    if ended(prefilter(
        db,
        db,
        tree::CANDIDATES + 1,
        &cand,
        a.threads,
        a.parts,
        g,
    ))? {
        return Ok(Follow::Done);
    }
    let reps_db = side(out, ".reps.icdb");
    let l1 = side(out, ".pairs.tsv");
    let l2 = side(out, ".rep_pairs.tsv");
    match wait_for(&l1, out, dir, can_lead)? {
        Wait::Ready => {
            if ended(search(a, db, &l1, &side(out, ".aligned.tsv"), g))? {
                return Ok(Follow::Done);
            }
        }
        Wait::Ended => return Ok(Follow::Done),
        Wait::Lead(c) => return Ok(Follow::Lead(c)),
    }
    // (the leader builds the representatives' index before their prefilter: no process builds it twice)
    match wait_for(&crate::prefilter::index_path(&reps_db), out, dir, can_lead)? {
        Wait::Ready => {
            if ended(prefilter(
                &reps_db,
                &reps_db,
                tree::CANDIDATES + 1,
                &side(out, ".reps_candidates.tsv"),
                a.threads,
                a.parts,
                g,
            ))? {
                return Ok(Follow::Done);
            }
        }
        Wait::Ended => return Ok(Follow::Done),
        Wait::Lead(c) => return Ok(Follow::Lead(c)),
    }
    match wait_for(&l2, out, dir, can_lead)? {
        // (an empty list: no pair of representatives to align)
        Wait::Ready if std::fs::metadata(&l2).is_ok_and(|m| m.len() > 0) => {
            if ended(search(a, db, &l2, &side(out, ".reps_aligned.tsv"), g))? {
                return Ok(Follow::Done);
            }
        }
        Wait::Ready => {}
        Wait::Ended => return Ok(Follow::Done),
        Wait::Lead(c) => return Ok(Follow::Lead(c)),
    }
    match wait_for(out, out, dir, can_lead)? {
        Wait::Ready | Wait::Ended => Ok(Follow::Done),
        Wait::Lead(c) => Ok(Follow::Lead(c)),
    }
}

/// What a shared step of the build (a split prefilter or search) gives its caller: its output is there, to be read;
/// or the build has ended (the tree written, complete and of this database) and nothing is left to do. A step's
/// output is read only after `Output`; on `Ended` the process leaves (exit 0): no check of a step's output can be
/// reached once the build has ended and its files are removed.
#[must_use]
#[derive(Debug)]
enum Step {
    Output,
    Ended,
}

/// `step!(expr)`: the output of a step, or (the build ended) return from the leader's function, nothing left to do.
macro_rules! step {
    ($e:expr) => {
        match $e? {
            Step::Output => {}
            Step::Ended => return Ok(()),
        }
    };
}

/// What `wait_for` found: the file waited for (`Ready`), the build ended (`Ended`: the tree written), or the lead
/// to take (`Lead`).
enum Wait {
    Ready,
    Ended,
    Lead(parts::Claim),
}

/// Wait until `file` is there (the leader writes each of its files under a name of its own and renames it), the
/// tree `out` is written, or (`can_lead`) the leader is gone (its claim stale: this process takes it).
fn wait_for(file: &Path, out: &Path, dir: &Path, can_lead: bool) -> Result<Wait> {
    let poll = std::time::Duration::from_secs(2);
    loop {
        ensure!(
            !crate::interrupt::requested(),
            "interrupted while waiting for {}; run the same command to go on",
            file.display()
        );
        // (opening the folders makes an NFS client look again at what other machines wrote there)
        for f in [file, out] {
            if let Some(d) = f.parent().filter(|d| !d.as_os_str().is_empty()) {
                let _ = File::open(d);
            }
        }
        // (the end of the build first: the tree written, complete and of this database, looked at directly)
        if parts::outer_ended() {
            return Ok(Wait::Ended);
        }
        if file.exists() {
            return Ok(Wait::Ready);
        }
        if let Some(names) = parts::listing(dir)?.filter(|_| can_lead) {
            let got = match parts::try_claim(dir, "leader", &names) {
                Ok(t) => t,
                Err(e) if parts::gone_error(&e) && parts::outer_ended() => return Ok(Wait::Ended),
                Err(e) => return Err(e),
            };
            if let Taken::Mine(c) = got {
                return Ok(Wait::Lead(c));
            }
        }
        std::thread::sleep(poll);
    }
}

/// The whole build, in this process (`cluster` without --parts), or as the leader of a build split with --parts.
fn lead(a: &ClusterArgs, g: &Global, out: &Path, claim: Option<&parts::Claim>) -> Result<()> {
    let db = db_path(a);
    let out = out.to_path_buf();
    // (before each step that writes a file of the build: a leader that was replaced stops there; `run` makes it a
    // helper)
    let still = |what: &str| -> Result<()> {
        ensure!(
            !claim.is_some_and(|c| c.lost()),
            "the lead was taken over before {what}"
        );
        Ok(())
    };
    let t0 = std::time::Instant::now();
    let names: Vec<String> = db::index_db(db)?.into_iter().map(|r| r.name).collect();
    let n = names.len();
    ensure!(
        n >= 2,
        "{}: a tree needs two structures at least",
        db.display()
    );
    let mut at: HashMap<&str, u32> = HashMap::with_capacity(n);
    for (i, x) in names.iter().enumerate() {
        ensure!(
            at.insert(x.as_str(), i as u32).is_none(),
            "{}: the name {x} twice",
            db.display()
        );
    }

    // 1. candidates and random pairs
    let cand = side(&out, ".candidates.tsv");
    step!(prefilter(
        db,
        db,
        tree::CANDIDATES + 1,
        &cand,
        a.threads,
        a.parts,
        g,
    ));
    // the candidate pairs, sorted and each once, and with the random pairs the pairs aligned in step 1: files of
    // keys (a sort in pieces of `KEYS_AT_ONCE`), never every pair in memory
    let random = random_pairs(n, tree::RANDOM_PAIRS);
    let mut random_sorted = random.clone();
    random_sorted.sort_unstable();
    let keys_file = sorted_candidates(&cand, &at, &side(&out, ".keys"), KEYS_AT_ONCE)?;
    let random_set: std::collections::HashSet<u64> = random.iter().copied().collect();
    let mut random_only = random_set.clone();
    keys_file.scan(|k| {
        random_only.remove(&k);
        Ok(())
    })?;
    let all_file = KeyFile::merge(&keys_file, &random_sorted, &side(&out, ".all_keys"))?;
    let l1 = side(&out, ".pairs.tsv");
    let s1 = side(&out, ".aligned.tsv");
    // the pairs listed (and aligned, and cut into --parts) in an order where the structures they join are near, so
    // that a part names few structures; the rows are the same, in that order (a list of database numbers)
    let near = locality(
        n,
        &keys_file,
        &own_tmp(&side(&out, ".neighbours")),
        KEYS_AT_ONCE,
    )?;
    let made_l1 = made_step(db, "the first pair list")?;
    if !crate::made::reusable(&l1, &made_l1, BUILD_HINT)? {
        still("the first pair list")?;
        write_in_order(
            &l1,
            &near,
            KEYS_AT_ONCE,
            &mut |f| all_file.scan(f),
            &still,
            &made_l1,
        )?;
    }
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "1/3 {} pairs: each of the {} structures with its {} best prefilter candidates, and {} random pairs ({}, \
             resumable)",
            human::count(keys_file.count),
            human::count(n as u64),
            tree::CANDIDATES,
            human::count(random.len() as u64),
            s1.display()
        ),
    );
    step!(search(a, db, &l1, &s1, g));
    // the measured pairs (the candidate pairs with a log-odds) to a file of their own, in order; the rows of the
    // random pairs kept for the floor (a random pair that is no candidate is not a measured pair)
    let measured_path = side(&out, ".measured");
    still("the measured pairs")?;
    let (pf, random_rows) = measured_pairs(&s1, &at, &random_set, &random_only, &measured_path)?;
    let floor = {
        let mut r: Vec<f64> = random
            .iter()
            .filter_map(|k| random_rows.get(k).copied())
            .collect();
        ensure!(
            !r.is_empty(),
            "{}: none of the random pairs has a log-odds",
            s1.display()
        );
        median(&mut r)
    };

    // 2. families (component by component), representatives, the representatives' own candidates
    let (fam, cst) = crate::families::families(
        n,
        &pf,
        floor,
        // unique per-process scratch folder for component-by-component family clustering
        &own_tmp(&side(&out, ".families")),
        crate::families::GROUP_PAIRS,
    )?;
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "families from {} measured pairs, component by component: {} components of two structures or more \
             (the largest: {} structures, {} pairs), held in {} group{} of at most {} pairs",
            human::count(pf.pairs),
            human::count(cst.components as u64),
            human::count(cst.largest_structures as u64),
            human::count(cst.largest_pairs as u64),
            cst.groups,
            human::plural(cst.groups),
            human::count(cst.most_pairs_held as u64)
        ),
    );
    let mut reps: Vec<u32> = fam.rep.values().copied().collect();
    reps.sort_unstable();
    let reps_db = side(&out, ".reps.icdb");
    still("the representatives' database")?;
    let made_reps = made_step(db, "the representatives' database")?;
    if !crate::made::reusable(&reps_db, &made_reps, BUILD_HINT)? {
        let keep: std::collections::HashSet<&str> =
            reps.iter().map(|&r| names[r as usize].as_str()).collect();
        let min_plddt = match db::header(db)?.masking {
            db::Masking::MinPlddt(v) => Some(v),
            _ => None,
        };
        let tmp = own_tmp(&reps_db);
        copy_records(db, |x| keep.contains(x), &tmp, min_plddt)?;
        still("publishing the representatives' database")?;
        crate::made::publish(&tmp, &reps_db, &made_reps, false)?;
    }
    // (built here, by this process alone: with --parts the others wait for it before the representatives'
    // prefilter)
    still("the representatives' index")?;
    crate::commands::prefilter::ensure_index(&reps_db, WHAT, g.quiet, false)?;
    let rc = side(&out, ".reps_candidates.tsv");
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "2/3 {} families ({} of one, the largest of {}); the {} best candidates of each representative among \
             the representatives",
            human::count(fam.roots.len() as u64),
            human::count(fam.roots.iter().filter(|&&r| (r as usize) < n).count() as u64),
            human::count(largest(&fam.of) as u64),
            tree::CANDIDATES
        ),
    );
    step!(prefilter(
        &reps_db,
        &reps_db,
        tree::CANDIDATES + 1,
        &rc,
        a.threads,
        a.parts,
        g,
    ));

    // 3. the pairs of representatives to align, then the tree (`crate::upper`): the pairs of families sorted in a
    // file, from the measured pairs and the representatives' candidates
    still("the pairs of families")?;
    let up = crate::upper::Upper::prepare(
        &fam,
        &pf,
        &mut |f| each_candidate(&rc, &at, f),
        &side(&out, ".family_pairs"),
        KEYS_AT_ONCE,
    )?;
    // (a pair step 1 aligned already, a random pair or one without a log-odds, is not aligned again: the pairs of
    // step 1 that are not measured pairs)
    let unmeasured = unmeasured_pairs(&all_file, &pf)?;
    let l2 = side(&out, ".rep_pairs.tsv");
    let s2 = side(&out, ".reps_aligned.tsv");
    let mut n_ask = 0u64;
    let made_l2 = made_step(db, "the pairs of representatives")?;
    if crate::made::reusable(&l2, &made_l2, BUILD_HINT)? {
        up.to_align(&fam, |x, y| {
            if unmeasured.binary_search(&key(x, y)).is_err() {
                n_ask += 1;
            }
            Ok(())
        })?;
    } else {
        still("the pairs of representatives")?;
        write_in_order(
            &l2,
            &near,
            KEYS_AT_ONCE,
            &mut |f| {
                up.to_align(&fam, |x, y| {
                    let k = key(x, y);
                    if unmeasured.binary_search(&k).is_err() {
                        n_ask += 1;
                        f(k)?;
                    }
                    Ok(())
                })
                .map(|_| ())
            },
            &still,
            &made_l2,
        )?;
    }
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "3/3 {} pairs of representatives ({}, resumable)",
            human::count(n_ask),
            s2.display()
        ),
    );
    let more: Vec<(u64, f64)> = if n_ask == 0 {
        Vec::new()
    } else {
        step!(search(a, db, &l2, &s2, g));
        sorted_rows(&s2, &at)?
    };
    let (merges, st, missing) = up.build(floor, &fam, pf.pairs as usize, &mut |x, y| {
        let k = key(x, y);
        more.binary_search_by_key(&k, |e| e.0)
            .ok()
            .map(|i| more[i].1)
            .or_else(|| random_rows.get(&k).copied())
    })?;
    drop(more);
    if missing > 0 {
        human::warn(
            g.quiet,
            &format!("{missing} pairs of representatives have no log-odds: counted as the floor ({floor:.3})"),
        );
    }
    let mut representative = vec![0u32; n];
    for (i, f) in fam.of.iter().enumerate() {
        representative[i] = fam.rep[f];
    }
    let n_aligned = all_file.count as usize + n_ask as usize;
    let id = crate::prefilter::DbId::of(db)?;
    let tf = TreeFile {
        format: tree::FORMAT.to_string(),
        names,
        merges,
        floor,
        representative,
        built_from: format!(
            "icarus {} cluster {} ({} structures): {} alignments ({:.1} a structure), floor {:.3}, {} families",
            env!("CARGO_PKG_VERSION"),
            db.display(),
            n,
            n_aligned,
            n_aligned as f64 / n as f64,
            floor,
            st.families
        ),
        db_size: id.size,
        db_count: id.count,
        db_hash: id.content_hash,
    };
    // the families first, then the tree, published once: the tree written is the end of the build, never written
    // again (a leader that was replaced, or one that resumes after the build ended, stops here)
    still("the tree")?;
    if out.exists() {
        return Ok(());
    }
    let clusters = clusters_path(db);
    {
        let tmp = own_tmp(&clusters);
        let mut w = BufWriter::new(parts::create_file(&tmp)?);
        writeln!(w, "representative\tmember")?;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (tf.representative[i], i));
        for i in order {
            writeln!(
                w,
                "{}\t{}",
                tf.names[tf.representative[i] as usize], tf.names[i]
            )?;
        }
        w.flush()?;
        drop(w);
        still("publishing the families")?;
        let mine = {
            let len = std::fs::metadata(&tmp)?.len();
            let h = crate::runrec::fnv64(File::open(&tmp)?)?;
            crate::retry::same_content(len, h)
        };
        crate::retry::rename(
            &format!("publishing {}", clusters.display()),
            &tmp,
            &clusters,
            &mine,
        )
        .with_context(|| format!("cannot write {}", clusters.display()))?;
    }
    let tmp = own_tmp(&out);
    tf.save(&tmp)?;
    still("publishing the tree")?;
    // (with its record: the database and the settings it was built with, which a later run compares)
    if !crate::made::publish_hashed(&tmp, &out, &made_step(db, "the tree")?, true)? {
        return Ok(());
    }
    if !a.keep_files && a.parts.is_none() {
        for f in [
            &cand,
            &l1,
            &s1,
            &rc,
            &l2,
            &s2,
            &reps_db,
            &measured_path,
            &keys_file.path,
            &all_file.path,
            &side(&out, ".family_pairs"),
        ] {
            let _ = std::fs::remove_file(f);
            let _ = std::fs::remove_file(crate::runrec::meta_path(f));
            let _ = std::fs::remove_file(side(f, ".lock"));
            let _ = std::fs::remove_file(crate::made::path(f));
        }
        let _ = std::fs::remove_file(crate::prefilter::index_path(&reps_db));
        for ext in [".verified", ".verified.made"] {
            let _ = std::fs::remove_file(side(&reps_db, ext));
        }
    }
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "tree of {} structures in {} families, from {} alignments ({:.0} a structure) in {} -> {} and {}",
            human::count(n as u64),
            human::count(st.families as u64),
            human::count(n_aligned as u64),
            n_aligned as f64 / n as f64,
            human::duration(t0.elapsed().as_secs_f64()),
            out.display(),
            clusters.display()
        ),
    );
    Ok(())
}

/// The families as a table next to the database: `X.icdb` -> `X.clusters.tsv`.
pub fn clusters_path(db: &Path) -> PathBuf {
    let base = if db
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("icdb"))
    {
        db.with_extension("")
    } else {
        db.to_path_buf()
    };
    let mut s = base.into_os_string();
    s.push(".clusters.tsv");
    PathBuf::from(s)
}

fn side(p: &Path, ext: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(ext);
    PathBuf::from(s)
}

/// A temporary name of this process next to `p` (renamed into place when complete).
fn own_tmp(p: &Path) -> PathBuf {
    crate::commands::search_parts::remove_dead_temporaries_of(p);
    side(p, &format!(".tmp.{}", crate::commands::search_parts::tag()))
}

/// An unordered pair as one key (the smaller index in the high half).
fn key(u: u32, v: u32) -> u64 {
    let (a, b) = if u < v { (u, v) } else { (v, u) };
    ((a as u64) << 32) | b as u64
}

/// A numbering of the `n` structures in which those the pairs `keys` join are near: the order a breadth-first walk
/// along the pairs meets them (each connected part in turn, from its lowest-numbered structure not met yet; the
/// neighbours of a structure in increasing number). Measured on the pairs of the Swiss-Prot tree:
/// a run of 100,000 pairs in this order names 29,768 structures on average, against 72,166 in raw database order.
/// The neighbour lists are never held: each pair is written in both directions, (a, b) and (b, a), to a file sorted
/// in pieces of `at_once` keys (`path`), so that the neighbours of a structure lie together in increasing order; the walk reads
/// the neighbours of each structure from there when it meets it (16 bytes a pair on disk, removed after). Held: 16
/// bytes a structure (where its neighbours start; its place; the walk's queue) and the sort's `at_once` keys.
pub fn locality(n: usize, keys: &KeyFile, path: &Path, at_once: usize) -> Result<Vec<u32>> {
    use std::os::unix::fs::FileExt;
    let mut start = vec![0u64; n + 1];
    let both = {
        let mut s = KeySorter::new(path, at_once);
        keys.scan(|k| {
            let (a, b) = (k >> 32, k & 0xffff_ffff);
            start[a as usize + 1] += 1;
            start[b as usize + 1] += 1;
            s.push(k)?;
            s.push((b << 32) | a)
        })?;
        s.finish()?
    };
    for v in 0..n {
        start[v + 1] += start[v];
    }
    ensure!(
        both.count == start[n],
        "{}: {} keys, {} expected",
        both.path.display(),
        both.count,
        start[n]
    );
    let f =
        File::open(&both.path).with_context(|| format!("cannot open {}", both.path.display()))?;
    let mut buf: Vec<u8> = Vec::new();
    let mut new = vec![u32::MAX; n];
    let mut next = 0u32;
    let mut queue = std::collections::VecDeque::new();
    for s in 0..n {
        if new[s] != u32::MAX {
            continue;
        }
        new[s] = next;
        next += 1;
        queue.push_back(s as u32);
        while let Some(x) = queue.pop_front() {
            let (a, z) = (start[x as usize], start[x as usize + 1]);
            buf.resize(8 * (z - a) as usize, 0);
            f.read_exact_at(&mut buf, 8 * a)
                .with_context(|| format!("cannot read {}", both.path.display()))?;
            for &c in buf.as_chunks::<8>().0 {
                let k = u64::from_le_bytes(c);
                debug_assert_eq!(k >> 32, u64::from(x));
                let y = (k & 0xffff_ffff) as usize;
                if new[y] == u32::MAX {
                    new[y] = next;
                    next += 1;
                    queue.push_back(y as u32);
                }
            }
        }
    }
    drop(f);
    let _ = std::fs::remove_file(&both.path);
    Ok(new)
}

/// A list of pairs by number (`search --pairs-by-number`: the two database numbers of each pair, the smaller first),
/// the pairs given as keys (the smaller number in the high half, each once) to `pairs`, written to `path` in the order
/// of `near`: by the place of the smaller structure, then of the other (sorted in pieces of `at_once` keys).
fn write_in_order(
    path: &Path,
    near: &[u32],
    at_once: usize,
    pairs: &mut dyn FnMut(&mut dyn FnMut(u64) -> Result<()>) -> Result<()>,
    still: &dyn Fn(&str) -> Result<()>,
    made: &crate::made::Made,
) -> Result<()> {
    let sorted = {
        // (a file of this process: the processes of a build split with --parts may write the same list)
        let mut s = KeySorter::new(&side(&own_tmp(path), ".order"), at_once);
        pairs(&mut |k| {
            s.push(
                ((near[(k >> 32) as usize] as u64) << 32) | near[(k & 0xffff_ffff) as usize] as u64,
            )
        })?;
        s.finish()?
    };
    let mut back = vec![0u32; near.len()];
    for (x, &p) in near.iter().enumerate() {
        back[p as usize] = x as u32;
    }
    let tmp = own_tmp(path);
    {
        let mut w = BufWriter::new(parts::create_file(&tmp)?);
        sorted.scan(|m| {
            let (a, b) = (back[(m >> 32) as usize], back[(m & 0xffff_ffff) as usize]);
            writeln!(w, "{}\t{}", a, b)?;
            Ok(())
        })?;
        w.flush()?;
    }
    let _ = std::fs::remove_file(&sorted.path);
    // (the last check of ownership, just before publishing)
    still(&format!("publishing {}", path.display()))?;
    crate::made::publish(&tmp, path, made, false).map(|_| ())
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        (v[m - 1] + v[m]) / 2.0
    }
}

fn largest(of: &[u32]) -> usize {
    let mut c: HashMap<u32, usize> = HashMap::new();
    for &f in of {
        *c.entry(f).or_default() += 1;
    }
    c.into_values().max().unwrap_or(0)
}

/// `k` distinct random pairs of `n` structures (SplitMix64 from `SEED`; fixed for a given `n`), as pair keys.
pub fn random_pairs(n: usize, k: usize) -> Vec<u64> {
    let mut x = SEED;
    let mut next = || {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let want = k.min(n * (n - 1) / 2);
    let mut seen = std::collections::HashSet::with_capacity(want);
    let mut out = Vec::with_capacity(want);
    while out.len() < want {
        let (u, v) = ((next() % n as u64) as u32, (next() % n as u64) as u32);
        if u != v && seen.insert(key(u, v)) {
            out.push(key(u, v));
        }
    }
    out
}

/// `icarus prefilter QUERY TARGET -n hits -o out`, unless `out` exists. With `parts` (`cluster --parts`): `prefilter
/// --parts`, the queries shared with the other processes of the build (the join writes `out` whole).
#[allow(clippy::too_many_arguments)]
fn prefilter(
    q: &Path,
    t: &Path,
    hits: usize,
    out: &Path,
    threads: usize,
    parts: Option<usize>,
    g: &Global,
) -> Result<Step> {
    // (an `out` already there is taken as done only with the record of this very work: `prefilter` checks it, and
    // writes `out` with its record, under a name of its own then renamed, or by the join of the parts)
    let tmp = out.to_path_buf();
    let mut args: Vec<OsString> = vec!["icarus".into()];
    if g.quiet {
        args.push("-q".into());
    }
    for x in [
        OsString::from("prefilter"),
        q.into(),
        t.into(),
        "-n".into(),
        hits.to_string().into(),
        "-o".into(),
        tmp.clone().into_os_string(),
        "-t".into(),
        threads.to_string().into(),
    ] {
        args.push(x);
    }
    if let Some(n) = parts {
        args.push("--parts".into());
        args.push(n.to_string().into());
    }
    match Cli::try_parse_from(args)?.cmd {
        Cmd::Prefilter(pa) => {
            // (said in the build's words first)
            if crate::made::reusable(out, &crate::commands::prefilter::made_of(&pa)?, BUILD_HINT)? {
                // (the end of the step finished too: what a joiner stopped after publishing left)
                let dir = parts::parts_dir(out);
                if dir.exists() {
                    parts::leave(&dir);
                }
                return Ok(Step::Output);
            }
            crate::commands::prefilter::run(pa, g)?
        }
        _ => unreachable!("the command built above is a prefilter"),
    }
    step_outcome(
        out,
        &|| out.exists(),
        "the candidates of every part are not joined yet",
    )
}

/// After a step ran: its output there (`Output`), or the build ended meanwhile (`Ended`: the tree written, whatever
/// is left of the step's files); otherwise an error saying what is missing.
fn step_outcome(out: &Path, there: &dyn Fn() -> bool, missing: &str) -> Result<Step> {
    if there() {
        return Ok(Step::Output);
    }
    if parts::outer_ended() {
        return Ok(Step::Ended);
    }
    bail!("{}: {missing}", out.display())
}

/// `icarus search DB DB --pairs list -o out` with the build's columns.
fn search(a: &ClusterArgs, db: &Path, list: &Path, out: &Path, g: &Global) -> Result<Step> {
    let mut args: Vec<OsString> = vec!["icarus".into()];
    if g.quiet {
        args.push("-q".into());
    }
    for x in [
        OsString::from("search"),
        db.into(),
        db.into(),
        "--pairs-by-number".into(),
        "--pairs".into(),
        list.into(),
        "-o".into(),
        out.into(),
        "--columns".into(),
        COLUMNS.into(),
        "--no-tree".into(),
        "--sort".into(),
        "list".into(),
        "--top".into(),
        "0".into(),
        "-t".into(),
        a.threads.to_string().into(),
    ] {
        args.push(x);
    }
    if let Some(p) = a.parts {
        args.push("--parts".into());
        args.push(p.to_string().into());
    }
    match Cli::try_parse_from(args)?.cmd {
        // (a search's output of another run is refused by the search, in a search's words: --force there is the
        // build's --force, of one process)
        Cmd::Search(sa) => crate::commands::search::run(sa, g).map_err(|e| {
            if format!("{e:#}").contains("--force") {
                e.context(format!(
                    "{} is a file of the build of the tree; {BUILD_HINT}",
                    out.display()
                ))
            } else {
                e
            }
        })?,
        _ => unreachable!("the command built above is a search"),
    }
    step_outcome(
        out,
        &|| parts::complete_record(out).is_ok_and(|r| r.is_some()),
        "the rows of every part are not joined yet",
    )
}

/// A database of the records of `db` whose name `keep` accepts, in their order, copied as they are (the database
/// `db::write_db` writes of the same structures), read from the disk as it goes.
pub(crate) fn copy_records(
    db: &Path,
    keep: impl Fn(&str) -> bool,
    out: &Path,
    min_plddt: Option<f32>,
) -> Result<()> {
    use std::os::unix::fs::FileExt;
    let (mut starts, mut kept) = (Vec::new(), Vec::new());
    let end = db::scan_light(db, 4096, |batch| {
        for l in batch {
            starts.push(l.offset);
            kept.push(keep(&l.name));
        }
        Ok(())
    })?;
    let f = File::open(db).with_context(|| format!("cannot open {}", db.display()))?;
    let mut w = db::DbWriter::create(out, min_plddt)?;
    let mut buf = Vec::new();
    for i in (0..starts.len()).filter(|&i| kept[i]) {
        let e = starts.get(i + 1).copied().unwrap_or(end);
        buf.resize((e - starts[i]) as usize, 0);
        f.read_exact_at(&mut buf, starts[i])
            .with_context(|| format!("truncated database {}", db.display()))?;
        w.push_bytes(&buf)?;
    }
    w.finish()?;
    Ok(())
}

/// Keys of pairs held in memory at once while pairs are sorted (8 bytes each: 512 MiB).
const KEYS_AT_ONCE: usize = 64 << 20;

/// The pairs of a prefilter output (as `read_candidates` reads them), sorted and each once, in a key file at `path`:
/// sorted in pieces of `at_once` keys written next to it, then merged.
fn sorted_candidates(
    cand: &Path,
    at: &HashMap<&str, u32>,
    path: &Path,
    at_once: usize,
) -> Result<KeyFile> {
    let mut s = KeySorter::new(path, at_once);
    each_candidate(cand, at, |k| s.push(k))?;
    s.finish()
}

/// Each pair of a prefilter output (query, target, ...; a header), both named in the database, as its key; a
/// structure with itself left out.
fn each_candidate(
    path: &Path,
    at: &HashMap<&str, u32>,
    mut f: impl FnMut(u64) -> Result<()>,
) -> Result<()> {
    let rd = BufReader::with_capacity(
        1 << 20,
        File::open(path).with_context(|| format!("cannot open {}", path.display()))?,
    );
    for (k, l) in rd.lines().enumerate() {
        let l = l?;
        if k == 0 {
            continue;
        }
        let mut x = l.split('\t');
        let (q, t) = (x.next().unwrap_or(""), x.next().unwrap_or(""));
        if q == t || q.is_empty() {
            continue;
        }
        let (Some(&u), Some(&v)) = (at.get(q), at.get(t)) else {
            bail!("{}: {q} or {t} is not in the database", path.display());
        };
        f(key(u, v))?;
    }
    Ok(())
}

/// The pairs of a prefilter output (query, target, ...; a header), both named in the database, each unordered pair
/// once, a structure never with itself.
fn read_candidates(
    path: &Path,
    qat: &HashMap<&str, u32>,
    tat: &HashMap<&str, u32>,
) -> Result<Vec<u64>> {
    let mut out = Vec::new();
    let rd = BufReader::new(
        File::open(path).with_context(|| format!("cannot open {}", path.display()))?,
    );
    for (k, l) in rd.lines().enumerate() {
        let l = l?;
        if k == 0 {
            continue;
        }
        let mut f = l.split('\t');
        let (q, t) = (f.next().unwrap_or(""), f.next().unwrap_or(""));
        if q == t || q.is_empty() {
            continue;
        }
        let (Some(&u), Some(&v)) = (qat.get(q), tat.get(t)) else {
            bail!("{}: {q} or {t} is not in the database", path.display());
        };
        out.push(key(u, v));
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// The measured pairs of step 1 from its rows (read as `read_rows` reads them), written in increasing order to `path`
/// (a row of a random pair that is no candidate pair is left out), and the log-odds of the random pairs. The rows
/// come in the order of the pair list, each pair once; they are sorted in pieces of `RECORDS_AT_ONCE` pairs.
fn measured_pairs(
    rows: &Path,
    at: &HashMap<&str, u32>,
    random: &std::collections::HashSet<u64>,
    random_only: &std::collections::HashSet<u64>,
    path: &Path,
) -> Result<(crate::families::PairFile, HashMap<u64, f64>)> {
    let tmp = own_tmp(path);
    let mut sorter = crate::families::PairSorter::new(&tmp, RECORDS_AT_ONCE);
    let mut rand = HashMap::new();
    each_row(rows, at, |k, s, d| {
        if random.contains(&k) {
            rand.insert(k, s);
        }
        if !random_only.contains(&k) {
            sorter.push(&Pair {
                a: (k >> 32) as u32,
                b: (k & 0xffff_ffff) as u32,
                s,
                described: d,
            })?;
        }
        Ok(())
    })?;
    let mut pf = sorter
        .finish()
        .with_context(|| format!("{}", rows.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("cannot write {}", path.display()))?;
    pf.path = path.to_path_buf();
    Ok((pf, rand))
}

/// Measured pairs held in memory at once while they are sorted (24 bytes each: 384 MiB).
const RECORDS_AT_ONCE: usize = 16 << 20;

/// The pairs of `all` (the pairs step 1 aligned) that are not measured pairs (`pf`): the random pairs that are no
/// candidate pair, and the pairs without a log-odds; both files in increasing order.
fn unmeasured_pairs(all: &KeyFile, pf: &crate::families::PairFile) -> Result<Vec<u64>> {
    let mut m = pf.keys()?;
    let mut cur = m.next_key()?;
    let mut out = Vec::new();
    all.scan(|k| {
        while cur.is_some_and(|c| c < k) {
            cur = m.next_key()?;
        }
        if cur != Some(k) {
            out.push(k);
        }
        Ok(())
    })?;
    Ok(out)
}

/// The log-odds of the build's search rows (as `read_rows` reads them), sorted by pair, each pair once (the last
/// row of a pair, as `read_rows` keeps it).
fn sorted_rows(path: &Path, at: &HashMap<&str, u32>) -> Result<Vec<(u64, f64)>> {
    let mut v: Vec<(u64, f64)> = Vec::new();
    let mut sorted = true;
    each_row(path, at, |k, s, _| {
        if v.last().is_some_and(|l| l.0 >= k) {
            sorted = false;
        }
        v.push((k, s));
        Ok(())
    })?;
    if !sorted {
        // (a stable sort keeps the rows of a pair in the file's order: the last one is kept)
        v.sort_by_key(|e| e.0);
        let mut out: Vec<(u64, f64)> = Vec::with_capacity(v.len());
        for e in v {
            match out.last_mut() {
                Some(l) if l.0 == e.0 => *l = e,
                _ => out.push(e),
            }
        }
        v = out;
    }
    v.shrink_to_fit();
    Ok(v)
}

/// The build's search rows: (log-odds, the smaller of the two flexible TM-scores) of each pair with a log-odds.
fn read_rows(path: &Path, at: &HashMap<&str, u32>) -> Result<HashMap<u64, (f64, f64)>> {
    let mut out = HashMap::new();
    each_row(path, at, |k, s, d| {
        out.insert(k, (s, d));
        Ok(())
    })?;
    Ok(out)
}

/// Each row of the build's search rows with a log-odds, in the file's order: (pair key, log-odds, the smaller of the
/// two flexible TM-scores).
fn each_row(
    path: &Path,
    at: &HashMap<&str, u32>,
    mut f: impl FnMut(u64, f64, f64) -> Result<()>,
) -> Result<()> {
    let mut rd = BufReader::new(
        File::open(path).with_context(|| format!("cannot open {}", path.display()))?,
    );
    let mut head = String::new();
    rd.read_line(&mut head)?;
    let cols: Vec<&str> = head.trim_end().split('\t').collect();
    let col = |c: &str| {
        cols.iter()
            .position(|x| *x == c)
            .with_context(|| format!("{}: no column {c}", path.display()))
    };
    let (iq, it, il, ifq, ift) = (
        col("query")?,
        col("target")?,
        col("prob_logodds")?,
        col("tm_flex_q")?,
        col("tm_flex_t")?,
    );
    for l in rd.lines() {
        let l = l?;
        let f_: Vec<&str> = l.split('\t').collect();
        if f_.len() <= iq.max(it).max(il).max(ifq).max(ift) {
            continue;
        }
        let (Some(&u), Some(&v)) = (at.get(f_[iq]), at.get(f_[it])) else {
            continue;
        };
        let Ok(s) = f_[il].parse::<f64>() else {
            continue;
        };
        if !s.is_finite() || u == v {
            continue;
        }
        let d = f_[ifq]
            .parse::<f64>()
            .unwrap_or(0.0)
            .min(f_[ift].parse::<f64>().unwrap_or(0.0));
        f(key(u, v), s, d)?;
    }
    Ok(())
}

/// The column `tree` added to a complete search output (TSV with query, target, prob_logodds; each query's rows
/// together), from the database's tree: the file is rewritten with the column last. In a search of the database
/// against itself (`same`) a query is read in the tree; any other query is placed from its own rows.
pub fn add_tree_column(
    out: &Path,
    tree_path: &Path,
    db: &Path,
    same: bool,
    quiet: bool,
) -> Result<()> {
    let tf = TreeFile::load(tree_path)?;
    tf.check_db(tree_path, db)?;
    let t = Tree::new(tf.names.len(), &tf.merges, tf.floor);
    let at: HashMap<&str, u32> = tf
        .names
        .iter()
        .enumerate()
        .map(|(i, x)| (x.as_str(), i as u32))
        .collect();
    let mut rd =
        BufReader::new(File::open(out).with_context(|| format!("cannot open {}", out.display()))?);
    let mut head = String::new();
    rd.read_line(&mut head)?;
    let head = head.trim_end().to_string();
    let cols: Vec<&str> = head.split('\t').collect();
    if cols.contains(&"tree") {
        return Ok(());
    }
    let pos = |c: &str| cols.iter().position(|x| *x == c);
    let (Some(iq), Some(it), Some(il)) = (pos("query"), pos("target"), pos("prob_logodds")) else {
        bail!(
            "{}: the column tree needs the columns query, target and prob_logodds",
            out.display()
        );
    };
    // a name of this process: two processes adding the column to one file (processes of a search split with --parts)
    // each write a whole file and rename it, never one file together
    let tmp = own_tmp(out);
    let mut w = BufWriter::with_capacity(
        1 << 20,
        File::create(&tmp).with_context(|| format!("cannot write {}", tmp.display()))?,
    );
    writeln!(w, "{head}\ttree")?;
    let (mut rows, mut queries, mut outside) = (0u64, 0u64, 0u64);
    let mut block: Vec<String> = Vec::new();
    let mut flush = |block: &mut Vec<String>, w: &mut BufWriter<File>| -> Result<()> {
        if block.is_empty() {
            return Ok(());
        }
        let q = block[0].split('\t').nth(iq).unwrap_or("").to_string();
        let parsed: Vec<(Option<u32>, Option<f64>)> = block
            .iter()
            .map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                (
                    f.get(it).and_then(|x| at.get(x)).copied(),
                    f.get(il)
                        .and_then(|x| x.parse::<f64>().ok())
                        .filter(|v| v.is_finite()),
                )
            })
            .collect();
        outside += parsed.iter().filter(|r| r.0.is_none()).count() as u64;
        // a query is read in the tree only in a search of the database against itself; any other is placed
        let own = if same {
            at.get(q.as_str()).copied()
        } else {
            None
        };
        let v = tree::column(&t, &parsed, own);
        for (l, x) in block.iter().zip(v) {
            match x {
                Some(x) => writeln!(w, "{l}\t{x:.3}")?,
                None => writeln!(w, "{l}\tNA")?,
            }
        }
        rows += block.len() as u64;
        queries += 1;
        block.clear();
        Ok(())
    };
    let mut cur = String::new();
    for l in rd.lines() {
        let l = l?;
        let q = l.split('\t').nth(iq).unwrap_or("").to_string();
        if q != cur {
            flush(&mut block, &mut w)?;
            cur = q;
        }
        block.push(l);
    }
    flush(&mut block, &mut w)?;
    w.flush()?;
    drop(w);
    std::fs::rename(&tmp, out)
        .with_context(|| format!("cannot rename {} to {}", tmp.display(), out.display()))?;
    if outside * 100 > rows.max(1) {
        human::warn(
            quiet,
            &format!(
                "{} of {} rows have a target that is not in the tree {}: is it the tree of this database? \
                 (icarus cluster DB.icdb --force)",
                human::count(outside),
                human::count(rows),
                tree_path.display()
            ),
        );
    }
    human::status(
        quiet,
        "search",
        &format!(
            "column tree added ({} rows of {} queries, the tree {} of {} structures)",
            human::count(rows),
            human::count(queries),
            tree_path.display(),
            human::count(tf.names.len() as u64)
        ),
    );
    Ok(())
}

/// Research check of the family step (`examples/families_check.rs`): the families of `db` from the step-1 rows of a
/// build (`rows`, its `X.ict.aligned.tsv`), computed component by component (groups of `group_pairs` pairs) and by
/// the whole run (`tree::families`), compared with each other and with the family part of the tree `reference`
/// (its first merges and its representatives). `candidates` (the build's `X.ict.candidates.tsv`) tells which random
/// pairs are candidate pairs too; without it every random pair is left out. Returns a report, one line a finding.
pub fn check_families(
    db: &Path,
    rows: &Path,
    candidates: Option<&Path>,
    reference: &Path,
    work: &Path,
    group_pairs: usize,
) -> Result<Vec<String>> {
    let names: Vec<String> = db::index_db(db)?.into_iter().map(|r| r.name).collect();
    let n = names.len();
    let at: HashMap<&str, u32> = names
        .iter()
        .enumerate()
        .map(|(i, x)| (x.as_str(), i as u32))
        .collect();
    let random = random_pairs(n, tree::RANDOM_PAIRS);
    let random_set: std::collections::HashSet<u64> = random.iter().copied().collect();
    let random_only: std::collections::HashSet<u64> = match candidates {
        // (no candidate list: a random pair whose row could join a family is taken as a candidate pair too)
        Some(c) if c.as_os_str() == "related" => {
            let mut related = std::collections::HashSet::new();
            each_row(rows, &at, |k, s, d| {
                if random_set.contains(&k) && s >= tree::FAMILY && d >= tree::DESCRIBED {
                    related.insert(k);
                }
                Ok(())
            })?;
            random_set.difference(&related).copied().collect()
        }
        Some(c) => {
            let keys = read_candidates(c, &at, &at)?;
            random
                .iter()
                .copied()
                .filter(|k| keys.binary_search(k).is_err())
                .collect()
        }
        None => random_set.clone(),
    };
    let mut out = vec![format!(
        "{} structures; {} random pairs left out of the measured pairs{}",
        n,
        random_only.len(),
        if candidates.is_none() {
            " (no candidate list: all of them)"
        } else {
            ""
        }
    )];
    std::fs::create_dir_all(work)?;
    let t = std::time::Instant::now();
    let (pf, _) = measured_pairs(rows, &at, &random_set, &random_only, &work.join("measured"))?;
    out.push(format!(
        "{} measured pairs written in {:.1} s",
        pf.pairs,
        t.elapsed().as_secs_f64()
    ));
    let t = std::time::Instant::now();
    let (fam, st) = crate::families::families(n, &pf, 0.0, &work.join("groups"), group_pairs)?;
    out.push(format!(
        "by components in {:.1} s: {st:?}; peak so far {}",
        t.elapsed().as_secs_f64(),
        crate::resources::resident_memory().map_or("?".into(), |(_, p)| human::bytes(p))
    ));
    let tf = TreeFile::load(reference)?;
    ensure!(
        tf.names == names,
        "{}: other names than {}",
        reference.display(),
        db.display()
    );
    let same_merges = |m: &[tree::Merge]| {
        m.len() <= tf.merges.len()
            && m.iter().zip(&tf.merges).all(|(x, y)| {
                x.a == y.a
                    && x.b == y.b
                    && x.size == y.size
                    && x.height.to_bits() == y.height.to_bits()
            })
    };
    let reps_of = |f: &tree::Families| -> Vec<u32> { f.of.iter().map(|r| f.rep[r]).collect() };
    {
        let m = fam.merges();
        let (mut nodes, mut heights, mut first) = (0usize, 0usize, None);
        for (k, (x, y)) in m.iter().zip(&tf.merges).enumerate() {
            if (x.a, x.b, x.size) != (y.a, y.b, y.size) {
                nodes += 1;
                first.get_or_insert(k);
            } else if x.height.to_bits() != y.height.to_bits() {
                heights += 1;
                first.get_or_insert(k);
            }
        }
        out.push(format!(
            "family merges against the reference: {nodes} differ in their nodes or size, {heights} in their height only; \
             the first difference: {}",
            first.map_or("none".into(), |k| format!(
                "merge {k}: {:?} here, {:?} in the reference",
                m[k], tf.merges[k]
            ))
        ));
        if let Some(k) = first {
            for j in k.saturating_sub(2)..(k + 3).min(m.len()) {
                out.push(format!("  {j}: {:?} | {:?}", m[j], tf.merges[j]));
            }
        }
    }
    out.push(format!(
        "by components vs the reference tree: family merges {} ({} merges), representatives {}",
        if same_merges(fam.merges()) {
            "IDENTICAL"
        } else {
            "DIFFER"
        },
        fam.merges().len(),
        if reps_of(&fam) == tf.representative {
            "IDENTICAL"
        } else {
            "DIFFER"
        }
    ));
    let mut pairs = Vec::with_capacity(pf.pairs as usize);
    pf.scan(|p| {
        pairs.push(*p);
        Ok(())
    })?;
    let t = std::time::Instant::now();
    let whole = tree::families(n, &pairs, 0.0);
    out.push(format!(
        "whole run in {:.1} s: family merges {}, families {}, representatives {} (vs by components)",
        t.elapsed().as_secs_f64(),
        if whole.merges() == fam.merges() && whole.merges().iter().zip(fam.merges()).all(|(x, y)| x.height.to_bits() == y.height.to_bits()) { "IDENTICAL" } else { "DIFFER" },
        if whole.of == fam.of && whole.roots == fam.roots { "IDENTICAL" } else { "DIFFER" },
        if whole.rep == fam.rep { "IDENTICAL" } else { "DIFFER" }
    ));
    let _ = std::fs::remove_file(work.join("measured"));
    Ok(out)
}

/// Check of the whole tree from the kept files of a build (its step-1 rows `rows`, the pairs of representatives
/// it aligned `rep_list` and their rows `rep_rows`), computing the families component by component and the tree above
/// them as `icarus cluster` makes them, compared with the build's tree `reference` when `copies` is 1.
#[allow(clippy::too_many_arguments)]
pub fn check_tree(
    db: &Path,
    rows: &Path,
    rep_list: &Path,
    rep_rows: &Path,
    candidates: &Path,
    reference: &Path,
    work: &Path,
    group_pairs: usize,
    copies: usize,
    dump: Option<&Path>,
) -> Result<Vec<String>> {
    let mem = || {
        crate::resources::resident_memory().map_or("?".into(), |(c, p)| {
            format!("{} now, {} at the peak", human::bytes(c), human::bytes(p))
        })
    };
    let names: Vec<String> = db::index_db(db)?.into_iter().map(|r| r.name).collect();
    let n0 = names.len();
    let n = n0 * copies;
    let at: HashMap<&str, u32> = names
        .iter()
        .enumerate()
        .map(|(i, x)| (x.as_str(), i as u32))
        .collect();
    let random = random_pairs(n0, tree::RANDOM_PAIRS);
    let random_set: std::collections::HashSet<u64> = random.iter().copied().collect();
    let keys = read_candidates(candidates, &at, &at)?;
    let random_only: std::collections::HashSet<u64> = random
        .iter()
        .copied()
        .filter(|k| keys.binary_search(k).is_err())
        .collect();
    drop(keys);
    let mut out = vec![format!(
        "{n0} structures x {copies} = {n}; {} of the {} random pairs are no candidate pair",
        random_only.len(),
        random.len()
    )];
    std::fs::create_dir_all(work)?;
    // the measured pairs of every copy, in order
    let (pf0, random_rows) = measured_pairs(
        rows,
        &at,
        &random_set,
        &random_only,
        &work.join("measured0"),
    )?;
    let pf = if copies == 1 {
        pf0
    } else {
        let mut w = crate::families::PairWriter::create(&work.join("measured"))?;
        for c in 0..copies as u32 {
            let off = c * n0 as u32;
            pf0.scan(|p| {
                w.push(&Pair {
                    a: p.a + off,
                    b: p.b + off,
                    ..*p
                })
            })?;
        }
        let _ = std::fs::remove_file(&pf0.path);
        w.finish()?
    };
    let floor = {
        let mut r: Vec<f64> = random
            .iter()
            .filter_map(|k| random_rows.get(k).copied())
            .collect();
        median(&mut r)
    };
    out.push(format!(
        "{} measured pairs, floor {floor}; memory {}",
        pf.pairs,
        mem()
    ));
    let t = std::time::Instant::now();
    let (fam, st) = crate::families::families(n, &pf, floor, &work.join("groups"), group_pairs)?;
    out.push(format!(
        "families by components in {:.1} s: {} families, {st:?}; memory {}",
        t.elapsed().as_secs_f64(),
        fam.roots.len(),
        mem()
    ));
    let t = std::time::Instant::now();
    let (merges, bst, missing) = match dump {
        None => compact_tree(
            &fam,
            &pf,
            floor,
            rep_list,
            rep_rows,
            &at,
            &random_rows,
            n0,
            copies,
            work,
            &mut out,
            &mem,
        )?,
        Some(d) => {
            let t = std::time::Instant::now();
            let r = in_memory_tree(
                &fam,
                &pf,
                floor,
                rep_list,
                rep_rows,
                &at,
                &random_rows,
                n0,
                copies,
                d,
                &mut out,
                &mem,
            )?;
            out.push(format!(
                "(the tree of `tree::build_from`, kept for the dump, in {:.1} s)",
                t.elapsed().as_secs_f64()
            ));
            r
        }
    };
    out.push(format!(
        "tree in {:.1} s (from the end of the families): {bst:?}, {missing} pairs of representatives without a \
         score; memory {}",
        t.elapsed().as_secs_f64(),
        mem()
    ));
    if copies == 1 {
        let tf = TreeFile::load(reference)?;
        let same = merges.len() == tf.merges.len()
            && merges.iter().zip(&tf.merges).all(|(x, y)| {
                (x.a, x.b, x.size, x.height.to_bits()) == (y.a, y.b, y.size, y.height.to_bits())
            });
        let first = merges.iter().zip(&tf.merges).position(|(x, y)| {
            (x.a, x.b, x.size, x.height.to_bits()) != (y.a, y.b, y.size, y.height.to_bits())
        });
        let mut representative = vec![0u32; n];
        for (i, f) in fam.of.iter().enumerate() {
            representative[i] = fam.rep[f];
        }
        out.push(format!(
            "against the reference: merges {} (first difference {:?}), representatives {}, floor {}",
            if same { "IDENTICAL" } else { "DIFFER" },
            first,
            if representative == tf.representative { "IDENTICAL" } else { "DIFFER" },
            if floor.to_bits() == tf.floor.to_bits() { "IDENTICAL" } else { "DIFFERS" }
        ));
    }
    let _ = std::fs::remove_file(&pf.path);
    Ok(out)
}

/// `check_tree`'s tree above the families as `icarus cluster` makes it (`crate::upper`), the database taken `copies`
/// times.
#[allow(clippy::too_many_arguments)]
fn compact_tree(
    fam: &tree::Families,
    pf: &crate::families::PairFile,
    floor: f64,
    rep_list: &Path,
    rep_rows: &Path,
    at: &HashMap<&str, u32>,
    random_rows: &HashMap<u64, f64>,
    n0: usize,
    copies: usize,
    work: &Path,
    out: &mut Vec<String>,
    mem: &dyn Fn() -> String,
) -> Result<(Vec<tree::Merge>, tree::BuildStats, usize)> {
    let up = crate::upper::Upper::prepare(
        fam,
        pf,
        &mut |f| {
            each_candidate(rep_list, at, |k| {
                let (u, v) = ((k >> 32) as u32, (k & 0xffff_ffff) as u32);
                for c in 0..copies as u32 {
                    f(key(u + c * n0 as u32, v + c * n0 as u32))?;
                }
                Ok(())
            })
        },
        &work.join("family_pairs"),
        KEYS_AT_ONCE,
    )?;
    let asked = up.to_align(fam, |_, _| Ok(()))?;
    out.push(format!(
        "{} pairs of families sorted in a file, {asked} pairs of representatives to align; memory {}",
        up.family_pairs.count,
        mem()
    ));
    let more0 = sorted_rows(rep_rows, at)?;
    let mut more: Vec<(u64, f64)> = Vec::with_capacity(more0.len() * copies);
    for c in 0..copies as u32 {
        for &(k, s) in &more0 {
            let (u, v) = ((k >> 32) as u32, (k & 0xffff_ffff) as u32);
            more.push((key(u + c * n0 as u32, v + c * n0 as u32), s));
        }
    }
    drop(more0);
    let fp = up.family_pairs.path.clone();
    let r = up.build(floor, fam, pf.pairs as usize, &mut |x, y| {
        let k = key(x, y);
        more.binary_search_by_key(&k, |e| e.0)
            .ok()
            .map(|i| more[i].1)
            .or_else(|| {
                (copies == 1)
                    .then(|| random_rows.get(&k).copied())
                    .flatten()
            })
    })?;
    let _ = std::fs::remove_file(fp);
    Ok(r)
}

/// `check_tree`'s tree above the families by `tree::build_from` (everything in memory), with the dump of its input.
#[allow(clippy::too_many_arguments)]
fn in_memory_tree(
    fam: &tree::Families,
    pf: &crate::families::PairFile,
    floor: f64,
    rep_list: &Path,
    rep_rows: &Path,
    at: &HashMap<&str, u32>,
    random_rows: &HashMap<u64, f64>,
    n0: usize,
    copies: usize,
    dump: &Path,
    out: &mut Vec<String>,
    mem: &dyn Fn() -> String,
) -> Result<(Vec<tree::Merge>, tree::BuildStats, usize)> {
    let n = fam.of.len();
    let d = dump;
    let mut asked: Vec<(u32, u32)> = Vec::new();
    for k in read_candidates(rep_list, at, at)? {
        let (u, v) = ((k >> 32) as u32, (k & 0xffff_ffff) as u32);
        for c in 0..copies as u32 {
            asked.push((u + c * n0 as u32, v + c * n0 as u32));
        }
    }
    let more0 = read_rows(rep_rows, at)?;
    let mut more: HashMap<u64, f64> = HashMap::with_capacity(more0.len() * copies);
    for (&k, &(s, _)) in &more0 {
        let (u, v) = ((k >> 32) as u32, (k & 0xffff_ffff) as u32);
        for c in 0..copies as u32 {
            more.insert(key(u + c * n0 as u32, v + c * n0 as u32), s);
        }
    }
    drop(more0);
    let mut is_rep = vec![false; n];
    for &r in fam.rep.values() {
        is_rep[r as usize] = true;
    }
    let (mut cross, mut known): (Vec<u64>, HashMap<u64, f64>) = (Vec::new(), HashMap::new());
    pf.scan(|p| {
        if fam.of[p.a as usize] != fam.of[p.b as usize] {
            cross.push(fam.family_key(p.a, p.b));
            if is_rep[p.a as usize] && is_rep[p.b as usize] {
                known.insert(tree::pair_key(n, p.a, p.b), p.s);
            }
        }
        Ok(())
    })?;
    cross.sort_unstable();
    cross.dedup();
    out.push(format!(
        "{} pairs of families from the measured pairs, {} measured pairs of representatives; memory {}",
        cross.len(),
        known.len(),
        mem()
    ));
    let mut missing = 0usize;
    let score = |x: u32, y: u32| -> Option<f64> {
        let k = key(x, y);
        known
            .get(&tree::pair_key(n, x, y))
            .or_else(|| more.get(&k))
            .copied()
            .or_else(|| {
                (copies == 1)
                    .then(|| random_rows.get(&k).copied())
                    .flatten()
            })
    };
    {
        // the input of the phase above the families, as `build_from` makes it: the families (node, size, and the
        // node's number of structures), and each pair of families with the score of their representatives
        let mut w = BufWriter::new(File::create(d)?);
        writeln!(
            w,
            "nodes\t{}\tfloor\t{floor:?}\tstructures\t{n}",
            fam.nodes()
        )?;
        let mut keys = cross.clone();
        keys.extend(
            asked
                .iter()
                .filter(|&&(x, y)| fam.of[x as usize] != fam.of[y as usize])
                .map(|&(x, y)| fam.family_key(x, y)),
        );
        keys.sort_unstable();
        keys.dedup();
        let base = fam.nodes() as u64;
        let mut sizes: HashMap<u32, usize> = HashMap::new();
        for &f in &fam.of {
            *sizes.entry(f).or_default() += 1;
        }
        for &r in &fam.roots {
            writeln!(w, "F\t{r}\t{}", sizes[&r])?;
        }
        for k in keys {
            let (fa, fb) = ((k / base) as u32, (k % base) as u32);
            let (x, y) = (fam.rep[&fa], fam.rep[&fb]);
            writeln!(w, "E\t{fa}\t{fb}\t{:?}", score(x, y).unwrap_or(floor))?;
        }
        w.flush()?;
    }
    let (merges, bst) = tree::build_from(
        n,
        floor,
        fam,
        &asked,
        cross,
        &known,
        pf.pairs as usize,
        &mut |p: &[(u32, u32)]| {
            p.iter()
                .map(|&(x, y)| {
                    let k = key(x, y);
                    match more.get(&k).copied().or_else(|| {
                        (copies == 1)
                            .then(|| random_rows.get(&k).copied())
                            .flatten()
                    }) {
                        Some(v) => v,
                        None => {
                            missing += 1;
                            floor
                        }
                    }
                })
                .collect()
        },
    );
    Ok((merges, bst, missing))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// F38: a step whose output is not there after it ran gives `Ended` when the build has ended (the tree written),
    /// and an error otherwise; its output there gives `Output`. No step output is checked once the build ended.
    #[test]
    fn a_step_gives_its_output_or_the_end_of_the_build() {
        let d = tempfile::tempdir().unwrap();
        let out = d.path().join("x.ict.reps_candidates.tsv");
        let tree = d.path().join("x.ict");
        let t = tree.clone();
        parts::set_outer_end(Box::new(move || t.exists()));
        let e = step_outcome(&out, &|| out.exists(), "not joined yet")
            .unwrap_err()
            .to_string();
        assert!(e.contains("not joined yet"), "{e}");
        std::fs::write(&tree, b"t").unwrap();
        assert!(matches!(
            step_outcome(&out, &|| out.exists(), "x").unwrap(),
            Step::Ended
        ));
        std::fs::write(&out, b"c").unwrap();
        assert!(matches!(
            step_outcome(&out, &|| out.exists(), "x").unwrap(),
            Step::Output
        ));
        parts::set_outer_end(Box::new(|| false));
    }

    /// The numbering of `locality` as it was computed before (the neighbours held as arrays, 8 bytes a
    /// pair): the reference of `the_numbering_from_the_file_equals_the_one_in_memory`.
    fn locality_in_memory(n: usize, keys: &[u64]) -> Vec<u32> {
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); n];
        for &k in keys {
            let (a, b) = ((k >> 32) as u32, (k & 0xffff_ffff) as u32);
            nb[a as usize].push(b);
            nb[b as usize].push(a);
        }
        for v in &mut nb {
            v.sort_unstable();
        }
        let mut new = vec![u32::MAX; n];
        let mut next = 0u32;
        let mut queue = std::collections::VecDeque::new();
        for s in 0..n {
            if new[s] != u32::MAX {
                continue;
            }
            new[s] = next;
            next += 1;
            queue.push_back(s as u32);
            while let Some(x) = queue.pop_front() {
                for &y in &nb[x as usize] {
                    if new[y as usize] == u32::MAX {
                        new[y as usize] = next;
                        next += 1;
                        queue.push_back(y);
                    }
                }
            }
        }
        new
    }

    #[test]
    fn the_numbering_from_the_file_equals_the_one_in_memory() {
        let d = tempfile::tempdir().unwrap();
        let mut x = 11u64;
        let mut rnd = |m: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) % m
        };
        for (case, (n, pairs)) in [
            (2, 1),
            (10, 0),
            (50, 30),
            (200, 600),
            (1000, 3000),
            (3000, 40_000),
        ]
        .into_iter()
        .enumerate()
        {
            let mut keys: Vec<u64> = (0..pairs)
                .filter_map(|_| {
                    let (u, v) = (rnd(n as u64) as u32, rnd(n as u64) as u32);
                    (u != v).then(|| key(u, v))
                })
                .collect();
            keys.sort_unstable();
            keys.dedup();
            let kf = KeyFile::merge(
                &KeyFile::merge(
                    &{
                        let p = d.path().join(format!("e{case}"));
                        std::fs::write(&p, b"").unwrap();
                        KeyFile { path: p, count: 0 }
                    },
                    &[],
                    &d.path().join(format!("z{case}")),
                )
                .unwrap(),
                &keys,
                &d.path().join(format!("k{case}")),
            )
            .unwrap();
            let want = locality_in_memory(n, &keys);
            for at_once in [1, 5, 64, 1 << 20] {
                let got = locality(n, &kf, &d.path().join(format!("nb{case}")), at_once).unwrap();
                assert_eq!(got, want, "case {case}, pieces of {at_once}");
                assert!(!d.path().join(format!("nb{case}")).exists());
            }
        }
    }

    #[test]
    fn candidate_pairs_sorted_in_pieces_equal_the_sort_in_memory() {
        let d = tempfile::tempdir().unwrap();
        let names: Vec<String> = (0..40).map(|i| format!("s{i}")).collect();
        let at: HashMap<&str, u32> = names
            .iter()
            .enumerate()
            .map(|(i, x)| (x.as_str(), i as u32))
            .collect();
        // a prefilter output: every query with candidates in both orders, itself, and repeats
        let cand = d.path().join("c.tsv");
        let mut t = String::from("query\ttarget\tscore\n");
        let mut x = 7u64;
        for q in 0..40u64 {
            for _ in 0..12 {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                t += &format!("s{q}\ts{}\t0.5\n", (x >> 33) % 40);
            }
        }
        std::fs::write(&cand, t).unwrap();
        let want = read_candidates(&cand, &at, &at).unwrap();
        let random = random_pairs(40, 30);
        let mut rs = random.clone();
        rs.sort_unstable();
        let mut want_all = want.clone();
        want_all.extend(&random);
        want_all.sort_unstable();
        want_all.dedup();
        for at_once in [1, 7, 100, 1 << 20] {
            let kf = sorted_candidates(&cand, &at, &d.path().join("k"), at_once).unwrap();
            let mut got = Vec::new();
            kf.scan(|k| {
                got.push(k);
                Ok(())
            })
            .unwrap();
            assert_eq!(got, want, "pieces of {at_once}");
            let all = KeyFile::merge(&kf, &rs, &d.path().join("a")).unwrap();
            let mut got = Vec::new();
            all.scan(|k| {
                got.push(k);
                Ok(())
            })
            .unwrap();
            assert_eq!(got, want_all, "pieces of {at_once}");
        }
        // only the two key files are left
        let mut left: Vec<String> = std::fs::read_dir(d.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(left, ["a", "c.tsv", "k"]);
    }
}
