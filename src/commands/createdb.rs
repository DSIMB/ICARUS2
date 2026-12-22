//! `icarus createdb`: preprocess structures (parse, DSSP, Protein Peeling)
//! into a database. The database is written under a temporary name and
//! renamed once complete; files that cannot be read are listed next to it
//! (`<output>.skipped.tsv`).

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::cli::{CreatedbArgs, Global};
use crate::commands::common::{collect_files, is_structure_file, load, load_bytes, strip_name};
use crate::db::DbWriter;
use crate::human;
use crate::interrupt::{self, Interrupted};
use crate::outfiles::{self, TempPath};
use crate::prep::{prepare, PrepParams, Prepared};
use crate::progress::{JobContext, Progress};

const WHAT: &str = "icarus createdb";

fn sidecar(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// A tar archive given as input: `-` (a tar stream on the standard input) or a file named `.tar`, `.tar.gz`,
/// `.tgz`.
fn is_tar(p: &Path) -> bool {
    let n = p.to_string_lossy().to_ascii_lowercase();
    n == "-" || n.ends_with(".tar") || n.ends_with(".tar.gz") || n.ends_with(".tgz")
}

/// The structure names of a `--names` file: one a line, extensions dropped as in a database (`strip_name`); empty
/// lines and lines starting with `#` are ignored.
fn read_names(path: &Path) -> Result<HashSet<String>> {
    use std::io::BufRead;
    let f = std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut out = HashSet::new();
    for line in std::io::BufReader::new(f).lines() {
        let l = line.with_context(|| format!("cannot read {}", path.display()))?;
        let l = l.trim();
        if !l.is_empty() && !l.starts_with('#') {
            out.insert(strip_name(l.rsplit('/').next().unwrap_or(l)));
        }
    }
    Ok(out)
}

/// The error of a write that failed (a full disk, a quota): no database is written.
fn no_room(p: &Path) -> String {
    format!(
        "cannot write {} (disk full or over quota?): no database written, temporary files removed",
        p.display()
    )
}

/// A warning when names of the `--names` file have no structure file in the input.
fn warn_unfound(unfound: usize, from: &str, quiet: bool) {
    if unfound > 0 {
        human::warn(
            quiet,
            &format!(
                "{} name{} of the --names file match{} no structure file of {from}",
                human::count(unfound as u64),
                human::plural(unfound),
                if unfound == 1 { "es" } else { "" }
            ),
        );
    }
}

/// Members of a tar archive handed to the workers at once: at most this many …
const TAR_BATCH: usize = 20_000;
/// … and at most this many bytes (as stored in the archive: gzipped members stay gzipped until a worker reads them)
const TAR_BATCH_BYTES: usize = 1 << 30;

/// One member of a tar archive kept for the database: its path in the archive and its bytes.
type Member = (PathBuf, Vec<u8>);

/// What `tar_members` met besides the members it hands on.
#[derive(Default)]
struct TarCounts {
    /// structure files not named in `--names` (skipped)
    unlisted: u64,
    /// other members (folders, links, files that are not structures, e.g. AlphaFold's .json)
    other: u64,
    /// structure files larger than `TAR_MEMBER_MAX` bytes (not read: listed as unreadable)
    too_large: Vec<(PathBuf, u64)>,
}

/// Largest member of an archive read (bytes as stored): far above any structure file (the largest mmCIF files of
/// the PDB are a few hundred MB uncompressed).
const TAR_MEMBER_MAX: u64 = 1 << 31;

/// Read a tar archive from `r` (gzipped as a whole or not: told by its first bytes; several archives one after
/// the other are read as one, e.g. `cat a.tar b.tar |`), handing its structure files to `send` in batches, in the
/// order of the archive. A structure file is a regular file whose name `is_structure_file` accepts, as in a folder;
/// it is handed on when its name (`strip_name`) is in `names` (if given). `send` returns false to stop.
fn tar_members(
    r: impl std::io::Read,
    names: Option<&HashSet<String>>,
    mut send: impl FnMut(Vec<Member>) -> bool,
) -> Result<TarCounts> {
    use std::io::{BufRead, Read};
    let mut r = std::io::BufReader::with_capacity(1 << 20, r);
    let gz = {
        let head = r.fill_buf().context("cannot read the archive")?;
        head.len() >= 2 && head[0] == 0x1f && head[1] == 0x8b
    };
    let r: Box<dyn Read> = if gz {
        Box::new(flate2::read::MultiGzDecoder::new(r))
    } else {
        Box::new(r)
    };
    let mut ar = tar::Archive::new(r);
    ar.set_ignore_zeros(true);
    let mut counts = TarCounts::default();
    let (mut batch, mut bytes) = (Vec::<Member>::new(), 0usize);
    for e in ar.entries().context("cannot read the archive")? {
        let mut e = e.context("cannot read the archive")?;
        let path = e
            .path()
            .context("a member of the archive has a name that cannot be read")?
            .into_owned();
        let fname = path
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_default();
        if !e.header().entry_type().is_file() || fname.is_empty() || !is_structure_file(&path) {
            counts.other += 1;
            continue;
        }
        if names.is_some_and(|n| !n.contains(&strip_name(&fname))) {
            counts.unlisted += 1;
            continue;
        }
        // (the size a header announces is not trusted: a member larger than any structure file is not read)
        if e.size() > TAR_MEMBER_MAX {
            counts.too_large.push((path, e.size()));
            continue;
        }
        let mut data = Vec::with_capacity(e.size() as usize);
        e.read_to_end(&mut data)
            .with_context(|| format!("cannot read {} in the archive", path.display()))?;
        bytes += data.len();
        batch.push((path, data));
        if batch.len() >= TAR_BATCH || bytes >= TAR_BATCH_BYTES {
            if !send(std::mem::take(&mut batch)) {
                return Ok(counts);
            }
            bytes = 0;
        }
    }
    if !batch.is_empty() {
        send(batch);
    }
    Ok(counts)
}

pub fn run(mut a: CreatedbArgs, g: &Global) -> Result<()> {
    if a.verify {
        anyhow::ensure!(
            crate::db::is_db(&a.input),
            "--verify: {} is not an ICARUS database",
            a.input.display()
        );
        let t0 = Instant::now();
        crate::db::verify(&a.input)?;
        human::status(
            g.quiet,
            WHAT,
            &format!(
                "{}: the hash of its records agrees with its header (verified in {:.1} s)",
                a.input.display(),
                t0.elapsed().as_secs_f64()
            ),
        );
        return Ok(());
    }
    let out_db = a.output.clone().expect("required without --verify");
    let tar = is_tar(&a.input);
    if !tar && crate::db::is_db(&a.input) {
        return copy_db(&a, &out_db, g);
    }
    let given = a.input.clone();
    if !tar {
        a.input = crate::fetch::local(&a.input, WHAT, g.quiet)?;
    }
    // one structure: a downloaded identifier, or a file with a structure extension (plain or .gz); otherwise a
    // directory, a text file listing structure paths, or a tar archive
    let one = !tar
        && (a.input != given
            || !a.input.is_dir() && {
                let n = a.input.to_string_lossy().to_ascii_lowercase();
                let n = n.strip_suffix(".gz").unwrap_or(&n);
                [".pdb", ".cif", ".ent", ".mmcif"]
                    .iter()
                    .any(|e| n.ends_with(e))
            });
    anyhow::ensure!(
        !(tar && a.complexes),
        "--complexes reads structure files, not a tar archive"
    );
    if a.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(a.threads)
            .build_global()
            .ok();
    }
    let names = a
        .names
        .as_deref()
        .map(read_names)
        .transpose()?
        .map(std::sync::Arc::new);
    let skipped = sidecar(&out_db, ".skipped.tsv");
    let mut files = if tar {
        Vec::new()
    } else if one {
        vec![a.input.clone()]
    } else {
        collect_files(&a.input)?
    };
    let found = files.len();
    if let Some(n) = &names {
        files.retain(|p| {
            n.contains(&strip_name(
                &p.file_name().unwrap_or_default().to_string_lossy(),
            ))
        });
    }
    let stdin = a.input.as_os_str() == "-";
    let mut inputs: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
    if !stdin {
        inputs.push(&a.input);
    }
    if let Some(n) = &a.names {
        inputs.push(n);
    }
    let table = crate::complexdb::Table::path(&out_db);
    let mut outs = vec![out_db.clone(), skipped.clone()];
    if a.complexes {
        outs.push(table.clone());
    }
    outfiles::check_distinct(&outs, &inputs)?;
    // (a table of complexes or a list of skipped files without their database is not an output: what a createdb
    // stopped before the database left (both are written before it); replaced without --force, which stays for a
    // database there; only a file createdb wrote: a table that reads as one, a list with createdb's header; any
    // other file of that name is refused as an existing output)
    if !out_db.exists() {
        let written_by_createdb = |f: &Path| {
            if f == table.as_path() {
                std::fs::read_to_string(f)
                    .ok()
                    .is_some_and(|t| serde_json::from_str::<crate::complexdb::Table>(&t).is_ok())
            } else {
                std::fs::read(f).is_ok_and(|b| b.starts_with(b"path\treason\n"))
            }
        };
        for f in [&table, &skipped] {
            if f.exists() && written_by_createdb(f) {
                std::fs::remove_file(f)
                    .with_context(|| format!("cannot remove {}", f.display()))?;
                human::status(
                    g.quiet,
                    WHAT,
                    &format!(
                        "{} removed: it belonged to no database (a createdb stopped before it)",
                        f.display()
                    ),
                );
            }
        }
    }
    for d in outfiles::check_outputs(&outs, a.force)? {
        human::status(g.quiet, WHAT, &format!("created directory {}", d.display()));
    }
    let from = if stdin {
        "the standard input".to_string()
    } else {
        a.input.display().to_string()
    };
    if tar {
        human::status(g.quiet, WHAT, &format!("reading the tar archive {from}"));
    } else {
        anyhow::ensure!(found > 0, "no structure file found in {from}");
        anyhow::ensure!(
            !files.is_empty(),
            "none of the {} structure files in {from} is named in {}",
            human::count(found as u64),
            a.names.as_deref().unwrap_or(Path::new("")).display()
        );
        human::status(
            g.quiet,
            WHAT,
            &format!(
                "{} structure files in {from}{}",
                human::count(files.len() as u64),
                if names.is_some() {
                    format!(
                        " named in the --names file (of {})",
                        human::count(found as u64)
                    )
                } else {
                    String::new()
                }
            ),
        );
        if let Some(n) = &names {
            warn_unfound(n.len() - files.len(), &from, g.quiet);
        }
    }

    let pp = PrepParams::default();
    interrupt::install("stopping after the current batch of files; no database is written");
    let tmp = TempPath::new(&out_db)?;
    let mut db = DbWriter::create(tmp.path(), a.opts.min_plddt)?;
    let t0 = Instant::now();
    let prog = Progress::start(
        WHAT,
        "files",
        files.len() as u64,
        0,
        &JobContext::default(),
        g.quiet,
    );
    let (mut nres, mut failed) = (0usize, Vec::<(PathBuf, String)>::new());
    // (with --complexes) the complexes written, and the structures (chains) written before each
    let mut complexes: Vec<crate::complexdb::Entry> = Vec::new();
    let mut written = 0u32;
    if tar {
        // A reader thread walks the archive while the workers prepare the batch before (one batch waits at most).
        // The records go to a spill file in the order of the archive; the database takes them in the order of the
        // members' paths, one structure a name (the first path), as from a folder of the same files.
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<Member>>(1);
        let (input, listed) = (a.input.clone(), names.clone());
        let reader = std::thread::spawn(move || -> Result<TarCounts> {
            let send = |b: Vec<Member>| tx.send(b).is_ok();
            if input.as_os_str() == "-" {
                tar_members(std::io::stdin(), listed.as_deref(), send)
            } else {
                let f = std::fs::File::open(&input)
                    .with_context(|| format!("cannot open {}", input.display()))?;
                tar_members(f, listed.as_deref(), send)
                    .with_context(|| format!("while reading {}", input.display()))
            }
        });
        let spill = TempPath::new(&sidecar(&out_db, ".spill"))?;
        let mut sw = std::io::BufWriter::new(
            std::fs::File::create(spill.path())
                .with_context(|| format!("cannot create {}", spill.path().display()))?,
        );
        // every member read: its path, then where its record is in the spill file (offset, length, residues) or
        // why it could not be read
        type Done = (PathBuf, std::result::Result<(u64, u64, usize), String>);
        let mut done: Vec<Done> = Vec::new();
        let (mut at, mut bad) = (0u64, 0u64);
        for batch in rx.iter() {
            if interrupt::requested() {
                break;
            }
            // (residues, record) of each member, or why it could not be read
            let items: Vec<std::result::Result<(usize, Vec<u8>), String>> = batch
                .par_iter()
                .map(|(path, data)| {
                    load_bytes(path, data, &a.opts)
                        .map(|s| prepare(s, &pp))
                        .and_then(|p| crate::db::record_bytes(&p).map(|r| (p.len(), r)))
                        .map_err(|e| format!("{e:#}"))
                })
                .collect();
            for ((path, _), it) in batch.into_iter().zip(items) {
                match it {
                    Ok((n, r)) => {
                        sw.write_all(&r).with_context(|| no_room(spill.path()))?;
                        done.push((path, Ok((at, r.len() as u64, n))));
                        at += r.len() as u64;
                    }
                    Err(e) => {
                        bad += 1;
                        done.push((path, Err(e)));
                    }
                }
            }
            human::status(
                g.quiet,
                WHAT,
                &format!(
                    "{} structure files read from the archive ({} could not be read), in {}",
                    human::count(done.len() as u64),
                    human::count(bad),
                    human::duration(t0.elapsed().as_secs_f64())
                ),
            );
        }
        drop(rx);
        let counts = reader
            .join()
            .map_err(|_| anyhow::anyhow!("the thread reading the archive failed"))??;
        if interrupt::requested() {
            return Err(Interrupted::new(
                "interrupted: no database written (it is written only when complete)",
            )
            .into());
        }
        sw.flush().with_context(|| no_room(spill.path()))?;
        drop(sw);
        for (path, size) in &counts.too_large {
            done.push((
                path.clone(),
                Err(format!(
                    "{size} bytes in the archive, more than a structure file (not read)"
                )),
            ));
        }
        anyhow::ensure!(
            !done.is_empty(),
            "no structure file found in {from}{}",
            if a.names.is_some() {
                " (among those named in the --names file)"
            } else {
                ""
            }
        );
        // the order of a folder (`collect_files`): by path, one file a structure name, the first
        done.sort_by(|x, y| x.0.cmp(&y.0));
        let mut seen = HashSet::new();
        let total = done.len();
        done.retain(|(p, _)| {
            seen.insert(strip_name(
                &p.file_name().unwrap_or_default().to_string_lossy(),
            ))
        });
        drop(seen);
        let repeated = total - done.len();
        let mut sr = std::fs::File::open(spill.path())
            .with_context(|| format!("cannot read {}", spill.path().display()))?;
        let mut buf = Vec::new();
        for (path, d) in done {
            match d {
                Ok((off, len, n)) => {
                    use std::io::{Read, Seek};
                    buf.resize(len as usize, 0);
                    sr.seek(std::io::SeekFrom::Start(off))?;
                    sr.read_exact(&mut buf)?;
                    db.push_bytes(&buf).with_context(|| no_room(tmp.path()))?;
                    nres += n;
                }
                Err(e) => failed.push((PathBuf::from(format!("{from}:{}", path.display())), e)),
            }
        }
        drop(spill);
        human::status(
            g.quiet,
            WHAT,
            &format!(
                "archive {from}: {} structure files read; skipped: {} whose name was met before in the order of \
                 the paths, {} not named in the --names file, {} other members",
                human::count(total as u64),
                human::count(repeated as u64),
                human::count(counts.unlisted),
                human::count(counts.other)
            ),
        );
        if let Some(n) = &names {
            warn_unfound(n.len() - (total - repeated), &from, g.quiet);
        }
    }
    // batches bound memory on large collections (e.g. all of Swiss-Prot)
    for batch in files.chunks(if a.complexes { 2_000 } else { 20_000 }) {
        if interrupt::requested() {
            prog.finish();
            return Err(Interrupted::new(
                "interrupted: no database written (it is written only when complete)",
            )
            .into());
        }
        if a.complexes {
            type Read = std::result::Result<(Vec<Prepared>, Vec<u16>), (PathBuf, String)>;
            let items: Vec<Read> = batch
                .par_iter()
                .map(|p| {
                    let r = complex_chains(p, a.all_models, &pp)
                        .map_err(|e| (p.clone(), format!("{e:#}")));
                    prog.inc(1);
                    r
                })
                .collect();
            for (it, path) in items.into_iter().zip(batch) {
                match it {
                    Ok((chains, copy_of)) => {
                        let residues: usize = chains.iter().map(Prepared::len).sum();
                        complexes.push(crate::complexdb::Entry {
                            name: crate::structure::file_stem(path),
                            first: written,
                            residues: residues as u32,
                            copy_of,
                        });
                        for p in &chains {
                            db.push(p)?;
                        }
                        nres += residues;
                        written += chains.len() as u32;
                    }
                    Err(f) => failed.push(f),
                }
            }
            continue;
        }
        let items: Vec<std::result::Result<Prepared, (PathBuf, String)>> = batch
            .par_iter()
            .map(|p| {
                let r = load(p, None, false, &a.opts)
                    .map(|s| prepare(s, &pp))
                    .map_err(|e| (p.clone(), format!("{e:#}")));
                prog.inc(1);
                r
            })
            .collect();
        for it in items {
            match it {
                Ok(p) => {
                    nres += p.len();
                    db.push(&p).with_context(|| no_room(tmp.path()))?;
                }
                Err(f) => failed.push(f),
            }
        }
    }
    prog.finish();
    if interrupt::requested() {
        return Err(Interrupted::new(
            "interrupted: no database written (it is written only when complete)",
        )
        .into());
    }
    let n = db.finish().with_context(|| no_room(tmp.path()))?;

    if failed.is_empty() {
        if a.force && skipped.exists() {
            std::fs::remove_file(&skipped)?;
        }
    } else {
        outfiles::write_file_force(&skipped, a.force, |w| {
            writeln!(w, "path\treason")?;
            for (p, e) in &failed {
                writeln!(w, "{}\t{}", p.display(), e.replace(['\t', '\n'], " "))?;
            }
            Ok(())
        })?;
        human::warn(
            g.quiet,
            &format!(
                "{} file{} could not be read, listed in {} (first: {}: {})",
                human::count(failed.len() as u64),
                human::plural(failed.len()),
                skipped.display(),
                failed[0].0.display(),
                failed[0].1
            ),
        );
    }
    if interrupt::requested() {
        return Err(Interrupted::new("interrupted: no database written").into());
    }
    // (the table of complexes first, made from the database as written, then the database: what is published is
    // complete; a table of an earlier database of this name goes first)
    if !a.complexes && table.exists() {
        // a table of complexes left by an earlier database of this name describes another one
        std::fs::remove_file(&table)
            .with_context(|| format!("cannot remove {}", table.display()))?;
    }
    let made_table = if a.complexes {
        let copies = complexes
            .iter()
            .flat_map(|e| e.copy_of.iter().enumerate())
            .filter(|&(k, &r)| r as usize != k)
            .count();
        let t = crate::complexdb::Table {
            icarus: env!("CARGO_PKG_VERSION").to_string(),
            db: crate::prefilter::DbId::of(tmp.path())?,
            complexes,
        };
        let tt = TempPath::new(&table)?;
        t.write(tt.path())?;
        tt.persist(&table, true)?;
        Some((t, copies))
    } else {
        None
    };
    tmp.persist(&out_db, a.force)?;
    if let Some((t, copies)) = made_table {
        human::status(
            g.quiet,
            WHAT,
            &format!(
                "{} complexes: {} chains ({} of them copies of another chain of their complex, {} residues) \
                 preprocessed in {} -> {} and {}",
                human::count(t.complexes.len() as u64),
                human::count(n as u64),
                human::count(copies as u64),
                human::count(nres as u64),
                human::duration(t0.elapsed().as_secs_f64()),
                out_db.display(),
                table.display()
            ),
        );
        return Ok(());
    }
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "{} structures ({} residues{}) preprocessed in {} -> {}",
            human::count(n as u64),
            human::count(nres as u64),
            a.opts
                .min_plddt
                .filter(|&t| t > 0.0)
                .map_or(String::new(), |t| format!(" with pLDDT >= {t}")),
            human::duration(t0.elapsed().as_secs_f64()),
            out_db.display()
        ),
    );
    Ok(())
}

/// The chains of the complex of one file as a database holds them, and, for each, the chain it is a copy of
/// (`multimer::copies_of`): a chain is prepared once (secondary structure, Protein Units), its copies take what it
/// was given and keep their own coordinates. Each is named `<file>:<chain>`.
/// `icarus createdb OLD.icdb NEW.icdb`: the records of a database copied as they are into a new one, which holds
/// the hash of its records in its header (what identifies a database, `prefilter::DbId`): once, for a database
/// written before that hash was recorded. Nothing the alignments read changes.
fn copy_db(a: &CreatedbArgs, out_db: &Path, g: &Global) -> Result<()> {
    anyhow::ensure!(
        a.names.is_none()
            && !a.complexes
            && a.opts.min_plddt.is_none()
            && a.opts.model.is_none(),
        "a database given as input is copied as it is: --names, --complexes, --model and --min-plddt do not apply"
    );
    let outs = [out_db.to_path_buf()];
    outfiles::check_distinct(&outs, &[a.input.as_path()])?;
    for d in outfiles::check_outputs(&outs, a.force)? {
        human::status(g.quiet, WHAT, &format!("created directory {}", d.display()));
    }
    let h = crate::db::header(&a.input)?;
    let min_plddt = match h.masking {
        crate::db::Masking::MinPlddt(v) => Some(v),
        _ => None,
    };
    let t0 = Instant::now();
    let tmp = TempPath::new(out_db)?;
    crate::commands::cluster::copy_records(&a.input, |_| true, tmp.path(), min_plddt)?;
    tmp.persist(out_db, a.force)?;
    let to = crate::db::header(out_db)?;
    anyhow::ensure!(
        to.count == h.count,
        "{}: {} records copied, {} in {}",
        out_db.display(),
        to.count,
        h.count,
        a.input.display()
    );
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "{} structures of {} copied with the hash of their records in {:.1} s -> {}",
            human::count(u64::from(h.count)),
            a.input.display(),
            t0.elapsed().as_secs_f64(),
            out_db.display()
        ),
    );
    Ok(())
}

fn complex_chains(
    path: &Path,
    all_models: bool,
    pp: &PrepParams,
) -> Result<(Vec<Prepared>, Vec<u16>)> {
    let mut chains = crate::structure::read_complex(path, all_models, false)?;
    anyhow::ensure!(!chains.is_empty(), "no protein chain");
    anyhow::ensure!(
        chains.len() <= usize::from(u16::MAX),
        "{} chains, more than a complex may hold",
        chains.len()
    );
    let name = crate::structure::file_stem(path);
    for s in chains.iter_mut() {
        // (as `prepare` rounds them: the copies are told on what the database stores)
        for c in s.ca.iter_mut() {
            *c = c.map(|v| v as f32 as f64);
        }
        s.name = format!(
            "{name}{}{}",
            crate::complexdb::CHAIN_SEP,
            s.chain.replace(crate::complexdb::CHAIN_SEP, "_")
        );
    }
    let (rep, _) = crate::multimer::copies_of(&chains);
    let mut out: Vec<Prepared> = Vec::with_capacity(chains.len());
    for (k, s) in chains.into_iter().enumerate() {
        let p = if rep[k] == k {
            prepare(s, pp)
        } else {
            let r = &out[rep[k]];
            Prepared {
                frags: crate::prep::fragment_signatures(&s.ca),
                ss: r.ss.clone(),
                tree: r.tree.clone(),
                cache: Default::default(),
                s,
            }
        };
        out.push(p);
    }
    Ok((out, rep.iter().map(|&r| r as u16).collect()))
}

/// The database of a folder of structures given where a database is expected (`icarus search QUERY FOLDER`): built
/// on first use and kept in the cache (`fetch::cache_dir`, `folders/`), under a name made of the folder's path and
/// of its structure files (paths, sizes, modification times). A folder that changed gets a new database; the old
/// one, with its index and tree, is removed.
pub fn cached_db(dir: &Path, threads: usize, g: &Global) -> Result<PathBuf> {
    cached(dir, threads, g, None, "icarus search")
}

/// The same for a folder of complexes (`icarus multimer QUERY FOLDER`): the database of complexes of the folder
/// (`--complexes`; `all_models` as `--all-models`), with its table.
pub fn cached_complex_db(
    dir: &Path,
    all_models: bool,
    threads: usize,
    g: &Global,
) -> Result<PathBuf> {
    cached(dir, threads, g, Some(all_models), "icarus multimer")
}

/// `complexes`: a database of complexes (with `--all-models` or not), else one of structures. `what`: the command
/// the messages are from.
fn cached(
    dir: &Path,
    threads: usize,
    g: &Global,
    complexes: Option<bool>,
    what: &str,
) -> Result<PathBuf> {
    use anyhow::Context;
    let files = collect_files(dir)?;
    if files.is_empty() {
        // a folder that holds a database (e.g. a pipeline's output folder): name the file to give
        let inside = std::fs::read_dir(dir).ok().and_then(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .find(|p| p.extension().is_some_and(|x| x == "icdb"))
        });
        match inside {
            Some(db) => anyhow::bail!(
                "{} is a folder without structure files; it holds the database {}: give that file",
                dir.display(),
                db.display()
            ),
            None => anyhow::bail!(
                "{} is a folder without structure files (.pdb, .cif, .ent, .mmcif, plain or .gz)",
                dir.display()
            ),
        }
    }
    let canon =
        std::fs::canonicalize(dir).with_context(|| format!("cannot resolve {}", dir.display()))?;
    let hash = |t: &str| crate::runrec::fnv64(t.as_bytes()).unwrap_or(0);
    let mut listing = String::new();
    for f in &files {
        let m = std::fs::metadata(f).with_context(|| format!("cannot read {}", f.display()))?;
        let t = m
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        listing += &format!("{}\t{}\t{t}\n", f.display(), m.len());
    }
    let stem = canon.file_name().map_or_else(
        || "folder".to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    // (the version in the part of the name that says whose files these are: two versions of ICARUS sharing a
    // cache keep a database each)
    // (and the database format: a database of an earlier format, under the same version number, is not this one's)
    let own = format!(
        "{stem}-{:016x}-{}-db{}-{}",
        hash(&canon.to_string_lossy()),
        env!("CARGO_PKG_VERSION"),
        crate::db::VERSION,
        match complexes {
            None => "",
            Some(false) => "complexes-",
            Some(true) => "complexes-all-models-",
        }
    );
    // the cache root is checked first (private when it is the one in the temporary directory), so
    // nothing in it, read or written, can have been put there by another user
    let root = crate::fetch::cache_dir();
    crate::fetch::make_cache_dir(&root)?;
    let cache = root.join("folders");
    let this = format!("{own}{:016x}", hash(&listing));
    let db = cache.join(format!("{this}.icdb"));
    if db.exists() {
        human::status(
            g.quiet,
            what,
            &format!(
                "target: the folder {} ({} structure files), its database from the cache: {}",
                dir.display(),
                human::count(files.len() as u64),
                db.display()
            ),
        );
        return Ok(db);
    }
    std::fs::create_dir_all(&cache)
        .with_context(|| format!("cannot create {}", cache.display()))?;
    // the databases (and their indexes, trees) of earlier states of this folder, of this kind: the
    // name goes on with the hash of the listing and the extension (the other kinds' names go on
    // with their own words, `complexes-`, `all-models-`, and are left alone)
    let earlier = |n: &str| -> bool {
        n.strip_prefix(own.as_str()).is_some_and(|rest| {
            let b = rest.as_bytes();
            b.len() > 16 && b[..16].iter().all(u8::is_ascii_hexdigit) && b[16] == b'.'
        }) && !n.starts_with(&this)
    };
    if let Ok(rd) = std::fs::read_dir(&cache) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            // (not the files of this state of the folder, which another process may be building)
            if earlier(&n) {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    human::status(
        g.quiet,
        what,
        &format!(
            "target: the folder {} ({} structure files); its database is built once and kept in the cache ({}); \
             `icarus createdb` makes a database you keep where you want",
            dir.display(),
            human::count(files.len() as u64),
            db.display()
        ),
    );
    // built under a name of this process, then renamed: two searches that meet the folder for the first time
    // together each build it, and the second rename replaces the first database by the same one
    let building = cache.join(format!(
        "{this}.build-{}.icdb",
        crate::commands::search_parts::tag()
    ));
    run(
        CreatedbArgs {
            input: dir.to_path_buf(),
            output: Some(building.clone()),
            verify: false,
            threads,
            force: true,
            complexes: complexes.is_some(),
            all_models: complexes == Some(true),
            names: None,
            opts: crate::cli::InputOpts::default(),
        },
        g,
    )?;
    let skipped = sidecar(&building, ".skipped.tsv");
    if skipped.exists() {
        let _ = std::fs::rename(&skipped, sidecar(&db, ".skipped.tsv"));
    }
    if complexes.is_some() {
        // (the table names the database by its content, not by its path)
        let (from, to) = (
            crate::complexdb::Table::path(&building),
            crate::complexdb::Table::path(&db),
        );
        crate::outfiles::publish_once(&from, &to)
            .with_context(|| format!("cannot rename {} to {}", from.display(), to.display()))?;
    }
    // (two searches that met the folder together each built it: the first one is kept, never replaced under a
    // reader)
    crate::outfiles::publish_once(&building, &db)
        .with_context(|| format!("cannot rename {} to {}", building.display(), db.display()))?;
    Ok(db)
}
