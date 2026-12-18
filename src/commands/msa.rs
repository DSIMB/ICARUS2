//! `icarus msa`: multiple flexible alignment of structures, through a
//! consensus model (`consensus`, the default) or around a center (`star`);
//! the report on the terminal and the output files in `-o DIR`.

use std::borrow::Cow;
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::cli::{Global, InputOpts, MsaArgs};
use crate::columns::{self, FormatMode, OutputSpec};
use crate::commands::common::{collect_files, is_structure_file, load};
use crate::db;
use crate::formats::msa::{self as fm, MsaFormat};
use crate::human;
use crate::mc::{self, McParams, Method};
use crate::mc_large::{self, Inputs};
use crate::msa::{self, CenterChoice};
use crate::outfiles::{self, AtomicFile};
use crate::prep::{prepare, PrepParams, Prepared};
use crate::progress::{JobContext, Progress};
use crate::resources::stage;
use crate::structure::Structure;

const WHAT: &str = "icarus msa";

/// Where the structures come from.
enum Source {
    File(PathBuf),
    Db(PathBuf),
}

/// One structure to align: a file, or a record of a database.
enum Item {
    File(PathBuf),
    Record(Arc<Path>, db::Record),
}

impl Item {
    /// The structure, prepared (with all its atoms when a file is read with
    /// `keep`).
    fn prepared(&self, keep: bool, input: &InputOpts, pp: &PrepParams) -> Result<Prepared> {
        match self {
            Item::File(p) => Ok(prepare(read(p, keep, input)?, pp)),
            Item::Record(p, r) => db::read_record(p, r),
        }
    }
}

fn read(p: &Path, keep: bool, input: &InputOpts) -> Result<Structure> {
    load(p, None, keep, input).with_context(|| format!("cannot read {}", p.display()))
}

/// The inputs: structure files, directories, list files and databases.
fn sources(inputs: &[PathBuf]) -> Result<Vec<Source>> {
    let mut v = Vec::new();
    for p in inputs {
        if db::is_db(p) {
            v.push(Source::Db(p.clone()));
        } else if p.is_dir() || !is_structure_file(p) {
            let files = collect_files(p).with_context(|| format!("cannot read {}", p.display()))?;
            anyhow::ensure!(!files.is_empty(), "no structure file in {}", p.display());
            v.extend(files.into_iter().map(Source::File));
        } else {
            v.push(Source::File(p.clone()));
        }
    }
    Ok(v)
}

fn read_names(path: &Path) -> Result<HashSet<String>> {
    Ok(std::fs::read_to_string(path)
        .with_context(|| format!("cannot read {}", path.display()))?
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.split_whitespace().next().unwrap_or(l).to_string())
        .collect())
}

/// Names identify the rows: two structures of one name are refused.
fn check_names<'a>(names: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut seen = HashSet::new();
    for n in names {
        if !seen.insert(n) {
            bail!("two structures are named {n}: names identify the rows of the alignment");
        }
    }
    Ok(())
}

/// The columns of the members' table that describe the alignment of each
/// member with its center or model: the 2.0 columns and the mode's
/// coverage. Those of its significance follow (`fm::MEMBER_COLUMNS`).
fn members_spec() -> Result<OutputSpec> {
    let cols: Vec<&str> = columns::LEGACY
        .into_iter()
        .chain([
            "mode",
            "alntmscore",
            "qcov",
            "tcov",
            "tm_rigid_q",
            "tm_rigid_t",
        ])
        .collect();
    OutputSpec::new(FormatMode::Tsv, Some(&cols.join(",")))
}

/// The files to write for `n` structures: `formats`; above `full_rows` rows
/// only those written for any number of rows (the others are refused when
/// they were asked for with --formats).
fn formats_for(
    formats: Vec<MsaFormat>,
    explicit: bool,
    n: usize,
    full_rows: usize,
    quiet: bool,
) -> Result<Vec<MsaFormat>> {
    if n <= full_rows {
        return Ok(formats);
    }
    let keys = |any_size: bool| -> String {
        let v: Vec<&str> = MsaFormat::ALL
            .into_iter()
            .filter(|f| f.any_size() == any_size)
            .map(|f| f.key())
            .collect();
        v.join(", ")
    };
    if explicit {
        let heavy: Vec<&str> = formats
            .iter()
            .filter(|f| !f.any_size())
            .map(|f| f.key())
            .collect();
        if !heavy.is_empty() {
            bail!(
                "--formats {}: not written for {n} structures; above {full_rows} rows the alignment is not held whole in memory and the files are {} only",
                heavy.join(","),
                keys(true)
            );
        }
        return Ok(formats);
    }
    human::status(
        quiet,
        WHAT,
        &format!(
            "{n} structures: above {full_rows} rows the files are {} (fasta on request with --formats; {} are not written)",
            MsaFormat::DEFAULT_LARGE.map(|f| f.key()).join(", "),
            keys(false)
        ),
    );
    Ok(MsaFormat::DEFAULT_LARGE.to_vec())
}

pub fn run(mut a: MsaArgs, g: &Global) -> Result<()> {
    if a.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(a.threads)
            .build_global()
            .ok();
    }
    if let Some(k) = a.part {
        return run_part(&a, g, k);
    }
    if a.join {
        return run_join(&a, g);
    }
    let formats = fm::select(a.formats.as_deref())?;
    let t0 = Instant::now();
    stage("start");

    // structures: the files are listed, the databases indexed
    let names = a.names.as_deref().map(read_names).transpose()?;
    for p in &mut a.inputs {
        *p = crate::fetch::local(p, WHAT, g.quiet)?;
    }
    let mut items: Vec<Item> = Vec::new();
    let mut any_db = false;
    for input in &a.inputs {
        for s in sources(std::slice::from_ref(input))? {
            match s {
                Source::File(p) => items.push(Item::File(p)),
                Source::Db(p) => {
                    any_db = true;
                    let p: Arc<Path> = p.into();
                    let kept = db::index_db(&p)?
                        .into_iter()
                        .filter(|r| names.as_ref().is_none_or(|n| n.contains(&r.name)));
                    items.extend(kept.map(|r| Item::Record(p.clone(), r)));
                }
            }
        }
    }
    if names.is_some() && !any_db {
        bail!("--names selects structures of a database (.icdb) input");
    }
    let n = items.len();
    anyhow::ensure!(
        n >= 2,
        "a multiple alignment needs at least 2 structures ({n} given)"
    );

    if let Some(parts) = a.split {
        return run_split(&a, g, items, formats, parts, t0);
    }

    // files
    let formats = formats_for(formats, a.formats.is_some(), n, a.full_rows, g.quiet)?;
    let plan: Vec<(MsaFormat, PathBuf)> = formats
        .iter()
        .map(|&f| (f, a.out_dir.join(format!("{}.{}", a.prefix, f.suffix()))))
        .collect();
    if plan
        .iter()
        .any(|(f, _)| matches!(f, MsaFormat::Pml | MsaFormat::Cxc))
    {
        crate::formats::check_script_file_name(&a.prefix)?;
    }
    let outs: Vec<PathBuf> = plan.iter().map(|(_, p)| p.clone()).collect();
    let input_refs: Vec<&Path> = a.inputs.iter().map(|p| p.as_path()).collect();
    outfiles::check_distinct(&outs, &input_refs)?;
    for d in outfiles::check_outputs(&outs, a.force)? {
        human::status(g.quiet, WHAT, &format!("created directory {}", d.display()));
    }
    let listed: Vec<(String, String)> = plan
        .iter()
        .map(|(f, p)| (p.display().to_string(), f.describe().to_string()))
        .collect();

    let ap = a.opts.params();
    let method = default_method(&a, ap.mode, g);
    if method == Method::Consensus && ap.mode != crate::align::Mode::Global {
        human::warn(
            g.quiet,
            &format!(
                "--method consensus is validated in global mode only; in {} mode its re-alignment keeps the scale of the shorter structure (--method star follows the mode throughout)",
                ap.mode.name()
            ),
        );
    }
    let o = msa::MsaOptions {
        full_rows: a.full_rows,
        ..msa::MsaOptions::default()
    };
    if method == Method::Consensus && n > a.full_rows {
        return run_large(&a, g, &items, &plan, &listed, &o, t0);
    }

    let keep = formats.contains(&MsaFormat::Pdb);
    let pp = PrepParams::default();
    let prog = Progress::start(
        WHAT,
        "structures",
        items.iter().filter(|x| matches!(x, Item::File(_))).count() as u64,
        0,
        &JobContext::default(),
        g.quiet,
    );
    let mut paths: Vec<Option<String>> = items
        .iter()
        .map(|x| match x {
            Item::File(p) => Some(p.display().to_string()),
            Item::Record(..) => None,
        })
        .collect();
    let loaded: Vec<Result<Prepared>> = items
        .par_iter()
        .map(|x| {
            let r = x.prepared(keep, &a.input, &pp);
            if matches!(x, Item::File(_)) {
                prog.inc(1);
            }
            r
        })
        .collect();
    prog.finish();
    let mut inputs: Vec<Prepared> = loaded.into_iter().collect::<Result<_>>()?;
    check_names(inputs.iter().map(|p| p.s.name.as_str()))?;
    stage("structures read and prepared");
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "{n} structures read in {}",
            human::duration(t0.elapsed().as_secs_f64())
        ),
    );

    let (m, choice) = match method {
        Method::Consensus => {
            if a.center.is_some() {
                bail!("--center chooses the center of --method star");
            }
            let mcp = McParams::default();
            human::status(
                g.quiet,
                WHAT,
                &format!(
                    "consensus model of {} seed structures; aligning the {n} structures to it",
                    mcp.sketch_seeds(n)
                ),
            );
            let prog = Progress::start(
                WHAT,
                "alignments",
                mc::alignments(n, &mcp),
                0,
                &JobContext::default(),
                g.quiet,
            );
            let r = mc::align(&mut inputs, &ap, &mcp, &o, &|| prog.inc(1));
            prog.finish();
            // the model, when there is one
            paths.resize(inputs.len(), None);
            r
        }
        Method::Star => {
            let (center, choice) = star_center(&a, &inputs, g)?;
            human::status(
                g.quiet,
                WHAT,
                &format!(
                    "center {} ({}); aligning {} members to it",
                    inputs[center].s.name,
                    match choice {
                        CenterChoice::Given => "--center",
                        _ => "medoid",
                    },
                    n - 1
                ),
            );
            let q = msa::member_params(&ap);
            let prog = Progress::start(
                WHAT,
                "members",
                n as u64,
                0,
                &JobContext::default(),
                g.quiet,
            );
            let results = msa::align_members(&inputs, center, &q, &|| prog.inc(1));
            prog.finish();
            (msa::build(&inputs, center, ap.mode, results, &o), choice)
        }
    };
    let elapsed = t0.elapsed().as_secs_f64();
    stage("alignment built");

    // files
    let pdb_name = plan
        .iter()
        .find(|(f, _)| *f == MsaFormat::Pdb)
        .and_then(|(_, p)| p.file_name())
        .map(|x| x.to_string_lossy().into_owned())
        .unwrap_or_default();
    for (f, path) in &plan {
        match f {
            MsaFormat::Report => {
                let txt = fm::report(&m, &inputs, &choice, &listed, Some(elapsed));
                outfiles::write_file_force(path, a.force, |w| w.write_all(txt.as_bytes()))?
            }
            MsaFormat::Fasta => {
                outfiles::write_file_force(path, a.force, |w| fm::write_fasta(&m, &inputs, w))?
            }
            MsaFormat::CoreFasta => {
                outfiles::write_file_force(path, a.force, |w| fm::write_core_fasta(&m, &inputs, w))?
            }
            MsaFormat::A3m => {
                outfiles::write_file_force(path, a.force, |w| fm::write_a3m(&m, &inputs, w))?
            }
            MsaFormat::Clustal => {
                outfiles::write_file_force(path, a.force, |w| fm::write_clustal(&m, &inputs, w))?
            }
            MsaFormat::Sto => {
                outfiles::write_file_force(path, a.force, |w| fm::write_sto(&m, &inputs, w))?
            }
            MsaFormat::Pdb => {
                outfiles::write_file_force(path, a.force, |w| fm::write_pdb(&m, &inputs, w))?
            }
            MsaFormat::Pml => outfiles::write_file_force(path, a.force, |w| {
                fm::write_pml(&m, &inputs, &pdb_name, w)
            })?,
            MsaFormat::Cxc => outfiles::write_file_force(path, a.force, |w| {
                fm::write_cxc(&m, &inputs, &pdb_name, w)
            })?,
            MsaFormat::Json => outfiles::write_file_force(path, a.force, |w| {
                fm::write_json(&m, &inputs, &paths, &choice, Some(elapsed * 1e3), w)
            })?,
            MsaFormat::Members => {
                let spec = members_spec()?;
                outfiles::write_file_force(path, a.force, |w| {
                    writeln!(w, "{}", fm::members_header(&spec))?;
                    for (k, r) in m.results.iter().enumerate() {
                        let x = &inputs[m.rows[k + 1].input];
                        writeln!(
                            w,
                            "{}\t{}",
                            spec.row(r, x, m.target(k, &inputs), 0.0)
                                .unwrap_or_default(),
                            fm::member_fields(
                                &m.members[k],
                                n,
                                &fm::closest_name(&m, &inputs, k + 1)
                            )
                        )?;
                    }
                    Ok(())
                })?
            }
        }
        stage(&format!("written: {}", f.key()));
    }
    if !g.quiet {
        print!(
            "{}",
            fm::report(&m, &inputs, &choice, &listed, Some(elapsed))
        );
    }
    Ok(())
}

/// The structures of a large alignment, read on demand.
struct OnDemand<'a> {
    items: &'a [Item],
    input: &'a InputOpts,
    prep: PrepParams,
}

impl Inputs for OnDemand<'_> {
    fn len(&self) -> usize {
        self.items.len()
    }

    fn sequence(&self, k: usize) -> Result<(String, Vec<u8>)> {
        let s = match &self.items[k] {
            Item::File(p) => read(p, false, self.input)?,
            Item::Record(p, r) => db::read_record(p, r)?.s,
        };
        Ok((s.name, s.seq))
    }

    fn prepared(&self, k: usize) -> Result<Cow<'_, Prepared>> {
        Ok(Cow::Owned(
            self.items[k].prepared(false, self.input, &self.prep)?,
        ))
    }
}

/// The method of a run: the one asked for; otherwise the consensus method, except where
/// only the star alignment applies: a center is given, or the mode is one
/// in which it is not validated.
fn default_method(a: &MsaArgs, mode: crate::align::Mode, g: &Global) -> Method {
    if let Some(m) = a.method {
        return m;
    }
    let why = if a.center.is_some() {
        "--center is given"
    } else if mode != crate::align::Mode::Global {
        "--method consensus is validated in global mode only"
    } else {
        return Method::Consensus;
    };
    human::status(g.quiet, WHAT, &format!("method star ({why})"));
    Method::Star
}

/// `--method consensus` above `--full-rows` structures (`mc_large`): the structures
/// are read twice and the rows written as the members are aligned.
fn run_large(
    a: &MsaArgs,
    g: &Global,
    items: &[Item],
    plan: &[(MsaFormat, PathBuf)],
    listed: &[(String, String)],
    o: &msa::MsaOptions,
    t0: Instant,
) -> Result<()> {
    if a.center.is_some() {
        bail!("--center chooses the center of --method star");
    }
    let n = items.len();
    let inputs = OnDemand {
        items,
        input: &a.input,
        prep: PrepParams::default(),
    };
    let sc = scan(&inputs, g, t0)?;
    let mcp = McParams::default();
    let p = a.opts.params();
    write_large(a.force, g, plan, listed, n, &mcp, t0, |out, tick| {
        mc_large::align(&inputs, sc, &p, &mcp, o, out, tick)
    })
}

/// The names and sketches of the inputs (`mc_large::scan`), their names
/// checked.
fn scan(inputs: &OnDemand, g: &Global, t0: Instant) -> Result<mc_large::Scan> {
    let n = inputs.len();
    let prog = Progress::start(
        WHAT,
        "structures",
        n as u64,
        0,
        &JobContext::default(),
        g.quiet,
    );
    let sc = mc_large::scan(inputs, &|| prog.inc(1))?;
    prog.finish();
    check_names(sc.names.iter().map(String::as_str))?;
    stage("structures scanned");
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "{n} structures scanned in {}",
            human::duration(t0.elapsed().as_secs_f64())
        ),
    );
    Ok(sc)
}

/// The files of a large alignment (`plan`, listed in the report as
/// `listed`) from `align`, given where its rows go and what to call after
/// each alignment; `t0`: when the command started.
#[allow(clippy::too_many_arguments)]
fn write_large(
    force: bool,
    g: &Global,
    plan: &[(MsaFormat, PathBuf)],
    listed: &[(String, String)],
    n: usize,
    mcp: &McParams,
    t0: Instant,
    align: impl FnOnce(mc_large::Outputs, &(dyn Fn() + Sync)) -> Result<mc_large::Large>,
) -> Result<()> {
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "consensus model of {} seed structures; aligning the {n} structures to it",
            mcp.sketch_seeds(n)
        ),
    );
    let path = |f: MsaFormat| plan.iter().find(|(x, _)| *x == f).map(|(_, p)| p);
    let open = |f: MsaFormat| -> Result<Option<AtomicFile>> {
        path(f)
            .map(|p| AtomicFile::create_with_force(p, force))
            .transpose()
    };
    let mut a3m = open(MsaFormat::A3m)?;
    let mut members = open(MsaFormat::Members)?;
    let spec = members_spec()?;
    let prog = Progress::start(
        WHAT,
        "alignments",
        mc::alignments(n, mcp),
        0,
        &JobContext::default(),
        g.quiet,
    );
    let m = align(
        mc_large::Outputs {
            a3m: a3m.as_mut().map(|w| w as &mut dyn Write),
            members: members.as_mut().map(|w| (w as &mut dyn Write, &spec)),
            keep_rows: path(MsaFormat::Fasta).is_some(),
        },
        &|| prog.inc(1),
    )?;
    prog.finish();
    let elapsed = t0.elapsed().as_secs_f64();
    stage("alignment built");

    for w in [a3m, members].into_iter().flatten() {
        w.commit()?;
    }
    if let Some(p) = path(MsaFormat::Fasta) {
        outfiles::write_file_force(p, force, |w| fm::write_fasta_large(&m, w))?;
        stage("written: fasta");
    }
    let txt = fm::report_large(&m, listed, Some(elapsed));
    if let Some(p) = path(MsaFormat::Report) {
        outfiles::write_file_force(p, force, |w| w.write_all(txt.as_bytes()))?;
    }
    if !g.quiet {
        print!("{txt}");
    }
    Ok(())
}

/// A split alignment (`--split`): what its parts and its join need, saved
/// where its model is built (`parts_dir`). The paths of the structures are
/// relative to that folder, so that a machine that mounts the disk
/// elsewhere finds them.
#[derive(serde::Serialize, serde::Deserialize)]
struct Plan {
    version: String,
    /// Identifies the plan in the files of its parts.
    id: u64,
    items: Vec<PlanItem>,
    min_plddt: Option<f32>,
    #[serde(default)]
    input_model: Option<usize>,
    params: crate::align::AlignParams,
    mc: McParams,
    /// The files to write (`MsaFormat::key`).
    formats: Vec<String>,
    prefix: String,
    /// The inputs of each part (seeds left out: their rows are in `model`).
    parts: Vec<(usize, usize)>,
    model: mc_large::SplitModel,
}

#[derive(serde::Serialize, serde::Deserialize)]
enum PlanItem {
    File(PathBuf),
    Record(PathBuf, db::Record),
}

/// The head of the file of a part.
#[derive(serde::Serialize, serde::Deserialize)]
struct PartHead {
    id: u64,
    part: usize,
    start: usize,
    end: usize,
    rows: usize,
}

/// The folder of the plan and parts of a split alignment.
fn parts_dir(out_dir: &Path, prefix: &str) -> PathBuf {
    out_dir.join(format!("{prefix}.parts"))
}

fn part_path(dir: &Path, k: usize) -> PathBuf {
    dir.join(format!("part_{k:05}.bin.gz"))
}

/// `path` relative to the folder `base` (both made absolute; `..` steps
/// where they part).
fn relative(base: &Path, path: &Path) -> Result<PathBuf> {
    let b =
        std::fs::canonicalize(base).with_context(|| format!("cannot read {}", base.display()))?;
    let p =
        std::fs::canonicalize(path).with_context(|| format!("cannot read {}", path.display()))?;
    let (bc, pc): (Vec<_>, Vec<_>) = (b.components().collect(), p.components().collect());
    let common = bc.iter().zip(&pc).take_while(|(x, y)| x == y).count();
    let mut out = PathBuf::new();
    for _ in common..bc.len() {
        out.push("..");
    }
    for c in &pc[common..] {
        out.push(c);
    }
    Ok(out)
}

fn read_plan(dir: &Path) -> Result<Plan> {
    let f = dir.join("plan.bin.gz");
    let open = || -> Result<_> {
        let r = std::io::BufReader::new(
            std::fs::File::open(&f)
                .with_context(|| format!("cannot read {} (made by --split)", f.display()))?,
        );
        Ok(flate2::read::GzDecoder::new(r))
    };
    // the version first (the first field of the plan): the layout of the other fields may differ between versions
    let version: String = bincode::deserialize_from(open()?)
        .with_context(|| format!("cannot read the plan {}", f.display()))?;
    anyhow::ensure!(
        version == env!("CARGO_PKG_VERSION"),
        "{} was made by icarus {}; this is icarus {}: split the alignment again",
        f.display(),
        version,
        env!("CARGO_PKG_VERSION")
    );
    let plan: Plan = bincode::deserialize_from(open()?)
        .with_context(|| format!("cannot read the plan {}", f.display()))?;
    Ok(plan)
}

/// The structures of a plan, read from the folder of the plan.
fn plan_items(dir: &Path, plan: &Plan) -> Vec<Item> {
    let mut dbs: std::collections::HashMap<PathBuf, Arc<Path>> = Default::default();
    plan.items
        .iter()
        .map(|it| match it {
            PlanItem::File(p) => Item::File(dir.join(p)),
            PlanItem::Record(p, r) => {
                let p = dbs.entry(p.clone()).or_insert_with(|| dir.join(p).into());
                Item::Record(p.clone(), r.clone())
            }
        })
        .collect()
}

/// `--split N`: the model is built here, and saved with the plan of the
/// parts; the parts then align the other structures (`run_part`).
fn run_split(
    a: &MsaArgs,
    g: &Global,
    items: Vec<Item>,
    formats: Vec<MsaFormat>,
    parts: usize,
    t0: Instant,
) -> Result<()> {
    anyhow::ensure!(parts >= 1, "--split needs at least 1 part");
    if a.center.is_some() || a.method == Some(Method::Star) {
        bail!("--split splits --method consensus (no --center)");
    }
    let n = items.len();
    // the files of a large alignment, whatever the number of structures
    let formats = formats_for(formats, a.formats.is_some(), n, 0, true)?;
    let dir = parts_dir(&a.out_dir, &a.prefix);
    std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let plan_file = dir.join("plan.bin.gz");
    anyhow::ensure!(
        a.force || !plan_file.exists(),
        "{} exists (use --force to overwrite it)",
        plan_file.display()
    );
    let inputs = OnDemand {
        items: &items,
        input: &a.input,
        prep: PrepParams::default(),
    };
    let sc = scan(&inputs, g, t0)?;
    let mcp = McParams::default();
    let p = a.opts.params();
    if p.mode != crate::align::Mode::Global {
        human::warn(
            g.quiet,
            "--method consensus is validated in global mode only",
        );
    }
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "consensus model of {} seed structures; the {n} structures in {parts} parts",
            mcp.sketch_seeds(n)
        ),
    );
    let o = msa::MsaOptions {
        full_rows: 0,
        ..msa::MsaOptions::default()
    };
    let spec = members_spec()?;
    let members = formats.contains(&MsaFormat::Members);
    let model =
        mc_large::SplitModel::build(&inputs, sc, &p, &mcp, &o, members.then_some(&spec), &|| ())?;
    stage("consensus: the model of the parts");
    // the parts: contiguous ranges of inputs
    let ranges: Vec<(usize, usize)> = (0..parts)
        .map(|k| (k * n / parts, (k + 1) * n / parts))
        .collect();
    let plan_items = items
        .iter()
        .map(|it| -> Result<PlanItem> {
            Ok(match it {
                Item::File(p) => PlanItem::File(relative(&dir, p)?),
                Item::Record(p, r) => PlanItem::Record(relative(&dir, p)?, r.clone()),
            })
        })
        .collect::<Result<_>>()?;
    let id = {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        t ^ ((std::process::id() as u64) << 32)
    };
    let plan = Plan {
        version: env!("CARGO_PKG_VERSION").to_string(),
        id,
        items: plan_items,
        min_plddt: a.input.min_plddt,
        input_model: a.input.model,
        params: p,
        mc: mcp,
        formats: formats.iter().map(|f| f.key().to_string()).collect(),
        prefix: a.prefix.clone(),
        parts: ranges,
        model,
    };
    let mut f = AtomicFile::create_with_force(&plan_file, true)?;
    {
        let mut z = flate2::write::GzEncoder::new(&mut f, flate2::Compression::fast());
        bincode::serialize_into(&mut z, &plan)?;
        z.finish()?;
    }
    f.commit()?;
    let out = a.out_dir.display();
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "model built in {}; plan of {parts} parts in {}",
            human::duration(t0.elapsed().as_secs_f64()),
            dir.display()
        ),
    );
    if !g.quiet {
        println!(
            "Next, on any machines that reach {out} and the structures:\n  \
             icarus msa --part K -o {out}{prefix}   for K = 1 to {parts} (each part on its own)\n\
             then, once every part is done:\n  \
             icarus msa --join -o {out}{prefix}",
            prefix = if a.prefix == "msa" {
                String::new()
            } else {
                format!(" --prefix {}", a.prefix)
            }
        );
    }
    Ok(())
}

/// `--part K`: the structures of part K of a split alignment aligned onto
/// its model, their rows saved for the join.
fn run_part(a: &MsaArgs, g: &Global, k: usize) -> Result<()> {
    let t0 = Instant::now();
    let dir = parts_dir(&a.out_dir, &a.prefix);
    let plan = read_plan(&dir)?;
    anyhow::ensure!(
        (1..=plan.parts.len()).contains(&k),
        "--part {k}: the plan has parts 1 to {}",
        plan.parts.len()
    );
    let (start, end) = plan.parts[k - 1];
    let items = plan_items(&dir, &plan);
    let input = InputOpts {
        min_plddt: plan.min_plddt,
        model: plan.input_model,
    };
    let inputs = OnDemand {
        items: &items,
        input: &input,
        prep: PrepParams::default(),
    };
    let sd = plan.model.seeded(&inputs, &plan.params, &plan.mc)?;
    let spec = members_spec()?;
    let members = plan.formats.iter().any(|f| f == MsaFormat::Members.key());
    let rows = mc_large::Rows::new(
        &sd,
        items.len(),
        &plan.params,
        &plan.mc,
        members.then_some(&spec),
    );
    let todo: Vec<usize> = (start..end).filter(|&i| !sd.is_seed(i)).collect();
    let prog = Progress::start(
        &format!("{WHAT} (part {k})"),
        "structures",
        todo.len() as u64,
        0,
        &JobContext::default(),
        g.quiet,
    );
    let path = part_path(&dir, k);
    let mut f = AtomicFile::create_with_force(&path, true)?;
    {
        let mut z = flate2::write::GzEncoder::new(&mut f, flate2::Compression::fast());
        let head = PartHead {
            id: plan.id,
            part: k,
            start,
            end,
            rows: todo.len(),
        };
        bincode::serialize_into(&mut z, &head)?;
        for chunk in todo.chunks(mc_large::CHUNK) {
            let done: Vec<(mc_large::One, [f64; 2])> = chunk
                .par_iter()
                .map_init(crate::dp::DpWork::default, |wk, &i| -> Result<_> {
                    let x = inputs.prepared(i)?;
                    let r = rows.one(i, &x, wk, &|| ());
                    prog.inc(1);
                    Ok(r)
                })
                .collect::<Result<_>>()?;
            for (&i, (one, fit)) in chunk.iter().zip(done) {
                bincode::serialize_into(&mut z, &(i, one, fit))?;
            }
        }
        z.finish()?;
    }
    f.commit()?;
    prog.finish();
    human::status(
        g.quiet,
        WHAT,
        &format!(
            "part {k} of {}: {} structures aligned in {} ({})",
            plan.parts.len(),
            todo.len(),
            human::duration(t0.elapsed().as_secs_f64()),
            path.display()
        ),
    );
    Ok(())
}

/// The rows of a split alignment in input order: those of the seeds, from
/// the plan, and the others from the files of the parts.
struct Joined {
    dir: PathBuf,
    id: u64,
    parts: Vec<(usize, usize)>,
    next: usize,
    current: Option<(
        flate2::read::GzDecoder<std::io::BufReader<std::fs::File>>,
        usize,
    )>,
    seeds: std::collections::HashMap<usize, (mc_large::One, [f64; 2])>,
}

impl Joined {
    fn take(&mut self, range: std::ops::Range<usize>) -> Result<Vec<(mc_large::One, [f64; 2])>> {
        let mut out = Vec::with_capacity(range.len());
        for i in range {
            if let Some(x) = self.seeds.remove(&i) {
                out.push(x);
                continue;
            }
            loop {
                if let Some((r, left)) = &mut self.current {
                    if *left > 0 {
                        let (j, one, fit): (usize, mc_large::One, [f64; 2]) =
                            bincode::deserialize_from(r)?;
                        *left -= 1;
                        anyhow::ensure!(j == i, "part files out of order: {j} for {i}");
                        out.push((one, fit));
                        break;
                    }
                }
                let k = self.next + 1;
                anyhow::ensure!(k <= self.parts.len(), "no part holds structure {}", i + 1);
                let path = part_path(&self.dir, k);
                let file = std::fs::File::open(&path).with_context(|| {
                    format!(
                        "part {k} is missing ({}): run icarus msa --part {k}",
                        path.display()
                    )
                })?;
                let mut z = flate2::read::GzDecoder::new(std::io::BufReader::new(file));
                let head: PartHead = bincode::deserialize_from(&mut z)
                    .with_context(|| format!("cannot read {}", path.display()))?;
                anyhow::ensure!(
                    head.id == self.id
                        && head.part == k
                        && (head.start, head.end) == self.parts[k - 1],
                    "{} is not a part of this plan: run icarus msa --part {k} again",
                    path.display()
                );
                self.current = Some((z, head.rows));
                self.next += 1;
            }
        }
        Ok(out)
    }
}

/// `--join`: the rows of the parts of a split alignment, laid out as one
/// alignment, and its files written (those of a large alignment).
fn run_join(a: &MsaArgs, g: &Global) -> Result<()> {
    let t0 = Instant::now();
    let dir = parts_dir(&a.out_dir, &a.prefix);
    let mut plan = read_plan(&dir)?;
    let formats = fm::select(Some(&plan.formats.join(",")))?;
    let files: Vec<(MsaFormat, PathBuf)> = formats
        .iter()
        .map(|&f| (f, a.out_dir.join(format!("{}.{}", plan.prefix, f.suffix()))))
        .collect();
    let outs: Vec<PathBuf> = files.iter().map(|(_, p)| p.clone()).collect();
    outfiles::check_outputs(&outs, a.force)?;
    let listed: Vec<(String, String)> = files
        .iter()
        .map(|(f, p)| (p.display().to_string(), f.describe().to_string()))
        .collect();
    let items = plan_items(&dir, &plan);
    let input = InputOpts {
        min_plddt: plan.min_plddt,
        model: plan.input_model,
    };
    let inputs = OnDemand {
        items: &items,
        input: &input,
        prep: PrepParams::default(),
    };
    let n = items.len();
    let sd = plan.model.seeded(&inputs, &plan.params, &plan.mc)?;
    let sc = plan.model.scan();
    let mut joined = Joined {
        dir: dir.clone(),
        id: plan.id,
        parts: plan.parts.clone(),
        next: 0,
        current: None,
        seeds: plan.model.seed_rows(),
    };
    let o = msa::MsaOptions {
        full_rows: 0,
        ..msa::MsaOptions::default()
    };
    let (params, mcp) = (plan.params.clone(), plan.mc);
    write_large(a.force, g, &files, &listed, n, &mcp, t0, |out, _| {
        mc_large::finish(&inputs, sc, &sd, &params, &mcp, &o, out, &mut |r| {
            joined.take(r)
        })
    })
}

/// The center of `--method star`: `--center`, or the medoid.
fn star_center(a: &MsaArgs, inputs: &[Prepared], g: &Global) -> Result<(usize, CenterChoice)> {
    if let Some(c) = &a.center {
        let k = inputs
            .iter()
            .position(|p| &p.s.name == c)
            .with_context(|| format!("--center {c}: no structure of that name"))?;
        return Ok((k, CenterChoice::Given));
    }
    // the medoid is found on lighter alignments (one peeling direction)
    let fp = a.opts.params().one_direction();
    let sample = msa::medoid_sample(inputs.len());
    let jobs = msa::medoid_jobs(&sample, fp.mode).len();
    let prog = Progress::start(
        &format!("{WHAT} (medoid)"),
        "pairs",
        jobs as u64,
        0,
        &JobContext::default(),
        g.quiet,
    );
    let r = msa::medoid(inputs, &fp, &|| prog.inc(1));
    prog.finish();
    Ok(r)
}

#[cfg(test)]
mod plan_tests {
    use std::io::Write;

    /// A plan of another version is refused by its version, whatever the layout of its other fields.
    #[test]
    fn a_plan_of_another_version_is_refused_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let mut z = flate2::write::GzEncoder::new(
            std::fs::File::create(dir.path().join("plan.bin.gz")).unwrap(),
            flate2::Compression::fast(),
        );
        z.write_all(&bincode::serialize(&("2.7.1".to_string(), 7u64, vec![1u8, 2, 3])).unwrap())
            .unwrap();
        z.finish().unwrap();
        let e = super::read_plan(dir.path())
            .err()
            .expect("refused")
            .to_string();
        assert!(e.contains("was made by icarus 2.7.1"), "{e}");
    }
}
