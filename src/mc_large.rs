//! The consensus method on many structures (more than `msa::FULL_ROWS`), in time linear
//! in their number and memory O(structures x model length) with a constant
//! of one byte.
//!
//! The structures are read twice. `scan` keeps their names and the sketches
//! the seeds are chosen from. `align` builds the model from the seeds
//! (`mc::Seeded`, as for a small set) and aligns the members onto it
//! `CHUNK` at a time: each one is read, prepared, aligned and reduced to
//! what the outputs need — its scores (`Member`) and its row as text —
//! before the next one takes its place, so that only the seeds, the model
//! and the structures being aligned (one per thread) are in memory. A3M rows
//! and the members' table are written as the chunks finish, or once every
//! structure is aligned when some may follow another model (`mc::others`):
//! the rows are then held as text until the columns are known. The
//! significance of a member (`msa::MemberSig`) is that of the in-memory
//! path: `mc::Tested` counts the same alignments.
//!
//! Insertions are not aligned to each other: the columns are the model
//! positions any member holds and, after each of them, the stacked insertion
//! columns of `msa::stack_runs`. The two scores of the alignment are means
//! over samples of rows (`msa::score_samples`), the only rows whose
//! coordinates are kept.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::Write;

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::align::{AlignParams, Mode};
use crate::columns::OutputSpec;
use crate::dp::DpWork;
use crate::evalue::PValue;
use crate::formats::msa as fm;
use crate::geom::{dist, V3};
use crate::mc::{net, others, seeded, sketch, McParams, Seeded, SeededPlan, Sketch, Tested};
use crate::msa::{self, CenterChoice, MemberSig, MsaOptions, MsaScores, Row};
use crate::prep::Prepared;
use crate::resources::stage;
use crate::summary::{self, Topology};

/// Members aligned between two writes of the outputs.
pub const CHUNK: usize = 4096;

/// The structures to align, read on demand.
pub trait Inputs: Sync {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Name and sequence of input `k`.
    fn sequence(&self, k: usize) -> Result<(String, Vec<u8>)>;
    /// Input `k`, prepared.
    fn prepared(&self, k: usize) -> Result<Cow<'_, Prepared>>;
}

/// First pass over the inputs: their names and sketches.
pub struct Scan {
    pub names: Vec<String>,
    sketches: Vec<Sketch>,
}

/// Read every input once (`tick` after each).
pub fn scan(inputs: &dyn Inputs, tick: &(dyn Fn() + Sync)) -> Result<Scan> {
    let v: Vec<(String, Sketch)> = (0..inputs.len())
        .into_par_iter()
        .map(|k| {
            let (name, seq) = inputs.sequence(k)?;
            tick();
            Ok((name, sketch(&seq)))
        })
        .collect::<Result<_>>()?;
    let (names, sketches) = v.into_iter().unzip();
    Ok(Scan { names, sketches })
}

/// A set split in parts (`icarus msa --split`), as it is kept where its
/// model is built: the inputs' names and sketches, the model, and the rows
/// of its seeds (their alignments onto the model are corrected by the votes
/// of the seeds, which only that step has). The parts align the other
/// inputs (`Rows`); the join reads them in input order (`finish`).
#[derive(serde::Serialize, serde::Deserialize)]
pub struct SplitModel {
    names: Vec<String>,
    /// The sketches one after the other (`mc::SKETCH` values each).
    sketches: Vec<u32>,
    seeded: SeededPlan,
    seeds: Vec<(usize, One, [f64; 2])>,
}

impl SplitModel {
    /// The model of `inputs` (scanned: `sc`) and the rows of its seeds.
    /// `spec`: the members' table, when it is written.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        inputs: &dyn Inputs,
        sc: Scan,
        p: &AlignParams,
        mc: &McParams,
        o: &MsaOptions,
        spec: Option<&OutputSpec>,
        tick: &(dyn Fn() + Sync),
    ) -> Result<Self> {
        let sd = model(inputs, &sc, p, mc, o, tick)?;
        let rows = Rows::new(&sd, inputs.len(), p, mc, spec);
        let mut seeds: Vec<usize> = sd.seeds.clone();
        seeds.sort_unstable();
        let rows: Vec<(usize, One, [f64; 2])> = seeds
            .par_iter()
            .map_init(DpWork::default, |wk, &k| -> Result<_> {
                let (one, fit) = rows.one(k, &*inputs.prepared(k)?, wk, tick);
                Ok((k, one, fit))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            names: sc.names,
            sketches: sc.sketches.iter().flat_map(|x| x.0).collect(),
            seeded: sd.plan(),
            seeds: rows,
        })
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The scan the model was built from.
    pub fn scan(&self) -> Scan {
        Scan {
            names: self.names.clone(),
            sketches: self
                .sketches
                .chunks(crate::mc::SKETCH)
                .map(|c| Sketch(c.try_into().expect("a sketch")))
                .collect(),
        }
    }

    /// The model, as it aligns the inputs that are no seeds.
    pub fn seeded(&self, inputs: &dyn Inputs, p: &AlignParams, mc: &McParams) -> Result<Seeded> {
        Seeded::from_plan(self.seeded.clone(), p, mc, &|k| inputs.prepared(k))
    }

    /// The rows of the seeds, by input.
    pub fn seed_rows(&mut self) -> HashMap<usize, (One, [f64; 2])> {
        std::mem::take(&mut self.seeds)
            .into_iter()
            .map(|(k, one, fit)| (k, (one, fit)))
            .collect()
    }
}

/// What the report and the sequence headers say of one member.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Member {
    pub length: usize,
    pub tm_flex: f64,
    pub tm_rigid: f64,
    /// Rigid TM-score normalised by the member's own length (avoids penalising
    /// shorter members against a longer consensus model).
    #[serde(default)]
    pub tm_rigid_member: f64,
    /// Fraction of the center / consensus model aligned within 5 Å (`tcov`).
    #[serde(default)]
    pub model_cov: f64,
    pub bodies: usize,
    pub n_core: usize,
    pub rmsd_core: f64,
    /// ln of the E-value of the member (`sig`, for the structures of the
    /// set).
    pub ln_evalue: f64,
    pub sig: MemberSig,
    pub topology: Topology,
}

/// A large alignment around a consensus model: one row per input, in input
/// order.
pub struct Large {
    pub mode: Mode,
    pub names: Vec<String>,
    pub members: Vec<Member>,
    /// Name of the model and how it was built.
    pub model: String,
    /// Names of the consensus models the members are aligned to: the first,
    /// then the others (`msa::Closest::Model`).
    pub models: Vec<String>,
    pub choice: CenterChoice,
    pub scores: MsaScores,
    /// Members holding each model position.
    pub occupancy: Vec<u32>,
    /// Insertion columns before the first model position (`width[0]`) and
    /// after each one: the longest insertion of a member there.
    pub width: Vec<u32>,
    /// The rows as text (`Row::a3m` without the residues outside a local
    /// hit), when `Outputs::keep_rows`.
    pub rows: Vec<Box<[u8]>>,
}

/// Where the rows go as the members are aligned.
pub struct Outputs<'a> {
    pub a3m: Option<&'a mut dyn Write>,
    /// The members' table and the columns of the alignments (those of the
    /// significance follow: `formats::msa::MEMBER_COLUMNS`).
    pub members: Option<(&'a mut dyn Write, &'a OutputSpec)>,
    /// Keep the rows in the alignment (the FASTA is written from them).
    pub keep_rows: bool,
}

/// One member, aligned: what the outputs keep of it.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct One {
    member: Member,
    a3m: String,
    /// `a3m` without the residues outside a local hit, when it differs.
    cols: Option<String>,
    /// Model positions it holds within `msa::CORE_DIST`.
    near: Vec<u32>,
    /// The columns of its alignment in the members' table.
    tsv: Option<String>,
    /// P-value of its alignment to the model, when the model was built
    /// without it (`mc::Seeded::onto`).
    onto: Option<PValue>,
    /// Its row and its C-alpha coordinates, when a score sample holds it.
    sample: Option<(Row, Vec<V3>)>,
}

/// Count a row (`Row::a3m` text) in the occupancy of the model positions and
/// in the widths of the insertion columns.
fn tally(text: &[u8], occupancy: &mut [u32], width: &mut [u32]) {
    let (mut j, mut run) = (0, 0u32);
    for &c in text {
        if c.is_ascii_lowercase() {
            run += 1;
            continue;
        }
        width[j] = width[j].max(run);
        run = 0;
        occupancy[j] += (c != b'-') as u32;
        j += 1;
    }
    width[j] = width[j].max(run);
}

/// A row in the columns of a model (`Row::a3m` text) as a row in those of
/// the root of several models: `to` the position in the root, of `len`
/// positions, of each position of the model. An insertion stays after the
/// position it follows.
fn spread(text: &[u8], to: &[usize], len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() + len - to.len());
    let (mut j, mut at) = (0, 0);
    for &c in text {
        if !c.is_ascii_lowercase() {
            out.resize(out.len() + to[j] - at, b'-');
            at = to[j] + 1;
            j += 1;
        }
        out.push(c);
    }
    out.resize(out.len() + len - at, b'-');
    out
}

/// One member (`x`, input `k`) from its alignment `r` to the model `mp`;
/// `n` structures in all, `sample`: a score sample holds it; `onto`: the
/// P-value of the alignment when the model was built without the member.
fn one_row(
    k: usize,
    x: &Prepared,
    r: &crate::align::PairResult,
    mp: &Prepared,
    n: usize,
    spec: Option<&OutputSpec>,
    sample: bool,
    onto: Option<PValue>,
) -> One {
    let l = mp.len();
    // (onto a model: no probability of homology, as `msa::build_on_model`)
    let s = summary::build_no_prob(r, x, mp, [None, None]).with_db_size(n as u64);
    let mut row = msa::member_row(k, &s, x, l);
    let near = (0..l)
        .filter(|&j| {
            row.matched[j].is_some_and(|i| dist(&row.xyz[i], &mp.s.ca[j]) <= msa::CORE_DIST)
        })
        .map(|j| j as u32)
        .collect();
    row.body = Vec::new();
    One {
        member: Member {
            length: x.len(),
            tm_flex: s.scores.tm_flex,
            tm_rigid: s.scores.tm_rigid,
            tm_rigid_member: s.scores.tm_rigid_1,
            model_cov: s.scores.tcov,
            bodies: s.bodies.len(),
            n_core: s.scores.n_core,
            rmsd_core: s.scores.rmsd_core,
            // (set when every alignment of the member is known)
            ln_evalue: 0.0,
            sig: MemberSig::none(),
            topology: s.topology,
        },
        a3m: row.a3m(&x.s.seq, true),
        cols: row
            .outside
            .contains(&true)
            .then(|| row.a3m(&x.s.seq, false)),
        near,
        tsv: spec.map(|sp| sp.row(r, x, mp, 0.0).unwrap_or_default()),
        onto,
        sample: sample.then(|| (row, x.s.ca.clone())),
    }
}

/// The consensus method on `inputs` (scanned: `sc`). `p`: the alignment parameters
/// (mode, preset); `tick` is called after each pairwise alignment.
pub fn align(
    inputs: &dyn Inputs,
    sc: Scan,
    p: &AlignParams,
    mc: &McParams,
    o: &MsaOptions,
    out: Outputs,
    tick: &(dyn Fn() + Sync),
) -> Result<Large> {
    let sd = model(inputs, &sc, p, mc, o, tick)?;
    let spec = out.members.as_ref().map(|(_, s)| *s);
    let rows = Rows::new(&sd, inputs.len(), p, mc, spec);
    finish(inputs, sc, &sd, p, mc, o, out, &mut |range| {
        rows.align(inputs, range, tick)
    })
}

/// The seeds of `inputs` (scanned: `sc`) and the consensus model built from
/// them, named apart from the inputs.
pub fn model(
    inputs: &dyn Inputs,
    sc: &Scan,
    p: &AlignParams,
    mc: &McParams,
    o: &MsaOptions,
    tick: &(dyn Fn() + Sync),
) -> Result<Seeded> {
    let get = |k: usize| inputs.prepared(k);
    let mut sd = seeded(inputs.len(), &sc.sketches, &get, p, mc, o, tick)?;
    sd.name_model(|name| sc.names.iter().any(|x| x == name));
    Ok(sd)
}

/// How each of `n` inputs is aligned onto the model of `sd` and reduced to
/// its row (`One`), with its fit and what it scores above chance when other
/// models may be built (`mc::net`). `spec`: the members' table, when it is
/// written.
pub struct Rows<'a> {
    sd: &'a Seeded,
    n: usize,
    nest: bool,
    in_sample: Vec<bool>,
    spec: Option<&'a OutputSpec>,
}

impl<'a> Rows<'a> {
    pub fn new(
        sd: &'a Seeded,
        n: usize,
        p: &AlignParams,
        mc: &McParams,
        spec: Option<&'a OutputSpec>,
    ) -> Self {
        let sampled = n > msa::EXACT_ROWS;
        let mut in_sample = vec![!sampled; n];
        if sampled {
            for &k in msa::score_samples(n).iter().flatten() {
                in_sample[k] = true;
            }
        }
        Self {
            sd,
            n,
            nest: nests(sd, n, p, mc),
            in_sample,
            spec,
        }
    }

    /// Input `k` (`x`), aligned.
    pub fn one(
        &self,
        k: usize,
        x: &Prepared,
        wk: &mut DpWork,
        tick: &(dyn Fn() + Sync),
    ) -> (One, [f64; 2]) {
        let sd = self.sd;
        let r = sd.member(k, x, wk, tick);
        let fit = if self.nest {
            [sd.fit(&r, x), net(&r, x)]
        } else {
            [1.0; 2]
        };
        let onto = (!sd.is_seed(k)).then(|| sd.onto(&r, x));
        let mp = &sd.model.prepared;
        let row = one_row(k, x, &r, mp, self.n, self.spec, self.in_sample[k], onto);
        (row, fit)
    }

    /// The inputs of `range`, in parallel.
    pub fn align(
        &self,
        inputs: &dyn Inputs,
        range: std::ops::Range<usize>,
        tick: &(dyn Fn() + Sync),
    ) -> Result<Vec<(One, [f64; 2])>> {
        range
            .into_par_iter()
            .map_init(DpWork::default, |wk, k| {
                Ok(self.one(k, &*inputs.prepared(k)?, wk, tick))
            })
            .collect()
    }
}

/// Other models may be built, which a structure the first one fits poorly
/// may follow: the rows are then held until the columns are known.
fn nests(sd: &Seeded, n: usize, p: &AlignParams, mc: &McParams) -> bool {
    mc.own_model > 0.0 && p.mode == Mode::Global && n > sd.seeds.len()
}

/// The members of a set, in input order, `CHUNK` at a time: aligned here, or
/// read from the parts of a split alignment.
pub type Source<'a> = dyn FnMut(std::ops::Range<usize>) -> Result<Vec<(One, [f64; 2])>> + 'a;

/// The alignment of `inputs` (scanned: `sc`) around the model of `sd`,
/// whose members `members` gives, written to `out`: the members' rows, the
/// other models and the structures that follow them, the columns of all.
#[allow(clippy::too_many_arguments)]
pub fn finish(
    inputs: &dyn Inputs,
    sc: Scan,
    sd: &Seeded,
    p: &AlignParams,
    mc: &McParams,
    o: &MsaOptions,
    mut out: Outputs,
    members_of: &mut Source,
) -> Result<Large> {
    let n = inputs.len();
    let Scan { names, sketches } = sc;
    let get = |k: usize| inputs.prepared(k);
    let mp = &sd.model.prepared;
    let l = mp.len();
    // other models may be built, which a structure this one fits poorly may
    // follow: the rows are then held until the columns are known
    let nest = nests(sd, n, p, mc);
    // what the significance of each structure counts (`mc::Tested`)
    let mut tested = Tested::new(n, p.mode);
    tested.pairs(&sd.tests);
    let waits = |fit: f64| nest && fit < mc.follow.max(mc.own_model);
    let sampled = n > msa::EXACT_ROWS;
    let spec = out.members.as_ref().map(|(_, s)| *s);
    let in_sample = Rows::new(sd, n, p, mc, spec).in_sample;
    // the columns of the significance of a member; `models`: the names of
    // the consensus models, the first, then the others
    let fields = |g: &MemberSig, models: &[String]| {
        fm::member_fields(g, n, &fm::closest_of(g.closest, &names, models))
    };

    let mut members = Vec::with_capacity(n);
    let mut occupancy = vec![0u32; l];
    let mut near = vec![0u32; l];
    let mut width = vec![0u32; l + 1];
    let mut rows: Vec<Box<[u8]>> = Vec::new();
    let mut kept: HashMap<usize, (Row, Vec<V3>)> = HashMap::new();
    // with `nest`: every row's lines, and what the rows that wait hold near
    let mut tsvs: Vec<String> = Vec::new();
    let mut fits: Vec<f64> = Vec::new();
    let mut nets: Vec<f64> = Vec::new();
    let mut waiting: HashMap<usize, Vec<u32>> = HashMap::new();
    let hold = nest && (out.a3m.is_some() || out.keep_rows);
    if let Some((w, sp)) = &mut out.members {
        writeln!(w, "{}", fm::members_header(sp))?;
    }
    for lo in (0..n).step_by(CHUNK) {
        let chunk = members_of(lo..n.min(lo + CHUNK))?;
        for (k, (mut x, [fit, above])) in (lo..).zip(chunk) {
            if let Some(pv) = x.onto {
                tested.model(k, 0, pv);
            }
            if !nest {
                // no other model: every alignment of the member is known
                x.member.sig = tested.sig(k);
                x.member.ln_evalue = x.member.sig.ln_evalue(n as u64);
                if let Some(w) = &mut out.a3m {
                    writeln!(w, ">{}\n{}", msa::row_name(&names[k]), x.a3m)?;
                }
                if let (Some((w, _)), Some(t)) = (&mut out.members, &x.tsv) {
                    let models = std::slice::from_ref(&mp.s.name);
                    writeln!(w, "{t}\t{}", fields(&x.member.sig, models))?;
                }
            }
            let text = x.cols.unwrap_or(x.a3m);
            if waits(fit) {
                waiting.insert(k, x.near);
            } else {
                tally(text.as_bytes(), &mut occupancy, &mut width);
                for &j in &x.near {
                    near[j as usize] += 1;
                }
            }
            if nest {
                fits.push(fit);
                nets.push(above);
                tsvs.extend(x.tsv);
            }
            if out.keep_rows || hold || waits(fit) {
                rows.push(text.into_bytes().into_boxed_slice());
            } else if nest {
                rows.push(Box::default());
            }
            if let Some(s) = x.sample {
                kept.insert(k, s);
            }
            members.push(x.member);
        }
    }
    stage("consensus: members onto the model, votes");

    // the other models, and the rows in the columns of all of them
    let quiet = || ();
    let ot = if nest {
        let found = others(sd, &fits, &sketches, &get, p, mc, o, &quiet)?;
        tested.pairs(&found.tests);
        found.others
    } else {
        None
    };
    drop(sketches);
    let mut choice = sd.choice();
    let mut model = mp.s.name.clone();
    let mut models = vec![mp.s.name.clone()];
    if let Some(ot) = &ot {
        let rp = &ot.root.prepared;
        let lr = rp.len();
        let (seeds, rest) = ot.candidates(&fits, mc);
        // a structure that follows another model: its row and its scores
        // with that model, as those of the others are with the first
        type Moved = (usize, (usize, One));
        // with each structure tried: the P-values of its alignments to the
        // other models that were built without it
        type Tried = (usize, Option<(usize, One)>, Vec<PValue>);
        let follow = |batch: &[usize]| -> Result<Vec<Tried>> {
            batch
                .par_iter()
                .map_init(DpWork::default, |wk, &k| -> Result<Tried> {
                    let x = inputs.prepared(k)?;
                    let (to, tried) = ot.follow(k, &x, nets[k], wk, &quiet);
                    let to = to.map(|(g, r)| {
                        let own = ot.model(g);
                        (g, one_row(k, &x, &r, own, n, spec, in_sample[k], None))
                    });
                    Ok((k, to, tried))
                })
                .collect()
        };
        let mut moved: HashMap<usize, (usize, One)> = HashMap::new();
        // (true when a structure of the batch follows another model)
        let mut take = |batch: Vec<Tried>, tested: &mut Tested| -> bool {
            let before = moved.len();
            for (k, to, tried) in batch {
                tested.others(k, &tried);
                moved.extend(to.map(|m: (usize, One)| -> Moved { (k, m) }));
            }
            moved.len() > before
        };
        take(follow(&seeds)?, &mut tested);
        crate::mc::for_batches(&rest, follow, |batch| take(batch, &mut tested))?;
        // what was counted on the first model, on the root
        let first = ot.to_root(None);
        let (occ0, near0, width0) = (occupancy, near, width);
        occupancy = vec![0u32; lr];
        near = vec![0u32; lr];
        width = vec![0u32; lr + 1];
        width[0] = width0[0];
        for j in 0..l {
            occupancy[first[j]] = occ0[j];
            near[first[j]] = near0[j];
            width[first[j] + 1] = width0[j + 1];
        }
        for (k, row) in rows.iter_mut().enumerate() {
            let held = waiting.remove(&k);
            match moved.remove(&k) {
                Some((g, x)) => {
                    let to = ot.to_root(Some(g));
                    *row = spread(x.a3m.as_bytes(), to, lr).into_boxed_slice();
                    for &j in &x.near {
                        near[to[j as usize]] += 1;
                    }
                    if let Some(t) = x.tsv {
                        tsvs[k] = t;
                    }
                    if let Some((mut r, ca)) = x.sample {
                        ot.root_row(Some(g), &mut r);
                        kept.insert(k, (r, ca));
                    }
                    members[k] = x.member;
                }
                None => {
                    if !row.is_empty() {
                        *row = spread(row, first, lr).into_boxed_slice();
                    }
                    for &j in held.iter().flatten() {
                        near[first[j as usize]] += 1;
                    }
                    if let Some((r, _)) = kept.get_mut(&k) {
                        ot.root_row(None, r);
                    }
                }
            }
            if held.is_some() {
                tally(row, &mut occupancy, &mut width);
            }
        }
        choice = ot.choice(sd);
        model.clone_from(&rp.s.name);
        models = ot.targets(sd).into_iter().map(|t| t.s.name).collect();
        stage("consensus: other models, the structures that follow them");
    } else if nest {
        for (k, held) in waiting.drain() {
            tally(&rows[k], &mut occupancy, &mut width);
            for &j in &held {
                near[j as usize] += 1;
            }
        }
    }
    if nest {
        for k in 0..n {
            // every alignment of the member is known now
            members[k].sig = tested.sig(k);
            members[k].ln_evalue = members[k].sig.ln_evalue(n as u64);
            if let Some(w) = &mut out.a3m {
                w.write_all(format!(">{}\n", msa::row_name(&names[k])).as_bytes())?;
                w.write_all(&rows[k])?;
                w.write_all(b"\n")?;
            }
            if let (Some((w, _)), Some(t)) = (&mut out.members, tsvs.get(k)) {
                writeln!(w, "{t}\t{}", fields(&members[k].sig, &models))?;
            }
        }
        if !out.keep_rows {
            rows = Vec::new();
        }
    }
    let l = occupancy.len();

    let score = |sample: &[usize]| {
        let rs: Vec<&Row> = sample.iter().map(|k| &kept[k].0).collect();
        let cols = msa::stacked_columns(&rs, l);
        let ca: Vec<&[V3]> = sample.iter().map(|k| kept[k].1.as_slice()).collect();
        let xyz: Vec<&[V3]> = rs.iter().map(|r| r.xyz.as_slice()).collect();
        (msa::msa_lddt(&ca, &cols), msa::pair_tm(&xyz, &cols))
    };
    let (lddt, pair_tm, sampled) = if sampled {
        msa::sampled_scores(n, score)
    } else {
        let (a, b) = score(&(0..n).collect::<Vec<_>>());
        (a, b, None)
    };
    stage("msa: MSA-LDDT and pair TM-score");
    let match_columns = occupancy.iter().filter(|&&x| x > 0).count();
    let scores = MsaScores {
        lddt,
        pair_tm,
        sampled,
        core: near
            .iter()
            .filter(|&&x| x > 0 && 2 * x as usize >= n)
            .count(),
        columns: match_columns + width.iter().map(|&w| w as usize).sum::<usize>(),
        match_columns,
    };
    Ok(Large {
        mode: p.mode,
        names,
        members,
        model,
        models,
        choice,
        scores,
        occupancy,
        width,
        rows,
    })
}

impl Large {
    /// Row `k` in the columns of the alignment (residues and '-'), from its
    /// kept text: the model positions any member holds, each followed by its
    /// insertion columns (`msa::stacked_slot`).
    pub fn text(&self, k: usize) -> Result<Vec<u8>> {
        let row = self.rows.get(k).context("the rows were not kept")?;
        let l = self.occupancy.len();
        let mut out = Vec::with_capacity(self.scores.columns);
        let block = |out: &mut Vec<u8>, anchor: usize, run: &[u8]| {
            let width = self.width[anchor] as usize;
            let at = out.len();
            out.resize(at + width, b'-');
            for (t, c) in run.iter().enumerate() {
                out[at + msa::stacked_slot(anchor, l, width, run.len(), t)] =
                    c.to_ascii_uppercase();
            }
        };
        let (mut j, mut start) = (0, 0);
        for (i, &c) in row.iter().enumerate() {
            if c.is_ascii_lowercase() {
                continue;
            }
            block(&mut out, j, &row[start..i]);
            if self.occupancy[j] > 0 {
                out.push(c);
            }
            j += 1;
            start = i + 1;
        }
        block(&mut out, j, &row[start..]);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_of_a_model_spread_over_the_root() {
        // a model of 3 positions, the 2nd, 4th and 5th of a root of 7
        let to = [1, 3, 4];
        assert_eq!(spread(b"ABC", &to, 7), b"-A-BC--");
        // an insertion stays after the position it follows
        assert_eq!(spread(b"xyA-zCw", &to, 7), b"xy-A--zCw--");
        assert_eq!(spread(b"---", &to, 7), b"-------");
        // the same model: the same row
        assert_eq!(spread(b"aB-c", &[0, 1], 2), b"aB-c");
    }

    #[test]
    fn rows_are_tallied_and_laid_out_as_the_stacked_columns() {
        // three members on a model of 3 positions; residues by row: the text
        let texts: [&[u8]; 3] = [b"abA-cdeC", b"-BfC", b"gA-hChi"];
        let mut occupancy = vec![0; 3];
        let mut width = vec![0; 4];
        for t in texts {
            tally(t, &mut occupancy, &mut width);
        }
        assert_eq!(occupancy, [2, 1, 3]);
        assert_eq!(width, [2, 0, 3, 2]);
        let m = Large {
            mode: Mode::Global,
            names: Vec::new(),
            members: Vec::new(),
            model: String::new(),
            models: Vec::new(),
            choice: CenterChoice::Given,
            scores: MsaScores {
                lddt: 0.0,
                pair_tm: 0.0,
                sampled: None,
                core: 0,
                columns: 10,
                match_columns: 3,
            },
            occupancy,
            width,
            rows: texts
                .iter()
                .map(|t| t.to_vec().into_boxed_slice())
                .collect(),
        };
        // N-terminal runs flush right, inner runs split, C-terminal flush left
        assert_eq!(m.text(0).unwrap(), b"ABA-CDEC--");
        assert_eq!(m.text(1).unwrap(), b"---BF--C--");
        assert_eq!(m.text(2).unwrap(), b"-GA-H--CHI");

        // the same columns from the rows themselves
        let row = |text: &[u8]| {
            let mut r = Row {
                input: 0,
                matched: Vec::new(),
                inserts: vec![Vec::new()],
                outside: vec![false; text.len()],
                body: Vec::new(),
                xyz: Vec::new(),
            };
            let mut i = 0;
            for &c in text {
                if c.is_ascii_lowercase() {
                    r.inserts.last_mut().unwrap().push(i);
                } else {
                    r.matched.push((c != b'-').then_some(i));
                    r.inserts.push(Vec::new());
                }
                i += (c != b'-') as usize;
            }
            r
        };
        let rows: Vec<Row> = texts.iter().map(|t| row(t)).collect();
        let cols = msa::stacked_columns(&rows.iter().collect::<Vec<_>>(), 3);
        assert_eq!(cols.len(), 10);
        for (k, t) in texts.iter().enumerate() {
            let seq: Vec<u8> = t
                .iter()
                .filter(|&&c| c != b'-')
                .map(|c| c.to_ascii_uppercase())
                .collect();
            let text: Vec<u8> = cols
                .iter()
                .map(|c| c.residue(k).map_or(b'-', |i| seq[i]))
                .collect();
            assert_eq!(text, m.text(k).unwrap(), "row {k}");
            assert_eq!(rows[k].a3m(&seq, true).as_bytes(), *t);
        }
    }
}
