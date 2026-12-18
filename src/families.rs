//! The family step of `icarus cluster` computed component by component, with the memory of a process bounded by the
//! largest group of components it holds, not by the number of measured pairs.
//!
//! Why it gives the same families as [`tree::families`] (the definition), merge for merge:
//! - a family merge needs a mean log-odds of at least `FAMILY` over the described pairs between two groups, so at
//!   least one described pair of at least `FAMILY` between them: every family lies inside one connected component
//!   of G = {described pairs (`described >= DESCRIBED`) with a log-odds >= `FAMILY`};
//! - the family step never imputes a missing pair (a merged group's link is the sum of its parts' links), so a merge
//!   inside one component changes no link of another, and a link between two components (all its pairs below
//!   `FAMILY`) never reaches `FAMILY`;
//! - inside a component, [`tree::families`] runs on the component's pairs with its structures numbered in increasing
//!   order (0..m) and its merges numbered m, m+1, ...: every comparison of the heap (mean, then the two node
//!   numbers) comes out as in the whole run, since the order of the leaves is kept, every leaf is below every merge,
//!   and the merges of one component are numbered in the order they happen in both runs. So the component's
//!   merges, heights (the same sums, in the same order), members and representative are those of the whole run;
//! - the whole run takes, at each step, the best entry of one heap over every component: so its merges are the
//!   components' merges merged in the order (mean, first node, second node) with the numbers the whole run gives
//!   (a structure keeps its number, merge k of the whole run is node `n + k`). [`merge_in_order`] does that, and
//!   numbers the merges as it goes.
//!
//! The pairs are read in passes over a file (`PairFile`: the measured pairs of the build in the order of their key,
//! 24 bytes a pair): a union-find over the edges of G (4 bytes a structure), a count of the pairs inside each
//! component, the pairs written to group files (components grouped up to `GROUP_PAIRS` pairs, a larger component
//! alone), then one group at a time in memory.

use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;

use crate::tree::{self, Families, Key, Merge, Pair, DESCRIBED, FAMILY};

/// Pairs of the components a process holds at once (a component with more pairs is held alone): about 100 bytes
/// a pair while its families are computed, so about 1.6 GB.
pub const GROUP_PAIRS: usize = 16_000_000;

/// Bytes of a pair in a pair file: the key (the smaller structure number in the high half), the log-odds and the
/// smaller of the two flexible TM-scores, little-endian.
const PAIR_BYTES: usize = 24;

/// A file of measured pairs in increasing order of their key (`X.ict.measured`): written once from the build's
/// rows, read in passes.
pub struct PairFile {
    pub path: PathBuf,
    pub pairs: u64,
}

fn key_of(a: u32, b: u32) -> u64 {
    ((a.min(b) as u64) << 32) | a.max(b) as u64
}

fn encode(p: &Pair, buf: &mut [u8; PAIR_BYTES]) {
    buf[0..8].copy_from_slice(&key_of(p.a, p.b).to_le_bytes());
    buf[8..16].copy_from_slice(&p.s.to_le_bytes());
    buf[16..24].copy_from_slice(&p.described.to_le_bytes());
}

fn decode(buf: &[u8]) -> Pair {
    let k = u64::from_le_bytes(buf[0..8].try_into().expect("8 bytes"));
    Pair {
        a: (k >> 32) as u32,
        b: (k & 0xffff_ffff) as u32,
        s: f64::from_le_bytes(buf[8..16].try_into().expect("8 bytes")),
        described: f64::from_le_bytes(buf[16..24].try_into().expect("8 bytes")),
    }
}

/// Writes a pair file; the pairs must come in strictly increasing order of their key (each pair once).
pub struct PairWriter {
    w: BufWriter<File>,
    path: PathBuf,
    last: Option<u64>,
    pairs: u64,
}

impl PairWriter {
    pub fn create(path: &Path) -> Result<Self> {
        Ok(PairWriter {
            w: BufWriter::with_capacity(
                1 << 20,
                File::create(path).with_context(|| format!("cannot write {}", path.display()))?,
            ),
            path: path.to_path_buf(),
            last: None,
            pairs: 0,
        })
    }

    pub fn push(&mut self, p: &Pair) -> Result<()> {
        let k = key_of(p.a, p.b);
        ensure!(
            p.a != p.b && self.last.is_none_or(|l| k > l),
            "the measured pairs are not in increasing order of their two structures (pair {} {})",
            p.a,
            p.b
        );
        self.last = Some(k);
        let mut buf = [0u8; PAIR_BYTES];
        encode(p, &mut buf);
        self.w.write_all(&buf)?;
        self.pairs += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<PairFile> {
        self.w.flush()?;
        Ok(PairFile {
            path: self.path,
            pairs: self.pairs,
        })
    }
}

impl PairFile {
    /// Every pair, in order, to `f`.
    pub fn scan(&self, mut f: impl FnMut(&Pair) -> Result<()>) -> Result<()> {
        let mut r = BufReader::with_capacity(
            1 << 22,
            File::open(&self.path)
                .with_context(|| format!("cannot open {}", self.path.display()))?,
        );
        let len = std::fs::metadata(&self.path)?.len();
        ensure!(
            len == self.pairs * PAIR_BYTES as u64,
            "{}: {} bytes, {} pairs expected",
            self.path.display(),
            len,
            self.pairs
        );
        let mut buf = vec![0u8; PAIR_BYTES * 4096];
        let mut left = self.pairs;
        while left > 0 {
            let k = (left as usize).min(4096);
            r.read_exact(&mut buf[..k * PAIR_BYTES])?;
            for c in buf[..k * PAIR_BYTES].as_chunks::<PAIR_BYTES>().0 {
                f(&decode(c))?;
            }
            left -= k as u64;
        }
        Ok(())
    }
}

impl PairFile {
    /// The keys of the pairs, in order, one at a time (a reader to walk beside another sorted file).
    pub fn keys(&self) -> Result<PairKeys> {
        Ok(PairKeys {
            r: BufReader::with_capacity(
                1 << 20,
                File::open(&self.path)
                    .with_context(|| format!("cannot open {}", self.path.display()))?,
            ),
            left: self.pairs,
        })
    }
}

/// The keys of a pair file, in order (`PairFile::keys`).
pub struct PairKeys {
    r: BufReader<File>,
    left: u64,
}

impl PairKeys {
    pub fn next_key(&mut self) -> Result<Option<u64>> {
        if self.left == 0 {
            return Ok(None);
        }
        self.left -= 1;
        let mut b = [0u8; PAIR_BYTES];
        self.r.read_exact(&mut b)?;
        Ok(Some(u64::from_le_bytes(
            b[0..8].try_into().expect("8 bytes"),
        )))
    }
}

/// Union-find over the structures (the smaller root number stays the root).
struct Dsu(Vec<u32>);

impl Dsu {
    fn find(&mut self, mut x: u32) -> u32 {
        while self.0[x as usize] != x {
            let p = self.0[x as usize];
            self.0[x as usize] = self.0[p as usize];
            x = p;
        }
        x
    }

    fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            self.0[hi as usize] = lo;
        }
    }
}

/// An edge of G: a described pair that can start a family.
fn joins(p: &Pair) -> bool {
    p.described >= DESCRIBED && p.s >= FAMILY
}

/// What the build reports of the components.
#[derive(Debug, Clone, Default)]
pub struct ComponentStats {
    /// Components of two structures or more, and the structures in them.
    pub components: usize,
    pub structures_in_components: usize,
    /// The largest component: structures and pairs.
    pub largest_structures: usize,
    pub largest_pairs: usize,
    /// Pairs inside components (the others cannot join a family), and the groups they were held in.
    pub pairs_inside: u64,
    pub groups: usize,
    /// The most pairs held at once.
    pub most_pairs_held: usize,
}

/// The family merges of one component, numbered in the component (its structures 0..m in increasing order, its
/// merges m, m+1, ...), with its structures' numbers in the database and the representative of each family made of
/// merges (by its node in the component).
struct Component {
    leaves: Vec<u32>,
    merges: Vec<Merge>,
    reps: Vec<(u32, u32)>,
}

fn component(leaves: Vec<u32>, pairs: &[Pair], floor: f64) -> Component {
    let local = |x: u32| {
        leaves
            .binary_search(&x)
            .expect("a structure of the component") as u32
    };
    let lp: Vec<Pair> = pairs
        .iter()
        .map(|p| Pair {
            a: local(p.a),
            b: local(p.b),
            s: p.s,
            described: p.described,
        })
        .collect();
    let m = leaves.len();
    let f = tree::families(m, &lp, floor);
    let reps = f
        .roots
        .iter()
        .filter(|&&r| (r as usize) >= m)
        .map(|&r| (r, leaves[f.rep[&r] as usize]))
        .collect();
    Component {
        merges: f.merges().to_vec(),
        leaves,
        reps,
    }
}

/// The components' merges in the order the whole run makes them, numbered as it numbers them; returns the merges
/// and, for every component, the number of its merge k.
fn merge_in_order(n: usize, comps: &[Component]) -> (Vec<Merge>, Vec<Vec<u32>>) {
    let total: usize = comps.iter().map(|c| c.merges.len()).sum();
    let mut out: Vec<Merge> = Vec::with_capacity(total);
    let mut glob: Vec<Vec<u32>> = comps
        .iter()
        .map(|c| Vec::with_capacity(c.merges.len()))
        .collect();
    // the node of the whole run for node x of component c (its merges already numbered)
    let node = |c: &Component, g: &[u32], x: u32| -> u32 {
        let m = c.leaves.len() as u32;
        if x < m {
            c.leaves[x as usize]
        } else {
            g[(x - m) as usize]
        }
    };
    // (-height as the heap of the whole run holds it, first node, second node, component), smallest first
    let mut heap: BinaryHeap<std::cmp::Reverse<(Key, u32, u32, usize)>> = BinaryHeap::new();
    let entry = |c: usize, g: &[u32]| {
        let mg = &comps[c].merges[g.len()];
        std::cmp::Reverse((
            Key(-mg.height),
            node(&comps[c], g, mg.a),
            node(&comps[c], g, mg.b),
            c,
        ))
    };
    for (c, comp) in comps.iter().enumerate() {
        if !comp.merges.is_empty() {
            heap.push(entry(c, &glob[c]));
        }
    }
    while let Some(std::cmp::Reverse((_, a, b, c))) = heap.pop() {
        let mg = comps[c].merges[glob[c].len()];
        out.push(Merge {
            a,
            b,
            height: mg.height,
            size: mg.size,
        });
        glob[c].push((n + out.len() - 1) as u32);
        if glob[c].len() < comps[c].merges.len() {
            heap.push(entry(c, &glob[c]));
        }
    }
    (out, glob)
}

/// Families from the components' merges (`merge_in_order`): the same value `tree::families` returns.
fn assemble(n: usize, comps: &[Component]) -> Families {
    let (merges, glob) = merge_in_order(n, comps);
    let nodes = n + merges.len();
    let mut size = vec![1u64; nodes];
    let mut root = vec![true; nodes];
    for (k, mg) in merges.iter().enumerate() {
        size[n + k] = mg.size;
        root[mg.a as usize] = false;
        root[mg.b as usize] = false;
    }
    let roots: Vec<u32> = (0..nodes as u32).filter(|&r| root[r as usize]).collect();
    let mut of: Vec<u32> = (0..n as u32).collect();
    let mut rep: HashMap<u32, u32> = HashMap::with_capacity(roots.len());
    for &r in roots.iter().filter(|&&r| (r as usize) < n) {
        rep.insert(r, r);
    }
    for (c, comp) in comps.iter().enumerate() {
        let m = comp.leaves.len() as u32;
        for &(r, x) in &comp.reps {
            let g = glob[c][(r - m) as usize];
            rep.insert(g, x);
        }
    }
    // each structure's family: its highest ancestor among the family merges (a parent comes after its children, so
    // from the last node down each node takes its parent's family)
    let mut parent = vec![u32::MAX; nodes];
    for (k, mg) in merges.iter().enumerate() {
        parent[mg.a as usize] = (n + k) as u32;
        parent[mg.b as usize] = (n + k) as u32;
    }
    let mut top: Vec<u32> = (0..nodes as u32).collect();
    for x in (0..nodes).rev() {
        if parent[x] != u32::MAX {
            top[x] = top[parent[x] as usize];
        }
    }
    for (x, f) in of.iter_mut().enumerate() {
        *f = top[x];
    }
    Families::from_parts(of, roots, rep, size, merges)
}

/// The families of `n` structures from the measured pairs in `pf`, component by component (the same value as
/// `tree::families(n, pairs of pf, floor)`). `work`: a folder for the group files (made, and emptied at the end).
pub fn families(
    n: usize,
    pf: &PairFile,
    floor: f64,
    work: &Path,
    group_pairs: usize,
) -> Result<(Families, ComponentStats)> {
    ensure!(n < u32::MAX as usize, "too many structures for a tree");
    // 1. the components of G
    let mut dsu = Dsu((0..n as u32).collect());
    pf.scan(|p| {
        ensure!(
            (p.a as usize) < n && (p.b as usize) < n,
            "{}: a pair of structures {} and {} in a database of {n}",
            pf.path.display(),
            p.a,
            p.b
        );
        if joins(p) {
            dsu.union(p.a, p.b);
        }
        Ok(())
    })?;
    let comp: Vec<u32> = (0..n as u32).map(|x| dsu.find(x)).collect();
    drop(dsu);
    let mut members = vec![0u32; n];
    for &c in &comp {
        members[c as usize] += 1;
    }
    // 2. the pairs inside each component of two structures or more, then the groups of components
    let mut inside = vec![0u32; n];
    pf.scan(|p| {
        let c = comp[p.a as usize];
        if c == comp[p.b as usize] && members[c as usize] > 1 {
            inside[c as usize] = inside[c as usize]
                .checked_add(1)
                .context("a component of more than 4 billion pairs")?;
        }
        Ok(())
    })?;
    let mut st = ComponentStats::default();
    let mut group = vec![u32::MAX; n];
    let (mut groups, mut held) = (0usize, 0usize);
    for c in 0..n {
        if members[c] < 2 {
            continue;
        }
        let k = inside[c] as usize;
        st.components += 1;
        st.structures_in_components += members[c] as usize;
        st.pairs_inside += k as u64;
        if members[c] as usize > st.largest_structures {
            st.largest_structures = members[c] as usize;
        }
        st.largest_pairs = st.largest_pairs.max(k);
        if groups == 0 || held + k > group_pairs && held > 0 {
            groups += 1;
            held = 0;
        }
        held += k;
        group[c] = (groups - 1) as u32;
    }
    drop(inside);
    st.groups = groups;
    // 3. the pairs to the group files, in the order of the pair file
    std::fs::create_dir_all(work).with_context(|| format!("cannot create {}", work.display()))?;
    let gpath = |g: usize| work.join(format!("group{g:06}.pairs"));
    let mut sizes = vec![0u64; groups];
    {
        // (at most 64 group files open at once: a pass for each 64 groups)
        for first in (0..groups).step_by(64) {
            let last = (first + 64).min(groups);
            let mut ws: Vec<BufWriter<File>> = (first..last)
                .map(|g| {
                    Ok(BufWriter::with_capacity(
                        1 << 16,
                        File::create(gpath(g))
                            .with_context(|| format!("cannot write {}", gpath(g).display()))?,
                    ))
                })
                .collect::<Result<_>>()?;
            let mut buf = [0u8; PAIR_BYTES];
            pf.scan(|p| {
                let c = comp[p.a as usize];
                if c != comp[p.b as usize] {
                    return Ok(());
                }
                let g = group[c as usize];
                if g == u32::MAX || (g as usize) < first || (g as usize) >= last {
                    return Ok(());
                }
                encode(p, &mut buf);
                ws[g as usize - first].write_all(&buf)?;
                sizes[g as usize] += 1;
                Ok(())
            })?;
            for mut w in ws {
                w.flush()?;
            }
        }
    }
    drop(group);
    // 4. one group at a time: its components' families, in parallel
    let mut comps: Vec<Component> = Vec::with_capacity(st.components);
    for (g, &count) in sizes.iter().enumerate() {
        let file = PairFile {
            path: gpath(g),
            pairs: count,
        };
        let mut ps: Vec<(u32, Pair)> = Vec::with_capacity(count as usize);
        file.scan(|p| {
            ps.push((comp[p.a as usize], *p));
            Ok(())
        })?;
        st.most_pairs_held = st.most_pairs_held.max(ps.len());
        // by component, each in the order of the pair file (a stable sort)
        ps.sort_by_key(|x| x.0);
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut s = 0;
        for i in 1..=ps.len() {
            if i == ps.len() || ps[i].0 != ps[s].0 {
                spans.push((s, i));
                s = i;
            }
        }
        let pairs: Vec<Pair> = ps.iter().map(|x| x.1).collect();
        drop(ps);
        let done: Vec<Component> = spans
            .par_iter()
            .map(|&(s, e)| {
                let mut leaves: Vec<u32> = pairs[s..e].iter().flat_map(|p| [p.a, p.b]).collect();
                leaves.sort_unstable();
                leaves.dedup();
                component(leaves, &pairs[s..e], floor)
            })
            .collect();
        comps.extend(done);
        let _ = std::fs::remove_file(gpath(g));
    }
    let _ = std::fs::remove_dir(work);
    // every component of two structures or more has its structures in its pairs
    let held_structures: usize = comps.iter().map(|c| c.leaves.len()).sum();
    if held_structures != st.structures_in_components {
        bail!(
            "the components hold {held_structures} structures in their pairs, {} expected",
            st.structures_in_components
        );
    }
    Ok((assemble(n, &comps), st))
}

/// Maximum number of sorted piece files opened at once in a single k-way merge pass.
const MERGE_WAYS: usize = 16;

fn merge_pair_pieces(pieces: &[PairFile], out: &Path) -> Result<PairFile> {
    let run = || -> Result<PairFile> {
        let mut readers: Vec<(BufReader<File>, u64)> = pieces
            .iter()
            .map(|p| {
                Ok((
                    BufReader::with_capacity(
                        256 << 10,
                        File::open(&p.path)
                            .with_context(|| format!("cannot open {}", p.path.display()))?,
                    ),
                    p.pairs,
                ))
            })
            .collect::<Result<_>>()?;
        let next = |r: &mut (BufReader<File>, u64)| -> Result<Option<Pair>> {
            if r.1 == 0 {
                return Ok(None);
            }
            r.1 -= 1;
            let mut b = [0u8; PAIR_BYTES];
            r.0.read_exact(&mut b)?;
            Ok(Some(decode(&b)))
        };
        let mut heap = BinaryHeap::new();
        let mut head: Vec<Option<Pair>> = Vec::with_capacity(readers.len());
        for (i, r) in readers.iter_mut().enumerate() {
            let p = next(r)?;
            if let Some(p) = &p {
                heap.push(std::cmp::Reverse((key_of(p.a, p.b), i)));
            }
            head.push(p);
        }
        let mut w = PairWriter::create(out)?;
        while let Some(std::cmp::Reverse((_, i))) = heap.pop() {
            let p = head[i].take().expect("a pair at the head of its piece");
            w.push(&p)?;
            head[i] = next(&mut readers[i])?;
            if let Some(q) = &head[i] {
                heap.push(std::cmp::Reverse((key_of(q.a, q.b), i)));
            }
        }
        w.finish()
    };
    match run() {
        Ok(pf) => {
            for p in pieces {
                let _ = std::fs::remove_file(&p.path);
            }
            Ok(pf)
        }
        Err(e) => {
            let _ = std::fs::remove_file(out);
            Err(e)
        }
    }
}

/// Sorts measured pairs given in any order (each pair once) into a pair file at `path`: `at_once` pairs in memory,
/// sorted pieces written next to it (pair files), then merged in bounded k-way passes.
pub struct PairSorter {
    path: PathBuf,
    at_once: usize,
    buf: Vec<Pair>,
    pieces: Vec<PairFile>,
    next_piece: usize,
}

impl PairSorter {
    pub fn new(path: &Path, at_once: usize) -> Self {
        PairSorter {
            path: path.to_path_buf(),
            at_once: at_once.max(1),
            buf: Vec::new(),
            pieces: Vec::new(),
            next_piece: 0,
        }
    }

    pub fn push(&mut self, p: &Pair) -> Result<()> {
        self.buf.push(*p);
        if self.buf.len() >= self.at_once {
            self.flush()?;
        }
        Ok(())
    }

    fn piece_path(&mut self) -> PathBuf {
        let mut s = self.path.as_os_str().to_owned();
        s.push(format!(".piece{}", self.next_piece));
        self.next_piece += 1;
        PathBuf::from(s)
    }

    fn flush(&mut self) -> Result<()> {
        self.buf.sort_unstable_by_key(|p| key_of(p.a, p.b));
        let p = self.piece_path();
        let write = || -> Result<PairFile> {
            let mut w = PairWriter::create(&p)?;
            for pair in &self.buf {
                w.push(pair)?;
            }
            w.finish()
        };
        match write() {
            Ok(pf) => {
                self.pieces.push(pf);
                self.buf.clear();
                Ok(())
            }
            Err(e) => {
                let _ = std::fs::remove_file(&p);
                Err(e)
            }
        }
    }

    pub fn finish(mut self) -> Result<PairFile> {
        if self.pieces.is_empty() {
            // (one piece: written in place)
            self.buf.sort_unstable_by_key(|p| key_of(p.a, p.b));
            let write = || -> Result<PairFile> {
                let mut w = PairWriter::create(&self.path)?;
                for p in &self.buf {
                    w.push(p)?;
                }
                w.finish()
            };
            return write().inspect_err(|_| {
                let _ = std::fs::remove_file(&self.path);
            });
        }
        if !self.buf.is_empty() {
            if let Err(e) = self.flush() {
                for p in &self.pieces {
                    let _ = std::fs::remove_file(&p.path);
                }
                return Err(e);
            }
        }
        self.buf = Vec::new();
        while self.pieces.len() > MERGE_WAYS {
            let old = std::mem::take(&mut self.pieces);
            let mut next_round = Vec::with_capacity(old.len().div_ceil(MERGE_WAYS));
            for (ci, chunk) in old.chunks(MERGE_WAYS).enumerate() {
                if chunk.len() == 1 {
                    next_round.push(PairFile {
                        path: chunk[0].path.clone(),
                        pairs: chunk[0].pairs,
                    });
                    continue;
                }
                let p = self.piece_path();
                match merge_pair_pieces(chunk, &p) {
                    Ok(pf) => next_round.push(pf),
                    Err(e) => {
                        for f in &next_round {
                            let _ = std::fs::remove_file(&f.path);
                        }
                        for f in &old[ci * MERGE_WAYS..] {
                            let _ = std::fs::remove_file(&f.path);
                        }
                        return Err(e);
                    }
                }
            }
            self.pieces = next_round;
        }
        merge_pair_pieces(&self.pieces, &self.path).inspect_err(|_| {
            for p in &self.pieces {
                let _ = std::fs::remove_file(&p.path);
            }
        })
    }
}

/// A temporary name of this process next to `p` (renamed into place when complete).
fn own_tmp(p: &Path) -> PathBuf {
    crate::commands::search_parts::remove_dead_temporaries_of(p);
    let mut s = p.as_os_str().to_owned();
    s.push(format!(".tmp.{}", crate::commands::search_parts::tag()));
    PathBuf::from(s)
}

/// A file of distinct keys in increasing order (8 bytes each, little-endian).
pub struct KeyFile {
    pub path: PathBuf,
    pub count: u64,
}

impl KeyFile {
    pub fn scan(&self, mut f: impl FnMut(u64) -> Result<()>) -> Result<()> {
        let len = std::fs::metadata(&self.path)
            .with_context(|| format!("cannot read {}", self.path.display()))?
            .len();
        ensure!(
            len == 8 * self.count,
            "{}: {len} bytes, {} keys expected",
            self.path.display(),
            self.count
        );
        let mut r = BufReader::with_capacity(
            1 << 22,
            File::open(&self.path)
                .with_context(|| format!("cannot open {}", self.path.display()))?,
        );
        let mut b = vec![0u8; 8 * 8192];
        let mut left = self.count;
        while left > 0 {
            let k = (left as usize).min(8192);
            r.read_exact(&mut b[..8 * k])?;
            for &c in b[..8 * k].as_chunks::<8>().0 {
                f(u64::from_le_bytes(c))?;
            }
            left -= k as u64;
        }
        Ok(())
    }

    /// The keys of `a` and `extra` (sorted), each once, written to `path`.
    pub fn merge(a: &KeyFile, extra: &[u64], path: &Path) -> Result<KeyFile> {
        let tmp = own_tmp(path);
        let mut w = BufWriter::with_capacity(
            1 << 20,
            File::create(&tmp).with_context(|| format!("cannot write {}", tmp.display()))?,
        );
        let (mut i, mut count, mut last) = (0usize, 0u64, None::<u64>);
        let mut put = |k: u64, w: &mut BufWriter<File>| -> Result<()> {
            if last != Some(k) {
                w.write_all(&k.to_le_bytes())?;
                count += 1;
                last = Some(k);
            }
            Ok(())
        };
        a.scan(|k| {
            while i < extra.len() && extra[i] <= k {
                put(extra[i], &mut w)?;
                i += 1;
            }
            put(k, &mut w)
        })?;
        while i < extra.len() {
            put(extra[i], &mut w)?;
            i += 1;
        }
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path).with_context(|| format!("cannot write {}", path.display()))?;
        Ok(KeyFile {
            path: path.to_path_buf(),
            count,
        })
    }
}

fn merge_key_pieces(pieces: &[KeyFile], out: &Path) -> Result<KeyFile> {
    let run = || -> Result<u64> {
        let mut w = BufWriter::with_capacity(
            1 << 20,
            File::create(out).with_context(|| format!("cannot write {}", out.display()))?,
        );
        let mut readers: Vec<(BufReader<File>, u64)> = pieces
            .iter()
            .map(|p| {
                Ok((
                    BufReader::with_capacity(
                        256 << 10,
                        File::open(&p.path)
                            .with_context(|| format!("cannot open {}", p.path.display()))?,
                    ),
                    p.count,
                ))
            })
            .collect::<Result<_>>()?;
        let next = |r: &mut (BufReader<File>, u64)| -> Result<Option<u64>> {
            if r.1 == 0 {
                return Ok(None);
            }
            r.1 -= 1;
            let mut b = [0u8; 8];
            r.0.read_exact(&mut b)?;
            Ok(Some(u64::from_le_bytes(b)))
        };
        let mut heap = BinaryHeap::new();
        for (i, r) in readers.iter_mut().enumerate() {
            if let Some(k) = next(r)? {
                heap.push(std::cmp::Reverse((k, i)));
            }
        }
        let (mut count, mut last) = (0u64, None::<u64>);
        while let Some(std::cmp::Reverse((k, i))) = heap.pop() {
            if last != Some(k) {
                w.write_all(&k.to_le_bytes())?;
                count += 1;
                last = Some(k);
            }
            if let Some(k2) = next(&mut readers[i])? {
                heap.push(std::cmp::Reverse((k2, i)));
            }
        }
        w.flush()?;
        Ok(count)
    };
    match run() {
        Ok(count) => {
            for p in pieces {
                let _ = std::fs::remove_file(&p.path);
            }
            Ok(KeyFile {
                path: out.to_path_buf(),
                count,
            })
        }
        Err(e) => {
            let _ = std::fs::remove_file(out);
            Err(e)
        }
    }
}

/// Sorts keys given in any order (repeats allowed) into a `KeyFile`: `at_once` keys in memory, sorted pieces
/// written next to the file, then merged in bounded k-way passes, each key once.
pub struct KeySorter {
    path: PathBuf,
    tmp_base: PathBuf,
    at_once: usize,
    buf: Vec<u64>,
    pieces: Vec<KeyFile>,
    next_piece: usize,
}

impl KeySorter {
    pub fn new(path: &Path, at_once: usize) -> Self {
        KeySorter {
            path: path.to_path_buf(),
            tmp_base: own_tmp(path),
            at_once: at_once.max(1),
            buf: Vec::new(),
            pieces: Vec::new(),
            next_piece: 0,
        }
    }

    pub fn push(&mut self, k: u64) -> Result<()> {
        if self.buf.capacity() == 0 {
            self.buf.reserve_exact(self.at_once.min(1 << 20));
        }
        self.buf.push(k);
        if self.buf.len() >= self.at_once {
            self.flush()?;
        }
        Ok(())
    }

    fn piece_path(&mut self) -> PathBuf {
        // (pieces named for this process: the processes of a build split with --parts sort at the same time)
        let mut s = self.tmp_base.as_os_str().to_owned();
        s.push(format!(".piece{}", self.next_piece));
        self.next_piece += 1;
        PathBuf::from(s)
    }

    fn flush(&mut self) -> Result<()> {
        self.buf.sort_unstable();
        self.buf.dedup();
        let p = self.piece_path();
        let write = || -> Result<()> {
            let mut w = BufWriter::with_capacity(
                1 << 20,
                File::create(&p).with_context(|| format!("cannot write {}", p.display()))?,
            );
            for &k in self.buf.iter() {
                w.write_all(&k.to_le_bytes())?;
            }
            w.flush()?;
            Ok(())
        };
        if let Err(e) = write() {
            let _ = std::fs::remove_file(&p);
            return Err(e);
        }
        self.pieces.push(KeyFile {
            path: p,
            count: self.buf.len() as u64,
        });
        self.buf.clear();
        Ok(())
    }

    pub fn finish(mut self) -> Result<KeyFile> {
        if self.pieces.is_empty() {
            self.buf.sort_unstable();
            self.buf.dedup();
            let count = self.buf.len() as u64;
            let write = || -> Result<()> {
                let mut w = BufWriter::with_capacity(
                    1 << 20,
                    File::create(&self.tmp_base)
                        .with_context(|| format!("cannot write {}", self.tmp_base.display()))?,
                );
                for &k in &self.buf {
                    w.write_all(&k.to_le_bytes())?;
                }
                w.flush()?;
                drop(w);
                std::fs::rename(&self.tmp_base, &self.path)
                    .with_context(|| format!("cannot write {}", self.path.display()))
            };
            if let Err(e) = write() {
                let _ = std::fs::remove_file(&self.tmp_base);
                return Err(e);
            }
            return Ok(KeyFile {
                path: self.path,
                count,
            });
        }
        if !self.buf.is_empty() {
            if let Err(e) = self.flush() {
                for p in &self.pieces {
                    let _ = std::fs::remove_file(&p.path);
                }
                return Err(e);
            }
        }
        self.buf = Vec::new();
        while self.pieces.len() > MERGE_WAYS {
            let old = std::mem::take(&mut self.pieces);
            let mut next_round = Vec::with_capacity(old.len().div_ceil(MERGE_WAYS));
            for (ci, chunk) in old.chunks(MERGE_WAYS).enumerate() {
                if chunk.len() == 1 {
                    next_round.push(KeyFile {
                        path: chunk[0].path.clone(),
                        count: chunk[0].count,
                    });
                    continue;
                }
                let p = self.piece_path();
                match merge_key_pieces(chunk, &p) {
                    Ok(kf) => next_round.push(kf),
                    Err(e) => {
                        for f in &next_round {
                            let _ = std::fs::remove_file(&f.path);
                        }
                        for f in &old[ci * MERGE_WAYS..] {
                            let _ = std::fs::remove_file(&f.path);
                        }
                        return Err(e);
                    }
                }
            }
            self.pieces = next_round;
        }
        let merged = match merge_key_pieces(&self.pieces, &self.tmp_base) {
            Ok(kf) => kf,
            Err(e) => {
                for p in &self.pieces {
                    let _ = std::fs::remove_file(&p.path);
                }
                return Err(e);
            }
        };
        if let Err(e) = std::fs::rename(&self.tmp_base, &self.path)
            .with_context(|| format!("cannot write {}", self.path.display()))
        {
            let _ = std::fs::remove_file(&self.tmp_base);
            return Err(e);
        }
        Ok(KeyFile {
            path: self.path,
            count: merged.count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A random sparse set of pairs, scores on a coarse grid (many ties) or on the rows' 0.001 grid.
    fn random_pairs(n: u32, per: u32, seed: u64, grid: f64, lo: f64, hi: f64) -> Vec<Pair> {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut keys = std::collections::BTreeMap::new();
        for a in 0..n {
            for _ in 0..per {
                let b = (next() % n as u64) as u32;
                if a == b {
                    continue;
                }
                let s = lo + ((next() % 1_000_000) as f64 / 1e6) * (hi - lo);
                let s = (s / grid).round() * grid;
                let s = (s * 1000.0).round() / 1000.0;
                let d = [0.3, 0.5, 0.5, 0.7, 0.9][(next() % 5) as usize];
                keys.insert(key_of(a, b), (s, d));
            }
        }
        keys.into_iter()
            .map(|(k, (s, d))| Pair {
                a: (k >> 32) as u32,
                b: (k & 0xffff_ffff) as u32,
                s,
                described: d,
            })
            .collect()
    }

    fn same(n: usize, pairs: &[Pair], group_pairs: usize) -> (ComponentStats, usize) {
        let want = tree::families(n, pairs, -7.0);
        let d = tempfile::tempdir().unwrap();
        let mut w = PairWriter::create(&d.path().join("p")).unwrap();
        for p in pairs {
            w.push(p).unwrap();
        }
        let pf = w.finish().unwrap();
        let (got, st) = families(n, &pf, -7.0, &d.path().join("work"), group_pairs).unwrap();
        assert_eq!(got.merges().len(), want.merges().len());
        for (x, y) in got.merges().iter().zip(want.merges()) {
            assert_eq!((x.a, x.b, x.size), (y.a, y.b, y.size));
            assert_eq!(x.height.to_bits(), y.height.to_bits());
        }
        assert_eq!(got.of, want.of);
        assert_eq!(got.roots, want.roots);
        assert_eq!(got.rep, want.rep);
        assert_eq!(got.nodes(), want.nodes());
        (st, got.merges().len())
    }

    #[test]
    fn families_by_components_equal_the_whole_run() {
        for seed in 0..12u64 {
            for (grid, lo, hi) in [(1.0, 2.0, 12.0), (0.001, 2.0, 11.0), (0.5, -10.0, 20.0)] {
                let n = 300 + 37 * seed as u32;
                let pairs = random_pairs(n, 2, seed, grid, lo, hi);
                for gp in [1, 50, 1_000_000] {
                    let (st, merges) = same(n as usize, &pairs, gp);
                    // several components, families of several merges, and (but at gp 1) groups of several
                    assert!(
                        st.components > 5 && merges > st.components,
                        "{st:?} {merges}"
                    );
                }
            }
        }
    }

    #[test]
    fn families_at_exactly_the_thresholds() {
        // a pair at exactly 8.000 and described exactly 0.5 joins; one just below does not
        let p = |a, b, s, d| Pair {
            a,
            b,
            s,
            described: d,
        };
        let pairs = vec![
            p(0, 1, 8.0, 0.5),
            p(0, 2, 7.999, 0.9),
            p(1, 2, 8.0, 0.4999),
            p(3, 4, 8.0, 0.5),
            p(3, 5, 8.0, 0.5),
            p(4, 5, 8.0, 0.5),
        ];
        assert_eq!(same(7, &pairs, 1).1, 3);
        assert_eq!(same(7, &pairs, 100).1, 3);
    }

    #[test]
    fn a_pair_file_refuses_pairs_out_of_order() {
        let d = tempfile::tempdir().unwrap();
        let mut w = PairWriter::create(&d.path().join("p")).unwrap();
        let p = |a, b| Pair {
            a,
            b,
            s: 1.0,
            described: 1.0,
        };
        w.push(&p(0, 2)).unwrap();
        assert!(w.push(&p(0, 1)).is_err());
        assert!(w.push(&p(0, 2)).is_err());
        assert!(w.push(&p(3, 3)).is_err());
    }

    #[test]
    fn pairs_sorted_in_pieces_equal_the_sort_in_memory() {
        let pairs = random_pairs(200, 4, 7, 0.001, -10.0, 20.0);
        let mut shuffled = pairs.clone();
        let mut x = 11u64;
        for i in (1..shuffled.len()).rev() {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            shuffled.swap(i, (x >> 33) as usize % (i + 1));
        }
        let d = tempfile::tempdir().unwrap();
        for at_once in [1, 7, 1000, 1 << 20] {
            let mut s = PairSorter::new(&d.path().join("p"), at_once);
            for p in &shuffled {
                s.push(p).unwrap();
            }
            let pf = s.finish().unwrap();
            let mut got = Vec::new();
            pf.scan(|p| {
                got.push(*p);
                Ok(())
            })
            .unwrap();
            assert_eq!(got.len(), pairs.len());
            for (a, b) in got.iter().zip(&pairs) {
                assert_eq!(
                    (a.a, a.b, a.s.to_bits(), a.described.to_bits()),
                    (b.a, b.b, b.s.to_bits(), b.described.to_bits())
                );
            }
            // only the pair file is left
            assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 1);
        }
        // a pair twice is refused
        let mut s = PairSorter::new(&d.path().join("q"), 3);
        for p in pairs.iter().take(5).chain(pairs.iter().take(1)) {
            s.push(p).unwrap();
        }
        assert!(s.finish().is_err());
    }
}
