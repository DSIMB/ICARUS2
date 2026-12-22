//! Exact standalone port of ICARUS2/src/tree.rs (v2.21.0) for fair cross-aligner UPGMA
//! family-tree reranking benchmarks across arbitrary pairwise similarity score matrices.
//!
//! Core algorithm (Agglo, families, build, Tree::new, Tree::joined, Tree::place, random_pairs)
//! copied verbatim from ICARUS2/src/tree.rs and ICARUS2/src/commands/cluster.rs.
//!
//! Binary I/O formats (all little-endian):
//!   Graph file (`--graph`): repeated records of (u: u32, v: u32, s: f64, d: f64) [24 bytes/record]
//!     Directed or undirected edges. Symmetrized internally: if both (u,v) and (v,u) exist,
//!     score = 0.5*(s_uv + s_vu) and d = 0.5*(d_uv + d_vu) (or min if --d-min); else the single value.
//!     Multiple rows for the same directed (u,v) keep the maximum score (matching score_v221.py).
//!   Query file (`--queries`): repeated records of (q: u32, t: u32, s: f64) [16 bytes/record]
//!     Directed rows to rerank; output writes f64 `tree = 0.5 * (s + T)` for every input record
//!     in identical order (or `s` if target is outside the tree / NaN).
//!   Optional held-out file (`--heldout`): text file with one u32 node index per line.
//!     Those nodes are completely removed before building the reduced tree, and queries are
//!     placed virtually via Tree::place.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::convert::TryInto;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};

const SEED: u64 = 20261112;
const RANDOM_PAIRS: usize = 3000;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Merge {
    a: u32,
    b: u32,
    height: f64,
    size: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Key(f64);
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Key {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// Exact port of Agglo from ICARUS2/src/tree.rs:91-241.
struct Agglo {
    floor: f64,
    adj: Vec<Option<HashMap<u32, (f64, f64)>>>,
    size: Vec<u64>,
    root: Vec<bool>,
    merges: Vec<Merge>,
    heap: BinaryHeap<Reverse<(Key, u32, u32)>>,
}

impl Agglo {
    fn new(n: usize, floor: f64) -> Self {
        Agglo {
            floor,
            adj: (0..n).map(|_| Some(HashMap::new())).collect(),
            size: vec![1; n],
            root: vec![true; n],
            merges: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }

    fn add(&mut self, a: u32, b: u32, s: f64, w: f64) {
        if a == b {
            return;
        }
        for (x, y) in [(a, b), (b, a)] {
            let e = self.adj[x as usize]
                .as_mut()
                .expect("a live node")
                .entry(y)
                .or_insert((0.0, 0.0));
            e.0 += s * w;
            e.1 += w;
        }
    }

    fn key(sum: f64, weight: f64) -> Key {
        Key(-sum / weight + 0.0)
    }

    fn start(&mut self) {
        let mut v = Vec::new();
        for (a, m) in self.adj.iter().enumerate() {
            if !self.root[a] {
                continue;
            }
            if let Some(m) = m {
                for (&b, &(s, w)) in m {
                    if (a as u32) < b {
                        v.push(Reverse((Self::key(s, w), a as u32, b)));
                    }
                }
            }
        }
        self.heap = BinaryHeap::from(v);
    }

    fn run(&mut self, tau: f64, complete: bool) {
        let f = self.floor;
        while let Some(&Reverse((Key(m), a, b))) = self.heap.peek() {
            if -m < tau {
                break;
            }
            self.heap.pop();
            if !self.root[a as usize] || !self.root[b as usize] {
                continue;
            }
            let c = self.adj.len() as u32;
            let (na, nb) = (self.size[a as usize], self.size[b as usize]);
            self.merges.push(Merge {
                a,
                b,
                height: -m,
                size: na + nb,
            });
            self.root[a as usize] = false;
            self.root[b as usize] = false;
            let mut ma = self.adj[a as usize].take().expect("a live node");
            let mut mb = self.adj[b as usize].take().expect("a live node");
            ma.remove(&b);
            mb.remove(&a);
            let mut mc: HashMap<u32, (f64, f64)> = HashMap::with_capacity(ma.len() + mb.len());
            for (&x, &(s, w)) in &ma {
                if let Some(&(s2, w2)) = mb.get(&x) {
                    mc.insert(x, (s + s2, w + w2));
                } else if complete {
                    let wf = (nb * self.size[x as usize]) as f64;
                    mc.insert(x, (s + f * wf, w + wf));
                } else {
                    mc.insert(x, (s, w));
                }
            }
            for (&x, &(s, w)) in &mb {
                if ma.contains_key(&x) {
                    continue;
                }
                if complete {
                    let wf = (na * self.size[x as usize]) as f64;
                    mc.insert(x, (s + f * wf, w + wf));
                } else {
                    mc.insert(x, (s, w));
                }
            }
            for (&x, &(s, w)) in &mc {
                let mx = self.adj[x as usize].as_mut().expect("a live neighbour");
                mx.remove(&a);
                mx.remove(&b);
                mx.insert(c, (s, w));
                self.heap.push(Reverse((Self::key(s, w), x, c)));
            }
            self.adj.push(Some(mc));
            self.size.push(na + nb);
            self.root.push(true);
        }
    }

    fn finish(&mut self) {
        let mut roots: Vec<u32> = (0..self.adj.len() as u32)
            .filter(|&r| self.root[r as usize])
            .collect();
        roots.sort_by(|&x, &y| {
            self.size[y as usize]
                .cmp(&self.size[x as usize])
                .then(x.cmp(&y))
        });
        let mut rest: VecDeque<u32> = roots.into();
        while rest.len() > 1 {
            let a = rest.pop_front().expect("two roots");
            let b = rest.pop_front().expect("two roots");
            let c = self.adj.len() as u32;
            let s = self.size[a as usize] + self.size[b as usize];
            self.merges.push(Merge {
                a,
                b,
                height: self.floor,
                size: s,
            });
            self.root[a as usize] = false;
            self.root[b as usize] = false;
            self.adj.push(Some(HashMap::new()));
            self.size.push(s);
            self.root.push(true);
            rest.push_front(c);
        }
    }
}

fn leaves_of(n: usize, merges: &[Merge], roots: &[u32]) -> HashMap<u32, Vec<u32>> {
    let mut out = HashMap::with_capacity(roots.len());
    for &r in roots {
        let (mut st, mut lv) = (vec![r], Vec::new());
        while let Some(x) = st.pop() {
            if (x as usize) < n {
                lv.push(x);
            } else {
                let m = &merges[x as usize - n];
                st.push(m.a);
                st.push(m.b);
            }
        }
        out.insert(r, lv);
    }
    out
}

/// Exact port of Tree from ICARUS2/src/tree.rs:520-665.
struct Tree {
    n: usize,
    floor: f64,
    left: Vec<u32>,
    right: Vec<u32>,
    height: Vec<f64>,
    size: Vec<u64>,
    parent: Vec<i64>,
    parent_height: Vec<f64>,
    order: Vec<u32>,
    lo: Vec<usize>,
    hi: Vec<usize>,
}

impl Tree {
    fn new(n: usize, merges: &[Merge], floor: f64) -> Self {
        assert_eq!(merges.len() + 1, n, "a tree of n leaves has n - 1 merges");
        let m = 2 * n - 1;
        let (mut left, mut right) = (vec![u32::MAX; m], vec![u32::MAX; m]);
        let (mut height, mut size) = (vec![f64::INFINITY; m], vec![1u64; m]);
        let mut parent = vec![-1i64; m];
        for (k, mg) in merges.iter().enumerate() {
            let x = n + k;
            left[x] = mg.a;
            right[x] = mg.b;
            height[x] = mg.height;
            size[x] = mg.size;
            parent[mg.a as usize] = x as i64;
            parent[mg.b as usize] = x as i64;
        }
        let mut order = Vec::with_capacity(n);
        let mut stack = vec![(m - 1) as u32];
        while let Some(x) = stack.pop() {
            if (x as usize) < n {
                order.push(x);
            } else {
                stack.push(right[x as usize]);
                stack.push(left[x as usize]);
            }
        }
        assert_eq!(order.len(), n);
        let (mut lo, mut hi) = (vec![0usize; m], vec![0usize; m]);
        for (p, &x) in order.iter().enumerate() {
            lo[x as usize] = p;
            hi[x as usize] = p + 1;
        }
        for x in n..m {
            let (a, b) = (left[x] as usize, right[x] as usize);
            lo[x] = lo[a].min(lo[b]);
            hi[x] = hi[a].max(hi[b]);
        }
        let parent_height = parent
            .iter()
            .map(|&p| if p >= 0 { height[p as usize] } else { f64::NEG_INFINITY })
            .collect();
        Tree {
            n,
            floor,
            left,
            right,
            height,
            size,
            parent,
            parent_height,
            order,
            lo,
            hi,
        }
    }

    fn joined(&self, leaf: usize) -> Vec<f64> {
        let mut t_ord = vec![f64::NAN; self.n];
        let mut x = leaf;
        while self.parent[x] >= 0 {
            let a = self.parent[x] as usize;
            let sib = if self.left[a] as usize == x {
                self.right[a]
            } else {
                self.left[a]
            } as usize;
            t_ord[self.lo[sib]..self.hi[sib]].fill(self.height[a]);
            x = a;
        }
        let mut t = vec![0.0f64; self.n];
        for (p, &l) in self.order.iter().enumerate() {
            t[l as usize] = t_ord[p];
        }
        t
    }

    fn place(&self, scores: &[f64]) -> (usize, Vec<f64>) {
        assert_eq!(scores.len(), self.n);
        let mut cs = vec![0.0f64; self.n + 1];
        for (p, &x) in self.order.iter().enumerate() {
            cs[p + 1] = cs[p] + scores[x as usize];
        }
        let m = 2 * self.n - 1;
        let mean = |x: usize| (cs[self.hi[x]] - cs[self.lo[x]]) / self.size[x] as f64;
        let (mut home, mut best) = (0usize, f64::NEG_INFINITY);
        for x in 0..m {
            let theta = mean(x).min(self.height[x]);
            if theta > self.parent_height[x] && theta > best {
                home = x;
                best = theta;
            }
        }
        let mut t_ord = vec![0.0f64; self.n];
        let mh = mean(home);
        t_ord[self.lo[home]..self.hi[home]].fill(mh);
        let mut x = home;
        while self.parent[x] >= 0 {
            let a = self.parent[x] as usize;
            let sib = if self.left[a] as usize == x {
                self.right[a]
            } else {
                self.left[a]
            } as usize;
            let nx = self.size[x] as f64;
            let v = (mean(sib) + nx * self.height[a]) / (nx + 1.0);
            t_ord[self.lo[sib]..self.hi[sib]].fill(v);
            x = a;
        }
        let mut t = vec![0.0f64; self.n];
        for (p, &leaf) in self.order.iter().enumerate() {
            t[leaf as usize] = t_ord[p];
        }
        (home, t)
    }
}

fn ukey(u: u32, v: u32) -> u64 {
    let (a, b) = if u < v { (u, v) } else { (v, u) };
    ((a as u64) << 32) | (b as u64)
}

/// Exact SplitMix64 random_pairs from ICARUS2/src/commands/cluster.rs:1216.
fn random_pairs(n: usize, k: usize) -> Vec<u64> {
    let mut x = SEED;
    let mut next = || {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let want = k.min(n * (n - 1) / 2);
    let mut seen = HashSet::with_capacity(want);
    let mut out = Vec::with_capacity(want);
    while out.len() < want {
        let (u, v) = ((next() % n as u64) as u32, (next() % n as u64) as u32);
        if u != v && seen.insert(ukey(u, v)) {
            out.push(ukey(u, v));
        }
    }
    out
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

fn build_tree(
    n: usize,
    dir_edges: &[(u32, u32, f64, f64)],
    k_cand: usize,
    fam_thresh: Option<f64>,
    described_min: f64,
    floor_override: Option<f64>,
    missing_floor: Option<f64>,
) -> (Tree, f64, usize, usize) {
    // Symmetrize: keep max score per directed (u,v), then average (u,v) and (v,u) if both exist.
    // Fast flat sort over directed edges avoids giant HashMap overhead!
    let mut dedup_dir: Vec<(u64, f64, f64)> = Vec::with_capacity(dir_edges.len());
    for &(u, v, s, d) in dir_edges {
        if u != v && (u as usize) < n && (v as usize) < n && s.is_finite() {
            dedup_dir.push((((u as u64) << 32) | (v as u64), s, d));
        }
    }
    dedup_dir.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
    // Keep best score per directed pair
    let mut uniq_dir: Vec<(u32, u32, f64, f64)> = Vec::with_capacity(dedup_dir.len());
    let mut last_k = u64::MAX;
    for (k, s, d) in dedup_dir {
        if k != last_k {
            uniq_dir.push(((k >> 32) as u32, (k & 0xffff_ffff) as u32, s, d));
            last_k = k;
        }
    }

    // Symmetrize into unordered pairs (a < b)
    let mut unord: Vec<(u64, f64, f64)> = Vec::with_capacity(uniq_dir.len());
    for &(u, v, s, d) in &uniq_dir {
        unord.push((ukey(u, v), s, d));
    }
    drop(uniq_dir);
    unord.sort_unstable_by_key(|x| x.0);

    let mut sym_keys: Vec<u64> = Vec::with_capacity(unord.len());
    let mut sym_s: Vec<f64> = Vec::with_capacity(unord.len());
    let mut sym_d: Vec<f64> = Vec::with_capacity(unord.len());
    let mut min_s = f64::INFINITY;
    let mut i = 0;
    while i < unord.len() {
        let k = unord[i].0;
        let (s, d) = if i + 1 < unord.len() && unord[i + 1].0 == k {
            let s_avg = 0.5 * (unord[i].1 + unord[i + 1].1);
            let d_avg = 0.5 * (unord[i].2 + unord[i + 1].2);
            i += 2;
            (s_avg, d_avg)
        } else {
            let v = (unord[i].1, unord[i].2);
            i += 1;
            v
        };
        if s < min_s {
            min_s = s;
        }
        sym_keys.push(k);
        sym_s.push(s);
        sym_d.push(d);
    }
    drop(unord);

    let lookup = |k: u64| -> Option<usize> { sym_keys.binary_search(&k).ok() };

    // Floor from RANDOM_PAIRS = 3000 SplitMix64 random pairs
    let floor = if let Some(fo) = floor_override {
        fo
    } else {
        let rkeys = random_pairs(n, RANDOM_PAIRS);
        let fill_miss = missing_floor.unwrap_or_else(|| if min_s.is_finite() { min_s } else { 0.0 });
        let mut vals: Vec<f64> = Vec::with_capacity(rkeys.len());
        let mut n_found = 0usize;
        for &rk in &rkeys {
            if let Some(idx) = lookup(rk) {
                vals.push(sym_s[idx]);
                n_found += 1;
            } else {
                vals.push(fill_miss);
            }
        }
        let fl = if vals.is_empty() { 0.0 } else { median(&mut vals) };
        eprintln!(
            "  [tree_rerank] n={n} sym_edges={} rand_found={n_found}/{} min_s={min_s:.4} fill_miss={fill_miss:.4} floor={fl:.4}",
            sym_keys.len(),
            rkeys.len()
        );
        fl
    };

    // Select top-K neighbors per node (symmetrized union: pair kept if either proposes the other)
    let mut adj_list: Vec<Vec<(f64, u32, usize)>> = vec![Vec::new(); n];
    for idx in 0..sym_keys.len() {
        let k = sym_keys[idx];
        let a = (k >> 32) as u32;
        let b = (k & 0xffff_ffff) as u32;
        let s = sym_s[idx];
        adj_list[a as usize].push((s, b, idx));
        adj_list[b as usize].push((s, a, idx));
    }
    let mut keep_idx: Vec<usize> = Vec::new();
    for v in &mut adj_list {
        if v.len() > k_cand {
            v.select_nth_unstable_by(k_cand, |x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
            v.truncate(k_cand);
        }
        for &(_, _, idx) in v.iter() {
            keep_idx.push(idx);
        }
    }
    drop(adj_list);
    keep_idx.sort_unstable();
    keep_idx.dedup();
    let n_kept = keep_idx.len();

    if fam_thresh.is_none() {
        let mut ag = Agglo::new(n, floor);
        for &idx in &keep_idx {
            let s = sym_s[idx];
            if s > floor {
                let k = sym_keys[idx];
                ag.add((k >> 32) as u32, (k & 0xffff_ffff) as u32, s, 1.0);
            }
        }
        ag.start();
        ag.run(floor, true);
        ag.finish();
        return (Tree::new(n, &ag.merges, floor), floor, n_kept, n);
    }

    // 2-stage exact src/tree.rs:313-517 (families -> representatives -> upper tree)
    let tau = fam_thresh.unwrap();
    let mut ag1 = Agglo::new(n, floor);
    for &idx in &keep_idx {
        if sym_d[idx] >= described_min {
            let k = sym_keys[idx];
            ag1.add((k >> 32) as u32, (k & 0xffff_ffff) as u32, sym_s[idx], 1.0);
        }
    }
    ag1.start();
    ag1.run(tau, false);
    let roots: Vec<u32> = (0..ag1.adj.len() as u32)
        .filter(|&r| ag1.root[r as usize])
        .collect();
    let members = leaves_of(n, &ag1.merges, &roots);
    let mut of = vec![0u32; n];
    for (&r, lv) in &members {
        for &x in lv {
            of[x as usize] = r;
        }
    }
    let (mut ssum, mut scnt) = (vec![0.0f64; n], vec![0u32; n]);
    for second in [false, true] {
        for &idx in &keep_idx {
            let k = sym_keys[idx];
            let (a, b) = ((k >> 32) as u32, (k & 0xffff_ffff) as u32);
            if of[a as usize] == of[b as usize] {
                let x = if second { b } else { a } as usize;
                ssum[x] += sym_s[idx];
                scnt[x] += 1;
            }
        }
    }
    let mut rep = HashMap::with_capacity(roots.len());
    let mut is_rep_node: Vec<Option<u32>> = vec![None; n]; // leaf -> family root if it is rep
    for &r in &roots {
        let lv = &members[&r];
        let mut best = lv[0];
        if lv.len() > 1 {
            let sc = |x: u32| {
                if scnt[x as usize] > 0 {
                    ssum[x as usize] / scnt[x as usize] as f64
                } else {
                    f64::NEG_INFINITY
                }
            };
            let mut bs = sc(best);
            for &x in &lv[1..] {
                let v = sc(x);
                if v > bs {
                    best = x;
                    bs = v;
                }
            }
        }
        rep.insert(r, best);
        is_rep_node[best as usize] = Some(r);
    }

    // Cross-family pairs: member pairs + top-K among representatives
    let base = ag1.adj.len() as u64;
    let fkey = |fa: u32, fb: u32| -> u64 {
        let (x, y) = (fa.min(fb) as u64, fa.max(fb) as u64);
        x * base + y
    };
    let mut fkeys: Vec<u64> = Vec::new();
    for &idx in &keep_idx {
        let k = sym_keys[idx];
        let (a, b) = ((k >> 32) as u32, (k & 0xffff_ffff) as u32);
        let (fa, fb) = (of[a as usize], of[b as usize]);
        if fa != fb {
            fkeys.push(fkey(fa, fb));
        }
    }
    // Top-K among reps from sym_keys
    let mut rep_adj: HashMap<u32, Vec<(f64, u32)>> = HashMap::with_capacity(roots.len());
    for idx in 0..sym_keys.len() {
        let k = sym_keys[idx];
        let (a, b) = ((k >> 32) as u32, (k & 0xffff_ffff) as u32);
        if let (Some(fa), Some(fb)) = (is_rep_node[a as usize], is_rep_node[b as usize]) {
            if fa != fb {
                let s = sym_s[idx];
                rep_adj.entry(fa).or_default().push((s, fb));
                rep_adj.entry(fb).or_default().push((s, fa));
            }
        }
    }
    for (fa, mut v) in rep_adj {
        if v.len() > k_cand {
            v.select_nth_unstable_by(k_cand, |x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
            v.truncate(k_cand);
        }
        for (_, fb) in v {
            fkeys.push(fkey(fa, fb));
        }
    }
    fkeys.sort_unstable();
    fkeys.dedup();

    let mut ag2 = Agglo::new(0, floor);
    ag2.adj = (0..ag1.adj.len()).map(|_| None).collect();
    ag2.size = ag1.size.clone();
    ag2.root = vec![false; ag1.adj.len()];
    ag2.merges = ag1.merges.clone();
    for &r in &roots {
        ag2.adj[r as usize] = Some(HashMap::new());
        ag2.root[r as usize] = true;
    }
    for fk in fkeys {
        let (fa, fb) = ((fk / base) as u32, (fk % base) as u32);
        let (u, v) = (rep[&fa], rep[&fb]);
        let s = lookup(ukey(u, v)).map_or(floor, |idx| sym_s[idx]);
        ag2.add(fa, fb, s, (ag2.size[fa as usize] * ag2.size[fb as usize]) as f64);
    }
    ag2.start();
    ag2.run(floor, true);
    ag2.finish();
    (Tree::new(n, &ag2.merges, floor), floor, n_kept, roots.len())
}

fn read_graph_bin(path: &str) -> Vec<(u32, u32, f64, f64)> {
    let mut f = BufReader::with_capacity(4 << 20, File::open(path).expect("open graph"));
    let mut raw = Vec::new();
    f.read_to_end(&mut raw).expect("read graph");
    assert_eq!(raw.len() % 24, 0, "graph.bin must be a multiple of 24 bytes");
    let n = raw.len() / 24;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(24) {
        let u = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let v = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let s = f64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let d = f64::from_le_bytes(chunk[16..24].try_into().unwrap());
        out.push((u, v, s, d));
    }
    out
}

fn read_queries_bin(path: &str) -> Vec<(u32, u32, f64)> {
    let mut f = BufReader::with_capacity(4 << 20, File::open(path).expect("open queries"));
    let mut raw = Vec::new();
    f.read_to_end(&mut raw).expect("read queries");
    assert_eq!(raw.len() % 16, 0, "queries.bin must be a multiple of 16 bytes");
    let n = raw.len() / 16;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(16) {
        let q = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let t = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let s = f64::from_le_bytes(chunk[8..16].try_into().unwrap());
        out.push((q, t, s));
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut n: usize = 0;
    let mut graph_path = String::new();
    let mut queries_path = String::new();
    let mut out_path = String::new();
    let mut heldout_path: Option<String> = None;
    let mut mode = String::from("joined"); // joined | placed | leaveout
    let mut k_cand: usize = 100;
    let mut fam_thresh: Option<f64> = None;
    let mut described_min: f64 = 0.5;
    let mut floor_override: Option<f64> = None;
    let mut missing_floor: Option<f64> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--n" => { i += 1; n = args[i].parse().unwrap(); }
            "--graph" => { i += 1; graph_path = args[i].clone(); }
            "--queries" => { i += 1; queries_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--heldout" => { i += 1; heldout_path = Some(args[i].clone()); }
            "--mode" => { i += 1; mode = args[i].clone(); }
            "--k" => { i += 1; k_cand = args[i].parse().unwrap(); }
            "--fam-thresh" => { i += 1; fam_thresh = Some(args[i].parse().unwrap()); }
            "--described-min" => { i += 1; described_min = args[i].parse().unwrap(); }
            "--floor" => { i += 1; floor_override = Some(args[i].parse().unwrap()); }
            "--missing-floor" => { i += 1; missing_floor = Some(args[i].parse().unwrap()); }
            other => panic!("unknown arg: {}", other),
        }
        i += 1;
    }

    let raw_graph = read_graph_bin(&graph_path);
    let queries = read_queries_bin(&queries_path);

    // Optional node remapping for leave-out
    let mut map_to_red: Vec<Option<u32>> = (0..n).map(|x| Some(x as u32)).collect();
    let n_tree = if let Some(hp) = &heldout_path {
        let mut is_held = vec![false; n];
        for line in BufReader::new(File::open(hp).expect("open heldout")).lines() {
            let l = line.unwrap();
            let s = l.trim();
            if !s.is_empty() {
                let idx: usize = s.parse().unwrap();
                is_held[idx] = true;
            }
        }
        let mut next = 0u32;
        for x in 0..n {
            if is_held[x] {
                map_to_red[x] = None;
            } else {
                map_to_red[x] = Some(next);
                next += 1;
            }
        }
        next as usize
    } else {
        n
    };

    let filtered_graph: Vec<(u32, u32, f64, f64)> = if heldout_path.is_some() {
        raw_graph
            .into_iter()
            .filter_map(|(u, v, s, d)| {
                let ru = map_to_red[u as usize]?;
                let rv = map_to_red[v as usize]?;
                Some((ru, rv, s, d))
            })
            .collect()
    } else {
        raw_graph
    };

    let (tree, floor, n_kept, n_fam) = build_tree(
        n_tree,
        &filtered_graph,
        k_cand,
        fam_thresh,
        described_min,
        floor_override,
        missing_floor,
    );
    drop(filtered_graph);

    // Group query rows by query id while preserving output indices
    let mut by_q: HashMap<u32, Vec<usize>> = HashMap::new();
    for (idx, &(q, _, _)) in queries.iter().enumerate() {
        by_q.entry(q).or_default().push(idx);
    }

    let mut out_scores = vec![f64::NAN; queries.len()];
    let mut q_keys: Vec<u32> = by_q.keys().copied().collect();
    q_keys.sort_unstable();

    for q in q_keys {
        let idxs = &by_q[&q];
        if mode == "joined" {
            if let Some(rq) = map_to_red[q as usize] {
                let tvec = tree.joined(rq as usize);
                for &ri in idxs {
                    let (_, t, s) = queries[ri];
                    if let Some(rt) = map_to_red[t as usize] {
                        let tv = tvec[rt as usize];
                        out_scores[ri] = if s.is_finite() && tv.is_finite() {
                            0.5 * (s + tv)
                        } else {
                            s
                        };
                    } else {
                        out_scores[ri] = s;
                    }
                }
            } else {
                for &ri in idxs {
                    out_scores[ri] = queries[ri].2;
                }
            }
        } else {
            // "placed" or "leaveout": exact tree::column(..., None) from src/tree.rs:775-795
            let mut lowest = f64::INFINITY;
            for &ri in idxs {
                let (_, t, s) = queries[ri];
                if map_to_red[t as usize].is_some() && s.is_finite() && s < lowest {
                    lowest = s;
                }
            }
            if !lowest.is_finite() {
                for &ri in idxs {
                    out_scores[ri] = queries[ri].2;
                }
                continue;
            }
            let fill = lowest.min(tree.floor);
            let mut sc = vec![fill; tree.n];
            for &ri in idxs {
                let (_, t, s) = queries[ri];
                if let Some(rt) = map_to_red[t as usize] {
                    if s.is_finite() {
                        sc[rt as usize] = s;
                    }
                }
            }
            let (_, tvec) = tree.place(&sc);
            for &ri in idxs {
                let (_, t, s) = queries[ri];
                if let Some(rt) = map_to_red[t as usize] {
                    let tv = tvec[rt as usize];
                    out_scores[ri] = if s.is_finite() && tv.is_finite() {
                        0.5 * (s + tv)
                    } else {
                        s
                    };
                } else {
                    out_scores[ri] = s;
                }
            }
        }
    }

    let mut w = BufWriter::with_capacity(4 << 20, File::create(&out_path).expect("create out"));
    for v in &out_scores {
        w.write_all(&v.to_le_bytes()).expect("write");
    }
    w.flush().expect("flush");
    println!(
        "DONE n_tree={n_tree} kept_edges={n_kept} n_fam={n_fam} floor={floor:.6} out_rows={}",
        out_scores.len()
    );
}
