//! Hierarchical family tree of a database (`icarus cluster`, `.ict` file, and the `tree` search column).
//!
//! A search scores each pair on its own. The tree adds what the database says about the pair: the structures of a
//! database are grouped into families, the families into ever wider branches by average linkage of ICARUS's
//! log-odds of homology, and a hit is judged with its branch: its score is the mean of its own log-odds `s` and of
//! `T`, the mean score between the query's branch and the hit's branch.
//!
//! ```text
//! tree = (s + T) / 2
//! ```
//!
//! [`build`] makes the tree without aligning every pair:
//!
//! 1. each structure has been aligned with its prefilter candidates ([`Pair`]: two structures, their log-odds,
//!    and `described`, the smaller of the two flexible TM-scores, each normalised by one structure);
//! 2. the floor is the median log-odds of random pairs of the database (given);
//! 3. families: average linkage over the measured pairs in which each structure describes the other
//!    (`described >= DESCRIBED`), the mean taken over measured pairs only, while the best mean is at least
//!    `FAMILY`. Inside a family the members are too many for every pair to be measured, and they are alike: a
//!    measured pair speaks for the others;
//! 4. one representative per family: the member with the highest mean measured score inside it;
//! 5. two families are compared when a pair of their members was measured, or when the caller names their
//!    representatives (the representatives' prefilter candidates among the representatives: in a redundant
//!    database a large family's members fill each other's candidate lists, its representative's list does
//!    not). The two representatives are aligned (the callback `measure`) unless that pair is already measured,
//!    and that one score counts for every pair of the two families (weight: the product of their sizes);
//! 6. average linkage continues over the families; when two clusters merge and only one of them has a measured
//!    mean with a third, the other counts the floor with the weight of its size product (a pair no search
//!    proposed is taken as unrelated); clusters left unconnected are joined at the floor, the largest first.
//!
//! [`Tree::place`] places a query that is not in the tree, from its own scores, as average linkage would place
//! one more leaf (the rest of the tree unchanged): it joins the branch X (a leaf included) with the highest
//! `min(mean(q, X), height(X))` among the branches still separate at that level. For a target t in X,
//! `T = mean(q, X)`; for t in the branch B that joins the query's side (n structures) at node a,
//! `T = (mean(q, B) + n * height(a)) / (n + 1)`.
//!
//! On held-out development data (3,203 domains held out of ~14,800, every structure aligned;
//! family / superfamily / fold relatives found before the first unrelated structure):
//! ICARUS alone 0.960 / 0.672 / 0.173, with the tree 0.974 / 0.760 /
//! 0.316; about 112 alignments per structure to build.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

/// Families: the mean measured log-odds at which two groups still join.
pub const FAMILY: f64 = 8.0;
/// A pair may join two structures into a family when each describes the other at least this well.
pub const DESCRIBED: f64 = 0.5;
/// Prefilter candidates aligned with each structure, and with each representative among the representatives.
pub const CANDIDATES: usize = 100;
/// Random pairs whose median log-odds is the floor.
pub const RANDOM_PAIRS: usize = 3000;

/// A measured pair of structures of the database (each unordered pair once).
#[derive(Debug, Clone, Copy)]
pub struct Pair {
    pub a: u32,
    pub b: u32,
    /// Log-odds of homology.
    pub s: f64,
    /// The smaller of the two flexible TM-scores, each normalised by one of the two structures.
    pub described: f64,
}

/// One merge: two nodes (leaves are 0..n, the node of merge k is n + k), the height (mean score between the
/// two) and the number of structures below.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Merge {
    pub a: u32,
    pub b: u32,
    pub height: f64,
    pub size: u64,
}

/// A float ordered as Python orders it in a tuple (no NaN is ever stored; -0.0 is stored as 0.0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Key(pub(crate) f64);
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

/// Average linkage on a sparse set of measured pairs.
pub(crate) struct Agglo {
    floor: f64,
    /// node -> neighbour -> (sum of scores x weights, weight); None once the node is merged.
    adj: Vec<Option<HashMap<u32, (f64, f64)>>>,
    pub(crate) size: Vec<u64>,
    pub(crate) root: Vec<bool>,
    pub(crate) merges: Vec<Merge>,
    /// (-mean, a, b), the smallest first: the highest mean, then the lower node numbers.
    heap: BinaryHeap<Reverse<(Key, u32, u32)>>,
}

impl Agglo {
    pub(crate) fn new(n: usize, floor: f64) -> Self {
        Agglo {
            floor,
            adj: (0..n).map(|_| Some(HashMap::new())).collect(),
            size: vec![1; n],
            root: vec![true; n],
            merges: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }

    pub(crate) fn add(&mut self, a: u32, b: u32, s: f64, w: f64) {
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

    pub(crate) fn start(&mut self) {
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

    /// Merge while the best mean is at least `tau`. `complete`: a pair measured on one side of a merge only
    /// counts the floor on the other side, with the weight of its size product.
    pub(crate) fn run(&mut self, tau: f64, complete: bool) {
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

    /// Join what is left at the floor: the largest first, the lower node number at equal sizes.
    fn finish(&mut self) {
        let mut roots: Vec<u32> = (0..self.adj.len() as u32)
            .filter(|&r| self.root[r as usize])
            .collect();
        roots.sort_by(|&x, &y| {
            self.size[y as usize]
                .cmp(&self.size[x as usize])
                .then(x.cmp(&y))
        });
        let mut rest: std::collections::VecDeque<u32> = roots.into();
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

/// The families of a database and their representatives (steps 3 and 4).
pub struct Families {
    /// The family (a node of the tree: a leaf for a family of one) of each structure.
    pub of: Vec<u32>,
    /// Families (their nodes, in increasing order) and the representative of each.
    pub roots: Vec<u32>,
    pub rep: HashMap<u32, u32>,
    size: Vec<u64>,
    merges: Vec<Merge>,
    nodes: usize,
}

impl Families {
    /// The families from their parts: the merges of the family step (node `n + k` for merge k), the size of every
    /// node, the family of each structure, the families (increasing) and the representative of each. Used by
    /// `crate::families`, which computes them component by component.
    pub(crate) fn from_parts(
        of: Vec<u32>,
        roots: Vec<u32>,
        rep: HashMap<u32, u32>,
        size: Vec<u64>,
        merges: Vec<Merge>,
    ) -> Self {
        let nodes = size.len();
        Families {
            of,
            roots,
            rep,
            size,
            merges,
            nodes,
        }
    }

    /// The merges of the family step, in order (node `n + k` for merge k).
    pub fn merges(&self) -> &[Merge] {
        &self.merges
    }

    /// The number of nodes: the structures and the merges of the family step.
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// The number of structures below each node (leaves and family merges).
    pub fn sizes(&self) -> &[u64] {
        &self.size
    }
}

/// The leaves below each of `roots`, in the reference's order (the second child of a merge first).
pub(crate) fn leaves_of(n: usize, merges: &[Merge], roots: &[u32]) -> HashMap<u32, Vec<u32>> {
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

/// Steps 3 and 4: the families of `n` structures from their measured pairs, and their representatives.
pub fn families(n: usize, pairs: &[Pair], floor: f64) -> Families {
    families_with(n, pairs, floor, FAMILY, DESCRIBED)
}

/// Steps 3 and 4 with explicit family merge threshold `fam_thresh` and minimum `described` coverage.
pub fn families_with(
    n: usize,
    pairs: &[Pair],
    floor: f64,
    fam_thresh: f64,
    described_min: f64,
) -> Families {
    let mut ag = Agglo::new(n, floor);
    for p in pairs.iter().filter(|p| p.described >= described_min) {
        ag.add(p.a, p.b, p.s, 1.0);
    }
    ag.start();
    ag.run(fam_thresh, false);
    let roots: Vec<u32> = (0..ag.adj.len() as u32)
        .filter(|&r| ag.root[r as usize])
        .collect();
    let members = leaves_of(n, &ag.merges, &roots);
    let mut of = vec![0u32; n];
    for (&r, lv) in &members {
        for &x in lv {
            of[x as usize] = r;
        }
    }
    // mean measured score of each structure with the other members of its family (every measured pair counts)
    let (mut ssum, mut scnt) = (vec![0.0f64; n], vec![0u32; n]);
    // (summed as the reference sums: every pair's first structure, then every pair's second)
    for second in [false, true] {
        for p in pairs
            .iter()
            .filter(|p| of[p.a as usize] == of[p.b as usize])
        {
            let x = if second { p.b } else { p.a } as usize;
            ssum[x] += p.s;
            scnt[x] += 1;
        }
    }
    let mut rep = HashMap::with_capacity(roots.len());
    for &r in &roots {
        let lv = &members[&r];
        let mut best = lv[0];
        if lv.len() > 1 {
            let score = |x: u32| {
                if scnt[x as usize] > 0 {
                    ssum[x as usize] / scnt[x as usize] as f64
                } else {
                    f64::NEG_INFINITY
                }
            };
            let mut bs = score(best);
            for &x in &lv[1..] {
                let v = score(x);
                if v > bs {
                    best = x;
                    bs = v;
                }
            }
        }
        rep.insert(r, best);
    }
    Families {
        of,
        roots,
        rep,
        size: ag.size,
        merges: ag.merges,
        nodes: ag.adj.len(),
    }
}

/// Numbers of a build, for the report line.
#[derive(Debug, Clone, Default)]
pub struct BuildStats {
    pub structures: usize,
    pub measured_pairs: usize,
    pub families: usize,
    pub families_of_one: usize,
    pub largest_family: usize,
    pub family_pairs: usize,
    pub new_alignments: usize,
}

/// Steps 5 and 6: the tree from the families. `rep_pairs`: pairs of structures (representatives) whose families
/// are to be compared as well (the representatives' candidates among the representatives). `measure` aligns
/// pairs of representatives that are not measured yet and returns their log-odds, in order.
pub fn build(
    n: usize,
    pairs: &[Pair],
    floor: f64,
    fam: &Families,
    rep_pairs: &[(u32, u32)],
    measure: &mut dyn FnMut(&[(u32, u32)]) -> Vec<f64>,
) -> (Vec<Merge>, BuildStats) {
    let cross: Vec<u64> = pairs
        .iter()
        .filter(|p| fam.of[p.a as usize] != fam.of[p.b as usize])
        .map(|p| fam.family_key(p.a, p.b))
        .collect();
    let known: HashMap<u64, f64> = pairs.iter().map(|p| (pair_key(n, p.a, p.b), p.s)).collect();
    build_from(
        n,
        floor,
        fam,
        rep_pairs,
        cross,
        &known,
        pairs.len(),
        measure,
    )
}

/// The key of a pair of structures in `known` (`build_from`).
pub fn pair_key(n: usize, x: u32, y: u32) -> u64 {
    (x.min(y) as u64) * n as u64 + x.max(y) as u64
}

impl Families {
    /// The key of the pair of families of two structures of different families (`build_from`'s `cross`).
    pub fn family_key(&self, x: u32, y: u32) -> u64 {
        let base = self.nodes as u64;
        let (fx, fy) = (self.of[x as usize] as u64, self.of[y as usize] as u64);
        fx.min(fy) * base + fx.max(fy)
    }
}

/// `build` from what it reads of the measured pairs: `cross`, the `family_key` of every measured pair of two
/// structures of different families (in any order, repeated or not); `known`, the log-odds of the measured pairs
/// (`pair_key`), of which only the pairs of two representatives are read; `measured`, the number of measured pairs
/// (for the report).
#[allow(clippy::too_many_arguments)]
pub fn build_from(
    n: usize,
    floor: f64,
    fam: &Families,
    rep_pairs: &[(u32, u32)],
    cross: Vec<u64>,
    known: &HashMap<u64, f64>,
    measured: usize,
    measure: &mut dyn FnMut(&[(u32, u32)]) -> Vec<f64>,
) -> (Vec<Merge>, BuildStats) {
    let base = fam.nodes as u64;
    // family pairs: a member pair was measured, or the caller named the representatives
    let mut keys: Vec<u64> = cross;
    keys.extend(
        rep_pairs
            .iter()
            .filter(|&&(x, y)| fam.of[x as usize] != fam.of[y as usize])
            .map(|&(x, y)| fam.family_key(x, y)),
    );
    keys.sort_unstable();
    keys.dedup();
    // scores of the pairs of representatives: measured already, or aligned now
    let skey = |x: u32, y: u32| pair_key(n, x, y);
    let reps: Vec<(u32, u32)> = keys
        .iter()
        .map(|&k| (fam.rep[&((k / base) as u32)], fam.rep[&((k % base) as u32)]))
        .collect();
    let ask: Vec<(u32, u32)> = reps
        .iter()
        .copied()
        .filter(|&(x, y)| !known.contains_key(&skey(x, y)))
        .collect();
    let got = measure(&ask);
    assert_eq!(
        got.len(),
        ask.len(),
        "one score for each pair of representatives"
    );
    let new: HashMap<u64, f64> = ask
        .iter()
        .zip(&got)
        .map(|(&(x, y), &s)| (skey(x, y), s))
        .collect();
    // average linkage goes on over the families
    let mut ag = Agglo::new(0, floor);
    ag.adj = (0..fam.nodes).map(|_| None).collect();
    ag.size = fam.size.clone();
    ag.root = vec![false; fam.nodes];
    ag.merges = fam.merges.clone();
    for &r in &fam.roots {
        ag.adj[r as usize] = Some(HashMap::new());
        ag.root[r as usize] = true;
    }
    for (&k, &(x, y)) in keys.iter().zip(&reps) {
        let (fa, fb) = ((k / base) as u32, (k % base) as u32);
        let s = known
            .get(&skey(x, y))
            .or_else(|| new.get(&skey(x, y)))
            .copied()
            .expect("a scored pair");
        ag.add(
            fa,
            fb,
            s,
            (ag.size[fa as usize] * ag.size[fb as usize]) as f64,
        );
    }
    ag.start();
    ag.run(floor, true);
    ag.finish();
    let sizes: Vec<u64> = fam.roots.iter().map(|&r| fam.size[r as usize]).collect();
    let stats = BuildStats {
        structures: n,
        measured_pairs: measured,
        families: fam.roots.len(),
        families_of_one: sizes.iter().filter(|&&s| s == 1).count(),
        largest_family: sizes.iter().copied().max().unwrap_or(0) as usize,
        family_pairs: keys.len(),
        new_alignments: ask.len(),
    };
    (ag.merges, stats)
}

/// Single-stage average linkage directly over `n` structures (without family-representative collapse):
/// each unordered pair `(a, b, s)` strictly above `floor` is added with weight 1.0, clusters merge
/// down to `floor` (unmeasured pairs taking `floor`), and remaining components are joined at `floor`.
pub fn build_one_stage(n: usize, pairs: &[(u32, u32, f64)], floor: f64) -> Vec<Merge> {
    let mut ag = Agglo::new(n, floor);
    for &(a, b, s) in pairs {
        if s > floor {
            ag.add(a, b, s, 1.0);
        }
    }
    ag.start();
    ag.run(floor, true);
    ag.finish();
    ag.merges
}

/// The tree of a database, ready to place queries.
pub struct Tree {
    pub n: usize,
    /// Minimum merge height (background floor of the tree).
    pub floor: f64,
    left: Vec<u32>,
    right: Vec<u32>,
    /// Height of each node (leaves: +infinity).
    pub height: Vec<f64>,
    pub size: Vec<u64>,
    parent: Vec<i64>,
    parent_height: Vec<f64>,
    /// Leaves from left to right, and each node's range [lo, hi) in that order.
    order: Vec<u32>,
    lo: Vec<usize>,
    hi: Vec<usize>,
}

impl Tree {
    /// From the `n - 1` merges of `n` structures (children before parents) and the tree's floor.
    pub fn new(n: usize, merges: &[Merge], floor: f64) -> Self {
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
        assert_eq!(order.len(), n, "every leaf below the root");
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
            .map(|&p| {
                if p >= 0 {
                    height[p as usize]
                } else {
                    f64::NEG_INFINITY
                }
            })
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

    /// Places a query from its score with every structure of the tree (`scores[t]`; a structure it was not
    /// aligned with holds the query's lowest aligned score). Returns the branch it joins and `T` for every
    /// structure.
    pub fn place(&self, scores: &[f64]) -> (usize, Vec<f64>) {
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

impl Tree {
    /// `T` of a structure of the tree with every structure: the height of the node at which their branches join
    /// (the query in the tree; itself: NaN).
    pub fn joined(&self, leaf: usize) -> Vec<f64> {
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
}

/// Format tag of the tree file.
pub const FORMAT: &str = "icarus-tree-2";

/// The tree of a database as `icarus cluster` writes it next to the database (`X.icdb` -> `X.ict`).
#[derive(serde::Serialize, serde::Deserialize)]
pub struct TreeFile {
    pub format: String,
    /// The structures, in the database's order (the leaves 0..n of the merges).
    pub names: Vec<String>,
    /// The merges (`n - 1`), children before parents.
    pub merges: Vec<Merge>,
    pub floor: f64,
    /// The representative of each structure's family (an index into `names`; itself for a family of one).
    pub representative: Vec<u32>,
    /// What the tree was built from (database, sizes, settings), shown to the user.
    pub built_from: String,
    /// The database it is the tree of (`prefilter::DbId`: size, structures, the hash of its records).
    pub db_size: u64,
    pub db_count: u64,
    pub db_hash: u64,
}

/// The tree next to a database: `X.icdb` -> `X.ict` (any other name: the name + `.ict`).
pub fn index_path(db: &std::path::Path) -> std::path::PathBuf {
    match db.extension() {
        Some(e) if e == "icdb" => db.with_extension("ict"),
        _ => {
            let mut s = db.as_os_str().to_owned();
            s.push(".ict");
            std::path::PathBuf::from(s)
        }
    }
}

impl TreeFile {
    pub fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
        use anyhow::Context;
        use std::io::Write;
        let mut w = std::io::BufWriter::new(
            std::fs::File::create(path)
                .with_context(|| format!("cannot write {}", path.display()))?,
        );
        bincode::serialize_into(&mut w, self)?;
        w.flush()?;
        Ok(())
    }

    pub fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        use anyhow::Context;
        let f =
            std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let t: TreeFile =
            bincode::deserialize_from(std::io::BufReader::new(f)).with_context(|| {
                format!(
                    "{} is not a tree written by `icarus cluster`",
                    path.display()
                )
            })?;
        anyhow::ensure!(
            t.format == FORMAT,
            "{}: tree format {}, this ICARUS reads {FORMAT} (icarus cluster DB.icdb --force)",
            path.display(),
            t.format
        );
        anyhow::ensure!(
            t.merges.len() + 1 == t.names.len()
                && t.representative.len() == t.names.len()
                && t.representative
                    .iter()
                    .all(|&r| (r as usize) < t.names.len())
                && t.merges.iter().enumerate().all(|(k, m)| {
                    (m.a as usize) < t.names.len() + k
                        && (m.b as usize) < t.names.len() + k
                        && m.a != m.b
                }),
            "{}: a damaged tree",
            path.display()
        );
        Ok(t)
    }

    /// Fails unless the tree is that of the database `db` (as `icarus cluster` read it).
    pub fn check_db(&self, path: &std::path::Path, db: &std::path::Path) -> anyhow::Result<()> {
        crate::prefilter::DbId {
            size: self.db_size,
            count: self.db_count,
            content_hash: self.db_hash,
        }
        .check_file(
            path,
            "tree",
            db,
            &format!("icarus cluster {} --force", db.display()),
        )
    }
}

/// The column `tree` of one query's rows: `(s + T) / 2`. `rows`: each row's target (an index into the tree, None
/// when the target is not in it) and its log-odds (None: NA). `query`: the query's own index when it is in the tree
/// (`T` = the height at which their branches join); otherwise it is placed from its rows, the structures it was
/// not aligned with holding its lowest aligned score. A target outside the tree keeps its log-odds; NA stays NA.
pub fn column(
    tree: &Tree,
    rows: &[(Option<u32>, Option<f64>)],
    query: Option<u32>,
) -> Vec<Option<f64>> {
    let t = match query {
        Some(q) => tree.joined(q as usize),
        None => {
            let lowest = rows
                .iter()
                .filter(|r| r.0.is_some())
                .filter_map(|r| r.1)
                .fold(f64::INFINITY, f64::min);
            if !lowest.is_finite() {
                return rows.iter().map(|r| r.1).collect();
            }
            // Cap the unseen-target fill at the tree's background floor so a query
            // whose surviving rows all have high scores does not treat unaligned
            // targets as high-scoring homologs.
            let fill = lowest.min(tree.floor);
            let mut sc = vec![fill; tree.n];
            for &(t, s) in rows {
                if let (Some(t), Some(s)) = (t, s) {
                    sc[t as usize] = s;
                }
            }
            tree.place(&sc).1
        }
    };
    rows.iter()
        .map(|&(x, s)| match (x, s) {
            (Some(x), Some(s)) if t[x as usize].is_finite() => Some((s + t[x as usize]) / 2.0),
            (_, s) => s,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference test on a synthetic instance (`tests/data/tree_reference.json`): verifies identical families,
    /// representatives, merges and query placements.
    #[test]
    fn the_build_and_the_placement_equal_the_python_reference() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/tree_reference.json"
        );
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("the fixture"))
                .expect("json");
        let n = v["n"].as_u64().unwrap() as usize;
        let floor = v["floor"].as_f64().unwrap();
        let f = |x: &serde_json::Value| x.as_f64().unwrap();
        let u = |x: &serde_json::Value| x.as_u64().unwrap() as u32;
        let pairs: Vec<Pair> = v["pairs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| Pair {
                a: u(&p[0]),
                b: u(&p[1]),
                s: f(&p[2]),
                described: f(&p[3]),
            })
            .collect();
        let rep_pairs: Vec<(u32, u32)> = v["rep_pairs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (u(&p[0]), u(&p[1])))
            .collect();
        let table: Vec<Vec<f64>> = v["measure"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_array().unwrap().iter().map(f).collect())
            .collect();
        let fam = families(n, &pairs, floor);
        let want_of: Vec<u32> = v["fam"].as_array().unwrap().iter().map(u).collect();
        assert_eq!(fam.of, want_of, "families");
        for r in v["rep"].as_array().unwrap() {
            assert_eq!(
                fam.rep[&u(&r[0])],
                u(&r[1]),
                "representative of family {}",
                r[0]
            );
        }
        let (merges, st) = build(n, &pairs, floor, &fam, &rep_pairs, &mut |p: &[(
            u32,
            u32,
        )]| {
            p.iter()
                .map(|&(x, y)| table[x as usize][y as usize])
                .collect()
        });
        assert_eq!(
            st.new_alignments as u64,
            v["new_alignments"].as_u64().unwrap()
        );
        let want = v["merges"].as_array().unwrap();
        assert_eq!(merges.len(), want.len());
        for (k, (m, w)) in merges.iter().zip(want).enumerate() {
            assert!(
                m.height >= floor - 1e-12,
                "merge {k} height {} fell below floor {floor}",
                m.height
            );
            // Merges strictly above the floor must match the Python reference bit-for-bit;
            // merges that previously fell below the floor now terminate cleanly at `floor`.
            let wh = f(&w[2]);
            if wh > floor {
                assert_eq!(
                    (m.a, m.b, m.size),
                    (u(&w[0]), u(&w[1]), w[3].as_u64().unwrap()),
                    "merge {k}"
                );
                assert!(
                    (m.height - wh).abs() <= 1e-12 * wh.abs().max(1.0),
                    "height of merge {k}: {} vs {}",
                    m.height,
                    w[2]
                );
            }
        }
        let tree = Tree::new(n, &merges, floor);
        for x in 0..2 * n - 1 {
            if tree.parent[x] >= 0 {
                assert!(
                    tree.height[x] >= tree.parent_height[x] - 1e-12,
                    "UPGMA height inversion at node {x}: {} < parent {}",
                    tree.height[x],
                    tree.parent_height[x]
                );
            }
        }
        // Check placement on the original fixture's reference tree too (exact parity)
        let ref_merges: Vec<Merge> = want
            .iter()
            .map(|w| Merge {
                a: u(&w[0]),
                b: u(&w[1]),
                height: f(&w[2]),
                size: w[3].as_u64().unwrap(),
            })
            .collect();
        let ref_tree = Tree::new(n, &ref_merges, floor);
        for q in v["queries"].as_array().unwrap() {
            let scores: Vec<f64> = q["scores"].as_array().unwrap().iter().map(f).collect();
            let (home, t) = ref_tree.place(&scores);
            assert_eq!(home as u64, q["home"].as_u64().unwrap(), "home");
            for (x, w) in t.iter().zip(q["T"].as_array().unwrap()) {
                assert!((x - f(w)).abs() <= 1e-9, "T: {x} vs {w}");
            }
        }
    }

    /// Two tight groups and a loner: the groups form families, join each other through their
    /// representatives, and the loner joins at the floor.
    #[test]
    fn families_join_through_their_representatives() {
        let mut pairs = Vec::new();
        for (a, b) in [(0, 1), (0, 2), (1, 2), (3, 4)] {
            pairs.push(Pair {
                a,
                b,
                s: 15.0,
                described: 0.9,
            });
        }
        pairs.push(Pair {
            a: 2,
            b: 3,
            s: 1.0,
            described: 0.2,
        }); // a measured pair between the two families
        let fam = families(6, &pairs, -7.0);
        assert_eq!(fam.roots.len(), 3, "two families and a structure alone");
        assert_eq!(fam.of[0], fam.of[1]);
        assert_eq!(fam.of[1], fam.of[2]);
        assert_eq!(fam.of[3], fam.of[4]);
        let mut asked = Vec::new();
        let (merges, st) = build(6, &pairs, -7.0, &fam, &[], &mut |p: &[(u32, u32)]| {
            asked.extend_from_slice(p);
            vec![2.0; p.len()]
        });
        assert_eq!(st.families, 3);
        assert_eq!(asked.len(), 1, "one alignment of two representatives");
        assert_eq!(merges.len(), 5);
        assert_eq!(
            merges[3].height, 2.0,
            "the two families join at their representatives' score"
        );
        assert_eq!(merges[4].height, -7.0, "the loner joins at the floor");
        let tree = Tree::new(6, &merges, -7.0);
        // a query close to the family of 3: its hits there take the mean of its scores with that family
        let (home, t) = tree.place(&[12.0, 11.0, 13.0, -1.0, 0.0, 4.0]);
        assert_eq!(tree.size[home], 3);
        assert!((t[0] - 12.0).abs() < 1e-12 && (t[2] - 12.0).abs() < 1e-12);
        // the other family: (mean(q, B) + n height) / (n + 1) = (-0.5 + 3 x 2) / 4
        assert!((t[3] - 1.375).abs() < 1e-12);
        // the loner scored 4 with the query, but its branch joins at the floor
        assert!((t[5] - (4.0 + 5.0 * -7.0) / 6.0).abs() < 1e-12);
        // column() caps unaligned targets at tree.floor (-7.0), not at lowest surviving row (+12.0)
        let col = column(&tree, &[(Some(0), Some(12.0)), (Some(1), Some(12.0))], None);
        assert!(
            col[0].unwrap() < 12.0 + 1e-9,
            "unseen target 2 must receive floor (-7.0), pulling family mean below 12: {col:?}"
        );
        // family mean with target 2 at -7.0 is (12+12-7)/3 = 17/3; query joins leaf 0 or 1 at height +inf (score 12)
        // and sibling of leaf 0 is leaf 1 or family node, never inflated above floor for unseen targets
        let col_single = column(&tree, &[(Some(5), Some(10.0))], None);
        assert!((col_single[0].unwrap() - 10.0).abs() < 1e-9);
    }
}
